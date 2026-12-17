"""Prompt templates: assemble the system prompt, few-shot examples and final question for each mode.

A template turns an item into one or more `queries` (prompt, labels), and their label probabilities into an output
`row`; `prompt_starts_for_cache` are the parts shared by all items. Template files are YAML or JSON.

Fields ({name}) in a system_prompt/prompt_format are filled in by choicellm ({n}, {scale}, ...; SPECIAL_FIELDS), else
from the prompt file's own extra top-level keys (`file_fields`), else from the input (`input_fields`): {item} is the
input line, other fields are columns of a CSV input with a header (and keys of each few-shot example).
"""
import csv
import json
import logging
import os
import string
from dataclasses import dataclass, field
from typing import Optional, Union

from . import results

Prompt = Union[str, list[dict]]


@dataclass(kw_only=True)
class PromptTemplate:
    mode: str
    is_chat: bool
    system_prompt: str
    examples: list           # list of (user_content, assistant_response) tuples, already rendered
    prompt: str              # the final question, with `{}` placeholder(s) for the item(s)
    labels_for_logits: list  # the tokens whose probabilities the backend should read
    input_fields: list = field(default_factory=list)   # the input fields the prompt uses: 'item', column names
    file_fields: list = field(default_factory=list)    # the prompt file's own top-level keys filled into the prompts

    def format(self, *items, **fields) -> Prompt:
        """The prompt for the item (or multiple-choice options) and, by name, any other input fields (columns)."""
        final_user = self.prompt.format(*items, **fields)
        if self.is_chat:
            return self._messages(final_user)
        return '\n\n'.join([self.system_prompt] + [f'{u} {a}' for u, a in self.examples] + [final_user])

    def _messages(self, final_user: str) -> list[dict]:
        messages = [{'role': 'system', 'content': self.system_prompt}]
        for user, assistant in self.examples:
            messages.append({'role': 'user', 'content': user})
            messages.append({'role': 'assistant', 'content': assistant})
        messages.append({'role': 'user', 'content': final_user})
        return messages

    @property
    def prompt_start_for_cache(self) -> Prompt:
        """Everything up to (but excluding) the final question -- shared across items, so cacheable."""
        if self.is_chat:
            return self._messages(final_user='')[:-1]
        return '\n\n'.join([self.system_prompt] + [f'{u} {a}' for u, a in self.examples])

    @property
    def prompt_starts_for_cache(self) -> list:
        return [self.prompt_start_for_cache]

    def labels_for(self, item) -> Optional[list]:
        """The labels for this item, if they differ per item; None means `labels_for_logits`."""
        return None

    def queries(self, item) -> list[tuple]:
        """The (prompt, labels or None) pairs to score for this item."""
        return [(self.format(*item.format_args, **item.format_kwargs), self.labels_for(item))]

    def row(self, item, probs_per_query: list) -> dict:
        return self.result(item, probs_per_query[0])

    def result(self, item, probs) -> dict:
        raise NotImplementedError

    def __str__(self):
        """The prompt as the model sees it, with {} where the item (or choices) go, and {name} for input columns."""
        n_positional = sum(1 for _, f, _, _ in string.Formatter().parse(self.prompt) if f == '')
        final_user = self.prompt.format(*['{}'] * n_positional,
                                        **{f: '{' + f + '}' for f in self.input_fields if f != 'item'})
        if self.is_chat:
            return json.dumps(self._messages(final_user), indent=2)
        return '\n\n'.join([self.system_prompt] + [f'{u} {a}' for u, a in self.examples] + [final_user])

    @classmethod
    def from_file(cls, file) -> "PromptTemplate":
        """From a YAML or JSON file (object or path). A CSV file of examples is relative to the prompt file's folder."""
        if not hasattr(file, 'read'):
            with open(file) as f:
                return cls.from_file(f)
        name = getattr(file, 'name', None)
        base_dir = os.path.dirname(name) if isinstance(name, str) else None
        return cls.from_dict(parse(file.read(), name or 'the prompt file'), base_dir=base_dir)

    from_json = from_file   # (older name)

    @classmethod
    def from_dict(cls, data: dict, base_dir=None) -> "PromptTemplate":
        """`examples` may be the path of a CSV file (see read_examples_csv), relative to `base_dir`."""
        if isinstance(data.get('examples'), str):
            data = dict(data, examples=read_examples_csv(os.path.join(base_dir or '', data['examples']), data))
        data = _strip_prompt_newlines({k: v for k, v in data.items() if not k.startswith('_')})   # _comment etc.
        data = _without_unused_keys(data, prompt_kind(data))
        data, file_fields = _fill_in_file_fields(data, prompt_kind(data))
        data = _escape_undefined_fields(data, prompt_kind(data))
        if 'chat' not in data:
            logging.warning('WARNING: The prompt file does not specify whether to use chat-style prompting; assuming "chat": false')
        is_chat = data.pop('chat', False)
        mode = MODE_ALIASES.get(data['mode'], data['mode'])
        del data['mode']

        if mode == 'categorical' and not data.pop('exclusive', True):
            return MultiLabelTemplate.build(is_chat=is_chat, file_fields=file_fields, **data)
        if mode == 'categorical':
            data['categories'], data['examples'] = _exclusive_categories(
                data['categories'], data.get('examples', []), _input_fields(data.get('prompt_format', '')))

        if mode == 'multiple-choice' and 'labels' not in data:
            data['labels'] = list(string.ascii_uppercase)

        if mode == 'scalar':
            template_cls, built = ScalarTemplate, _build_scalar(**data)
        elif mode == 'categorical':
            template_cls, built = CategoricalTemplate, _build_categorical(**data)
        elif mode == 'multiple-choice':
            template_cls, built = MultipleChoiceTemplate, _build_multiple_choice(**data)
        else:
            raise ValueError(f'Unknown prompt mode: {mode!r} (expected scalar, categorical or multiple-choice)')

        # Labels are kept bare; whether a leading space belongs to the label token or goes onto the prompt
        # depends on the tokenizer, so the backends work that out (see backends.base.plan_label_tokens).
        return template_cls(mode=mode, is_chat=is_chat, file_fields=file_fields, **built)


MODE_ALIASES = {'comparative': 'multiple-choice'}   # (older name)


def prompt_kind(data: dict) -> Optional[str]:
    """The mode, or 'multi-label' for a categorical prompt set with exclusive: false."""
    if data.get('mode') == 'categorical' and data.get('exclusive') is False:
        return 'multi-label'
    return MODE_ALIASES.get(data.get('mode'), data.get('mode'))


# The keys each kind of prompt file uses (besides keys starting with '_', for comments); scalar prompts also use
# any other key their system_prompt/prompt_format refers to, as {key}.
_COMMON_KEYS = {'mode', 'chat', 'system_prompt', 'prompt_format', 'examples'}
_KEYS = {'scalar': {'scale'}, 'categorical': {'exclusive', 'categories', 'labels'},
         'multi-label': {'exclusive', 'categories', 'scale'}, 'multiple-choice': {'n_choices', 'labels'}}
_EXAMPLE_KEYS = {'scalar': {'item', 'target_value'}, 'categorical': {'item', 'target_index'},
                 'multiple-choice': {'options', 'target_index'}}   # (multi-label: checked in _example_values)
_CATEGORY_KEYS = {'categorical': {'description'}, 'multi-label': {'description', 'system_prompt', 'prompt_format'}}


def _without_unused_keys(data: dict, kind) -> dict:
    """The data without the top-level keys this kind of prompt doesn't use; with a warning about any unused keys,
    also in examples and categories."""
    if kind not in _KEYS:
        return data   # (an unknown mode is an error later)
    used = _COMMON_KEYS | _KEYS[kind]
    used |= {f for text in _prompts(data) for f in _format_fields(text) if f not in SPECIAL_FIELDS}   # file fields
    unused = [repr(k) for k in data if k not in used]
    example_keys = _EXAMPLE_KEYS.get(kind, set()) | {f for text in _prompts(data, ('prompt_format',))
                                                     for f in _format_fields(text)}
    for i, example in enumerate(data.get('examples') or []):
        if kind in _EXAMPLE_KEYS and isinstance(example, dict) and (kind != 'categorical' or 'target_index' in example):
            unused += [f'examples[{i}].{k}' for k in example if k not in example_keys and not k.startswith('_')]
    if kind in _CATEGORY_KEYS and isinstance(data.get('categories'), dict):
        for name, category in data['categories'].items():
            if isinstance(category, dict):
                unused += [f'categories.{name}.{k}' for k in category
                           if k not in _CATEGORY_KEYS[kind] and not k.startswith('_')]
    if unused:
        logging.warning(f'WARNING: Not used by a {kind} prompt file, so ignored: {", ".join(unused)}.')
    return {k: v for k, v in data.items() if k in used}


def _prompts(data: dict, keys=('system_prompt', 'prompt_format')) -> list:
    """The system_prompt(s)/prompt_format(s) in raw prompt file data: the shared ones, and any per category."""
    categories = data.get('categories') if isinstance(data.get('categories'), dict) else {}
    parts = [data] + [c for c in categories.values() if isinstance(c, dict)]
    return [part[key] for part in parts for key in keys if isinstance(part.get(key), str)]


def _fill_in_file_fields(data: dict, kind) -> tuple[dict, list]:
    """The data with its own extra top-level keys (kept by _without_unused_keys) filled into its system_prompt(s) and
    prompt_format(s); and the names of these keys."""
    if kind not in _KEYS:
        return data, []
    own = {k: v.rstrip('\n') if isinstance(v, str) else v for k, v in data.items()
           if k not in _COMMON_KEYS | _KEYS[kind]}
    if not own:
        return data, []
    fill = lambda part: {k: _fill_in(v, own) if k in ('system_prompt', 'prompt_format') and isinstance(v, str) else v
                         for k, v in part.items() if k not in own}
    data = fill(data)
    if isinstance(data.get('categories'), dict):
        data['categories'] = {name: fill(c) if isinstance(c, dict) else c for name, c in data['categories'].items()}
    return data, list(own)


def _fill_in(text: str, values: dict, escape=()) -> str:
    """The text with the fields in `values` filled in (as is: they may contain fields themselves), and those in
    `escape` turned into literal text; other fields, and escaped braces, are left for later."""
    formatter, out = string.Formatter(), []
    for literal, name, spec, conversion in formatter.parse(text):
        out.append(literal.replace('{', '{{').replace('}', '}}'))
        if name is None:
            continue
        if name in values:
            out.append(format(formatter.convert_field(values[name], conversion), spec or ''))
            continue
        field_text = '{' + name + (f'!{conversion}' if conversion else '') + (f':{spec}' if spec else '') + '}'
        out.append(field_text.replace('{', '{{').replace('}', '}}') if name in escape else field_text)
    return ''.join(out)


# The fields choicellm fills in, per kind of prompt file: in system_prompt, and in prompt_format.
_SCALE_FIELDS = {'scale', 'scale_min', 'scale_max'}
_DEFINED_FIELDS = {
    'scalar': (_SCALE_FIELDS, {'n', 'label_hint'} | _SCALE_FIELDS),
    'multi-label': (_SCALE_FIELDS | {'category', 'description'},
                    _SCALE_FIELDS | {'n', 'label_hint', 'category', 'description'}),
    'categorical': ({'categories'}, {'n', 'label_hint', 'categories'}),
    'multiple-choice': (set(), {'n', 'label_hint', 'choices'}),
}


def _escape_undefined_fields(data: dict, kind) -> dict:
    """The data with fields that nothing fills in turned into literal text, with a warning. In a prompt_format, other
    fields are input columns, unless there are examples and none of them has that key."""
    if kind not in _DEFINED_FIELDS:
        return data
    examples = [e for e in data.get('examples') or [] if isinstance(e, dict)]
    example_keys = {k for e in examples for k in e}
    is_input = lambda f: f and f not in SPECIAL_FIELDS and (f == 'item' or not examples or f in example_keys)
    undefined = {}   # field -> None (an ordered set)

    def escape(part):
        part = dict(part)
        for key, defined in zip(('system_prompt', 'prompt_format'), _DEFINED_FIELDS[kind]):
            if isinstance(part.get(key), str):
                here = [f for f in _format_fields(part[key], positional=True)
                        if f not in defined and (key == 'system_prompt' or not is_input(f))]
                undefined.update(dict.fromkeys(here))
                part[key] = _fill_in(part[key], {}, escape=here)
        return part

    data = escape(data)
    if isinstance(data.get('categories'), dict):
        data['categories'] = {name: escape(c) if isinstance(c, dict) else c for name, c in data['categories'].items()}
    if undefined:
        fields = ', '.join('{' + f + '}' for f in undefined)
        logging.warning(f'WARNING: Nothing defines {fields} in the prompt (not choicellm, nor a top-level key of the '
                        f'prompt file, nor a key of the examples (input column)), so it is kept as literal text; '
                        f'write {fields.replace("{", "{{").replace("}", "}}")} to avoid this warning.')
    return data


def parse(text: str, name: str = 'the prompt file') -> dict:
    """JSON, or else YAML (needs PyYAML)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    try:
        import yaml
    except ImportError:
        raise SystemExit(f'Reading YAML ({name}) needs PyYAML: pip install pyyaml')
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f'{name} is not a JSON or YAML object.')
    return data


@dataclass(kw_only=True)
class ScalarTemplate(PromptTemplate):
    scale: list

    @property
    def n_choices(self) -> int:
        return len(self.scale)

    def result(self, item, probs) -> dict:
        return results.scalar_row(item, probs, self.scale)


@dataclass(kw_only=True)
class CategoricalTemplate(PromptTemplate):
    category_names: list

    def result(self, item, probs) -> dict:
        return results.categorical_row(item, probs, self.category_names)


@dataclass(kw_only=True)
class MultipleChoiceTemplate(PromptTemplate):
    """The options differ per item (input columns option1..optionN), e.g. an item among sampled others."""
    n_choices: int
    options_as_labels: bool = False

    def labels_for(self, item) -> Optional[list]:
        return [str(c) for c in item.choices] if self.options_as_labels else None

    def result(self, item, probs) -> dict:
        return results.multiple_choice_row(item, probs)


@dataclass(kw_only=True)
class MultiLabelTemplate:
    """Categorical, not mutually exclusive: one scalar prompt per category; one output row per item."""
    is_chat: bool
    categories: dict    # category name -> ScalarTemplate
    scale: list
    mode: str = 'categorical'
    file_fields: list = field(default_factory=list)

    @classmethod
    def build(cls, *, is_chat, categories, examples, scale, system_prompt=None, prompt_format=None, file_fields=()):
        templates = {}
        input_fields = list(dict.fromkeys(f for category in _normalize_categories(categories).values()
                                          for f in _input_fields(category.get('prompt_format', prompt_format) or '')))
        for name, category in _normalize_categories(categories).items():
            category = _strip_prompt_newlines(category)
            own_system_prompt = category.get('system_prompt', system_prompt)
            own_prompt_format = category.get('prompt_format', prompt_format)
            if own_system_prompt is None or own_prompt_format is None:
                raise ValueError(f'Category {name!r} has no system_prompt/prompt_format, and there is no shared one.')
            built = _build_scalar(own_system_prompt, own_prompt_format,
                                  _examples_for(name, examples, categories, input_fields), scale,
                                  category=name, description=category.get('description', ''))
            templates[name] = ScalarTemplate(mode='scalar', is_chat=is_chat, **built)
        return cls(is_chat=is_chat, categories=templates, scale=list(scale), file_fields=list(file_fields))

    def select(self, names) -> "MultiLabelTemplate":
        """Only these categories (e.g. to run them on different machines)."""
        unknown = [n for n in names if n not in self.categories]
        if unknown:
            raise ValueError(f'Unknown categories: {unknown} (this prompt set has: {list(self.categories)}).')
        return MultiLabelTemplate(is_chat=self.is_chat, categories={n: self.categories[n] for n in names},
                                  scale=self.scale, file_fields=self.file_fields)

    @property
    def labels_for_logits(self) -> list:
        return [str(i) for i in self.scale]

    @property
    def prompt_starts_for_cache(self) -> list:
        return [t.prompt_start_for_cache for t in self.categories.values()]

    @property
    def input_fields(self) -> list:
        return list(dict.fromkeys(f for t in self.categories.values() for f in t.input_fields))

    def queries(self, item) -> list[tuple]:
        return [(t.format(*item.format_args, **item.format_kwargs), None) for t in self.categories.values()]

    def row(self, item, probs_per_query: list) -> dict:
        return results.multilabel_row(item, dict(zip(self.categories, probs_per_query)), self.scale)

    def __str__(self):
        return '\n\n'.join(f'======= {name} =======\n{t}' for name, t in self.categories.items())


RESERVED_EXAMPLE_KEYS = ('item', 'include-in', 'exclude-from')

# Fields choicellm fills in itself (where they apply); a prompt file's top-level keys or input columns with these names
# are not used in the prompts.
SPECIAL_FIELDS = sorted({'n', 'label_hint', 'choices', 'category', 'description', 'categories', 'scale', 'scale_min',
                         'scale_max'})


def _format_fields(text: str, positional=False) -> list:
    """The named fields in a format string (with positional=True also '' for {}), in order, without duplicates."""
    return list(dict.fromkeys(f for _, f, _, _ in string.Formatter().parse(text) if f or (positional and f == '')))


def _input_fields(prompt_format: str, filled=()) -> list:
    """The fields of a prompt_format that come from the input: 'item', and column names."""
    return [f for f in _format_fields(prompt_format) if f not in SPECIAL_FIELDS and f not in filled]


def _final_question(prompt_format: str, values: dict, placeholders=None) -> str:
    """The prompt_format with `values` filled in, still a format string: with {} for the item (or, `placeholders`,
    the choices), {name} for columns, and literal braces still escaped."""
    escaped = {k: v.replace('{', '{{').replace('}', '}}') if isinstance(v, str) else v for k, v in values.items()}
    return _fill_in(prompt_format, {**escaped, **(placeholders or {'item': '{}'})})


def _example_inputs(example: dict, input_fields) -> dict:
    missing = [f for f in input_fields if f not in example]
    if missing:
        raise ValueError(f'Example {_name(example)} lacks {missing}, which the prompt_format uses.')
    return {f: example[f] for f in input_fields}


def _name(example: dict) -> str:
    """For messages: the example's item (or else its first value), shortened."""
    text = str(example.get('item', next(iter(example.values()), '')))
    return repr(text if len(text) <= 60 else text[:57] + '...')


def _strip_prompt_newlines(data: dict) -> dict:
    """Without trailing newlines in system_prompt/prompt_format: YAML's `|` adds one, practically never intended."""
    return {k: v.rstrip('\n') if k in ('system_prompt', 'prompt_format') and isinstance(v, str) else v
            for k, v in data.items()}


def _normalize_categories(categories: dict) -> dict:
    """name -> {'description': ..., and optionally 'system_prompt', 'prompt_format'}."""
    normalized = {}
    for name, category in categories.items():
        if name in RESERVED_EXAMPLE_KEYS:
            raise ValueError(f'{name!r} cannot be a category name (it is reserved for examples).')
        normalized[name] = {'description': category} if isinstance(category, str) else dict(category or {})
    return normalized


def _example_values(example: dict, categories, input_fields=()) -> tuple[dict, set, dict]:
    """An example's target value per category, the categories it is used for, and its input fields; with checks."""
    names = list(categories)
    clash = [f for f in input_fields if f in names]
    if clash:
        raise ValueError(f'{clash} are both categories and input fields (in a prompt_format); rename one.')
    unknown = [k for k in example if k not in RESERVED_EXAMPLE_KEYS and k not in names and k not in input_fields
               and not k.startswith('_')]
    if unknown:
        raise ValueError(f'Example {_name(example)} has unknown categories/keys: {unknown} (categories: {names}).')
    if 'include-in' in example and 'exclude-from' in example:
        raise ValueError(f'Example {_name(example)} has both include-in and exclude-from; use one.')
    values = {k: v for k, v in example.items() if k in names}
    used = set(names)
    if 'include-in' in example:
        used = set(_name_list(example['include-in'], names, example))
    elif 'exclude-from' in example:
        used -= set(_name_list(example['exclude-from'], names, example))
    inputs = {k: v for k, v in example.items() if k == 'item' or k in input_fields}
    return values, used, inputs


def _name_list(value, names, example) -> list:
    listed = [v.strip() for v in value.split(',')] if isinstance(value, str) else list(value)
    unknown = [v for v in listed if v not in names]
    if unknown:
        raise ValueError(f'Example {_name(example)} lists unknown categories: {unknown} (categories: {names}).')
    return listed


LIST_KEYS = ('include-in', 'exclude-from')   # in a CSV file of examples: category names separated by ';'


def read_examples_csv(path, data: dict) -> list:
    """Few-shot examples from a CSV file with a header: the input columns (`item`, or the prompt_format's other
    fields) as text; a column per category (or `target_value`, `target_index`) with a number, empty if not given; and
    optionally `include-in` (or `exclude-from`), with categories separated by ';', empty for all categories."""
    if prompt_kind(data) == 'multiple-choice':
        raise ValueError(f'Multiple-choice examples (lists of options) cannot come from a CSV file ({path}).')
    numeric = set(data.get('categories') or {}) | {'target_value', 'target_index'}
    examples = []
    with open(path, newline='', encoding='utf-8') as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            if None in row:
                raise ValueError(f'{path}, example {i}: more cells than columns in the header.')
            example = {}
            for key, value in row.items():
                value = value or ''   # (None: fewer cells than columns)
                if key in LIST_KEYS:
                    names = [name.strip() for name in value.split(';') if name.strip()]
                    if names:
                        example[key] = names
                elif key in numeric:
                    if value.strip():
                        example[key] = _number(value, f'{path}, example {i}, {key}')
                else:
                    example[key] = value
            if any(row.values()):   # (not an empty row)
                examples.append(example)
    return examples


def _number(text: str, where: str):
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            raise ValueError(f'{where}: not a number: {text!r}') from None


def examples_csv(data: dict) -> tuple[list, list]:
    """A prompt file's few-shot examples for a CSV file (see read_examples_csv): the column names, and the rows
    (dicts). A column for each category (examples with a target_index get a 1 there); include-in, and exclude-from
    if any example has it."""
    kind = prompt_kind(data)
    if kind not in ('scalar', 'categorical', 'multi-label'):
        raise ValueError(f'Only scalar and categorical examples can go in a CSV file, not {kind} ones.')
    if isinstance(data.get('examples'), str):
        raise ValueError(f'The examples are in a CSV file already: {data["examples"]}')
    categories = list(_normalize_categories(data['categories'])) if kind != 'scalar' else []
    rows = []
    for example in data.get('examples') or []:
        row = dict(example)
        if categories and 'target_index' in row:
            row[categories[row.pop('target_index')]] = 1
        for key in LIST_KEYS:
            if key in row:
                row[key] = ';'.join(_name_list(row[key], categories, example))
        rows.append(row)
    targets = categories or ['target_value']
    targets += [key for key in LIST_KEYS if any(key in row for row in rows)
                or (key == 'include-in' and kind == 'multi-label')]
    others = list(dict.fromkeys(k for row in rows for k in row if k not in targets))
    columns = [k for k in others if not k.startswith('_')] + targets + [k for k in others if k.startswith('_')]
    return columns, rows


def replace_examples(text: str, value) -> str:
    """A prompt file's text with `examples: <value>` instead of its examples. Comments and layout are kept, if it is
    YAML with a top-level `examples:` block; otherwise (with a warning) the data is written anew, as YAML."""
    import re
    data = parse(text)
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if re.match(r'examples\s*:', line)), None)
    if start is not None:
        end = start + 1
        while end < len(lines) and (not lines[end].strip() or lines[end][0] in ' \t-#'):
            end += 1
        while end > start + 1 and (not lines[end - 1].strip() or lines[end - 1].startswith('#')):
            end -= 1   # (blank lines and comments before the next key belong to that key)
        new_text = ''.join(lines[:start] + [to_yaml({'examples': value})] + lines[end:])
        try:
            if parse(new_text) == dict(data, examples=value):
                return new_text
        except Exception:
            pass
    try:
        json.loads(text)
    except json.JSONDecodeError:
        logging.warning('WARNING: Could not keep the layout and comments of the prompt file; written anew, as YAML.')
    return to_yaml(dict(data, examples=value))


def _examples_for(category: str, examples: list, categories, input_fields=()) -> list:
    """The scalar examples ({'item', ..., 'target_value'}) for one category, in the order listed."""
    selected = []
    for example in examples:
        values, used, inputs = _example_values(example, categories, input_fields)
        if category in used:
            selected.append({**inputs, 'target_value': values.get(category, 0)})
    return selected


def _exclusive_categories(categories: dict, examples: list, input_fields=()) -> tuple[dict, list]:
    """For mutually exclusive categorical prompts: name -> description, and examples with a target_index (also
    accepting examples in the prompt-set format, with value 1 for exactly one category)."""
    normalized = _normalize_categories(categories)
    per_category = [k for k, c in normalized.items() if 'system_prompt' in c or 'prompt_format' in c]
    if per_category:
        raise ValueError(f'Per-category prompts ({per_category}) need "exclusive: false"; mutually exclusive '
                         f'categories share one prompt.')
    converted = []
    for example in examples:
        if 'target_index' in example:
            converted.append(example)
            continue
        if 'include-in' in example or 'exclude-from' in example:
            raise ValueError(f'include-in/exclude-from need "exclusive: false" (example {_name(example)}).')
        values, _, inputs = _example_values(example, normalized, input_fields)
        chosen = [k for k, v in values.items() if v]
        if len(chosen) != 1 or values[chosen[0]] != 1:
            raise ValueError(f'With exclusive categories, an example needs exactly one category with value 1; '
                             f'{_name(example)} has {values}.')
        converted.append({**inputs, 'target_index': list(normalized).index(chosen[0])})
    return {name: c.get('description', '') for name, c in normalized.items()}, converted


def _build_scalar(system_prompt, prompt_format, examples, scale, **format_fields) -> dict:
    original_scale = scale
    if all(isinstance(n, int) for n in scale):
        rating_as_int = True
        scale = list(scale)
    else:
        rating_as_int = False
        scale = [float(n) for n in scale]

    labels = [str(number) for number in scale]
    scale_min, scale_max = scale[0], scale[-1]
    format_fields = dict(format_fields, scale=', '.join(labels), scale_min=scale_min, scale_max=scale_max)
    system_prompt = system_prompt.format(**format_fields)
    label_hint = f' (on scale {scale_min}-{scale_max})'
    input_fields = _input_fields(prompt_format, format_fields)

    examples_list = []
    n = 0  # in case there are no examples
    for n, example in enumerate(examples, start=1):
        rating_scaled = example['target_value'] * (scale_max - scale_min) + scale_min
        rating_scaled = int(rating_scaled) if rating_as_int else float(rating_scaled)
        examples_list.append((
            prompt_format.format(n=n, label_hint=label_hint, **_example_inputs(example, input_fields), **format_fields),
            str(rating_scaled),
        ))
    prompt = _final_question(prompt_format, dict(n=n + 1, label_hint=label_hint, **format_fields))

    return dict(
        system_prompt=system_prompt,
        examples=examples_list,
        prompt=prompt,
        labels_for_logits=[str(i) for i in original_scale],
        scale=list(original_scale),
        input_fields=input_fields,
    )


def _build_categorical(system_prompt, prompt_format, examples, categories, labels=None) -> dict:
    """With `labels` (e.g. A, B, C) the model answers with a label; without, with the category name itself."""
    category_names = list(categories.keys())
    if labels:
        categories_full = '\n'.join(f'{l}. {c}: {d}' for l, (c, d) in zip(labels, categories.items()))
        answers = labels[:len(categories)]
        answer_for = lambda i: f'{labels[i]} ({category_names[i]})'
    else:
        categories_full = '\n'.join(f'- {c}: {d}' for c, d in categories.items())
        answers = category_names
        answer_for = lambda i: category_names[i]
    system_prompt = system_prompt.format(categories=categories_full)
    prompt_format = _fill_in(prompt_format, {'categories': categories_full})
    label_hint = f' (choose from {"/".join(answers)})'
    input_fields = _input_fields(prompt_format)

    examples_list = []
    n = 0
    for n, example in enumerate(examples, start=1):
        examples_list.append((
            prompt_format.format(n=n, label_hint=label_hint, **_example_inputs(example, input_fields)),
            answer_for(example['target_index']),
        ))
    prompt = _final_question(prompt_format, dict(n=n + 1, label_hint=label_hint))

    return dict(
        system_prompt=system_prompt,
        examples=examples_list,
        prompt=prompt,
        labels_for_logits=answers,
        category_names=category_names,
        input_fields=input_fields,
    )


def _build_multiple_choice(system_prompt, prompt_format, n_choices, examples, labels=None) -> dict:
    """With `labels` (e.g. A, B, C) the model answers with a label; with "options", with the option itself."""
    system_prompt = system_prompt.format()   # (as in the other modes: {{ and }} for literal braces)
    options_as_labels = labels == 'options'
    labels = None if options_as_labels else labels[:n_choices]

    def make_choices_str(choices):
        if labels:
            return '\n'.join(f'{label}. {choice}' for label, choice in zip(labels, choices))
        return '\n'.join(f'- {choice}' for choice in choices)

    label_hint = f' (choose from {"/".join(labels)})' if labels else ''
    input_fields = _input_fields(prompt_format)

    examples_list = []
    n = 0
    for n, example in enumerate(examples, start=1):
        options = list(example['options'])
        target_index = example['target_index']
        if target_index >= n_choices:   # keep the target among the first n_choices options
            options[target_index % n_choices] = options[target_index]
            target_index %= n_choices
        options = options[:n_choices]
        examples_list.append((
            prompt_format.format(n=n, choices=make_choices_str(options), label_hint=label_hint,
                                 **_example_inputs(example, input_fields)),
            options[target_index] if options_as_labels else labels[target_index],
        ))
    prompt = _final_question(prompt_format, dict(n=n + 1, label_hint=label_hint),
                             placeholders={'choices': make_choices_str(['{}'] * n_choices)})

    return dict(
        system_prompt=system_prompt,
        examples=examples_list,
        prompt=prompt,
        labels_for_logits=[] if options_as_labels else labels,
        n_choices=n_choices,
        options_as_labels=options_as_labels,
        input_fields=input_fields,
    )


# ---------------------------------------------------------------------------
# Example templates (for the `choicellm-template` helper command).
# ---------------------------------------------------------------------------

TEMPLATE_SCALAR = {
    "mode": "scalar",
    "chat": False,
    "system_prompt": "# Concrete vs. abstract\n\nSome words and phrases are more concrete, some are more abstract. "
                     "We can indicate how concrete a given word or phrase is, as a rating on a scale {scale}, "
                     "with {scale_min} very abstract, and {scale_max} very concrete.",
    "prompt_format": "## Example {n}.\n\nWord/phrase: {item}\n\nConcreteness rating{label_hint}:",
    "scale": [1, 2, 3, 4, 5],
    "examples": [
        {"item": "essentialness", "target_value": 0.0},
        {"item": "frangipane", "target_value": 1.0},
        {"item": "although", "target_value": 0.0},
        {"item": "blackbird", "target_value": 1.0},
        {"item": "bat", "target_value": 1.0},
        {"item": "hope", "target_value": 0.0},
    ],
    "_comment": "In the examples, \"target_value\" is the target rating as a float between [0, 1]. This will be automatically mapped to whichever scale is used. This facilitates trying different scales with the same examples."
}

TEMPLATE_SCALAR_CHAT = TEMPLATE_SCALAR.copy()
TEMPLATE_SCALAR_CHAT.update({
    'chat': True,
    'system_prompt': 'Some words and phrases are more concrete, some are more abstract. You are a helpful assistant, '
                     'who is an expert on rating how *concrete* a given word or phrase is, as a rating on a scale '
                     '{scale}, with {scale_min} very abstract, and {scale_max} very concrete.',
    'prompt_format': '## Question {n}.\n\nWord/phrase: {item}\n\nHow concrete is this{label_hint}?',
})

TEMPLATE_MULTIPLE_CHOICE = {
    "mode": "multiple-choice",
    "chat": False,
    "system_prompt": "# Concrete vs. abstract\n\nSome words and phrases are more concrete, some are more abstract. "
                     "We can often tell which word or phrase, from a given set, is the _most concrete_ one.",
    "prompt_format": "## Example {n}.\n\n{choices}\n\nThe most concrete is{label_hint}:",
    "n_choices": 4,
    "labels": ["A", "B", "C", "D"],
    "examples": [
        {"options": ["essentialness", "simulation", "bat", "living"], "target_index": 2},
        {"options": ["blackbird", "high", "cause", "although"], "target_index": 0},
        {"options": ["signature", "frangipane", "hope", "simulation"], "target_index": 1},
    ],
    "_comment": "Each input row has the options, as columns option1, option2, ... (e.g. an item among others, from choicellm-compare sample). The prompt_format may use other columns too, like {question} (then also a key of each example). Labels may be any strings (also several tokens long), or \"options\" to have the model answer with the option itself; if omitted, A, B, C, ... are used. Under \"examples\", \"target_index\" is always the integer index of the correct choice in the list, 0-based."
}

TEMPLATE_MULTIPLE_CHOICE_CHAT = TEMPLATE_MULTIPLE_CHOICE.copy()
TEMPLATE_MULTIPLE_CHOICE_CHAT.update({
    'chat': True,
    'system_prompt': 'Some words and phrases are more concrete, some are more abstract. You are a helpful assistant, '
                     'who is an expert on deciding which of several words or phrases is the _most concrete_.',
    'prompt_format': '## Question {n}.\n\n{choices}\n\nWhich of these is the most concrete{label_hint}?',
})

TEMPLATE_CATEGORICAL = {
    "mode": "categorical",
    "chat": False,
    "system_prompt": "# Concrete vs. abstract\n\nSome words and phrases are more concrete, some are more abstract. "
                     "We distinguish the following categories:\n\n{categories}",
    "prompt_format": "## Example {n}.\n\nWord/phrase: {item}\n\nThis word/phrase fits best in category{label_hint}:",
    "labels": ["A", "B", "C"],
    "categories": {
        "concrete": "the word refers to something actual, concrete, empirical",
        "neutral": "the word is neither abstract nor concrete",
        "abstract": "the word refers to something conceptual, intangible, theoretical or vague"
    },
    "examples": [
        {"item": "essentialness", "abstract": 1},
        {"item": "frangipane", "concrete": 1},
        {"item": "although", "abstract": 1},
        {"item": "blackbird", "concrete": 1},
        {"item": "bat", "concrete": 1},
        {"item": "hope", "abstract": 1}
    ],
    "_comment": "If \"labels\" is omitted, the model answers with the category names themselves (these may be several tokens long). Each example gets value 1 for its category. With \"exclusive: false\", the categories are not mutually exclusive (one prompt per category; see choicellm-template --categorical --multi)."
}

TEMPLATE_CATEGORICAL_CHAT = TEMPLATE_CATEGORICAL.copy()
TEMPLATE_CATEGORICAL_CHAT.update({
    'chat': True,
    'system_prompt': 'Some words and phrases are more concrete, some are more abstract. You are a helpful assistant, '
                     'who is an expert on categorizing words and phrases into one of three categories:\n\n{categories}',
    'prompt_format': '## Question {n}.\n\n{item}\n\nIn which category does this word/phrase fit best{label_hint}?',
})


# Multi-label: not mutually exclusive categories, one prompt per category (shared parts can be overridden per
# category). Printed as YAML by `choicellm-template --categorical --multi`.
TEMPLATE_CATEGORICAL_MULTI = {
    "mode": "categorical",
    "exclusive": False,
    "chat": False,
    "scale": [1, 2, 3, 4, 5],
    "system_prompt": "# {category}\n\nWords and phrases can refer to {description}, to different degrees. We rate this on a "
                     "scale {scale}, from {scale_min} (not at all) to {scale_max} (very much).",
    "prompt_format": "## Example {n}.\n\nWord/phrase: {item}\n\nRating{label_hint}:",
    "categories": {
        "animal": "an animal",
        "tool": "a tool or instrument",
        "emotion": {
            "description": "an emotion or feeling",
            "prompt_format": "## Example {n}.\n\nWord/phrase: {item}\n\nHow much does this refer to an emotion{label_hint}?",
        },
    },
    "examples": [
        {"item": "blackbird", "animal": 1.0},
        {"item": "hammer", "tool": 1.0},
        {"item": "joy", "emotion": 1.0},
        {"item": "angry dog", "animal": 1.0, "emotion": 0.6},
        {"item": "hope"},
        {"item": "chisel", "tool": 1.0, "exclude-from": "emotion"},
    ],
    "_comment": "Each example is used in every category's prompt, with its target value (0-1) there; categories not "
                "listed: 0. Use 'include-in: [a, b]' or 'exclude-from: [c]' to use an example only in some prompts. "
                "Per category, 'system_prompt' and 'prompt_format' override the shared ones; {category} and "
                "{description} are filled in. With 'exclusive: true', the categories are mutually exclusive: one "
                "prompt listing them all (see choicellm-template --categorical).",
}


def to_yaml(data: dict) -> str:
    """Readable YAML: multi-line strings as blocks, short lists of plain values on one line, the rest as blocks."""
    import yaml

    class Dumper(yaml.SafeDumper):
        pass

    def str_representer(dumper, value):
        style = '|' if '\n' in value else None
        return dumper.represent_scalar('tag:yaml.org,2002:str', value, style=style)

    def list_representer(dumper, value):
        flow = all(isinstance(v, (int, float, str)) and '\n' not in str(v) for v in value)
        return dumper.represent_sequence('tag:yaml.org,2002:seq', value, flow_style=flow)

    Dumper.add_representer(str, str_representer)
    Dumper.add_representer(list, list_representer)
    return yaml.dump(data, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=120, default_flow_style=False)


def template_yaml(template: dict) -> str:
    """YAML for a template, with its _comment as comment lines on top."""
    import textwrap
    template = dict(template)
    comment = template.pop('_comment', '')
    lines = [f'# {line}' for line in textwrap.wrap(comment, 116)]
    return '\n'.join(lines + [to_yaml(template)])


def _extract_examples(prompt_path: str, csv_path: str, template) -> str:
    """Write the prompt file's examples to a new CSV file; the prompt file's text referring to it instead. Checked:
    the new prompt file gives the same prompts as `template` (the prompt file's)."""
    if os.path.exists(csv_path):
        raise SystemExit(f'{csv_path} exists already; choose another file name (or remove it first).')
    with open(prompt_path) as f:
        text = f.read()
    data = parse(text, prompt_path)
    columns, rows = examples_csv(data)
    # The path in the new prompt file is relative to its folder: that of the file stdout is redirected to, if known.
    new_dir = _stdout_dir() or os.path.dirname(prompt_path)
    reference = os.path.relpath(csv_path, new_dir or '.')
    new_text = replace_examples(text, reference)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, columns, restval='')
        writer.writeheader()
        writer.writerows(rows)

    logging.disable(logging.WARNING)   # (already shown)
    try:
        new_template = PromptTemplate.from_dict(parse(new_text), base_dir=new_dir)
    finally:
        logging.disable(logging.NOTSET)
    if str(new_template) != str(template):
        raise RuntimeError(f'Bug: the prompts differ with the examples from {csv_path}; please report.')
    logging.info(f'Wrote {len(rows)} examples to {csv_path}, columns: {", ".join(columns)}. The prompt file below has '
                 f'"examples: {reference}" instead (a path relative to the prompt file\'s folder).')
    return new_text


def _stdout_dir() -> Optional[str]:
    """The folder of the file that stdout is redirected to, if it is one (and this can be known: Linux)."""
    try:
        target = os.readlink('/proc/self/fd/1')
    except OSError:
        return None
    return os.path.dirname(target) if os.path.isfile(target) else None


def main():
    import argparse

    argparser = argparse.ArgumentParser('choicellm-template', description='Generate a prompt template (YAML) to adapt; or, given a prompt file, show the prompt as the model sees it.')
    argparser.add_argument('--chat', action='store_true', help='Generate a chat/instruct-style template; otherwise plain text generation.')
    argparser.add_argument('file', nargs='?',
                           help='An existing prompt file (YAML/JSON): print the prompt as the model would see it, '
                                'with {} where the item(s) go.')
    group = argparser.add_mutually_exclusive_group()
    group.add_argument('--multiple-choice', '--comparative', dest='multiple_choice', action='store_true',
                       help='Template for multiple-choice prompting, with options that differ per item (e.g. comparing '
                            'an item to others).')
    group.add_argument('--scalar', action='store_true', help='Template for scalar (rating) prompting.')
    group.add_argument('--categorical', action='store_true', help='Template for categorical (classification) prompting.')
    argparser.add_argument('--multi', action='store_true',
                           help='With --categorical: not mutually exclusive, i.e. a prompt set with one prompt per category.')
    argparser.add_argument('--extract-fewshot-to', metavar='CSV',
                           help='Given a prompt file: write its few-shot examples to this (new) CSV file, and print the '
                                'prompt file with "examples: <CSV>" instead (to save, e.g. > new_prompt.yaml).')

    args = argparser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.file:
        if args.multiple_choice or args.scalar or args.categorical or args.multi or args.chat:
            argparser.error('Given a prompt file, the mode and --chat come from the file; omit these options.')
        template = PromptTemplate.from_file(args.file)
        if args.extract_fewshot_to:
            try:
                print(_extract_examples(args.file, args.extract_fewshot_to, template), end='', flush=True)
            except (ValueError, OSError) as e:
                raise SystemExit(f'Error: {e}')
            return
        print(template, flush=True)
        columns = [f for f in template.input_fields if f != 'item']
        if columns:
            logging.info(f'Filled in per item from the input (a CSV file with a header): '
                         f'{", ".join("{" + c + "}" for c in columns)}'
                         f'{", and {} from its item column" if "item" in template.input_fields else ""}.')
        return
    if args.extract_fewshot_to:
        argparser.error('--extract-fewshot-to needs a prompt file.')
    if not (args.multiple_choice or args.scalar or args.categorical):
        argparser.error('Give a mode (--scalar, --categorical or --multiple-choice), or an existing prompt file to '
                        'render.')

    mode = 'multiple-choice' if args.multiple_choice else 'scalar' if args.scalar else 'categorical'
    if args.multi and mode != 'categorical':
        argparser.error('--multi goes with --categorical.')
    if args.multi:
        template = dict(TEMPLATE_CATEGORICAL_MULTI, chat=args.chat)
    else:
        template = globals()[f'TEMPLATE_{mode.upper().replace("-", "_")}{"_CHAT" if args.chat else ""}']
    logging.info(f'Creating a prompt template for {mode}{" (multi-label)" if args.multi else ""}, '
                 f'{"chat-style" if args.chat else "plain text generation"} prompting. '
                 f'Save this to a .yaml file, and modify to suit your needs.')
    print(template_yaml(template))


if __name__ == '__main__':
    main()
