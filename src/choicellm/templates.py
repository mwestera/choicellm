"""Prompt templates: assemble the system prompt, few-shot examples and final question for each mode.

A template turns an item into one or more `queries` (prompt, labels), and their label probabilities into an output
`row`; `prompt_starts_for_cache` are the parts shared by all items. Template files are YAML or JSON.
"""
import json
import logging
import random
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

    def format(self, *items) -> Prompt:
        final_user = self.prompt.format(*items)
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
        return [(self.format(*item.format_args), self.labels_for(item))]

    def row(self, item, probs_per_query: list) -> dict:
        return self.result(item, probs_per_query[0])

    def result(self, item, probs) -> dict:
        raise NotImplementedError

    def __str__(self):
        if self.is_chat:
            return json.dumps(self._messages(self.prompt), indent=2)
        return '\n\n'.join([self.system_prompt] + [f'{u} {a}' for u, a in self.examples] + [self.prompt])

    @classmethod
    def from_file(cls, file, rng: Optional[random.Random] = None) -> "PromptTemplate":
        """From a YAML or JSON file (object or path)."""
        if not hasattr(file, 'read'):
            with open(file) as f:
                return cls.from_file(f, rng=rng)
        return cls.from_dict(parse(file.read(), getattr(file, 'name', 'the prompt file')), rng=rng)

    from_json = from_file   # (older name)

    @classmethod
    def from_dict(cls, data: dict, rng: Optional[random.Random] = None) -> "PromptTemplate":
        data = _strip_prompt_newlines({k: v for k, v in data.items() if not k.startswith('_')})   # _comment etc.
        data = _without_unused_keys(data, prompt_kind(data))
        if 'chat' not in data:
            logging.warning('WARNING: The prompt file does not specify whether to use chat-style prompting; assuming "chat": false')
        is_chat = data.pop('chat', False)
        mode = data.pop('mode')

        if mode == 'categorical' and not data.pop('exclusive', True):
            return MultiLabelTemplate.build(is_chat=is_chat, **data)
        if mode == 'categorical':
            data['categories'], data['examples'] = _exclusive_categories(data['categories'], data.get('examples', []))

        if mode == 'comparative' and 'labels' not in data:
            # The options differ per item, so they can't serve as labels (yet); use A, B, C, ...
            data['labels'] = list(string.ascii_uppercase)

        if mode == 'scalar':
            template_cls, built = ScalarTemplate, _build_scalar(**data)
        elif mode == 'categorical':
            template_cls, built = CategoricalTemplate, _build_categorical(**data)
        elif mode == 'comparative':
            template_cls, built = ComparativeTemplate, _build_comparative(rng=rng or random.Random(), **data)
        else:
            raise ValueError(f'Unknown prompt mode: {mode!r} (expected scalar, categorical or comparative)')

        # Labels are kept bare; whether a leading space belongs to the label token or goes onto the prompt
        # depends on the tokenizer, so the backends work that out (see backends.base.plan_label_tokens).
        return template_cls(mode=mode, is_chat=is_chat, **built)


def prompt_kind(data: dict) -> Optional[str]:
    """The mode, or 'multi-label' for a categorical prompt set with exclusive: false."""
    if data.get('mode') == 'categorical' and data.get('exclusive') is False:
        return 'multi-label'
    return data.get('mode')


# The keys each kind of prompt file uses (besides keys starting with '_', for comments); scalar prompts also use
# any other key their system_prompt/prompt_format refers to, as {key}.
_COMMON_KEYS = {'mode', 'chat', 'system_prompt', 'prompt_format', 'examples'}
_KEYS = {'scalar': {'scale'}, 'categorical': {'exclusive', 'categories', 'labels'},
         'multi-label': {'exclusive', 'categories', 'scale'}, 'comparative': {'n_choices', 'labels'}}
_EXAMPLE_KEYS = {'scalar': {'item', 'target_value'}, 'categorical': {'item', 'target_index'},
                 'comparative': {'options', 'target_index'}}   # (multi-label examples: checked in _example_values)
_CATEGORY_KEYS = {'categorical': {'description'}, 'multi-label': {'description', 'system_prompt', 'prompt_format'}}


def _without_unused_keys(data: dict, kind) -> dict:
    """The data without the top-level keys this kind of prompt doesn't use; with a warning about any unused keys,
    also in examples and categories."""
    if kind not in _KEYS:
        return data   # (an unknown mode is an error later)
    used = _COMMON_KEYS | _KEYS[kind]
    if kind == 'scalar':
        used |= {field for key in ('system_prompt', 'prompt_format') if isinstance(data.get(key), str)
                 for _, field, _, _ in string.Formatter().parse(data[key]) if field}
    unused = [repr(k) for k in data if k not in used]
    for i, example in enumerate(data.get('examples') or []):
        if kind in _EXAMPLE_KEYS and isinstance(example, dict) and (kind != 'categorical' or 'target_index' in example):
            unused += [f'examples[{i}].{k}' for k in example if k not in _EXAMPLE_KEYS[kind] and not k.startswith('_')]
    if kind in _CATEGORY_KEYS and isinstance(data.get('categories'), dict):
        for name, category in data['categories'].items():
            if isinstance(category, dict):
                unused += [f'categories.{name}.{k}' for k in category
                           if k not in _CATEGORY_KEYS[kind] and not k.startswith('_')]
    if unused:
        logging.warning(f'WARNING: Not used by a {kind} prompt file, so ignored: {", ".join(unused)}.')
    return {k: v for k, v in data.items() if k in used}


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
class ComparativeTemplate(PromptTemplate):
    n_choices: int
    options_as_labels: bool = False

    def labels_for(self, item) -> Optional[list]:
        return [str(c) for c in item.choices] if self.options_as_labels else None

    def result(self, item, probs) -> dict:
        return results.comparative_row(item, probs)


@dataclass(kw_only=True)
class MultiLabelTemplate:
    """Categorical, not mutually exclusive: one scalar prompt per category; one output row per item."""
    is_chat: bool
    categories: dict    # category name -> ScalarTemplate
    scale: list
    mode: str = 'categorical'

    @classmethod
    def build(cls, *, is_chat, categories, examples, scale, system_prompt=None, prompt_format=None):
        templates = {}
        for name, category in _normalize_categories(categories).items():
            category = _strip_prompt_newlines(category)
            own_system_prompt = category.get('system_prompt', system_prompt)
            own_prompt_format = category.get('prompt_format', prompt_format)
            if own_system_prompt is None or own_prompt_format is None:
                raise ValueError(f'Category {name!r} has no system_prompt/prompt_format, and there is no shared one.')
            built = _build_scalar(own_system_prompt, own_prompt_format, _examples_for(name, examples, categories), scale,
                                  category=name, description=category.get('description', ''))
            templates[name] = ScalarTemplate(mode='scalar', is_chat=is_chat, **built)
        return cls(is_chat=is_chat, categories=templates, scale=list(scale))

    def select(self, names) -> "MultiLabelTemplate":
        """Only these categories (e.g. to run them on different machines)."""
        unknown = [n for n in names if n not in self.categories]
        if unknown:
            raise ValueError(f'Unknown categories: {unknown} (this prompt set has: {list(self.categories)}).')
        return MultiLabelTemplate(is_chat=self.is_chat, categories={n: self.categories[n] for n in names},
                                  scale=self.scale)

    @property
    def labels_for_logits(self) -> list:
        return [str(i) for i in self.scale]

    @property
    def prompt_starts_for_cache(self) -> list:
        return [t.prompt_start_for_cache for t in self.categories.values()]

    def queries(self, item) -> list[tuple]:
        return [(t.format(*item.format_args), None) for t in self.categories.values()]

    def row(self, item, probs_per_query: list) -> dict:
        return results.multilabel_row(item, dict(zip(self.categories, probs_per_query)), self.scale)

    def __str__(self):
        return '\n\n'.join(f'======= {name} =======\n{t}' for name, t in self.categories.items())


RESERVED_EXAMPLE_KEYS = ('item', 'include-in', 'exclude-from')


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


def _example_values(example: dict, categories) -> tuple[dict, set]:
    """An example's target value per category, and the categories it is used for; with checks."""
    names = list(categories)
    unknown = [k for k in example if k not in RESERVED_EXAMPLE_KEYS and k not in names and not k.startswith('_')]
    if unknown:
        raise ValueError(f'Example {example.get("item")!r} has unknown categories/keys: {unknown} (categories: {names}).')
    if 'include-in' in example and 'exclude-from' in example:
        raise ValueError(f'Example {example["item"]!r} has both include-in and exclude-from; use one.')
    values = {k: v for k, v in example.items() if k in names}
    used = set(names)
    if 'include-in' in example:
        used = set(_name_list(example['include-in'], names, example))
    elif 'exclude-from' in example:
        used -= set(_name_list(example['exclude-from'], names, example))
    return values, used


def _name_list(value, names, example) -> list:
    listed = [v.strip() for v in value.split(',')] if isinstance(value, str) else list(value)
    unknown = [v for v in listed if v not in names]
    if unknown:
        raise ValueError(f'Example {example["item"]!r} lists unknown categories: {unknown} (categories: {names}).')
    return listed


def _examples_for(category: str, examples: list, categories) -> list:
    """The scalar examples ({'item', 'target_value'}) for one category, in the order listed."""
    selected = []
    for example in examples:
        values, used = _example_values(example, categories)
        if category in used:
            selected.append({'item': example['item'], 'target_value': values.get(category, 0)})
    return selected


def _exclusive_categories(categories: dict, examples: list) -> tuple[dict, list]:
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
            raise ValueError(f'include-in/exclude-from need "exclusive: false" (example {example["item"]!r}).')
        values, _ = _example_values(example, normalized)
        chosen = [k for k, v in values.items() if v]
        if len(chosen) != 1 or values[chosen[0]] != 1:
            raise ValueError(f'With exclusive categories, an example needs exactly one category with value 1; '
                             f'{example["item"]!r} has {values}.')
        converted.append({'item': example['item'], 'target_index': list(normalized).index(chosen[0])})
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
    system_prompt = system_prompt.format(scale=', '.join(labels), scale_min=scale_min, scale_max=scale_max,
                                         **format_fields)
    label_hint = f' (on scale {scale_min}-{scale_max})'

    examples_list = []
    n = 0  # in case there are no examples
    for n, example in enumerate(examples, start=1):
        rating_scaled = example['target_value'] * (scale_max - scale_min) + scale_min
        rating_scaled = int(rating_scaled) if rating_as_int else float(rating_scaled)
        examples_list.append((
            prompt_format.format(n=n, item=example['item'], label_hint=label_hint, **format_fields),
            str(rating_scaled),
        ))
    prompt = prompt_format.format(n=n + 1, item='{}', label_hint=label_hint, **format_fields)

    return dict(
        system_prompt=system_prompt,
        examples=examples_list,
        prompt=prompt,
        labels_for_logits=[str(i) for i in original_scale],
        scale=list(original_scale),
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
    label_hint = f' (choose from {"/".join(answers)})'

    examples_list = []
    n = 0
    for n, example in enumerate(examples, start=1):
        examples_list.append((
            prompt_format.format(n=n, item=example['item'], label_hint=label_hint),
            answer_for(example['target_index']),
        ))
    prompt = prompt_format.format(n=n + 1, item='{}', label_hint=label_hint)

    return dict(
        system_prompt=system_prompt,
        examples=examples_list,
        prompt=prompt,
        labels_for_logits=answers,
        category_names=category_names,
    )


def _build_comparative(system_prompt, prompt_format, n_choices, examples, labels=None, rng=None) -> dict:
    """With `labels` (e.g. A, B, C) the model answers with a label; with "options", with the option itself."""
    rng = rng or random.Random()
    options_as_labels = labels == 'options'
    labels = None if options_as_labels else labels[:n_choices]

    def make_choices_str(choices):
        if labels:
            return '\n'.join(f'{label}. {choice}' for label, choice in zip(labels, choices))
        return '\n'.join(f'- {choice}' for choice in choices)

    label_hint = f' (choose from {"/".join(labels)})' if labels else ''

    examples_list = []
    n = 0
    for n, example in enumerate(examples, start=1):
        options = list(example['options'])
        target_index = example['target_index']
        if target_index >= n_choices:   # keep the target among the first n_choices options
            target = options[target_index]
            target_index = rng.randint(0, n_choices - 1)
            options[target_index] = target
        options = options[:n_choices]
        examples_list.append((
            prompt_format.format(n=n, choices=make_choices_str(options), label_hint=label_hint),
            options[target_index] if options_as_labels else labels[target_index],
        ))
    prompt = prompt_format.format(n=n + 1, choices=make_choices_str(['{}'] * n_choices), label_hint=label_hint)

    return dict(
        system_prompt=system_prompt,
        examples=examples_list,
        prompt=prompt,
        labels_for_logits=[] if options_as_labels else labels,
        n_choices=n_choices,
        options_as_labels=options_as_labels,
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

TEMPLATE_COMPARATIVE = {
    "mode": "comparative",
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
    "_comment": "Labels may be any strings (also several tokens long), or \"options\" to have the model answer with the option itself; if omitted, A, B, C, ... are used. Under \"examples\", \"target_index\" is always the integer index of the correct choice in the list, 0-based."
}

TEMPLATE_COMPARATIVE_CHAT = TEMPLATE_COMPARATIVE.copy()
TEMPLATE_COMPARATIVE_CHAT.update({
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


def main():
    import argparse

    argparser = argparse.ArgumentParser('choicellm-template', description='Generate a prompt template (YAML) to adapt; or, given a prompt file, show the prompt as the model sees it.')
    argparser.add_argument('--chat', action='store_true', help='Generate a chat/instruct-style template; otherwise plain text generation.')
    argparser.add_argument('file', nargs='?',
                           help='An existing prompt file (YAML/JSON): print the prompt as the model would see it, '
                                'with {} where the item(s) go.')
    group = argparser.add_mutually_exclusive_group()
    group.add_argument('--comparative', action='store_true', help='Template for comparative prompting.')
    group.add_argument('--scalar', action='store_true', help='Template for scalar (rating) prompting.')
    group.add_argument('--categorical', action='store_true', help='Template for categorical (classification) prompting.')
    argparser.add_argument('--multi', action='store_true',
                           help='With --categorical: not mutually exclusive, i.e. a prompt set with one prompt per category.')

    args = argparser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.file:
        if args.comparative or args.scalar or args.categorical or args.multi or args.chat:
            argparser.error('Given a prompt file, the mode and --chat come from the file; omit these options.')
        print(PromptTemplate.from_file(args.file))
        return
    if not (args.comparative or args.scalar or args.categorical):
        argparser.error('Give a mode (--scalar, --comparative or --categorical), or an existing prompt file to render.')

    mode = 'comparative' if args.comparative else 'scalar' if args.scalar else 'categorical'
    if args.multi and mode != 'categorical':
        argparser.error('--multi goes with --categorical.')
    if args.multi:
        template = dict(TEMPLATE_CATEGORICAL_MULTI, chat=args.chat)
    else:
        template = globals()[f'TEMPLATE_{mode.upper()}{"_CHAT" if args.chat else ""}']
    logging.info(f'Creating a prompt template for {mode}{" (multi-label)" if args.multi else ""}, '
                 f'{"chat-style" if args.chat else "plain text generation"} prompting. '
                 f'Save this to a .yaml file, and modify to suit your needs.')
    print(template_yaml(template))


if __name__ == '__main__':
    main()
