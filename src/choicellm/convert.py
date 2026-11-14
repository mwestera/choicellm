"""`choicellm-json-to-yaml`: convert prompt files to YAML; several scalar prompts (one per category) to one prompt set.

    choicellm-json-to-yaml old.json > new.yaml
    choicellm-json-to-yaml advice.json interest.json ... > prompt_set.yaml
"""
import argparse
import json
import logging
import textwrap
from pathlib import Path

from .templates import to_yaml


def convert(data: dict) -> dict:
    """One prompt file, as YAML-ready data: without _comment keys; old categorical examples (target_index) become
    values per category."""
    data = {k: v for k, v in data.items() if not k.startswith('_')}
    if data.get('mode') == 'categorical' and isinstance(data.get('categories'), dict):
        names = list(data['categories'])
        data['examples'] = [{'item': e['item'], names[e['target_index']]: 1} if 'target_index' in e else _clean(e)
                            for e in data.get('examples', [])]
    elif 'examples' in data:
        data['examples'] = [_clean(e) for e in data['examples']]
    return data


def combine(prompts: dict) -> dict:
    """Several scalar prompts {category name: data} -> one multi-label prompt set: examples listed once, with their
    value per category, and include-in/exclude-from where they weren't in every prompt."""
    names = list(prompts)
    for key in ('mode', 'chat', 'scale'):
        values = {json.dumps(d.get(key)) for d in prompts.values()}
        if len(values) > 1:
            raise ValueError(f'The prompts differ in {key!r} ({", ".join(sorted(values))}); they must agree to combine.')
    if next(iter(prompts.values())).get('mode') != 'scalar':
        raise ValueError('Only scalar prompts (one per category) can be combined into a prompt set.')

    first = next(iter(prompts.values()))
    result = {'mode': 'categorical', 'exclusive': False, 'chat': first.get('chat', False), 'scale': first['scale']}
    shared = [k for k in ('system_prompt', 'prompt_format') if len({d[k] for d in prompts.values()}) == 1]
    result.update({k: first[k] for k in shared})
    result['categories'] = {name: {k: d[k] for k in ('system_prompt', 'prompt_format') if k not in shared}
                            for name, d in prompts.items()}

    values, present = {}, {}   # item -> {category: value}, item -> [categories it appears in]; in first-seen order
    for name, d in prompts.items():
        for example in d.get('examples', []):
            item = example['item']
            if name in present.get(item, []):
                logging.warning(f'WARNING: {item!r} appears twice in {name!r}; using the first.')
                continue
            present.setdefault(item, []).append(name)
            values.setdefault(item, {})[name] = example['target_value']

    examples = []
    for item, item_values in values.items():
        example = {'item': item, **{name: v for name, v in item_values.items() if v}}
        absent = [n for n in names if n not in present[item]]
        if absent and len(present[item]) <= len(absent):
            example['include-in'] = present[item]
        elif absent:
            example['exclude-from'] = absent
        examples.append(example)
    result['examples'] = examples
    return result


def _clean(example: dict) -> dict:
    return {k: v for k, v in example.items() if not k.startswith('_')}


def main(argv=None):
    p = argparse.ArgumentParser('choicellm-json-to-yaml', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+', help='One prompt .json file; or several scalar ones, one per category '
                                            '(category names: the file names without extension).')
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format='%(message)s')

    loaded = {Path(f).stem: json.loads(Path(f).read_text()) for f in args.files}
    if len(loaded) != len(args.files):
        p.error('The files must have different names (they become the category names).')
    data = convert(next(iter(loaded.values()))) if len(loaded) == 1 else combine({k: convert(v) for k, v in loaded.items()})
    sources = ', '.join(Path(f).name for f in args.files)
    print('\n'.join(textwrap.wrap(f'Converted by choicellm-json-to-yaml from: {sources}', 116,
                                  initial_indent='# ', subsequent_indent='# ', break_on_hyphens=False)) + '\n' + to_yaml(data))


if __name__ == '__main__':
    main()
