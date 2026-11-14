import glob
import json
from pathlib import Path

import pytest

from choicellm import templates
from choicellm.convert import combine, convert
from choicellm.templates import PromptTemplate, parse, template_yaml, to_yaml


def scalar(system_prompt, examples, **kw):
    return {'mode': 'scalar', 'chat': False, 'scale': [1, 2, 3], 'system_prompt': system_prompt,
            'prompt_format': '{n}. {item}\nRating:', 'examples': examples, **kw}


def test_combine_scalar_prompts_into_a_prompt_set():
    data = combine({
        'advice': scalar('Advice?', [{'item': 'Try a walk.', 'target_value': 1.0}, {'item': 'Hi.', 'target_value': 0.0}]),
        'interest': scalar('Interest?', [{'item': 'Hi.', 'target_value': 0.0}, {'item': 'How so?', 'target_value': 1.0}]),
        'humor': scalar('Humor?', [{'item': 'Hi.', 'target_value': 0.5}]),
    })
    assert data['prompt_format'] == '{n}. {item}\nRating:'   # shared: moved to the top
    assert data['categories'] == {'advice': {'system_prompt': 'Advice?'}, 'interest': {'system_prompt': 'Interest?'},
                                  'humor': {'system_prompt': 'Humor?'}}
    assert data['examples'] == [{'item': 'Try a walk.', 'advice': 1.0, 'include-in': ['advice']},
                                {'item': 'Hi.', 'humor': 0.5},
                                {'item': 'How so?', 'interest': 1.0, 'include-in': ['interest']}]
    t = PromptTemplate.from_dict(parse(to_yaml(data)))
    assert 'Try a walk.' in t.categories['advice'].format('x') and 'Try a walk.' not in t.categories['humor'].format('x')


def test_combine_refuses_prompts_that_differ_in_scale():
    with pytest.raises(ValueError, match='scale'):
        combine({'a': scalar('A', []), 'b': scalar('B', [], scale=[1, 2, 3, 4, 5])})


def test_convert_old_categorical_examples():
    data = convert({'mode': 'categorical', 'categories': {'concrete': 'c', 'abstract': 'a'},
                    'examples': [{'item': 'bat', 'target_index': 0, '_note': 'x'}], '_comment': 'old'})
    assert data == {'mode': 'categorical', 'categories': {'concrete': 'c', 'abstract': 'a'},
                    'examples': [{'item': 'bat', 'concrete': 1}]}


def test_converting_the_empathy_files_gives_the_empathy_prompt_set():
    folder = Path(__file__).parent.parent / 'examples' / 'empathy'
    originals = {Path(f).stem: convert(json.loads(Path(f).read_text()))
                 for f in sorted(glob.glob(str(folder / 'original-json' / '*.json')))}
    converted = PromptTemplate.from_dict(parse(to_yaml(combine(originals))))
    reference = PromptTemplate.from_file(str(folder / 'empathy.yaml'))
    for name, t in reference.categories.items():
        assert str(converted.categories[name]) == str(t)


@pytest.mark.parametrize('name', ['SCALAR', 'SCALAR_CHAT', 'CATEGORICAL', 'CATEGORICAL_CHAT', 'COMPARATIVE',
                                  'COMPARATIVE_CHAT', 'CATEGORICAL_MULTI'])
def test_generated_templates_are_valid_yaml_templates(name):
    data = getattr(templates, f'TEMPLATE_{name}')
    yaml_text = template_yaml(data)
    assert yaml_text.startswith('# ')
    from_yaml = PromptTemplate.from_dict(parse(yaml_text))
    from_dict = PromptTemplate.from_dict(data)
    assert str(from_yaml) == str(from_dict)


OLD_JSON_PROMPTS = {
    'scalar': templates.TEMPLATE_SCALAR,
    'comparative_chat': templates.TEMPLATE_COMPARATIVE_CHAT,
    'categorical_old': {**templates.TEMPLATE_CATEGORICAL,   # the old format: examples with target_index
                        'examples': [{'item': 'essentialness', 'target_index': 2}, {'item': 'bat', 'target_index': 0}]},
}


@pytest.mark.parametrize('name', list(OLD_JSON_PROMPTS))
def test_json_file_and_its_yaml_conversion_load_the_same(tmp_path, capsys, name):
    import random
    from choicellm.convert import main
    json_file = tmp_path / f'{name}.json'
    json_file.write_text(json.dumps(OLD_JSON_PROMPTS[name]))
    main([str(json_file)])
    yaml_file = tmp_path / f'{name}.yaml'
    yaml_file.write_text(capsys.readouterr().out)
    from_json = PromptTemplate.from_file(str(json_file), rng=random.Random(0))
    from_yaml = PromptTemplate.from_file(str(yaml_file), rng=random.Random(0))
    assert str(from_json) == str(from_yaml) and from_json.labels_for_logits == from_yaml.labels_for_logits
