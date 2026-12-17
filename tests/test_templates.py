from choicellm.templates import MultipleChoiceTemplate, PromptTemplate, ScalarTemplate

SCALAR = {
    "mode": "scalar", "chat": False,
    "system_prompt": "Rate on {scale} from {scale_min} to {scale_max}.",
    "prompt_format": "Item: {item}{label_hint}:",
    "scale": [1, 2, 3],
    "examples": [{"item": "good", "target_value": 1.0}],
}


def test_scalar_template_labels_and_format():
    t = PromptTemplate.from_dict(SCALAR)
    assert isinstance(t, ScalarTemplate)
    assert t.scale == [1, 2, 3]
    assert t.labels_for_logits == ['1', '2', '3']  # bare; backends also try ' 1' etc.
    out = t.format('sunshine')
    assert isinstance(out, str)
    assert 'sunshine' in out
    assert 'Rate on 1, 2, 3 from 1 to 3.' in out


def test_scalar_chat_builds_messages():
    t = PromptTemplate.from_dict(dict(SCALAR, chat=True))
    messages = t.format('sunshine')
    assert isinstance(messages, list)
    assert messages[0]['role'] == 'system'
    assert messages[-1]['role'] == 'user' and 'sunshine' in messages[-1]['content']
    assert t.labels_for_logits == ['1', '2', '3']
    # cache prefix is everything but the final user turn
    assert t.prompt_start_for_cache == messages[:-1]


def test_multiple_choice_template_formats_choices():
    data = {
        "mode": "multiple-choice", "chat": False,
        "system_prompt": "Pick.", "prompt_format": "{choices}{label_hint}:",
        "n_choices": 2, "labels": ["A", "B"],
        "examples": [{"options": ["x", "y"], "target_index": 0}],
    }
    t = PromptTemplate.from_dict(data)
    assert isinstance(t, MultipleChoiceTemplate) and t.mode == 'multiple-choice'
    assert t.n_choices == 2
    out = t.format('foo', 'bar')
    assert 'A. foo' in out and 'B. bar' in out
    assert PromptTemplate.from_dict(dict(data, mode='comparative')).format('foo', 'bar') == out   # (older name)


def test_multiple_choice_target_beyond_n_choices_is_moved_deterministically():
    data = {"mode": "multiple-choice", "chat": False, "system_prompt": "Pick.", "prompt_format": "{choices}{label_hint}:",
            "n_choices": 2, "examples": [{"options": ["x", "y", "z"], "target_index": 2}]}
    assert str(PromptTemplate.from_dict(data)).startswith('Pick.\n\nA. z\nB. y (choose from A/B): A')


def test_multiple_choice_with_input_fields():
    from choicellm.sampling import Item
    data = {
        "mode": "multiple-choice", "chat": False, "system_prompt": "Answer.",
        "prompt_format": "{n}. {question}\n{choices}\nAnswer{label_hint}:", "n_choices": 2,
        "examples": [{"question": "Bigger?", "options": ["ant", "cow"], "target_index": 1}],
    }
    t = PromptTemplate.from_dict(data)
    assert t.input_fields == ['question']
    item = Item(choices=['a', 'b'], fields={'option1': 'a', 'option2': 'b', 'question': 'First?'})
    [(prompt, labels)] = t.queries(item)
    assert prompt == 'Answer.\n\n1. Bigger?\nA. ant\nB. cow\nAnswer (choose from A/B): B\n\n' \
                     '2. First?\nA. a\nB. b\nAnswer (choose from A/B):'
    assert str(t).endswith('2. {question}\nA. {}\nB. {}\nAnswer (choose from A/B):')


CATEGORICAL = {
    "mode": "categorical", "chat": False,
    "system_prompt": "Categories:\n{categories}", "prompt_format": "Item: {item}\nCategory{label_hint}:",
    "categories": {"concrete": "tangible", "abstract": "intangible"},
    "examples": [{"item": "spoon", "target_index": 0}, {"item": "hope", "target_index": 1}],
}


def test_categorical_without_labels_answers_with_category_names():
    t = PromptTemplate.from_dict(CATEGORICAL)
    assert t.labels_for_logits == ["concrete", "abstract"]
    out = t.format("hammer")
    assert "- concrete: tangible" in out
    assert "Item: spoon\nCategory (choose from concrete/abstract): concrete" in out
    assert "Item: hope\nCategory (choose from concrete/abstract): abstract" in out


def test_categorical_with_letter_labels():
    t = PromptTemplate.from_dict(dict(CATEGORICAL, labels=["A", "B"]))
    assert t.labels_for_logits == ["A", "B"]
    out = t.format("hammer")
    assert "A. concrete: tangible" in out and "Category (choose from A/B): A (concrete)" in out


def test_multiple_choice_with_options_as_labels():
    from choicellm.sampling import Item
    data = {
        "mode": "multiple-choice", "chat": False, "labels": "options",
        "system_prompt": "Pick.", "prompt_format": "{choices}\nMost concrete{label_hint}:",
        "n_choices": 2, "examples": [{"options": ["hope", "spoon"], "target_index": 1}],
    }
    t = PromptTemplate.from_dict(data)
    out = t.format('foo', 'bar')
    assert '- hope\n- spoon\nMost concrete: spoon' in out and '- foo\n- bar' in out
    assert t.labels_for(Item(choices=['foo', 'bar'])) == ['foo', 'bar']


# --- prompt sets: categorical, exclusive or not ----------------------------------------------------------------------

import pytest  # noqa: E402

from choicellm.sampling import Item  # noqa: E402
from choicellm.templates import MultiLabelTemplate, parse  # noqa: E402

PROMPT_SET = """
mode: categorical
exclusive: false
chat: false
scale: [1, 2, 3]
system_prompt: |
  Rate how much a reply shows {category} ({description}), from {scale_min} to {scale_max}.
prompt_format: "{n}. {item}\\nRating:"
categories:
  advice: giving advice
  interest:
    description: showing interest
    prompt_format: "{n}. {item}\\nInterested? (rating)"
examples:
  - item: Try a walk.
    advice: 1
  - item: How did it go?
    interest: 1
    exclude-from: advice
  - item: Same here.
    include-in: [interest]
"""


def test_yaml_and_json_parse_to_the_same():
    assert parse('{"a": [1, 2]}') == parse('a: [1, 2]') == {'a': [1, 2]}


def test_multilabel_prompt_set():
    t = PromptTemplate.from_dict(parse(PROMPT_SET))
    assert isinstance(t, MultiLabelTemplate) and list(t.categories) == ['advice', 'interest']
    advice, interest = (t.categories[c].format('Hi') for c in ('advice', 'interest'))
    assert advice.startswith('Rate how much a reply shows advice (giving advice), from 1 to 3.')
    assert '1. Try a walk.\nRating: 3' in advice and 'How did it go?' not in advice and 'Same here' not in advice
    assert '1. Try a walk.\nInterested? (rating) 1' in interest and '2. How did it go?\nInterested? (rating) 3' in interest
    assert '3. Same here.\nInterested? (rating) 1' in interest and interest.endswith('4. Hi\nInterested? (rating)')
    queries = t.queries(Item(target_id=0, target='Hi'))
    assert [q for q, _ in queries] == [advice, interest]
    row = t.row(Item(target_id=0, target='Hi'), [[1.0, 0.0, 0.0], [0.0, 0.5, 0.5]])
    assert row == {'target_id': 0, 'target': 'Hi', 'advice': 1.0, 'interest': 2.5,
                   'advice_probs': '1.0;0.0;0.0', 'interest_probs': '0.0;0.5;0.5'}
    assert len(t.prompt_starts_for_cache) == 2


@pytest.mark.parametrize('bad_example,error', [
    ({'item': 'x', 'advise': 1}, 'unknown categories'),
    ({'item': 'x', 'include-in': 'advice', 'exclude-from': 'interest'}, 'both'),
    ({'item': 'x', 'include-in': ['nope']}, 'unknown categories'),
])
def test_prompt_set_errors(bad_example, error):
    data = parse(PROMPT_SET)
    data['examples'] = [bad_example]
    with pytest.raises(ValueError, match=error):
        PromptTemplate.from_dict(data)


def test_exclusive_categorical_accepts_prompt_set_examples():
    data = {'mode': 'categorical', 'chat': False, 'system_prompt': 'Pick one:\n{categories}',
            'prompt_format': '{item}{label_hint}:', 'categories': {'advice': 'giving advice', 'interest': 'interest'},
            'examples': [{'item': 'Try a walk.', 'advice': 1}, {'item': 'How did it go?', 'interest': 1}]}
    t = PromptTemplate.from_dict(data)
    out = t.format('Hi')
    assert 'Try a walk. (choose from advice/interest): advice' in out and 'How did it go? (choose from advice/interest): interest' in out
    data['examples'] = [{'item': 'Both?', 'advice': 1, 'interest': 1}]
    with pytest.raises(ValueError, match='exactly one category'):
        PromptTemplate.from_dict(data)


def test_empathy_prompt_set_matches_the_original_files():
    import glob
    import json
    from pathlib import Path
    folder = Path(__file__).parent.parent / 'examples' / 'empathy'
    t = PromptTemplate.from_file(str(folder / 'empathy.yaml'))
    for path in sorted(glob.glob(str(folder / 'original-json' / '*.json'))):
        original = PromptTemplate.from_file(path)
        converted = t.categories[Path(path).stem]
        assert converted.system_prompt == original.system_prompt and converted.prompt == original.prompt
        assert sorted(converted.examples) != [] and len(converted.examples) == len(original.examples)
        as_answers = lambda examples: sorted((u.split('. ', 1)[1], a) for u, a in examples)   # ignore order/numbering
        assert as_answers(converted.examples) == as_answers(original.examples)


def test_unused_prompt_keys_give_a_warning_and_are_ignored(caplog):
    from choicellm.templates import PromptTemplate, TEMPLATE_SCALAR, TEMPLATE_MULTIPLE_CHOICE, TEMPLATE_CATEGORICAL_MULTI
    scalar = {**TEMPLATE_SCALAR, 'labels': ['a'], 'exclusive': False, '_comment': 'fine',
              'examples': [{**TEMPLATE_SCALAR['examples'][0], 'note': 'x'}]}
    PromptTemplate.from_dict(scalar)
    assert "Not used by a scalar prompt file, so ignored: 'labels', 'exclusive', examples[0].note." in caplog.text
    caplog.clear()
    PromptTemplate.from_dict({**TEMPLATE_MULTIPLE_CHOICE, 'scale': [1, 2]})   # (would otherwise be a TypeError)
    assert "multiple-choice prompt file, so ignored: 'scale'." in caplog.text
    caplog.clear()
    multi = {**TEMPLATE_CATEGORICAL_MULTI, 'labels': ['A', 'B']}
    multi['categories'] = {**multi['categories'], 'animal': {'description': 'an animal', 'promt_format': 'typo'}}
    PromptTemplate.from_dict(multi)
    assert "multi-label prompt file, so ignored: 'labels', categories.animal.promt_format." in caplog.text


def test_format_fields_of_scalar_prompts_are_used(caplog):
    from choicellm.templates import PromptTemplate, TEMPLATE_SCALAR
    template = PromptTemplate.from_dict({**TEMPLATE_SCALAR, 'prompt_format': 'About {topic}: {item}{label_hint}',
                                         'topic': 'words'})
    assert 'Not used' not in caplog.text and 'About words' in template.prompt


# --- input columns: prompt_format fields besides {item} ---------------------------------------------------------------

COLUMNS_SET = """
mode: categorical
exclusive: false
chat: false
scale: [1, 2, 3]
system_prompt: Rate {category}.
prompt_format: "{n}. ({title}) {item}\\nRating:"
categories:
  advice: giving advice
  interest:
    prompt_format: "{n}. {item}\\nInterested?"
examples:
  - {title: Sleepless, item: Try a walk., advice: 1}
  - {title: New job, item: 'How did it go?', interest: 1}
"""


def test_input_columns_in_prompt_format_and_examples():
    t = PromptTemplate.from_dict(parse(COLUMNS_SET))
    assert t.input_fields == ['title', 'item'] and t.categories['interest'].input_fields == ['item']
    advice = t.categories['advice']
    assert advice.prompt == '3. ({title}) {}\nRating:'
    out = advice.format('Hi', title='Lost', other='ignored')
    assert '1. (Sleepless) Try a walk.\nRating: 3' in out and out.endswith('3. (Lost) Hi\nRating:')
    item = Item(target_id=0, target='Hi', fields={'id': '7', 'title': 'Lost', 'item': 'Hi'})
    assert [q for q, _ in t.queries(item)] == [out, t.categories['interest'].format('Hi')]
    assert t.row(item, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]) == {
        'target_id': 0, 'id': '7', 'title': 'Lost', 'item': 'Hi', 'advice': 1.0, 'interest': 3.0,
        'advice_probs': '1.0;0.0;0.0', 'interest_probs': '0.0;0.0;1.0'}


def test_input_columns_in_scalar_and_exclusive_categorical_prompts(caplog):
    from choicellm.templates import TEMPLATE_SCALAR
    scalar = {**TEMPLATE_SCALAR, 'prompt_format': '{context}: {item}{label_hint}',
              'examples': [{'item': 'bat', 'context': 'zoo', 'target_value': 1.0}]}
    t = PromptTemplate.from_dict(scalar)
    assert t.input_fields == ['context', 'item'] and 'zoo: bat (on scale 1-5) 5' in t.format('x', context='y')
    assert 'Not used' not in caplog.text
    categorical = {**CATEGORICAL, 'prompt_format': '{context}: {item}{label_hint}:',
                   'examples': [{'item': 'spoon', 'context': 'kitchen', 'concrete': 1}]}
    t = PromptTemplate.from_dict(categorical)
    assert 'kitchen: spoon (choose from concrete/abstract): concrete' in t.format('x', context='y')


def test_input_column_missing_from_an_example():
    data = parse(COLUMNS_SET)
    data['examples'].append({'item': 'No title', 'advice': 1})
    with pytest.raises(ValueError, match=r"lacks \['title'\]"):
        PromptTemplate.from_dict(data)


# --- the prompt file's own top-level keys as fields ------------------------------------------------------------------

def test_own_top_level_keys_are_filled_into_the_prompts_of_any_mode(caplog):
    data = parse(COLUMNS_SET)
    data.update(intro='Replies to posts.\n', system_prompt='{intro} Rate {category}, {scale_min}-{scale_max}. {{x}}',
                question='Rating', unused_key=1, n=5)
    data['prompt_format'] = '{n}. ({title}) {item}\n{question}:'
    data['categories']['interest']['system_prompt'] = '{intro} Interest?'
    t = PromptTemplate.from_dict(data)
    assert t.file_fields == ['intro', 'question'] == t.select(['advice']).file_fields
    advice, interest = t.categories['advice'], t.categories['interest']
    assert advice.system_prompt == 'Replies to posts. Rate advice, 1-3. {x}'
    assert interest.system_prompt == 'Replies to posts. Interest?'
    assert advice.prompt == '3. ({title}) {}\nRating:' and advice.input_fields == ['title', 'item']
    assert "so ignored: 'unused_key', 'n'." in caplog.text

    categorical = PromptTemplate.from_dict({**CATEGORICAL, 'what': 'Category', 'system_prompt': '{what}:\n{categories}',
                                            'prompt_format': '{item}\n{what} (of {categories}){label_hint}:'})
    assert categorical.system_prompt.startswith('Category:\n- concrete') and categorical.input_fields == ['item']
    assert categorical.format('x').endswith(
        'x\nCategory (of - concrete: tangible\n- abstract: intangible) (choose from concrete/abstract):')
    comparative = PromptTemplate.from_dict({'mode': 'comparative', 'chat': False, 'n_choices': 2, 'examples': [],
                                            'property': 'concrete', 'system_prompt': 'Pick the most {property}. {{}}',
                                            'prompt_format': '{choices}\nMost {property}{label_hint}:'})
    assert comparative.system_prompt == 'Pick the most concrete. {}'
    assert comparative.prompt.endswith('Most concrete (choose from A/B):')


def test_input_columns_named_like_file_fields_are_not_used(tmp_path, monkeypatch, caplog):
    from choicellm import cli
    prompt = tmp_path / 'prompt.yaml'
    prompt.write_text('mode: scalar\nchat: false\nscale: [1, 2]\nthing: word\nsystem_prompt: Rate.\n'
                      'prompt_format: "{thing}: {item}"\nexamples: []\n')
    (tmp_path / 'items.csv').write_text('thing,item\nother,x\n')
    prompts = []
    monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: type('B', (), {
        'probs': lambda self, prompt, labels=None: prompts.append(prompt) or [0.5, 0.5]})())
    cli.main([str(tmp_path / 'items.csv'), '--csv', '--prompt', str(prompt), '-o', str(tmp_path / 'out.csv')])
    assert prompts == ['Rate.\n\nword: x'] and "Input columns ['thing'] are named like fields" in caplog.text


def test_undefined_fields_are_kept_as_literal_text_with_a_warning(caplog):
    from choicellm.templates import TEMPLATE_SCALAR
    t = PromptTemplate.from_dict({**TEMPLATE_SCALAR, 'system_prompt': 'Rate {blabla} {} on {scale}. {{ok}}',
                                  'prompt_format': '{n}. {item} {json!r:>3}{label_hint}:'})
    assert t.system_prompt == 'Rate {blabla} {} on 1, 2, 3, 4, 5. {ok}'
    assert t.format('x').endswith('7. x {json!r:>3} (on scale 1-5):') and t.input_fields == ['item']
    assert ('Nothing defines {blabla}, {}, {json} in the prompt' in caplog.text
            and 'write {{blabla}}, {{}}, {{json}} to avoid' in caplog.text)
    caplog.clear()
    t = PromptTemplate.from_dict({**TEMPLATE_SCALAR, 'examples': [], 'prompt_format': '{title}: {item}'})
    assert t.input_fields == ['title', 'item'] and 'Nothing defines' not in caplog.text   # (no examples: a column)


def test_shown_prompt_has_literal_braces_once_and_placeholders_for_the_input():
    from choicellm.templates import TEMPLATE_SCALAR
    t = PromptTemplate.from_dict({**TEMPLATE_SCALAR, 'examples': [{'title': 'T', 'item': 'a', 'target_value': 0}],
                                  'prompt_format': '{n}. ({title}) {item} {{lit}}{label_hint}:',
                                  'system_prompt': 'Rate. {{x}}'})
    assert str(t) == 'Rate. {x}\n\n1. (T) a {lit} (on scale 1-5): 1\n\n2. ({title}) {} {lit} (on scale 1-5):'
    assert t.format('x', title='y').endswith('2. (y) x {lit} (on scale 1-5):')


def _extract(path, prompt_text, csv_name='fewshot.csv', monkeypatch=None, capsys=None):
    """Run `choicellm-template prompt.yaml --extract-fewshot-to <csv_name>` in `path`; the printed prompt file."""
    import sys
    from choicellm import templates
    (path / 'prompt.yaml').write_text(prompt_text)
    monkeypatch.chdir(path)
    monkeypatch.setattr(sys, 'argv', ['choicellm-template', 'prompt.yaml', '--extract-fewshot-to', csv_name])
    templates.main()
    return capsys.readouterr().out


def test_extract_fewshot_to_csv(tmp_path, monkeypatch, capsys):
    original = '# A comment.\n' + PROMPT_SET.strip() + '\n# Last comment.\n'
    new_text = _extract(tmp_path, original, monkeypatch=monkeypatch, capsys=capsys)
    assert new_text == original.split('examples:')[0] + 'examples: fewshot.csv\n# Last comment.\n'
    assert (tmp_path / 'fewshot.csv').read_text() == ('item,advice,interest,include-in,exclude-from\n'
                                                      'Try a walk.,1,,,\n'
                                                      'How did it go?,,1,,advice\n'
                                                      'Same here.,,,interest,\n')
    (tmp_path / 'new.yaml').write_text(new_text)
    before, after = (PromptTemplate.from_file(str(tmp_path / name)) for name in ('prompt.yaml', 'new.yaml'))
    assert str(after) == str(before)
    with pytest.raises(SystemExit, match='exists already'):
        _extract(tmp_path, original, monkeypatch=monkeypatch, capsys=capsys)


def test_extract_fewshot_to_csv_with_columns_and_other_modes(tmp_path, monkeypatch, capsys):
    from choicellm.templates import TEMPLATE_CATEGORICAL, TEMPLATE_SCALAR, template_yaml
    new_text = _extract(tmp_path, COLUMNS_SET, 'columns.csv', monkeypatch=monkeypatch, capsys=capsys)
    assert (tmp_path / 'columns.csv').read_text().splitlines()[:2] == ['title,item,advice,interest,include-in',
                                                                      'Sleepless,Try a walk.,1,,']
    assert str(PromptTemplate.from_dict(parse(new_text), base_dir=str(tmp_path))) == str(PromptTemplate.from_dict(parse(COLUMNS_SET)))
    _extract(tmp_path, template_yaml(TEMPLATE_SCALAR), 'scalar.csv', monkeypatch=monkeypatch, capsys=capsys)
    assert (tmp_path / 'scalar.csv').read_text().splitlines()[:2] == ['item,target_value', 'essentialness,0.0']
    categorical = dict(TEMPLATE_CATEGORICAL, examples=[{'item': 'bat', 'target_index': 0}, {'item': 'hope', 'abstract': 1}])
    _extract(tmp_path, template_yaml(categorical), 'categorical.csv', monkeypatch=monkeypatch, capsys=capsys)
    assert (tmp_path / 'categorical.csv').read_text().splitlines() == ['item,concrete,neutral,abstract', 'bat,1,,',
                                                                      'hope,,,1']


@pytest.mark.parametrize('csv_text,error', [
    ('item,advice,interest\nTry a walk.,lots,\n', 'example 1, advice: not a number'),
    ('item,advice,interest\nTry a walk.,1,,0\n', 'example 1: more cells than columns'),
    ('item,advise\nTry a walk.,1\n', 'unknown categories'),
    ('item,include-in\nTry a walk.,advice;nope\n', 'unknown categories'),
    ('item,include-in,exclude-from\nTry a walk.,advice,interest\n', 'both'),
])
def test_examples_csv_errors(tmp_path, csv_text, error):
    (tmp_path / 'fewshot.csv').write_text(csv_text)
    data = dict(parse(PROMPT_SET), examples='fewshot.csv')
    with pytest.raises(ValueError, match=error):
        PromptTemplate.from_dict(data, base_dir=str(tmp_path))
