import random

from choicellm.templates import ComparativeTemplate, PromptTemplate, ScalarTemplate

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


def test_comparative_template_is_deterministic_and_formats_choices():
    data = {
        "mode": "comparative", "chat": False,
        "system_prompt": "Pick.", "prompt_format": "{choices}{label_hint}:",
        "n_choices": 2, "labels": ["A", "B"],
        "examples": [{"options": ["x", "y"], "target_index": 0}],
    }
    t = PromptTemplate.from_dict(data, rng=random.Random(0))
    assert isinstance(t, ComparativeTemplate)
    assert t.n_choices == 2
    out = t.format('foo', 'bar')
    assert 'A. foo' in out and 'B. bar' in out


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


def test_comparative_with_options_as_labels():
    from choicellm.sampling import Item
    data = {
        "mode": "comparative", "chat": False, "labels": "options",
        "system_prompt": "Pick.", "prompt_format": "{choices}\nMost concrete{label_hint}:",
        "n_choices": 2, "examples": [{"options": ["hope", "spoon"], "target_index": 1}],
    }
    t = PromptTemplate.from_dict(data, rng=random.Random(0))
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
    ({'item': 'x', 'advice': 1, 'exclude-from': 'advice'}, 'excluded from'),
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
    from choicellm.templates import PromptTemplate, TEMPLATE_SCALAR, TEMPLATE_COMPARATIVE, TEMPLATE_CATEGORICAL_MULTI
    scalar = {**TEMPLATE_SCALAR, 'labels': ['a'], 'exclusive': False, '_comment': 'fine',
              'examples': [{**TEMPLATE_SCALAR['examples'][0], 'note': 'x'}]}
    PromptTemplate.from_dict(scalar)
    assert "Not used by a scalar prompt file, so ignored: 'labels', 'exclusive', examples[0].note." in caplog.text
    caplog.clear()
    PromptTemplate.from_dict({**TEMPLATE_COMPARATIVE, 'scale': [1, 2]})   # (would otherwise be a TypeError)
    assert "comparative prompt file, so ignored: 'scale'." in caplog.text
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
