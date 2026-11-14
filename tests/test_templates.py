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
