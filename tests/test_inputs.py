import io

import pytest

from choicellm.inputs import read_inputs


def read(text, **kw):
    return list(read_inputs(io.StringIO(text), **kw))


def test_csv_with_or_without_header():
    assert read('a\n\n"b, c"\n"two\nlines"\n', columns=['item']) == ['a', 'b, c', 'two\nlines']
    assert read('item\nb\n', columns=['item']) == [{'item': 'b'}]
    assert read('﻿item\nb\n', columns=['item']) == [{'item': 'b'}]   # (byte order mark)
    assert read('') == []


def test_csv_with_header_gives_all_columns():
    text = 'id,title,item\n1,T1,"x, y"\n\n2,T2\n'
    expected = [{'id': '1', 'title': 'T1', 'item': 'x, y'}, {'id': '2', 'title': 'T2', 'item': ''}]
    assert read(text, columns=['title', 'item']) == expected
    assert read(text, columns=['item']) == expected


def test_plain_text_as_csv_is_an_error():
    with pytest.raises(ValueError, match='first row has 2 columns.*--input-lines'):
        read('a, b\nc\n', columns=['item'])
    with pytest.raises(ValueError, match='line 2 has 2 columns instead of 1.*--input-lines'):
        read('a\nb, c\n', columns=['item'])
    with pytest.raises(ValueError, match='line 1 is not valid CSV.*--input-lines'):
        read('"Hi," she said\n', columns=['item'])


def test_input_lines():
    assert read(' "Hi," she said \nb, c\n', lines=True) == ['"Hi," she said', 'b, c']
    with pytest.raises(ValueError, match='--input-lines'):
        read('title,item\nx,y\n', lines=True, columns=['title', 'item'])


def test_jsonl():
    text = '{"id": 1, "item": "a", "title": null}\n\n{"item": "b, \\"c\\"", "id": 2}\n'
    expected = [{'id': '1', 'item': 'a', 'title': ''}, {'id': '2', 'item': 'b, "c"', 'title': ''}]
    assert read(text, columns=['item']) == expected
    assert read(text) == ['a', 'b, "c"']   # (no columns: just the items)
    assert read('{"item": "a"}\n', force_csv=True) == ['{"item": "a"}']
    with pytest.raises(ValueError, match='missing'):
        read('{"title": "a"}\n', columns=['item'])
    with pytest.raises(ValueError, match='line 2 is not a JSON object'):
        read('{"item": "a"}\nb\n', columns=['item'])
    with pytest.raises(ValueError, match=r"line 2 has keys \['x'\]"):
        read('{"item": "a"}\n{"item": "b", "x": 1}\n', columns=['item'])


def test_csv_columns_named_like_special_fields_give_a_warning(caplog):
    items = read('n,label_hint,scale_min,item\n1,x,y,z\n', columns=['item'],
                    special=['n', 'label_hint', 'scale_min'])
    assert items == [{'n': '1', 'label_hint': 'x', 'scale_min': 'y', 'item': 'z'}]
    assert "Input columns ['n', 'label_hint', 'scale_min'] are named like fields" in caplog.text


def test_csv_without_the_prompts_columns():
    with pytest.raises(ValueError, match=r"missing: \['title'\].*write \{\{title\}\}"):
        read('id,item\n1,x\n', columns=['title', 'item'])


def test_multiple_choice_options():
    options = [{'option1': 'a', 'option2': 'b, c'}, {'option1': 'd', 'option2': 'e'}]
    assert read('a,"b, c"\nd,e\n', n_options=2) == options
    assert read('option2,option1\n"b, c",a\ne,d\n', n_options=2) == options
    text = 'id,option1,option2,question\n1,a,b,Q?\n'
    expected = [{'id': '1', 'option1': 'a', 'option2': 'b', 'question': 'Q?'}]
    assert read(text, n_options=2, columns=['question']) == expected
    assert read(text, n_options=2) == expected
    assert read('{"id": 1, "options": ["a", 2], "q": "Q?"}\n', n_options=2) == [
        {'id': '1', 'option1': 'a', 'option2': '2', 'q': 'Q?'}]


def test_multiple_choice_options_errors():
    with pytest.raises(ValueError, match='first row has 3 columns.*2 options'):
        read('a,b,c\n', n_options=2)
    with pytest.raises(ValueError, match='line 2 has 3 columns instead of 2'):
        read('a,b\nc,d,e\n', n_options=2)
    with pytest.raises(ValueError, match=r"missing: \['option3'\] \(header"):
        read('id,option1,option2\n1,a,b\n', n_options=3)
    with pytest.raises(ValueError, match=r"missing: \['question'\].*write \{\{question\}\}"):
        read('a,b\n', n_options=2, columns=['question'])
    with pytest.raises(ValueError, match='list of 2 options under "options"'):
        read('{"choices": ["a", "b"]}\n', n_options=2)
    with pytest.raises(ValueError, match='line 2: "options" must be a list of 2'):
        read('{"options": ["a", "b"]}\n{"options": ["a"]}\n', n_options=2)
    with pytest.raises(ValueError, match='not --input-lines'):
        read('a\n', n_options=2, lines=True)
