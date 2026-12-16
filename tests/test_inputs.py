import io

import pytest

from choicellm.inputs import read_inputs


def read(text, **kw):
    items, is_multicolumn = read_inputs(io.StringIO(text), **kw)
    return list(items), is_multicolumn


def test_csv_with_or_without_header():
    assert read('a\n\n"b, c"\n"two\nlines"\n', columns=['item']) == (['a', 'b, c', 'two\nlines'], False)
    assert read('item\nb\n', columns=['item']) == ([{'item': 'b'}], False)
    assert read('﻿item\nb\n', columns=['item']) == ([{'item': 'b'}], False)   # (byte order mark)
    assert read('a,b\nc,d\n', n_choices=2) == ([['a', 'b'], ['c', 'd']], True)
    assert read('') == ([], False)


def test_csv_with_header_gives_all_columns():
    text = 'id,title,item\n1,T1,"x, y"\n\n2,T2\n'
    expected = [{'id': '1', 'title': 'T1', 'item': 'x, y'}, {'id': '2', 'title': 'T2', 'item': ''}]
    assert read(text, columns=['title', 'item']) == (expected, False)
    assert read(text, columns=['item']) == (expected, False)


def test_plain_text_as_csv_is_an_error():
    with pytest.raises(ValueError, match='first row has 2 columns.*--input-lines'):
        read('a, b\nc\n', columns=['item'])
    with pytest.raises(ValueError, match='line 2 has 2 columns instead of 1.*--input-lines'):
        list(read_inputs(io.StringIO('a\nb, c\n'), columns=['item'])[0])
    with pytest.raises(ValueError, match='line 1 is not valid CSV.*--input-lines'):
        read('"Hi," she said\n', columns=['item'])
    with pytest.raises(ValueError, match='line 2 has 3 columns instead of 2'):
        read('a,b\nc,d,e\n', n_choices=2)


def test_input_lines():
    assert read(' "Hi," she said \nb, c\n', lines=True) == (['"Hi," she said', 'b, c'], False)
    with pytest.raises(ValueError, match='--input-lines'):
        read('title,item\nx,y\n', lines=True, columns=['title', 'item'])


def test_jsonl():
    text = '{"id": 1, "item": "a", "title": null}\n\n{"item": "b, \\"c\\"", "id": 2}\n'
    expected = [{'id': '1', 'item': 'a', 'title': ''}, {'id': '2', 'item': 'b, "c"', 'title': ''}]
    assert read(text, columns=['item']) == (expected, False)
    assert read(text) == (['a', 'b, "c"'], False)   # (no columns, e.g. comparative: just the items)
    assert read('{"item": "a"}\n', force_csv=True) == (['{"item": "a"}'], False)
    with pytest.raises(ValueError, match='missing'):
        read('{"title": "a"}\n', columns=['item'])
    with pytest.raises(ValueError, match='line 2 is not a JSON object'):
        read('{"item": "a"}\nb\n', columns=['item'])
    with pytest.raises(ValueError, match=r"line 2 has keys \['x'\]"):
        read('{"item": "a"}\n{"item": "b", "x": 1}\n', columns=['item'])


def test_csv_columns_named_like_special_fields_give_a_warning(caplog):
    items, _ = read('n,label_hint,scale_min,item\n1,x,y,z\n', columns=['item'],
                    special=['n', 'label_hint', 'scale_min'])
    assert items == [{'n': '1', 'label_hint': 'x', 'scale_min': 'y', 'item': 'z'}]
    assert "Input columns ['n', 'label_hint', 'scale_min'] are named like fields" in caplog.text


def test_csv_without_the_prompts_columns():
    with pytest.raises(ValueError, match=r"missing: \['title'\].*write \{\{title\}\}"):
        read('id,item\n1,x\n', columns=['title', 'item'])
