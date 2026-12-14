import io

import pytest

from choicellm.inputs import read_inputs


def read(text, **kw):
    items, is_multicolumn = read_inputs(io.StringIO(text), **kw)
    return list(items), is_multicolumn


def test_plain_and_headerless_csv_inputs():
    assert read('a\nb\n') == (['a', 'b'], False)
    assert read('item\nb\n', columns=['item']) == (['item', 'b'], False)   # plain text: no header
    assert read('"a,1"\nb\n', is_csv=True, columns=['item']) == (['a,1', 'b'], False)
    assert read('a,b\nc,d\n', is_csv=True) == ([['a', 'b'], ['c', 'd']], True)


def test_csv_with_header_gives_all_columns():
    text = 'id,title,item\n1,T1,"x, y"\n\n2,T2\n'
    expected = [{'id': '1', 'title': 'T1', 'item': 'x, y'}, {'id': '2', 'title': 'T2', 'item': ''}]
    assert read(text, columns=['title', 'item']) == (expected, False)   # (CSV implied)
    assert read(text, is_csv=True, columns=['item']) == (expected, False)   # an 'item' column: a header


def test_csv_columns_named_like_special_fields_give_a_warning(caplog):
    items, _ = read('n,label_hint,scale_min,item\n1,x,y,z\n', is_csv=True, columns=['item'],
                    special=['n', 'label_hint', 'scale_min'])
    assert items == [{'n': '1', 'label_hint': 'x', 'scale_min': 'y', 'item': 'z'}]
    assert "Input columns ['n', 'label_hint', 'scale_min'] are named like fields" in caplog.text


def test_csv_without_the_prompts_columns():
    with pytest.raises(ValueError, match=r"missing: \['title'\].*write \{\{title\}\}"):
        read('id,item\n1,x\n', columns=['title', 'item'])
    with pytest.raises(ValueError, match='--newlines'):
        read('title,item\nx,y\n', escaped_newlines=True, columns=['title', 'item'])
