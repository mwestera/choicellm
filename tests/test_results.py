import pytest

from choicellm.results import categorical_row, join, multiple_choice_row, scalar_row
from choicellm.sampling import Item


def test_join_semicolon():
    assert join([0.1, 0.2, 0.3]) == '0.1;0.2;0.3'


def test_scalar_row():
    row = scalar_row(Item(target_id=0, target='great'), [0.1, 0.2, 0.7], scale=[1, 2, 3])
    assert row['pred'] == 3
    assert row['prob'] == 0.7
    assert row['rating'] == round(0.1 * 1 + 0.2 * 2 + 0.7 * 3, 6)
    assert list(row) == ['target_id', 'target', 'pred', 'prob', 'rating', 'probs']


def test_categorical_row():
    row = categorical_row(Item(target_id=1, target='x'), [0.5, 0.3, 0.2], category_names=['a', 'b', 'c'])
    assert row['pred'] == 'a'
    assert list(row) == ['target_id', 'target', 'pred', 'prob', 'probs']


def test_multiple_choice_row_has_the_input_columns_then_pred_and_probs():
    fields = {'target_id': '2', 'position': '1', 'option1': 't', 'option2': 'u'}
    row = multiple_choice_row(Item(choices=['t', 'u'], fields=fields), [0.4, 0.6])
    assert row == {**fields, 'pred': 'u', 'probs': '0.4;0.6'}
    assert multiple_choice_row(Item(choices=['t', 'u'], fields=fields), None) == {**fields, 'pred': None, 'probs': None}
    with pytest.raises(ValueError, match='same names as output columns'):
        multiple_choice_row(Item(choices=['t'], fields={'option1': 't', 'pred': 'x'}), [1.0])


def test_csv_writer_uses_unix_line_endings():
    import io
    from choicellm.results import CsvWriter
    out = io.StringIO()
    w = CsvWriter(out)
    w.writerow({'a': 1, 'b': 'x;y'})
    w.writerow({'a': 2, 'b': 'z'})
    assert out.getvalue() == 'a,b\n1,x;y\n2,z\n'


def test_rows_for_items_with_columns():
    import pytest
    item = Item(target_id=3, target='x', fields={'id': 'a1', 'item': 'x'})
    assert scalar_row(item, [0.0, 1.0], scale=[1, 2]) == {
        'target_id': 3, 'id': 'a1', 'item': 'x', 'pred': 2, 'prob': 1.0, 'rating': 2.0, 'probs': '0.0;1.0'}
    with pytest.raises(ValueError, match=r"\['pred'\]"):
        scalar_row(Item(target_id=3, fields={'pred': 'x'}), [0.0, 1.0], scale=[1, 2])
