import random

from choicellm.sampling import basic_items, batched, comparison_rows, multiple_choice_items, sample_excluding


def test_basic_items():
    items = list(basic_items(['a', 'b', 'c']))
    assert [i.target for i in items] == ['a', 'b', 'c']
    assert [i.target_id for i in items] == [0, 1, 2]
    assert items[0].format_args == ['a']


def test_batched():
    assert list(batched([1, 2, 3, 4, 5], 2)) == [[1, 2], [3, 4], [5]]


def test_sample_excluding_never_returns_excluded():
    s = sample_excluding(list(range(20)), 5, to_exclude=3, rng=random.Random(0))
    assert 3 not in s
    assert len(s) == 5


def test_multiple_choice_items():
    rows = [{'id': '1', 'option1': 'a', 'option2': 'b'}]
    [item] = multiple_choice_items(rows, 2)
    assert item.choices == ['a', 'b'] and item.format_args == ['a', 'b'] and item.format_kwargs == rows[0]


def test_comparison_rows_deterministic_for_same_seed():
    pool = [f'w{i}' for i in range(20)]
    a = list(comparison_rows(['w0'], pool, n_choices=3, n_comparisons=2, all_positions=False, rng=random.Random(42)))
    b = list(comparison_rows(['w0'], pool, n_choices=3, n_comparisons=2, all_positions=False, rng=random.Random(42)))
    assert a == b and len(a) == 2
    assert list(a[0]) == ['target_id', 'comparison_id', 'position', 'target', 'option1', 'option2', 'option3']
    assert all(row[f'option{row["position"] + 1}'] == 'w0' == row['target'] for row in a)
    assert len({row['option2'] for row in a} | {row['option1'] for row in a}) > 1


def test_comparison_rows_all_positions_and_same_comparisons_per_item():
    pool = [f'w{i}' for i in range(20)]
    rows = list(comparison_rows(['w0'], pool, n_choices=3, n_comparisons=2, all_positions=True, rng=random.Random(0)))
    assert [r['position'] for r in rows] == [0, 1, 2] * 2
    rows = list(comparison_rows(['w0', 'w1'], pool, n_choices=3, n_comparisons=5, all_positions=False,
                                rng=random.Random(0), seed_per_item=5))
    assert [r['position'] for r in rows[:5]] == [r['position'] for r in rows[5:]]
