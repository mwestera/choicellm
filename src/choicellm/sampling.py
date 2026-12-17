"""Turn raw inputs into the individual items to score; and sample comparisons (for `choicellm-compare sample`).
Pure; all randomness goes through an injected RNG."""
import itertools
import random
from dataclasses import dataclass
from typing import Iterable, Iterator, Optional

from .inputs import option_columns


@dataclass
class Item:
    """One thing to score. For scalar/categorical, target is set (and fields, for an input with columns); for
    multiple-choice, choices and fields (all columns, including option1..optionN)."""
    target_id: Optional[int] = None
    target: Optional[str] = None
    choices: Optional[list] = None
    fields: Optional[dict] = None   # all columns of an input with a header (target: its 'item' column, if any)

    @property
    def format_args(self) -> list:
        """The positional arguments to pass to PromptTemplate.format."""
        return list(self.choices) if self.choices is not None else [self.target]

    @property
    def format_kwargs(self) -> dict:
        """The keyword arguments to pass to PromptTemplate.format: the columns."""
        return self.fields or {}


def basic_items(lines: Iterable) -> Iterator[Item]:
    """Scalar/categorical: one item per input line (a string, or a dict of columns)."""
    for n, line in enumerate(lines):
        if isinstance(line, dict):
            yield Item(target_id=n, target=line.get('item'), fields=line)
        else:
            yield Item(target_id=n, target=line)


def multiple_choice_items(rows: Iterable[dict], n_options: int) -> Iterator[Item]:
    """Multiple-choice: each input row (a dict of columns) is one set of options, option1..optionN."""
    names = option_columns(n_options)
    for row in rows:
        yield Item(choices=[row[name] for name in names], fields=row)


def comparison_rows(items: Iterable[str], compare_to: list, n_choices: int, n_comparisons: int,
                    all_positions: bool, rng: random.Random, seed_per_item: Optional[int] = None) -> Iterator[dict]:
    """
    For each item, sample `n_comparisons` sets of alternatives from `compare_to`, and place the target item in a
    random position (or, with all_positions, every position) among each set of alternatives. Rows: target_id,
    comparison_id, position, target, option1..optionN.
    """
    n_alternatives = n_choices - 1
    names = option_columns(n_choices)
    for item_id, item in enumerate(items):
        if seed_per_item is not None:
            rng.seed(seed_per_item)

        all_alternatives = sample_excluding(compare_to, n_comparisons * n_alternatives, item, rng)

        for comp_id, alternatives in enumerate(batched(all_alternatives, n_alternatives)):
            positions = range(n_choices) if all_positions else [rng.randint(0, n_alternatives)]
            for pos in positions:
                choices = alternatives[:pos] + [item] + alternatives[pos:]
                yield {'target_id': item_id, 'comparison_id': comp_id, 'position': pos, 'target': item,
                       **dict(zip(names, choices))}


def sample_excluding(items: list, k: int, to_exclude, rng: random.Random) -> list:
    """Like rng.sample(items, k) but excluding one specific element. Original order not preserved."""
    sample = rng.sample(items, k=min(k + 1, len(items)))  # one extra, in case the excluded item is drawn
    try:
        sample.remove(to_exclude)
    except ValueError:  # excluded item wasn't drawn
        if len(sample) > k:
            sample.pop()

    if len(sample) < k:
        raise ValueError(
            'Not enough items to compare to for n_choices x n_comparisons comparisons per item. '
            'Decrease --n-choices or --n-comparisons, or provide a longer list to compare to (--compare-to).'
        )
    return sample


def batched(iterable, n: int) -> Iterator[list]:
    """itertools.batched was only added in Python 3.12; small shim to keep supporting 3.10/3.11."""
    if n < 1:
        raise ValueError('n must be at least one')
    iterator = iter(iterable)
    while batch := list(itertools.islice(iterator, n)):
        yield batch
