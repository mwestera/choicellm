"""Reading the input file of items. Pure (stdlib only)."""
import csv
import itertools
import logging
from typing import Iterator, Union


def read_inputs(file, is_csv=False, escaped_newlines=False,
                columns=(), special=()) -> tuple[Iterator[Union[str, list[str], dict]], bool]:
    """
    Yield one item per input line. Returns (items, is_multicolumn).

    - default: one plain item per line (stripped).
    - escaped_newlines: as above, but literal '\\n' is turned into a real newline.
    - is_csv: parse as CSV. A single column behaves like the plain case (but allows quoting/newlines);
      multiple columns are the predetermined choices for comparative mode (is_multicolumn=True).
    - columns: the input fields the prompt uses ('item', column names). If the CSV's first row has them all, it is a
      header, and each item is a dict of all its columns. Column names other than 'item' imply is_csv, and need
      such a header. A warning if the header has columns named like `special` fields (filled in otherwise).
    """
    named = [c for c in columns if c != 'item']
    if named and escaped_newlines:
        raise ValueError(f'The prompt uses input columns {named}, so the input is CSV; --newlines is for plain text.')
    if is_csv or named:
        rows = csv.reader(file)
        first_row = next(rows, None)
        if first_row is None:
            return iter(()), False
        if columns and all(c in first_row for c in columns):
            clash = [c for c in first_row if c in special]
            if clash:
                logging.warning(f'WARNING: Input columns {clash} are named like fields that choicellm or the '
                                f'prompt file fills in itself ({", ".join("{" + c + "}" for c in clash)}), so they are not used '
                                f'in the prompt (only copied to the output).')
            n = len(first_row)
            return (dict(zip(first_row, row + [''] * (n - len(row)))) for row in rows if row), False
        if named:
            missing = [c for c in columns if c not in first_row]
            raise ValueError(f'The prompt uses input columns {list(columns)}, so the input must be a CSV file with '
                             f'a header row naming them; missing: {missing} (first row: {first_row[:10]}). (If '
                             f'{", ".join("{" + c + "}" for c in missing)} in the prompt is not meant as a column, '
                             f'write {", ".join("{{" + c + "}}" for c in missing)}.)')
        if len(first_row) > 1:
            return itertools.chain([first_row], rows), True
        return itertools.chain([first_row[0]], (row[0] for row in rows)), False
    if escaped_newlines:
        return (line.strip().replace('\\n', '\n') for line in file), False
    return (line.strip() for line in file), False
