"""Reading the input file of items. Pure (stdlib only)."""
import csv
import itertools
import json
import logging
from typing import Iterator, Optional, Union

LINES_HINT = 'for plain text, one item per line, use --input-lines'


def read_inputs(file, lines=False, force_csv=False, columns=(), special=(),
                n_choices=None) -> tuple[Iterator[Union[str, list[str], dict]], bool]:
    """
    Yield the items. Returns (items, is_multicolumn).

    - CSV, the default. A header if the first row names all `columns` (the input fields the prompt uses: 'item',
      column names); then each item is a dict of all its columns. Required if the prompt uses columns other than
      'item'. Without a header: one column, or n_choices columns (comparative: predetermined choices,
      is_multicolumn). Other column counts, or invalid CSV: an error suggesting --input-lines. Blank lines skipped.
    - JSONL, if the first line is a JSON object (unless force_csv): one object per line, keys as in a CSV header
      (without `columns`: only 'item' is used); also needs the 'item' key if the prompt uses only that.
    - With `lines`: plain text, one item per line (stripped).
    A warning if the header/keys include names of `special` fields (filled in otherwise).
    """
    named = [c for c in columns if c != 'item']
    if lines:
        if named:
            raise ValueError(f'The prompt uses input columns {named}, so the input must be CSV or JSONL, not '
                             f'--input-lines.')
        return (line.strip() for line in file), False

    file = iter(file)
    first_line = next(file, '').lstrip('\ufeff')   # (without a byte order mark)
    all_lines = itertools.chain([first_line], file)
    first_object = None if force_csv else _json_object(first_line)
    if first_object is not None:
        return _jsonl_items(all_lines, first_object, columns, special), False
    return _csv_items(all_lines, columns, special, n_choices)


def _json_object(line) -> Optional[dict]:
    if not line.lstrip().startswith('{'):
        return None
    try:
        value = json.loads(line)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def to_fields(obj: dict, keys) -> dict:
    """A JSON object's values as strings (None: ''; numbers etc. as JSON), for the given keys ('' if absent)."""
    return {k: '' if obj.get(k) is None else obj[k] if isinstance(obj[k], str) else json.dumps(obj[k]) for k in keys}


def _jsonl_items(lines, first_object, columns, special):
    keys = list(first_object)
    _check_columns(keys, columns or ['item'], 'The first JSON object has keys')
    _warn_about_special(keys, special)
    for n, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        obj = first_object if n == 1 else _json_object(line)
        if obj is None:
            raise ValueError(f'Input line {n} is not a JSON object, though the first line is (JSONL): {line[:100]!r}')
        extra = [k for k in obj if k not in keys]
        if extra:
            raise ValueError(f'Input line {n} has keys {extra} that the first line does not have (JSONL).')
        yield to_fields(obj, keys) if columns else to_fields(obj, ['item'])['item']


def _csv_items(lines, columns, special, n_choices):
    rows = csv.reader(lines, strict=True)

    def read():
        try:
            yield from rows
        except csv.Error as e:
            raise ValueError(f'Input line {rows.line_num} is not valid CSV ({e}); {LINES_HINT}.') from e

    rows_iter = (row for row in read() if row)   # (without blank lines)
    first_row = next(rows_iter, None)
    if first_row is None:
        return iter(()), False
    if columns and all(c in first_row for c in columns):
        _warn_about_special(first_row, special)
        n = len(first_row)
        return (dict(zip(first_row, row + [''] * (n - len(row)))) for row in rows_iter), False
    _check_columns(first_row, [c for c in columns if c != 'item'], 'first row')

    n_columns = len(first_row)
    if n_columns > 1 and n_columns != n_choices:
        raise ValueError(f'The input\'s first row has {n_columns} columns, but no header naming '
                         f'{", ".join("{" + c + "}" for c in columns) or "the columns"}; {LINES_HINT}.')

    def items():
        for row in itertools.chain([first_row], rows_iter):
            if len(row) != n_columns:
                raise ValueError(f'Input line {rows.line_num} has {len(row)} columns instead of {n_columns}: '
                                 f'{row[:5]}; {LINES_HINT}.')
            yield row if n_columns > 1 else row[0]
    return items(), n_columns > 1


def _check_columns(names, required, what):
    missing = [c for c in required if c not in names]
    if missing:
        raise ValueError(f'The input needs columns {list(required)}: a CSV file with a header row, or JSONL, naming '
                         f'them; missing: {missing} ({what}: {list(names)[:10]}). (If '
                         f'{", ".join("{" + c + "}" for c in missing)} in the prompt is not meant as a column, '
                         f'write {", ".join("{{" + c + "}}" for c in missing)}.)')


def _warn_about_special(names, special):
    clash = [c for c in names if c in special]
    if clash:
        logging.warning(f'WARNING: Input columns {clash} are named like fields that choicellm or the '
                        f'prompt file fills in itself ({", ".join("{" + c + "}" for c in clash)}), so they are not used '
                        f'in the prompt (only copied to the output).')
