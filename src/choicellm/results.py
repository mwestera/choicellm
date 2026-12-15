"""Turn choice probabilities into result rows, and write them as CSV. Pure (stdlib only)."""
import csv
import io

N_DECIMALS = 6


def _argmax(xs) -> int:
    return max(range(len(xs)), key=lambda i: xs[i])


def _round(probs) -> list[float]:
    return [round(p, N_DECIMALS) for p in probs]


def join(values, delimiter=';') -> str:
    """Join values into a single (properly quoted) delimited string."""
    output = io.StringIO()
    csv.writer(output, delimiter=delimiter).writerow(values)
    return output.getvalue().strip()


def _row(item, values: dict) -> dict:
    """target_id, the item (for an input with columns: all its columns), then the values."""
    start = {'target_id': item.target_id}
    if item.fields is None:
        start['target'] = item.target
    clash = [k for k in (item.fields or {}) if k in start or k in values]
    if clash:
        raise ValueError(f'Input columns {clash} have the same names as output columns; please rename them.')
    return {**start, **(item.fields or {}), **values}


# Probabilities None: an item skipped (out of memory, --skip-oom). Its row has the same columns, empty.

def scalar_row(item, probs, scale) -> dict:
    if probs is None:
        return _row(item, dict.fromkeys(['pred', 'prob', 'rating', 'probs']))
    max_index = _argmax(probs)
    probs = _round(probs)
    return _row(item, {
        'pred': scale[max_index],
        'prob': probs[max_index],
        'rating': round(sum(p * n for p, n in zip(probs, scale)), N_DECIMALS),
        'probs': join(probs),
    })


def multilabel_row(item, probs_per_category: dict, scale) -> dict:
    """One row per item: a rating per category (as in scalar_row), then the probabilities per category."""
    values = {}
    for category, probs in probs_per_category.items():
        values[category] = None if probs is None else round(sum(p * n for p, n in zip(probs, scale)), N_DECIMALS)
    for category, probs in probs_per_category.items():
        values[f'{category}_probs'] = None if probs is None else join(_round(probs))
    return _row(item, values)


def categorical_row(item, probs, category_names) -> dict:
    if probs is None:
        return _row(item, dict.fromkeys(['pred', 'prob', 'probs']))
    max_index = _argmax(probs)
    probs = _round(probs)
    return _row(item, {
        'pred': category_names[max_index],
        'prob': probs[max_index],
        'probs': join(probs),
    })


def comparative_row(item, probs) -> dict:
    row = {}
    if item.target_id is not None:
        row['target_id'] = item.target_id
    if item.comparison_id is not None:
        row['comparison_id'] = item.comparison_id
    if item.position is not None:
        row['position'] = item.position
    if item.target is not None:
        row['target'] = item.target
    row['choices'] = join(item.choices)
    if probs is None:
        return {**row, **dict.fromkeys(['pred'] + (['prob'] if item.position is not None else []) + ['probs'])}
    max_index = _argmax(probs)
    probs = _round(probs)
    row['pred'] = item.choices[max_index]
    if item.position is not None:
        row['prob'] = probs[item.position]
    row['probs'] = join(probs)
    return row


class CsvWriter(csv.DictWriter):
    """A csv.DictWriter that infers its fieldnames from -- and writes the header on -- the first row."""

    def __init__(self, f, write_header=True):
        super().__init__(f, fieldnames=[], lineterminator='\n')   # the csv default is '\r\n', even on Linux
        self.write_header = write_header

    def writerow(self, rowdict):
        if not self.fieldnames:
            self.fieldnames.extend(rowdict.keys())
            if self.write_header:
                self.writeheader()
        return super().writerow(rowdict)


def count_rows(path) -> int:
    """Complete data rows in a results CSV, after cutting off a partially written last line (if any)."""
    with open(path, 'rb+') as f:
        data = f.read()
        if data and not data.endswith(b'\n'):
            f.truncate(data.rfind(b'\n') + 1)
    with open(path, newline='') as f:
        return max(sum(1 for _ in csv.reader(f)) - 1, 0)   # minus the header
