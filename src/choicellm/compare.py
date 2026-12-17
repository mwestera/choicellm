"""`choicellm-compare`: score items by comparing each to sampled others, with a multiple-choice prompt.

    choicellm-compare sample items.txt --n-choices 4 > comparisons.csv
    choicellm comparisons.csv --prompt multiple_choice.yaml -o results.csv
    choicellm-compare aggregate results.csv --scale 1,5 > scores.csv
"""
import argparse
import csv
import logging
import random
import sys

from . import aggregate
from .inputs import read_inputs
from .sampling import comparison_rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser('choicellm-compare', description='Score items by comparing each to sampled others.',
                                epilog='Example:\n' + __doc__.split('\n\n', 1)[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(dest='command', required=True)

    sample = commands.add_parser(
        'sample', help='Sample comparisons: the input for choicellm with a multiple-choice prompt.',
        description='Sample comparisons for each item: sets of options with the item among others, as CSV (stdout) '
                    'with columns target_id, comparison_id, position, target, option1..optionN.')
    sample.add_argument('file', nargs='?', type=argparse.FileType('r'), default=sys.stdin,
                        help='Items: CSV with one column (with or without an "item" header), or JSONL with "item" '
                             'keys (default: stdin). For plain text, see --input-lines.')
    sample.add_argument('--n-choices', dest='n_choices', type=int, required=True,
                        help='Options per comparison: the item and n_choices - 1 others (as n_choices in the prompt).')
    sample.add_argument('--n-comparisons', dest='n_comparisons', type=int, default=100,
                        help='Comparisons per item (default: 100).')
    sample.add_argument('--all-positions', dest='all_positions', action='store_true',
                        help='Each comparison with the item in every position (n_choices rows), instead of a random '
                             'one.')
    sample.add_argument('--compare-to', dest='compare_to', type=argparse.FileType('r'),
                        help='Items to compare against, in the same format (default: the items themselves).')
    sample.add_argument('--deterministic', action='store_true',
                        help='Reuse the seed for every item, so each item gets the same set of comparisons.')
    sample.add_argument('--seed', type=int, default=None, help='Random seed (default: random, and logged).')
    sample.add_argument('--input-lines', dest='input_lines', action='store_true',
                        help='Input is plain text, one item per line.')

    commands.add_parser('aggregate', parents=[aggregate.build_parser(add_help=False)], help=aggregate.DESCRIPTION,
                        description=aggregate.DESCRIPTION)
    return p


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    args = build_parser().parse_args(argv)
    if args.command == 'aggregate':
        return aggregate.run(args)
    try:
        sample(args, sys.stdout)
    except ValueError as e:
        raise SystemExit(f'Error: {e}')


def sample(args, out):
    if args.n_choices < 2:
        raise ValueError('--n-choices must be at least 2.')
    if args.seed is None:
        args.seed = random.randint(0, 99999)
    logging.info(f'seed = {args.seed}')
    items = _read_items(args.file, args.input_lines)
    compare_to = _read_items(args.compare_to, args.input_lines) if args.compare_to else items
    rows = comparison_rows(items, compare_to, args.n_choices, args.n_comparisons, args.all_positions,
                           random.Random(args.seed), seed_per_item=args.seed if args.deterministic else None)
    writer = None
    for row in rows:
        if writer is None:
            writer = csv.DictWriter(out, fieldnames=list(row), lineterminator='\n')
            writer.writeheader()
        writer.writerow(row)


def _read_items(file, lines) -> list:
    return [x['item'] if isinstance(x, dict) else x for x in read_inputs(file, lines, columns=['item'])]


if __name__ == '__main__':
    main()
