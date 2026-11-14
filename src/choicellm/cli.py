"""Command-line entry point: parse args, build the template + backend, score each item, write CSV."""
import argparse
import collections
import itertools
import logging
import os
import random
import sys

from . import results, runinfo, sampling
from .backends import make_backend, probs_iter
from .inputs import read_inputs
from .progress import Progress
from .templates import PromptTemplate

DEFAULT_MODEL = "unsloth/Llama-3.2-1B"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        'choicellm',
        description='Rate items on a scale, compare them, or classify them, using LLM choice probabilities.',
    )
    p.add_argument('file', nargs='?', type=argparse.FileType('r'), default=sys.stdin,
                   help='Plaintext file with one item per line. See --csv / --newlines for other formats. '
                        'For comparative mode, a --csv file may also have n_choices columns of predetermined choices.')
    p.add_argument('--prompt', required=True, type=argparse.FileType('r'),
                   help='Prompt template .json file (create one with choicellm-template and adapt it). '
                        'The template also sets the mode: scalar, comparative or categorical.')
    p.add_argument('--model', default=DEFAULT_MODEL,
                   help='A local huggingface model, or a chat model served over an OpenAI-compatible API '
                        '(add --openai or --base-url in that case).')
    p.add_argument('--categories',
                   help='For a multi-label prompt set: run only these categories (comma-separated), e.g. to spread '
                        'categories over machines. Output columns follow this order.')
    p.add_argument('-o', '--output', help='CSV file for the results (default: stdout). Run info is written next to '
                                          'it, as <output>.meta.json.')
    p.add_argument('--resume', action='store_true',
                   help='Continue an interrupted run: skip the items already in --output, append the rest '
                        '(same settings and seed, from <output>.meta.json).')
    p.add_argument('-v', '--verbose', action='store_true', help='Show info logging (device, prompt, per-item output).')

    backend = p.add_argument_group('backend selection')
    backend.add_argument('--openai', action='store_true',
                         help='Use the OpenAI API; otherwise --model is a local huggingface model.')
    backend.add_argument('--base-url', dest='base_url', default=os.environ.get('OPENAI_BASE_URL'),
                         help='Base URL of an OpenAI-compatible server, e.g. http://localhost:8080/v1 for a local '
                              'llama.cpp / vLLM / Ollama server. Implies API mode. Defaults to $OPENAI_BASE_URL.')
    backend.add_argument('--tokenizer',
                         help="Huggingface tokenizer matching the API server's model, for anticipating label tokens and "
                              "logit_bias. Rarely needed: found automatically for OpenAI models, for llama.cpp/vLLM "
                              "servers (via their /tokenize endpoint), and for models served under their HF name.")
    backend.add_argument('--batch-size', dest='batch_size', type=int, default=None,
                         help='Items at once: for local models, sequences per forward pass (default 8; lower it if '
                              'memory runs out); for APIs, concurrent requests (default 8 for OpenAI, the number of '
                              'slots + 2 for llama.cpp, else 1).')
    backend.add_argument('--no-check', dest='check', action='store_false',
                         help='Skip the spot checks of concurrent results on self-hosted servers (2 sequential requests '
                              'per 16 x batch-size items, ~2%% of the time; they guard against server bugs like '
                              "llama.cpp ROCm's).")
    backend.add_argument('--dtype', help='Torch dtype for local models, e.g. "float32", "bfloat16", "auto" (the model\'s own). '
                              'Default: transformers\' default ("auto" since transformers 5; float32 before).')

    fmt = p.add_argument_group('input format').add_mutually_exclusive_group()
    fmt.add_argument('--csv', action='store_true',
                     help='Input is CSV (one column, or n_choices columns for predetermined comparative choices).')
    fmt.add_argument('--newlines', action='store_true',
                     help='Turn literal "\\n" in the input file into real newlines.')

    comp = p.add_argument_group('comparative mode (when comparisons are not predetermined in a --csv input)')
    comp.add_argument('--compare-to', dest='compare_to', type=argparse.FileType('r'),
                      help='File of items to compare against (default: the input items themselves).')
    comp.add_argument('--compare-deterministic', dest='compare_deterministic', action='store_true',
                      help='Reuse the seed for every item, so each item gets the same set of comparisons.')
    comp.add_argument('--n-comparisons', dest='n_comparisons', type=int, default=100, help='Comparisons per item.')
    comp.add_argument('--all-positions', dest='all_positions', action='store_true',
                      help='Average over all positions of the target item among the choices.')
    comp.add_argument('--seed', type=int, default=None, help='Random seed for comparison sampling (default: random).')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    for noisy in ('httpx', 'httpcore', 'openai', 'huggingface_hub'):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    n_done, previous_run = 0, None
    if args.resume:
        if not args.output:
            raise SystemExit('--resume needs --output.')
        previous_run = runinfo.read(args.output)
        args.seed = runinfo.check_resumable(previous_run, args)
        n_done = results.count_rows(args.output)
        logging.warning(f'Resuming: {n_done} items already done.')

    rng = random.Random()
    if args.seed is None:
        args.seed = rng.randint(0, 99999)
    rng.seed(args.seed)
    logging.info(f'seed = {args.seed}')

    template = PromptTemplate.from_file(args.prompt, rng=rng)
    if args.categories:
        if not hasattr(template, 'select'):
            raise SystemExit('--categories needs a multi-label prompt set (mode: categorical, exclusive: false).')
        template = template.select([c.strip() for c in args.categories.split(',')])
    inputs, is_multicolumn = read_inputs(args.file, args.csv, args.newlines)

    _warn_about_mismatches(args, template, is_multicolumn)

    backend = make_backend(
        args.model,
        template.labels_for_logits,
        use_api=args.openai or bool(args.base_url),
        base_url=args.base_url,
        tokenizer_name=args.tokenizer,
        prompt_starts_for_cache=template.prompt_starts_for_cache,
        dtype=args.dtype,
        batch_size=args.batch_size,
        check=args.check,
    )

    items = itertools.islice(_items_for(template, inputs, is_multicolumn, args, rng), n_done, None)
    logging.info(f'-------\n{template}\n-------')

    info = runinfo.start(args, template, backend, previous_run)
    progress = Progress(total=_count_items(args, template, is_multicolumn), already_done=n_done)
    output = open(args.output, 'a' if args.resume else 'w', newline='') if args.output else sys.stdout
    header_written = args.resume and os.path.getsize(args.output) > 0
    writer = results.CsvWriter(output, write_header=not header_written)
    finished = False
    try:
        for item, probs_per_query in _score(items, template, backend):
            writer.writerow(template.row(item, probs_per_query))
            output.flush()   # so that an interrupted run can be resumed from here
            n_done += 1
            progress.update()
        finished = True
    finally:
        print(progress.summary(stopped=not finished), file=sys.stderr, flush=True)
        if args.output:
            output.close()
            runinfo.finish(args.output, info, n_done, progress.stats(), backend)


def _count_items(args, template, is_multicolumn):
    """The number of items to score, if the input is a regular file (for the progress line); else None."""
    name = getattr(args.file, 'name', None)
    if not name or not os.path.isfile(name):
        return None
    with open(name, newline='') as f:
        n = sum(1 for _ in read_inputs(f, args.csv, args.newlines)[0])
    if template.mode == 'comparative' and not is_multicolumn:
        n *= args.n_comparisons * (template.n_choices if args.all_positions else 1)
    return n


def _score(items, template, backend):
    """(item, label probabilities per query) pairs, in order. An item may have several queries (multi-label: one per
    category); all go into one stream, so the backend may work on several items and queries at once."""
    pending = collections.deque()   # (item, number of queries)

    def queries():
        for item in items:
            item_queries = template.queries(item)
            pending.append((item, len(item_queries)))
            yield from item_queries

    collected = []
    for probs in probs_iter(backend, queries()):
        collected.append(probs)
        if len(collected) == pending[0][1]:
            yield pending.popleft()[0], collected
            collected = []


def _items_for(template, inputs, is_multicolumn, args, rng):
    if template.mode != 'comparative':
        return sampling.basic_items(inputs)

    if is_multicolumn:
        if args.compare_to:
            logging.warning('WARNING: --compare-to is ignored, because the input file is multi-column csv.')
        return sampling.multicolumn_items(inputs)

    if args.compare_to:
        compare_to, compare_multicolumn = read_inputs(args.compare_to, args.csv, args.newlines)
        if compare_multicolumn:
            raise ValueError('The --compare-to file must not contain multiple .csv columns.')
        compare_to = list(compare_to)
    else:
        inputs = compare_to = list(inputs)

    return sampling.comparison_items(
        inputs, compare_to, template.n_choices, args.n_comparisons, args.all_positions, rng,
        seed_per_item=args.seed if args.compare_deterministic else None,
    )


def _warn_about_mismatches(args, template, is_multicolumn):
    if is_multicolumn and template.mode != 'comparative':
        raise ValueError("Input .csv has multiple columns, which is only valid for 'comparative' mode.")
    if args.model == DEFAULT_MODEL:
        logging.warning(f'WARNING: Using the small default model {args.model}; results may be poor. Use --model to override.')
    if not args.openai and 'gpt' in args.model.lower():
        logging.warning('WARNING: If you meant a model on the OpenAI API, add --openai.')
    if 'instruct' in args.model.lower() and not template.is_chat:
        logging.warning('WARNING: With an "instruct" model you\'re advised to use a chat-style prompt.')


if __name__ == '__main__':
    main()
