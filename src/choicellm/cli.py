"""Command-line entry point: parse args, build the template + backend, score each item, write CSV."""
import argparse
import collections
import itertools
import logging
import os
import random
import sys
import urllib.parse

from . import results, runinfo, sampling
from .backends import ItemTooLarge, make_backend, probs_iter
from .inputs import read_inputs
from .progress import Progress
from .templates import SPECIAL_FIELDS, PromptTemplate, parse as parse_prompt_file, prompt_kind

DEFAULT_MODEL = "unsloth/Llama-3.2-1B"


def build_parser(kind=None) -> argparse.ArgumentParser:
    """The parser for a kind of prompt file (see _prompt_kind); None (unknown): all options."""
    p = argparse.ArgumentParser(
        'choicellm',
        description='Rate items on a scale, compare them, or classify them, using LLM choice probabilities.',
    )
    p.add_argument('file', nargs='?', type=argparse.FileType('r'), default=sys.stdin,
                   help='Items, as CSV: one column, with or without an "item" header; or, if the prompt_format '
                        'uses other fields like {title}, with a header naming them (other columns are copied to the '
                        'output). Comparative mode: or headerless, with n_choices columns of predetermined choices. '
                        'Or JSONL (if the first line is a JSON object): keys as in a CSV header. For plain text, '
                        'see --input-lines.')
    p.add_argument('--prompt', required=True, type=argparse.FileType('r'),
                   help='Prompt template file, YAML (create one with choicellm-template and adapt it). '
                        'The template also sets the mode: scalar, comparative or categorical.')
    p.add_argument('--model',
                   help='A local huggingface model, or a model served over an OpenAI-compatible API (add --openai '
                        f'or --base-url in that case). Default: the --base-url server\'s model, else {DEFAULT_MODEL}.')
    p.add_argument('-o', '--output', help='CSV file for the results (default: stdout). Run info is written next to '
                                          'it, as <output>.meta.json.')
    p.add_argument('--resume', action='store_true',
                   help='Continue an interrupted run: skip the items already in --output, append the rest '
                        '(same settings and seed, from <output>.meta.json).')
    p.add_argument('-v', '--verbose', action='store_true', help='Show info logging (device, prompt, per-item output).')

    backend = p.add_argument_group('backend selection')
    backend.add_argument('--openai', action='store_true',
                         help='Use the OpenAI API; otherwise --model is a local huggingface model.')
    backend.add_argument('--base-url', dest='base_url', default=os.environ.get('OPENAI_BASE_URL'), type=_base_url,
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
    backend.add_argument('--do-spot-checks', dest='check', action='store_true',
                         help='On self-hosted servers, recompute a few items one at a time early in the run (then '
                              'rarely), and continue one request at a time if concurrent results differ much. Catches '
                              "gross server errors (like llama.cpp ROCm's), not small shifts: for those, check a "
                              'server setup once with --check-server.')
    backend.add_argument('--check-server', dest='check_server', nargs='?', type=int, const=150, default=None,
                         metavar='N',
                         help='Only check a self-hosted server: score the first N requests (default 150) concurrently '
                              'and one at a time without prompt cache, and report whether they match (exit status 1 '
                              'if not). Nothing is written. Worth doing once per server setup (flags, slots, build).')
    backend.add_argument('--skip-oom', dest='skip_oom', action='store_true',
                         help='Skip items that run out of memory even on their own (local models; batches that run '
                              'out are split and retried anyway), or exceed the server\'s context: their rows get '
                              'empty results, with a warning. Without it, the run stops there (continue with '
                              '--resume --skip-oom).')
    backend.add_argument('--dtype', help='Torch dtype for local models, e.g. "float32", "bfloat16", "auto" (the model\'s own). '
                              'Default: transformers\' default ("auto" since transformers 5; float32 before).')

    fmt = p.add_argument_group('input format').add_mutually_exclusive_group()
    fmt.add_argument('--input-lines', dest='input_lines', action='store_true',
                     help='Input is plain text, one item per line (instead of CSV/JSONL), e.g. items with commas or '
                          'quotes that are not CSV-quoted.')
    fmt.add_argument('--csv', action='store_true', help=argparse.SUPPRESS)   # (deprecated: CSV even if JSONL-like)

    for group_kind, (title, description, add_options) in KIND_SPECIFIC_OPTIONS.items():
        if kind in (None, group_kind):
            title += f' ({group_kind} prompts only)' if kind is None else ''
            add_options(_adder(p.add_argument_group(title, description), group_kind))
        else:   # hidden, and absent from args unless given (then an error, see parse_args)
            add_options(_adder(p, group_kind, hidden=True))
    return p


def _adder(container, kind, hidden=False):
    def add(*names, help, **kw):
        if hidden:
            help, kw['default'] = argparse.SUPPRESS, argparse.SUPPRESS
        container.add_argument(*names, help=help, **kw).only_for = kind
    return add


def _add_comparative_options(add):
    add('--compare-to', dest='compare_to', type=argparse.FileType('r'),
        help='File of items to compare against (default: the input items themselves).')
    add('--compare-deterministic', dest='compare_deterministic', action='store_true',
        help='Reuse the seed for every item, so each item gets the same set of comparisons.')
    add('--n-comparisons', dest='n_comparisons', type=int, default=100, help='Comparisons per item.')
    add('--all-positions', dest='all_positions', action='store_true',
        help='Average over all positions of the target item among the choices.')
    add('--seed', type=int, default=None, help='Random seed for comparison sampling (default: random).')


def _add_multi_label_options(add):
    add('--categories-subset', dest='categories_subset',
        help='Run only these categories (comma-separated), e.g. to spread categories over machines. Output columns '
             'follow this order.')


# Options for some kinds of prompt file only: kind -> (group title, description, function adding them)
KIND_SPECIFIC_OPTIONS = {
    'comparative': ('comparative mode', 'For comparisons that are not predetermined in a CSV input.',
                    _add_comparative_options),
    'multi-label': ('multi-label prompt sets', 'Categorical prompt sets with exclusive: false.',
                    _add_multi_label_options),
}


def parse_args(argv=None) -> argparse.Namespace:
    """Two passes: first the kind of prompt file, then the options for that kind (options for other kinds are
    absent from args)."""
    kind = _prompt_kind(argv)
    parser = build_parser(kind)
    args = parser.parse_args(argv)
    misplaced = [action for action in parser._actions
                 if action.help == argparse.SUPPRESS and getattr(action, 'only_for', None) and hasattr(args, action.dest)]
    if misplaced:
        parser.error(', '.join(f'{a.option_strings[0]}: only for {a.only_for} prompts' for a in misplaced)
                     + f' ({args.prompt.name} is {kind}).')
    return args


def _prompt_kind(argv):
    """The --prompt file's mode, or 'multi-label' for a categorical prompt set with exclusive: false. None if the file
    can't be read here (the full parser then reports the problem)."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--prompt')
    prompt = pre.parse_known_args(argv)[0].prompt
    if not prompt or prompt == '-':
        return None
    try:
        with open(prompt) as f:
            return prompt_kind(parse_prompt_file(f.read(), prompt))
    except Exception:
        return None


def _base_url(url: str):
    """Check --base-url: without a path (/v1), llama.cpp answers /completions in its own, non-OpenAI format."""
    if not url:
        return None
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ('http', 'https') or not parts.netloc:
        raise argparse.ArgumentTypeError(f'{url!r} is not an http(s) URL, e.g. http://localhost:8080/v1')
    if not parts.path.strip('/'):
        raise argparse.ArgumentTypeError(f'{url!r} has no path; OpenAI-compatible servers serve their API under '
                                         f'/v1: {url.rstrip("/")}/v1')
    return url


def _resolve_model(args):
    """Default --model: the server's model with --base-url (which also fails early if the server can't be reached),
    else the small local default."""
    if args.model:
        return
    if args.base_url:
        from .backends.tokenizers import server_model
        args.model = server_model(args.base_url, os.environ.get('OPENAI_API_KEY'))
        logging.info(f'Using the server\'s model {args.model!r}.')
    elif args.openai:
        raise SystemExit('--openai needs a --model, e.g. --model gpt-4o.')
    else:
        args.model = DEFAULT_MODEL
        logging.warning(f'WARNING: Using the small default model {args.model}; results may be poor. '
                        f'Use --model to override.')


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format='%(message)s')
    for noisy in ('httpx', 'httpcore', 'openai', 'huggingface_hub'):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    if args.csv:
        logging.warning('Note: --csv is not needed: input is read as CSV by default (--csv only prevents reading '
                        'it as JSONL if its first line is a JSON object).')

    if args.check_server and not args.base_url:
        raise SystemExit('--check-server is for self-hosted servers (--base-url).')
    _resolve_model(args)

    n_done, previous_run = 0, None
    if args.resume:
        if not args.output:
            raise SystemExit('--resume needs --output.')
        previous_run = runinfo.read(args.output)
        seed = runinfo.check_resumable(previous_run, args)
        if hasattr(args, 'seed'):
            args.seed = seed
        n_done = results.count_rows(args.output)
        logging.warning(f'Resuming: {n_done} items already done.')

    rng = random.Random()
    if hasattr(args, 'seed'):   # (comparative: for sampling the comparisons and the order of the examples)
        if args.seed is None:
            args.seed = rng.randint(0, 99999)
        rng.seed(args.seed)
        logging.info(f'seed = {args.seed}')

    template = PromptTemplate.from_file(args.prompt, rng=rng)
    if getattr(args, 'categories_subset', None):
        if not hasattr(template, 'select'):   # (only if the kind of prompt file wasn't known when parsing args)
            raise SystemExit('--categories-subset needs a multi-label prompt set (mode: categorical, exclusive: false).')
        template = template.select([c.strip() for c in args.categories_subset.split(',')])
    if args.file is sys.stdin and sys.stdin.isatty():
        logging.warning('WARNING: No input file given, and nothing piped to stdin.')
        print('Type items, one per line; end with Ctrl+D (Ctrl+Z, Enter on Windows):', file=sys.stderr, flush=True)
    inputs, is_multicolumn = _read_inputs(args.file, args, template, special=SPECIAL_FIELDS + template.file_fields)

    _warn_about_mismatches(args, template)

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
        skip_oom=args.skip_oom and not args.check_server,
    )

    items = itertools.islice(_items_for(template, inputs, is_multicolumn, args, rng), n_done, None)
    logging.info(f'-------\n{template}\n-------')

    if args.check_server:
        from .servercheck import check_server
        queries = itertools.islice((query for item in items for query in template.queries(item)), args.check_server)
        raise SystemExit(0 if check_server(backend, list(queries)) else 1)

    info = runinfo.start(args, template, backend, previous_run)
    progress = Progress(total=_count_items(args, template, is_multicolumn), already_done=n_done)
    output = open(args.output, 'a' if args.resume else 'w', newline='') if args.output else sys.stdout
    header_written = args.resume and os.path.getsize(args.output) > 0
    writer = results.CsvWriter(output, write_header=not header_written)
    finished = False
    try:
        for item, probs_per_query in _score(items, template, backend):
            if any(probs is None for probs in probs_per_query):
                logging.warning(f'WARNING: Skipped item {n_done + 1} ({_describe(item)}): too large even on its own '
                                f'(out of memory, or longer than the server\'s context); its row has empty results.')
            writer.writerow(template.row(item, probs_per_query))
            output.flush()   # so that an interrupted run can be resumed from here
            n_done += 1
            progress.update()
        finished = True
    except ItemTooLarge as e:
        how = 'continue with --resume --skip-oom' if args.output else 'run again with --skip-oom'
        raise SystemExit(f'Stopped at item {n_done + 1}: {e}\nTo skip such items (with empty results), {how}.') from e
    finally:
        print(progress.summary(stopped=not finished), file=sys.stderr, flush=True)
        if args.output:
            output.close()
            runinfo.finish(args.output, info, n_done, progress.stats(), backend)


def _describe(item, max_chars=60) -> str:
    text = str(next((x for x in (item.target, item.choices, item.fields) if x is not None), ''))
    return repr(text if len(text) <= max_chars else text[:max_chars] + '...')


def _count_items(args, template, is_multicolumn):
    """The number of items to score, if the input is a regular file (for the progress line); else None."""
    name = getattr(args.file, 'name', None)
    if not name or not os.path.isfile(name):
        return None
    with open(name, newline='') as f:
        n = sum(1 for _ in _read_inputs(f, args, template)[0])
    if template.mode == 'comparative' and not is_multicolumn:
        n *= args.n_comparisons * (template.n_choices if args.all_positions else 1)
    return n


def _read_inputs(file, args, template, special=()):
    return read_inputs(file, args.input_lines, args.csv, template.input_fields, special,
                       n_choices=template.n_choices if template.mode == 'comparative' else None)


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
        compare_to = list(read_inputs(args.compare_to, args.input_lines, args.csv)[0])
    else:
        inputs = compare_to = list(inputs)

    return sampling.comparison_items(
        inputs, compare_to, template.n_choices, args.n_comparisons, args.all_positions, rng,
        seed_per_item=args.seed if args.compare_deterministic else None,
    )


def _warn_about_mismatches(args, template):
    if not args.openai and 'gpt' in args.model.lower():
        logging.warning('WARNING: If you meant a model on the OpenAI API, add --openai.')
    if 'instruct' in args.model.lower() and not template.is_chat:
        logging.warning('WARNING: With an "instruct" model you\'re advised to use a chat-style prompt.')


if __name__ == '__main__':
    main()
