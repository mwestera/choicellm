"""Run choicellm over a selection of small models x prompt modes, and summarize how well each separates
concrete from abstract words. Doubles as an end-to-end smoke test of the backends on real tokenizers.

Usage (from the repo root, in a venv with choicellm[local] installed):
    python tests/runs/run_models.py                       # all default local models (CPU-feasible, <=1B)
    python tests/runs/run_models.py --big                 # also a ~4B model
    python tests/runs/run_models.py --models Qwen/Qwen3-0.6B --prompts scalar_chat scalar10_chat
    # against an OpenAI-compatible server (llama.cpp / vLLM), e.g. llama-server -hf Qwen/Qwen3-4B-GGUF --port 8080:
    python tests/runs/run_models.py --base-url http://localhost:8080/v1 --models qwen3-4b --tokenizer Qwen/Qwen3-4B
    # just re-summarize existing outputs:
    python tests/runs/run_models.py --summary-only

Outputs go to tests/runs/out/<model>__<prompt>.csv (+ .log); tests/runs/out/summary.md summarizes all runs found there.
"""
import argparse
import csv
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / 'out'
ITEMS = HERE / 'items.txt'
N_CONCRETE = 8    # items.txt: the first 8 items are concrete, the last 8 abstract

BASE_PROMPTS = ['scalar', 'scalar10', 'categorical', 'categorical_names', 'comparative', 'comparative_options']
CHAT_PROMPTS = ['scalar_chat', 'scalar10_chat', 'categorical_chat', 'categorical_names_chat', 'comparative_chat',
                'comparative_options_chat']

# (model, is_chat). Ungated repos; a spread of tokenizer families (see probe_tokenizers.py).
MODELS = [
    ('Qwen/Qwen2.5-0.5B', False),
    ('Qwen/Qwen3-0.6B', True),
    ('unsloth/Llama-3.2-1B', False),
    ('unsloth/Llama-3.2-1B-Instruct', True),
    ('HuggingFaceTB/SmolLM2-360M', False),
    ('HuggingFaceTB/SmolLM2-360M-Instruct', True),
    ('unsloth/gemma-3-1b-pt', False),
    ('unsloth/gemma-3-1b-it', True),
]
BIG_MODELS = [
    ('Qwen/Qwen2.5-3B', False),
    ('microsoft/Phi-4-mini-instruct', True),
    ('Qwen/Qwen3-4B', True),
]


def slug(name):
    return name.replace('/', '_')


def run(model, prompt, args):
    out_csv = OUT / f'{slug(model)}__{prompt}.csv'
    log = out_csv.with_suffix('.log')
    cmd = [sys.executable, '-m', 'choicellm.cli', str(ITEMS), '--prompt', str(HERE / 'prompts' / f'{prompt}.yaml'),
           '--model', model, '-o', str(out_csv), '-v', '--seed', '1']
    if prompt.startswith('comparative'):
        cmd += ['--n-comparisons', str(args.n_comparisons)]
    if args.base_url:
        cmd += ['--base-url', args.base_url]
        if args.tokenizer:
            cmd += ['--tokenizer', args.tokenizer]
        if args.batch_size:
            cmd += ['--batch-size', str(args.batch_size)]
    elif args.dtype:
        cmd += ['--dtype', args.dtype]

    print(f'--- {model} / {prompt}', flush=True)
    start = time.time()
    with open(log, 'w') as f:
        result = subprocess.run(cmd, stderr=f, stdout=subprocess.DEVNULL)
    print(f'    {"ok" if result.returncode == 0 else f"FAILED (see {log})"} in {time.time() - start:.0f}s', flush=True)

    if result.returncode == 0 and prompt.startswith('comparative'):
        with open(out_csv) as f_in, open(out_csv.with_suffix('.agg.csv'), 'w') as f_out:
            subprocess.run([sys.executable, '-m', 'choicellm.aggregate'], stdin=f_in, stdout=f_out, check=True)


def score(path: Path, prompt: str):
    """(metric name, value): separation between concrete and abstract items; higher is better."""
    if prompt.startswith('comparative'):
        path = path.with_suffix('.agg.csv')
    if not path.exists() or path.stat().st_size == 0:
        return None
    with open(path) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r['target_id']))
    if prompt.startswith('categorical'):
        gold = ['concrete'] * N_CONCRETE + ['abstract'] * (len(rows) - N_CONCRETE)
        return 'accuracy', sum(r['pred'] == g for r, g in zip(rows, gold)) / len(rows)
    ratings = [float(r['rating']) for r in rows]
    scale_width = 9 if prompt.startswith('scalar10') else 4
    diff = statistics.mean(ratings[:N_CONCRETE]) - statistics.mean(ratings[N_CONCRETE:])
    return 'concrete−abstract (fraction of scale)', diff / scale_width


def warnings_in(path: Path):
    log = path.with_suffix('.log')
    if not log.exists():
        return ''
    text = log.read_text()
    flags = []
    if 'is a token-prefix of label' in text:
        flags.append('prefix-ambiguous labels')
    if 'cached prompt start is not an exact token-prefix' in text:
        flags.append('cache partially used')
    if 'None of the labels' in text:
        flags.append('labels missing from top logprobs')
    if 'Traceback' in text:
        flags.append('crashed: ' + text.strip().splitlines()[-1][:80])
    return '; '.join(flags)


def summarize():
    """One table over all runs found in tests/runs/out (local and API alike)."""
    lines = ['| model | prompt | metric | value | notes |', '|---|---|---|---|---|']
    for log in sorted(OUT.glob('*__*.log')):
        model, prompt = log.stem.split('__')
        path = log.with_suffix('.csv')
        s = score(path, prompt)
        metric, value = s if s else ('—', float('nan'))
        lines.append(f'| {model} | {prompt} | {metric} | {value:.2f} | {warnings_in(path)} |')
    table = '\n'.join(lines)
    (OUT / 'summary.md').write_text(table + '\n')
    print(table)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+', help='Model names (default: the built-in selection).')
    p.add_argument('--chat', action='store_true', help='Treat --models as chat models (default: inferred from name).')
    p.add_argument('--prompts', nargs='+', help='Prompt names from tests/runs/prompts (default: all matching).')
    p.add_argument('--big', action='store_true', help='Include bigger (~4B) models.')
    p.add_argument('--base-url', help='OpenAI-compatible server; runs both plain and chat prompts against it.')
    p.add_argument('--tokenizer', help='HF tokenizer for --base-url (enables logit_bias).')
    p.add_argument('--batch-size', type=int, help='Passed on to choicellm (e.g. 1 for one request at a time).')
    p.add_argument('--dtype', default='bfloat16', help='Torch dtype for local models (default bfloat16).')
    p.add_argument('--n-comparisons', type=int, default=5)   # x 3 others must fit in the 15 other items
    p.add_argument('--summary-only', action='store_true')
    args = p.parse_args()

    if args.models:
        models = [(m, args.chat or 'instruct' in m.lower() or '-it' in m.lower() or 'qwen3' in m.lower())
                  for m in args.models]
    else:
        models = MODELS + (BIG_MODELS if args.big else [])

    def prompts_for(is_chat):
        default = BASE_PROMPTS + CHAT_PROMPTS if args.base_url else CHAT_PROMPTS if is_chat else BASE_PROMPTS
        if args.prompts:   # those that suit this model (plain-text vs. chat); else all that were asked for
            return [p for p in args.prompts if p in default] or args.prompts
        return default

    OUT.mkdir(exist_ok=True)
    if not args.summary_only:
        for model, is_chat in models:
            for prompt in prompts_for(is_chat):
                run(model, prompt, args)
    summarize()


if __name__ == '__main__':
    main()
