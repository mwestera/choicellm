"""Check whether an OpenAI-compatible server (llama.cpp, vLLM, ...) gives the same answers regardless of how
requests are scheduled: one at a time vs. concurrently, with vs. without its prompt cache.

At temperature 0, the label probabilities for a prompt should not depend on other traffic. On one llama.cpp setup
(ROCm, Radeon 890M iGPU, Qwen3-30B-A3B, several slots) they did -- see todo.md. Run this after each server restart
with different flags, to find a configuration that is both correct and parallel.

Usage (from the repo root):
    python tests/runs/server_consistency.py --base-url http://172.18.0.1:8080/v1
    python tests/runs/server_consistency.py --base-url ... --concurrency 4 8 16 --repeats 3
"""
import argparse
import json
import logging
import time
import urllib.request
from pathlib import Path

from choicellm.backends.openai import OpenAICompatibleBackend
from choicellm.templates import PromptTemplate

HERE = Path(__file__).parent
GOLD = 'c' * 8 + 'a' * 8   # items.txt: 8 concrete, then 8 abstract
CATEGORY_LETTERS = 'cna'   # concrete, neutral, abstract


def run(backend, prompts, concurrency, cache):
    backend.dispatcher.concurrency = concurrency
    backend.dispatcher.check = False   # we're testing exactly that, so no automatic check/fallback
    backend.extra_body = dict(backend.extra_body or {}, cache_prompt=cache)
    start = time.time()
    probs = backend.probs_batch(prompts)
    return probs, time.time() - start


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-url', required=True)
    p.add_argument('--model', default='any', help='Model name to send (llama.cpp ignores it).')
    p.add_argument('--prompt', default=str(HERE / 'prompts' / 'categorical.json'))
    p.add_argument('--concurrency', type=int, nargs='+', default=[8])
    p.add_argument('--repeats', type=int, default=2)
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(message)s')

    root = args.base_url.rstrip('/').removesuffix('/v1')
    try:
        props = json.load(urllib.request.urlopen(f'{root}/props', timeout=10))
        print(f"server: build {props.get('build_info')}, {props.get('total_slots')} slot(s), "
              f"model {Path(props.get('model_path', '?')).name}")
    except Exception:
        print('server: (no /props endpoint)')

    template = PromptTemplate.from_json(open(args.prompt))
    words = [w.strip() for w in open(HERE / 'items.txt') if w.strip()]
    prompts = [template.format(w) for w in words]
    backend = OpenAICompatibleBackend(args.model, template.labels_for_logits, base_url=args.base_url)

    reference, _ = run(backend, prompts, concurrency=1, cache=False)
    modes = [(1, False), (1, True)] + [(c, cache) for c in args.concurrency for cache in (True, False)]
    print(f'reference = one at a time, no prompt cache; gold = {GOLD}\n')
    print(f'{"concurrency":>11} {"cache":>5} {"run":>3} {"time":>6}  {"predictions":16} {"acc":>4} {"max diff vs ref":>15}')
    for concurrency, cache in modes:
        for repeat in range(args.repeats):
            probs, seconds = run(backend, prompts, concurrency, cache)
            preds = ''.join(CATEGORY_LETTERS[max(range(len(p)), key=p.__getitem__)] for p in probs)
            accuracy = sum(a == b for a, b in zip(preds, GOLD)) / len(GOLD)
            diff = max(abs(a - b) for ps, rs in zip(probs, reference) for a, b in zip(ps, rs))
            flag = '' if diff < backend.CONCURRENCY_TOLERANCE else '  <-- differs'
            print(f'{concurrency:>11} {cache!s:>5} {repeat + 1:>3} {seconds:5.1f}s  {preds:16} {accuracy:4.2f} {diff:15.4f}{flag}')


if __name__ == '__main__':
    main()
