"""Throughput of an API server with never-seen items, as in real runs (server_consistency.py repeats the same
prompts, which the server's prompt cache makes misleadingly fast).

    python tests/runs/throughput.py --base-url http://172.18.0.1:8080/v1 --concurrency 1 8 16
"""
import argparse
import logging
import random
import time
from pathlib import Path

from choicellm.backends.openai import OpenAICompatibleBackend
from choicellm.templates import PromptTemplate

SYLLABLES = ['ba', 'ko', 'ri', 'men', 'tal', 'or', 'vex', 'ul', 'dra', 'sen', 'pho', 'ni', 'gar', 'lu', 'sto']


def fresh_items(n, rng):
    return [''.join(rng.choice(SYLLABLES) for _ in range(3)) + f'-{rng.randrange(10 ** 6)}' for _ in range(n)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base-url', required=True)
    p.add_argument('--prompt', default=str(Path(__file__).parent / 'prompts' / 'categorical.json'))
    p.add_argument('--concurrency', type=int, nargs='+', default=[1, 8, 16])
    p.add_argument('--items', type=int, default=128, help='Items per setting.')
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(message)s')

    template = PromptTemplate.from_json(open(args.prompt))
    rng = random.Random(0)
    for concurrency in args.concurrency:
        backend = OpenAICompatibleBackend('any', template.labels_for_logits, base_url=args.base_url,
                                          batch_size=concurrency)
        backend.dispatcher.check = False   # measure the server, not choicellm's checks
        list(backend.probs_iter((template.format(w), None) for w in fresh_items(concurrency, rng)))   # warm up
        prompts = [(template.format(w), None) for w in fresh_items(args.items, rng)]
        start = time.time()
        list(backend.probs_iter(prompts))
        per_item = (time.time() - start) / args.items
        print(f'concurrency {concurrency:>3}: {per_item * 1000:6.1f} ms/item -> 1M items in {per_item * 1e6 / 3600:5.1f} h')


if __name__ == '__main__':
    main()
