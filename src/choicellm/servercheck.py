"""--check-server: do concurrent requests give the same label probabilities as one request at a time?

A server bug can shift many results slightly rather than a few by much (llama.cpp with --kv-unified and 16+ slots:
no request off by more than 0.18 in probability, but ~8% off by more than 0.03, vs ~0.3% on a correct setup). The
spot checks during a run can't see that; this compares every request of a sample instead. The reference is one
request at a time without prompt cache (like a 1-slot server), so a corrupted cache can't affect it.
"""
import sys
import time

from .backends.dispatch import max_difference

DIFFERENCE = 0.03     # a request 'differs' if a label probability differs by more than this
MAX_SHARE = 0.03      # suspicious if more requests differ (correct setups: <= 0.5%; llama.cpp --kv-unified bug: 7-10%)


def check_server(backend, queries: list, out=None) -> bool:
    """Score the queries concurrently (as in a run), then one at a time without prompt cache; report; True if OK."""
    out = out or sys.stderr
    dispatcher = backend.dispatcher
    concurrency, check, extra_body = dispatcher.concurrency, dispatcher.check, backend.extra_body
    n = len(queries)
    if not n:
        raise SystemExit('--check-server: no requests to check (empty input?).')
    if concurrency <= 1:
        raise SystemExit('--check-server: requests would go one at a time anyway (--batch-size 1, or a server whose '
                         'slots are unknown), so there is nothing to compare. Set --batch-size to the concurrency to test.')
    try:
        dispatcher.check = False
        print(f'Checking the server: {n} requests concurrently ({concurrency} at a time) ...', file=out, flush=True)
        start = time.monotonic()
        concurrent = list(backend.probs_iter(queries))
        print(f'  {time.monotonic() - start:.0f} s. Now one at a time, without prompt cache (slower) ...',
              file=out, flush=True)
        dispatcher.concurrency = 1
        backend.extra_body = dict(extra_body or {}, cache_prompt=False)
        start = time.monotonic()
        reference = list(backend.probs_iter(queries))
        print(f'  {time.monotonic() - start:.0f} s.', file=out, flush=True)
    finally:
        dispatcher.concurrency, dispatcher.check, backend.extra_body = concurrency, check, extra_body

    differences = [max_difference([a], [b]) for a, b in zip(concurrent, reference)]
    share = sum(d > DIFFERENCE for d in differences) / n
    flips = sum(_argmax(a) != _argmax(b) for a, b in zip(concurrent, reference))
    ok = share <= MAX_SHARE
    print(f'Label probabilities, concurrent vs one at a time: largest difference {max(differences):.3f}; '
          f'{share:.1%} of requests differ by more than {DIFFERENCE} (correct setups: ~0.5% or less); '
          f'most likely label changed in {flips} of {n}.', file=out)
    print('OK: concurrent results match.' if ok else
          f'SUSPICIOUS: more than {MAX_SHARE:.0%} of requests differ. The server seems to compute concurrent requests '
          f'differently (seen with llama.cpp --kv-unified and 16+ slots, and with its ROCm build). Try other server '
          f'flags (e.g. --no-kv-unified, fewer slots) or another build, or run with --batch-size 1.', file=out)
    return ok


def _argmax(probs):
    return max(range(len(probs)), key=probs.__getitem__)
