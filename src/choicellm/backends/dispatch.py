"""Ordered, continuous dispatch of requests to a server, optionally spot-checking that concurrency doesn't change
results."""
import collections
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Iterator


class Dispatcher:
    """
    Maps `score` over inputs, yielding results in input order, with `concurrency` calls in flight: a new call starts
    as soon as one finishes, and results are yielded as soon as all earlier ones are in.

    With `check` (spot checks), some segments (SEGMENT_FACTOR x concurrency consecutive inputs: the 1st, 2nd, 4th,
    ... then every MAX_CHECK_INTERVAL-th) are held back until complete; then SPOT_CHECKS of their inputs are
    recomputed with nothing else in flight. If any differs by more than `tolerance`, we warn, redo the segment
    sequentially, and continue that way. This catches gross errors that affect many items (llama.cpp's ROCm build),
    early in a run; not rare ones, nor small shifts of many: see `--check-server`.
    """

    SEGMENT_FACTOR = 16
    SPOT_CHECKS = 2
    MAX_CHECK_INTERVAL = 64   # segments
    LOOKAHEAD = 4             # calls queued per concurrent call, so a slow one doesn't idle the others

    def __init__(self, score: Callable, concurrency: int = 1, check: bool = False, tolerance: float = 0.2):
        self.score, self.concurrency, self.check, self.tolerance = score, concurrency, check, tolerance
        self._rng = random.Random(0)
        self._n_checked_segments = 0
        self.n_spot_checks = 0
        self.n_fallbacks = 0

    def map(self, inputs: Iterable) -> Iterator:
        inputs = iter(inputs)
        if self.concurrency <= 1:
            yield from map(self.score, inputs)
            return
        segment = self.SEGMENT_FACTOR * self.concurrency
        checked_ends = self._checked_segment_ends(segment) if self.check else iter(())
        check_end = next(checked_ends, None)   # number of inputs after which the next check is due
        pending = collections.deque()          # (input, future), in input order
        held = []                              # (input, result) of the segment being checked
        n_submitted = n_done = 0
        pool = ThreadPoolExecutor(max_workers=self.concurrency)
        try:
            while True:
                # Keep the pool busy, but submit nothing past a check point until the check is done.
                while len(pending) < self.LOOKAHEAD * self.concurrency and n_submitted != check_end:
                    x = next(inputs, _END)
                    if x is _END:
                        break
                    pending.append((x, pool.submit(self.score, x)))
                    n_submitted += 1
                if not pending:   # inputs exhausted
                    if held:
                        yield from self._checked(held)
                    return
                x, future = pending.popleft()
                result = future.result()
                n_done += 1
                if check_end is not None and n_done > check_end - segment:
                    held.append((x, result))
                    if n_done == check_end:   # nothing in flight now
                        yield from self._checked(held)
                        held, check_end = [], next(checked_ends, None)
                        if self.concurrency <= 1:   # fell back
                            yield from map(self.score, inputs)
                            return
                else:
                    yield result
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _checked_segment_ends(self, segment: int) -> Iterator[int]:
        """Input counts at the ends of the segments to check: 1st, 2nd, 4th, ..., then every MAX_CHECK_INTERVAL-th."""
        k = 1
        while True:
            yield k * segment
            k = k * 2 if k < self.MAX_CHECK_INTERVAL else k + self.MAX_CHECK_INTERVAL

    def _checked(self, held: list) -> list:
        """The held segment's results, after a spot check; recomputed sequentially if the check fails."""
        inputs, results = [x for x, _ in held], [r for _, r in held]
        if self._spot_check(inputs, results):
            return results
        return [self.score(x) for x in inputs]

    def _spot_check(self, inputs: list, results: list) -> bool:
        differences = []
        for i in self._rng.sample(range(len(inputs)), min(self.SPOT_CHECKS, len(inputs))):
            differences.append(max_difference([self.score(inputs[i])], [results[i]]))
            self.n_spot_checks += 1
            if differences[-1] > self.tolerance:
                self._fall_back(differences[-1])
                return False
        if self._n_checked_segments == 0:
            logging.info(f'Spot checks: concurrent results match sequential ones (max difference '
                         f'{max(differences):.4f}); checking {self.SPOT_CHECKS} items in some segments of '
                         f'{len(inputs)}.')
        self._n_checked_segments += 1
        return True

    def _fall_back(self, difference):
        self.n_fallbacks += 1
        logging.warning(f'WARNING: The server gives different results for concurrent requests than for the same '
                        f'requests one at a time (label probabilities differ by up to {difference:.2f}). That is a '
                        f'server problem (e.g. llama.cpp with ROCm and several slots); continuing one request at a '
                        f'time. Try other server flags or another build (e.g. Vulkan instead of ROCm); check a setup with '
                        f'--check-server.')
        self.concurrency = 1


_END = object()


def max_difference(results_a, results_b) -> float:
    """Over results that are not None (skipped items)."""
    return max((abs(a - b) for xs, ys in zip(results_a, results_b) if xs is not None and ys is not None
                for a, b in zip(xs, ys)), default=0.0)
