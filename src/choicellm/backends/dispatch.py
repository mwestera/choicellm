"""Ordered, continuous dispatch of requests to a server, optionally checking that concurrency doesn't change results."""
import itertools
import logging
import random
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Iterable, Iterator


class Dispatcher:
    """
    Maps `score` over inputs, yielding results in input order, with up to `concurrency` calls in flight (a new call
    starts as soon as one finishes). Inputs go in segments of SEGMENT_FACTOR x concurrency; a segment is only yielded
    once complete (and checked).

    With `check`, concurrent results are compared with sequential ones: the first `concurrency` inputs in full, then
    SPOT_CHECKS random inputs per segment, recomputed with nothing else in flight. If any differ by more than
    `tolerance`, we warn, redo the segment sequentially, and continue that way. (Spot checks catch errors that affect
    many items, as llama.cpp's did; not rare isolated ones.)
    """

    SEGMENT_FACTOR = 16
    SPOT_CHECKS = 2

    def __init__(self, score: Callable, concurrency: int = 1, check: bool = False, tolerance: float = 0.2):
        self.score, self.concurrency, self.check, self.tolerance = score, concurrency, check, tolerance
        self._first_checked = False
        self._rng = random.Random(0)

    def map(self, inputs: Iterable) -> Iterator:
        inputs = iter(inputs)
        if self.check and self.concurrency > 1 and not self._first_checked:
            self._first_checked = True
            yield from self._first_check(list(itertools.islice(inputs, self.concurrency)))
        while True:
            if self.concurrency <= 1:
                yield from map(self.score, inputs)
                return
            segment = list(itertools.islice(inputs, self.SEGMENT_FACTOR * self.concurrency))
            if not segment:
                return
            results = self._concurrent(segment)
            if self.check and not self._spot_check(segment, results):
                results = [self.score(x) for x in segment]
            yield from results

    def _concurrent(self, inputs: list) -> list:
        with ThreadPoolExecutor(max_workers=min(self.concurrency, len(inputs))) as pool:
            return list(pool.map(self.score, inputs))

    def _first_check(self, inputs: list) -> list:
        sequential = [self.score(x) for x in inputs]
        if len(inputs) > 1:
            difference = max_difference(sequential, self._concurrent(inputs))
            if difference > self.tolerance:
                self._fall_back(difference)
            else:
                logging.info(f'Concurrent requests give the same results as sequential ones (max difference '
                             f'{difference:.4f}); continuing with {self.concurrency} concurrent requests, spot-checked.')
        return sequential

    def _spot_check(self, inputs: list, results: list) -> bool:
        for i in self._rng.sample(range(len(inputs)), min(self.SPOT_CHECKS, len(inputs))):
            difference = max_difference([self.score(inputs[i])], [results[i]])
            if difference > self.tolerance:
                self._fall_back(difference)
                return False
        return True

    def _fall_back(self, difference):
        logging.warning(f'WARNING: The server gives different results for concurrent requests than for the same '
                        f'requests one at a time (label probabilities differ by up to {difference:.2f}). That is a '
                        f'server problem (e.g. llama.cpp with ROCm and several slots); continuing one request at a '
                        f'time. Try other server flags or another build (e.g. Vulkan instead of ROCm).')
        self.concurrency = 1


def max_difference(results_a, results_b) -> float:
    return max(abs(a - b) for xs, ys in zip(results_a, results_b) for a, b in zip(xs, ys))
