"""The dispatcher, with plain functions standing in for a server (no backend needed)."""
import threading

from choicellm.backends.dispatch import Dispatcher


def correct(x):
    return [1.0, 0.0] if x % 2 else [0.0, 1.0]


def server(misbehave=lambda: False):
    """Correct when called from the main thread (one at a time); concurrent calls (from worker threads) get a wrong
    answer whenever misbehave() says so."""
    def score(x):
        concurrent = threading.current_thread() is not threading.main_thread()
        return [1.0, 0.0] if concurrent and misbehave() else correct(x)
    return score


def test_results_in_order_and_concurrent():
    threads = set()

    def score(x):
        threads.add(threading.current_thread())
        return correct(x)

    d = Dispatcher(score, concurrency=4)
    assert list(d.map(range(100))) == [correct(x) for x in range(100)]
    assert threading.main_thread() not in threads


def test_sequential_when_concurrency_1():
    calls = []
    d = Dispatcher(lambda x: calls.append(threading.current_thread()) or correct(x), concurrency=1, check=True)
    list(d.map(range(5)))
    assert all(t is threading.main_thread() for t in calls)


def test_starts_concurrently_without_a_full_sequential_pass():
    calls = []
    d = Dispatcher(lambda x: calls.append(threading.current_thread() is threading.main_thread()) or correct(x),
                   concurrency=4, check=True)
    list(d.map(range(64)))
    assert sum(calls) == d.SPOT_CHECKS   # only the spot checks run sequentially


def test_spot_check_catches_a_broken_server_from_the_start(caplog):
    d = Dispatcher(server(misbehave=lambda: True), concurrency=4, check=True)
    assert list(d.map(range(50))) == [correct(x) for x in range(50)]
    assert d.concurrency == 1 and "different results" in caplog.text


def test_spot_check_catches_later_trouble_and_redoes_the_segment():
    broken = [False]
    d = Dispatcher(server(misbehave=lambda: broken[0]), concurrency=2, check=True)
    d.SEGMENT_FACTOR = 4   # segments of 8
    results = d.map(range(40))
    first = [next(results) for _ in range(8)]   # first segment passes
    broken[0] = True                            # then every concurrent call goes wrong (the 2nd segment is checked)
    assert first + list(results) == [correct(x) for x in range(40)]
    assert d.concurrency == 1


def test_checked_segments_first_doubling_then_at_regular_intervals():
    d = Dispatcher(correct, concurrency=2, check=True)
    d.MAX_CHECK_INTERVAL = 4
    ends = d._checked_segment_ends(10)
    assert [next(ends) for _ in range(6)] == [10, 20, 40, 80, 120, 160]


def test_spot_checks_only_in_checked_segments():
    sequential = []
    d = Dispatcher(lambda x: sequential.append(threading.current_thread() is threading.main_thread()) or correct(x),
                   concurrency=2, check=True)
    d.SEGMENT_FACTOR = 4   # segments of 8: checked are the 1st, 2nd, 4th (ending at 8, 16, 32), not the 3rd
    assert list(d.map(range(32))) == [correct(x) for x in range(32)]
    assert d.n_spot_checks == 3 * d.SPOT_CHECKS == sum(sequential)


def test_no_pause_between_segments_without_checks():
    import time
    started, finished = {}, {}

    def score(x):
        started[x] = time.monotonic()
        time.sleep(0.2 if x == 7 else 0.001)   # the last of the first segment is slow
        finished[x] = time.monotonic()
        return correct(x)

    d = Dispatcher(score, concurrency=2)
    d.SEGMENT_FACTOR = 4   # segments of 8
    assert list(d.map(range(20))) == [correct(x) for x in range(20)]
    assert min(started[x] for x in range(8, 20)) < finished[7]   # the next segment didn't wait for it


def test_exception_in_a_call_propagates():
    import pytest

    def score(x):
        if x == 5:
            raise RuntimeError('boom')
        return correct(x)

    with pytest.raises(RuntimeError, match='boom'):
        list(Dispatcher(score, concurrency=3).map(range(50)))


def test_no_check_keeps_concurrency_even_if_wrong():
    d = Dispatcher(server(misbehave=lambda: True), concurrency=4, check=False)
    list(d.map(range(20)))
    assert d.concurrency == 4
