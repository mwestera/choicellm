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
    broken[0] = True                            # then every concurrent call goes wrong
    assert first + list(results) == [correct(x) for x in range(40)]
    assert d.concurrency == 1


def test_no_check_keeps_concurrency_even_if_wrong():
    d = Dispatcher(server(misbehave=lambda: True), concurrency=4, check=False)
    list(d.map(range(20)))
    assert d.concurrency == 4
