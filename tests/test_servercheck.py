import json
import types

import pytest

from choicellm import cli, templates
from choicellm.servercheck import check_server


class FakeServerBackend:
    """Concurrent requests get probabilities shifted by `shift` for every `every`-th query; records request settings."""

    def __init__(self, labels=('1', '2'), shift=0.0, every=1, concurrency=10):
        self.labels, self.shift, self.every = labels, shift, every
        self.dispatcher = types.SimpleNamespace(concurrency=concurrency, check=True)
        self.extra_body = {'chat_template_kwargs': {}}
        self.seen = []   # (concurrency, extra_body) per query

    def probs_iter(self, queries):
        for i, _ in enumerate(queries):
            self.seen.append((self.dispatcher.concurrency, self.extra_body))
            off = self.shift if self.dispatcher.concurrency > 1 and i % self.every == 0 else 0.0
            yield [0.6 + off, 0.4 - off]


def test_matching_results_are_ok(capsys):
    b = FakeServerBackend(shift=0.01)
    assert check_server(b, [('p', None)] * 100)
    assert 'OK' in capsys.readouterr().err


def test_many_slightly_shifted_results_are_suspicious(capsys):
    # like llama.cpp --kv-unified: no large differences, but ~10% of requests off by more than 0.03
    b = FakeServerBackend(shift=0.06, every=10)
    assert not check_server(b, [('p', None)] * 100)
    assert 'SUSPICIOUS' in capsys.readouterr().err


def test_reference_is_one_at_a_time_without_cache_and_settings_are_restored():
    b = FakeServerBackend()
    check_server(b, [('p', None)] * 3)
    assert [c for c, _ in b.seen] == [10, 10, 10, 1, 1, 1]
    assert [body.get('cache_prompt') for _, body in b.seen] == [None, None, None, False, False, False]
    assert (b.dispatcher.concurrency, b.dispatcher.check, b.extra_body) == (10, True, {'chat_template_kwargs': {}})


@pytest.fixture
def run_cli(tmp_path, monkeypatch):
    import choicellm.backends.tokenizers as tk
    monkeypatch.setattr(tk, 'get_json', lambda url, *a, **k: {'data': [{'id': 'my-alias'}]})

    def run(*extra, mode='scalar', backend=None):
        (tmp_path / 'items.txt').write_text('\n'.join(f'word{i}' for i in range(20)) + '\n')
        template = getattr(templates, f'TEMPLATE_{mode.upper()}')
        (tmp_path / 'prompt.yaml').write_text(templates.template_yaml(template))
        backend = backend or FakeServerBackend()
        monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: backend)
        with pytest.raises(SystemExit) as exit_info:
            cli.main([str(tmp_path / 'items.txt'), '--prompt', str(tmp_path / 'prompt.yaml'),
                      '-o', str(tmp_path / 'out.csv'), *extra])
        return exit_info.value.code, backend
    run.path = tmp_path
    return run


def test_cli_check_server_scores_n_requests_and_writes_nothing(run_cli):
    code, backend = run_cli('--base-url', 'http://localhost:1/v1', '--check-server', '7')
    assert code == 0 and len(backend.seen) == 2 * 7
    assert not (run_cli.path / 'out.csv').exists() and not (run_cli.path / 'out.csv.meta.json').exists()


def test_cli_check_server_exit_status_1_if_suspicious(run_cli):
    code, _ = run_cli('--base-url', 'http://localhost:1/v1', '--check-server',
                      backend=FakeServerBackend(shift=0.06, every=10))
    assert code == 1


def test_cli_check_server_counts_requests_across_categories(run_cli):
    # multi-label prompt set: one request per category per item; N counts requests, not items
    code, backend = run_cli('--base-url', 'http://localhost:1/v1', '--check-server', '5', mode='categorical_multi')
    assert code == 0 and len(backend.seen) == 2 * 5


def test_cli_check_server_needs_a_server(run_cli):
    code, _ = run_cli('--check-server')
    assert 'self-hosted servers' in str(code)


def test_nothing_to_compare_at_concurrency_1():
    with pytest.raises(SystemExit, match='nothing to compare'):
        check_server(FakeServerBackend(concurrency=1), [('p', None)])
