from choicellm.backends.base import probs_iter


def test_probs_iter_falls_back_to_probs_for_simple_backends():
    class OnlyProbs:
        def probs(self, prompt, labels=None):
            return [len(prompt)]

    assert list(probs_iter(OnlyProbs(), [("a", None), ("bb", None)])) == [[1], [2]]


# --- end to end, with a fake backend ------------------------------------------------------------------------------

import csv  # noqa: E402
import json  # noqa: E402
import zlib  # noqa: E402

import pytest  # noqa: E402

from choicellm import cli, templates  # noqa: E402


class FakeBackend:
    """Deterministic probabilities from the prompt text; optionally 'crashes' after `fail_after` items."""

    def __init__(self, labels, fail_after=None):
        self.labels, self.fail_after, self.n = labels, fail_after, 0

    def probs(self, prompt, labels=None):
        if self.fail_after is not None and self.n >= self.fail_after:
            raise KeyboardInterrupt('simulated crash')
        self.n += 1
        text = prompt if isinstance(prompt, str) else prompt[-1]['content']
        weights = [1 + zlib.crc32(f'{text}|{label}'.encode()) % 100 for label in (labels or self.labels)]
        return [w / sum(weights) for w in weights]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    def run(mode, *extra, fail_after=None, words=20):
        (tmp_path / 'items.txt').write_text('\n'.join(f'word{i}' for i in range(words)) + '\n')
        (tmp_path / 'prompt.json').write_text(json.dumps(getattr(templates, f'TEMPLATE_{mode.upper()}')))
        monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: FakeBackend(labels, fail_after))
        cli.main([str(tmp_path / 'items.txt'), '--prompt', str(tmp_path / 'prompt.json'),
                  '-o', str(tmp_path / 'out.csv'), '--seed', '1', *extra])
        with open(tmp_path / 'out.csv', newline='') as f:
            return list(csv.DictReader(f))
    run.path = tmp_path
    return run


@pytest.mark.parametrize('mode', ['scalar', 'categorical'])
def test_cli_writes_one_row_per_item(setup, mode):
    rows = setup(mode)
    assert [r['target'] for r in rows] == [f'word{i}' for i in range(20)]
    meta = json.loads((setup.path / 'out.csv.meta.json').read_text())
    assert meta['n_items_done'] == 20 and meta['settings']['seed'] == 1 and meta['mode'] == mode


def test_cli_comparative(setup):
    rows = setup('comparative', '--n-comparisons', '3')
    assert len(rows) == 20 * 3 and set(rows[0]) >= {'target_id', 'comparison_id', 'choices', 'prob'}


@pytest.mark.parametrize('mode,extra', [('scalar', []), ('comparative', ['--n-comparisons', '3'])])
def test_resume_gives_the_same_output_as_an_uninterrupted_run(setup, mode, extra):
    complete = setup(mode, *extra)
    with pytest.raises(KeyboardInterrupt):
        setup(mode, *extra, fail_after=7)
    with open(setup.path / 'out.csv', 'a') as f:
        f.write('8,word8,3,0.4')   # a half-written last line, as after a crash
    resumed = setup(mode, '--resume', *extra)
    assert resumed == complete
    meta = json.loads((setup.path / 'out.csv.meta.json').read_text())
    assert len(meta['resumed']) == 1 and meta['n_items_done'] == len(complete)


def test_resume_refuses_changed_settings(setup):
    setup('scalar')
    with pytest.raises(SystemExit, match='seed'):
        setup('scalar', '--resume', '--seed', '2')


def test_cli_comparative_with_options_as_labels(setup, monkeypatch):
    seen = []
    original = FakeBackend.probs

    def spy(self, prompt, labels=None):
        seen.append(labels)
        return original(self, prompt, labels)

    monkeypatch.setattr(FakeBackend, 'probs', spy)
    monkeypatch.setitem(templates.TEMPLATE_COMPARATIVE, 'labels', 'options')
    rows = setup('comparative', '--n-comparisons', '2')
    assert all(labels == row['choices'].split(';') for labels, row in zip(seen, rows))
