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
    def run(mode, *extra, fail_after=None, words=20, prompt_format='yaml'):
        (tmp_path / 'items.txt').write_text('\n'.join(f'word{i}' for i in range(words)) + '\n')
        template = getattr(templates, f'TEMPLATE_{mode.upper()}')
        prompt_file = tmp_path / f'prompt.{prompt_format}'
        prompt_file.write_text(templates.template_yaml(template) if prompt_format == 'yaml' else json.dumps(template))
        monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: FakeBackend(labels, fail_after))
        cli.main([str(tmp_path / 'items.txt'), '--prompt', str(prompt_file),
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
    session = meta['sessions'][0]
    assert session['items'] == 20 and session['seconds'] >= 0 and 'items_per_second' in session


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
    assert [session['items'] for session in meta['sessions']] == [7, len(complete) - 7]
    assert meta['n_items_done'] == len(complete)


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


def test_progress_line_and_summary(monkeypatch):
    import io
    from choicellm import progress as progress_module
    clock = [0.0]
    monkeypatch.setattr(progress_module.time, 'monotonic', lambda: clock[0])
    out = io.StringIO()
    p = progress_module.Progress(total=1000, already_done=100, stream=out)
    for _ in range(200):
        clock[0] += 2.0   # 0.5 items/s
        p.update()
    assert out.getvalue().splitlines()[0] == '250/1000 items, 0.50 items/s, ~25m00s to go'
    assert p.summary() == 'Done: 200 items in 6m40s (0.50 items/s); 300 in total'
    assert p.stats()['items'] == 200 and p.stats()['items_per_second'] == 0.5


def test_count_items_for_comparative(setup):
    setup('comparative', '--n-comparisons', '3')   # writes the input and prompt files
    args = cli.build_parser().parse_args([str(setup.path / 'items.txt'), '--prompt', str(setup.path / 'prompt.yaml'),
                                          '--n-comparisons', '3', '--all-positions'])
    template = templates.PromptTemplate.from_dict(templates.TEMPLATE_COMPARATIVE)
    assert cli._count_items(args, template, False) == 20 * 3 * 4


def test_cli_multilabel_writes_one_row_per_item_with_all_categories(setup):
    rows = setup('categorical_multi')
    assert len(rows) == 20
    assert list(rows[0]) == ['target_id', 'target', 'animal', 'tool', 'emotion',
                             'animal_probs', 'tool_probs', 'emotion_probs']
    assert all(1 <= float(r['animal']) <= 5 for r in rows)


def test_cli_multilabel_resume(setup):
    complete = setup('categorical_multi')
    with pytest.raises(KeyboardInterrupt):
        setup('categorical_multi', fail_after=10)   # crashes partway through an item's categories
    assert setup('categorical_multi', '--resume') == complete


def test_cli_multilabel_selected_categories(setup):
    rows = setup('categorical_multi', '--categories', 'emotion, animal')
    assert list(rows[0]) == ['target_id', 'target', 'emotion', 'animal', 'emotion_probs', 'animal_probs']
    with pytest.raises(ValueError, match='Unknown categories'):
        setup('categorical_multi', '--categories', 'plant')
    with pytest.raises(SystemExit, match='multi-label'):
        setup('scalar', '--categories', 'animal')


@pytest.mark.parametrize('mode', ['scalar', 'categorical', 'comparative', 'categorical_multi'])
def test_cli_json_and_yaml_prompt_files_give_the_same_output(setup, mode):
    extra = ['--n-comparisons', '3'] if mode == 'comparative' else []
    assert setup(mode, *extra, prompt_format='json') == setup(mode, *extra, prompt_format='yaml')
