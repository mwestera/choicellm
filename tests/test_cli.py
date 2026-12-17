from choicellm.backends.base import probs_iter


def test_probs_iter_falls_back_to_probs_for_simple_backends():
    class OnlyProbs:
        def probs(self, prompt, labels=None):
            return [len(prompt)]

    assert list(probs_iter(OnlyProbs(), [("a", None), ("bb", None)])) == [[1], [2]]


# --- end to end, with a fake backend ------------------------------------------------------------------------------

import csv  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import zlib  # noqa: E402

import pytest  # noqa: E402

from choicellm import cli, compare, templates  # noqa: E402
from choicellm.backends import ItemTooLarge  # noqa: E402


class FakeBackend:
    """Deterministic probabilities from the prompt text; optionally 'crashes' after `fail_after` items. Prompts
    containing `too_large` run out of memory."""
    too_large = None

    def __init__(self, labels, fail_after=None, skip_oom=False):
        self.labels, self.fail_after, self.skip_oom, self.n = labels, fail_after, skip_oom, 0

    def probs(self, prompt, labels=None):
        if self.fail_after is not None and self.n >= self.fail_after:
            raise KeyboardInterrupt('simulated crash')
        self.n += 1
        text = prompt if isinstance(prompt, str) else prompt[-1]['content']
        if self.too_large and re.search(self.too_large, text):
            if self.skip_oom:
                return None
            raise ItemTooLarge('Out of memory (simulated).')
        weights = [1 + zlib.crc32(f'{text}|{label}'.encode()) % 100 for label in (labels or self.labels)]
        return [w / sum(weights) for w in weights]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    def run(mode, *extra, fail_after=None, words=20, prompt_format='yaml', items=None):
        if items is None:
            items = '\n'.join(f'word{i}' for i in range(words)) + '\n'
            if mode == 'multiple_choice':   # (3 comparisons per word)
                items = sample_comparisons(tmp_path, items, '--n-comparisons', '3')
        (tmp_path / 'items.txt').write_text(items)
        template = getattr(templates, f'TEMPLATE_{mode.upper()}')
        prompt_file = tmp_path / f'prompt.{prompt_format}'
        prompt_file.write_text(templates.template_yaml(template) if prompt_format == 'yaml' else json.dumps(template))
        monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: FakeBackend(labels, fail_after, kw['skip_oom']))
        cli.main([str(tmp_path / 'items.txt'), '--prompt', str(prompt_file),
                  '-o', str(tmp_path / 'out.csv'), *extra])
        with open(tmp_path / 'out.csv', newline='') as f:
            return list(csv.DictReader(f))
    run.path = tmp_path
    return run


def sample_comparisons(tmp_path, items, *options):
    import io
    (tmp_path / 'words.txt').write_text(items)
    out = io.StringIO()
    compare.sample(compare.build_parser().parse_args(
        ['sample', str(tmp_path / 'words.txt'), '--n-choices', '4', '--seed', '1', *options]), out)
    return out.getvalue()


@pytest.mark.parametrize('mode', ['scalar', 'categorical'])
def test_cli_writes_one_row_per_item(setup, mode):
    rows = setup(mode)
    assert [r['target'] for r in rows] == [f'word{i}' for i in range(20)]
    meta = json.loads((setup.path / 'out.csv.meta.json').read_text())
    assert meta['n_items_done'] == 20 and meta['mode'] == mode
    assert not {'n_comparisons', 'seed', 'categories_subset'} & set(meta['settings'])   # not for this kind
    session = meta['sessions'][0]
    assert session['items'] == 20 and session['seconds'] >= 0 and 'items_per_second' in session


def test_cli_multiple_choice(setup):
    rows = setup('multiple_choice')
    assert len(rows) == 20 * 3
    assert list(rows[0]) == ['target_id', 'comparison_id', 'position', 'target', 'option1', 'option2', 'option3',
                             'option4', 'pred', 'probs']
    assert all(r['pred'] in [r[f'option{i}'] for i in range(1, 5)] for r in rows)


def test_compare_sample_then_choicellm_then_aggregate(setup, capsys):
    setup('multiple_choice')
    compare.main(['aggregate', str(setup.path / 'out.csv'), '--scale', '1,5'])
    scores = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert [r['target'] for r in scores] == [f'word{i}' for i in range(20)]
    assert all(1 <= float(r['rating']) <= 5 for r in scores)


def test_cli_multiple_choice_headerless_and_with_a_question_column(setup, monkeypatch):
    rows = setup('multiple_choice', items='a,b,c,d\ne,"f, g",h,i\n')
    assert [list(r.values())[:4] for r in rows] == [['a', 'b', 'c', 'd'], ['e', 'f, g', 'h', 'i']]
    assert list(rows[0])[4:] == ['pred', 'probs']
    seen = []
    original = FakeBackend.probs
    monkeypatch.setattr(FakeBackend, 'probs', lambda self, prompt, labels=None: seen.append(prompt) or
                        original(self, prompt, labels))
    examples = [dict(e, question='Most concrete?') for e in templates.TEMPLATE_MULTIPLE_CHOICE['examples']]
    monkeypatch.setitem(templates.TEMPLATE_MULTIPLE_CHOICE, 'examples', examples)
    monkeypatch.setitem(templates.TEMPLATE_MULTIPLE_CHOICE, 'prompt_format', '{question}\n{choices}\nAnswer:')
    rows = setup('multiple_choice', items='id,question,option1,option2,option3,option4\n7,Q?,a,b,c,d\n')
    assert list(rows[0]) == ['id', 'question', 'option1', 'option2', 'option3', 'option4', 'pred', 'probs']
    assert seen[-1].endswith('Most concrete?\nA. signature\nB. frangipane\nC. hope\nD. simulation\nAnswer: B\n\n'
                             'Q?\nA. a\nB. b\nC. c\nD. d\nAnswer:')


@pytest.mark.parametrize('mode,extra', [('scalar', []), ('multiple_choice', [])])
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
    with pytest.raises(SystemExit, match='model'):
        setup('scalar', '--resume', '--model', 'other')


def test_resume_of_a_run_whose_meta_has_comparative_settings_in_another_mode(setup, caplog):
    setup('scalar', fail_after=None)
    meta_path = setup.path / 'out.csv.meta.json'
    meta = json.loads(meta_path.read_text())
    meta['settings'].update(n_comparisons=100, all_positions=False, seed=123, categories=None)   # as in 0.4.0
    meta_path.write_text(json.dumps(meta))
    setup('scalar', '--resume')
    assert 'not used (anymore), so ignored: n_comparisons=100, seed=123' in caplog.text


def test_multi_label_options_are_hidden_for_other_modes(setup, capsys):
    setup('scalar')   # writes the files
    with pytest.raises(SystemExit):
        cli.parse_args(['--prompt', str(setup.path / 'prompt.yaml'), '--help'])
    assert '--categories-subset' not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli.parse_args(['--help'])
    assert 'multi-label prompts only' in capsys.readouterr().out


def test_categories_subset_only_for_multi_label_prompt_sets(setup, capsys):
    setup('categorical')   # writes the files
    with pytest.raises(SystemExit):
        cli.parse_args(['--prompt', str(setup.path / 'prompt.yaml'), '--categories-subset', 'animal'])
    assert '--categories-subset: only for multi-label prompts' in capsys.readouterr().err
    setup('categorical_multi', '--categories-subset', 'animal')
    meta = json.loads((setup.path / 'out.csv.meta.json').read_text())
    assert meta['settings']['categories_subset'] == 'animal' and 'n_comparisons' not in meta['settings']



def test_cli_multiple_choice_with_options_as_labels(setup, monkeypatch):
    seen = []
    original = FakeBackend.probs

    def spy(self, prompt, labels=None):
        seen.append(labels)
        return original(self, prompt, labels)

    monkeypatch.setattr(FakeBackend, 'probs', spy)
    monkeypatch.setitem(templates.TEMPLATE_MULTIPLE_CHOICE, 'labels', 'options')
    rows = setup('multiple_choice')
    assert all(labels == [row[f'option{i}'] for i in range(1, 5)] for labels, row in zip(seen, rows))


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


def test_count_items_for_multiple_choice(setup):
    setup('multiple_choice')   # writes the input and prompt files
    args = cli.build_parser().parse_args([str(setup.path / 'items.txt'), '--prompt', str(setup.path / 'prompt.yaml')])
    template = templates.PromptTemplate.from_dict(templates.TEMPLATE_MULTIPLE_CHOICE)
    assert cli._count_items(args, template) == 20 * 3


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
    rows = setup('categorical_multi', '--categories-subset', 'emotion, animal')
    assert list(rows[0]) == ['target_id', 'target', 'emotion', 'animal', 'emotion_probs', 'animal_probs']
    with pytest.raises(ValueError, match='Unknown categories'):
        setup('categorical_multi', '--categories-subset', 'plant')
    with pytest.raises(SystemExit):
        setup('scalar', '--categories-subset', 'animal')


@pytest.mark.parametrize('mode', ['scalar', 'categorical', 'multiple_choice', 'categorical_multi'])
def test_cli_json_and_yaml_prompt_files_give_the_same_output(setup, mode):
    assert setup(mode, prompt_format='json') == setup(mode, prompt_format='yaml')

@pytest.mark.parametrize('url', ['http://localhost:8080', 'http://localhost:8080/', 'localhost:8080/v1'])
def test_base_url_without_path_or_scheme_is_refused(url, capsys):
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(['--prompt', __file__, '--base-url', url])
    assert '--base-url' in capsys.readouterr().err


def test_model_defaults_to_the_servers_with_base_url(setup, monkeypatch):
    import choicellm.backends.tokenizers as tk
    monkeypatch.setattr(tk, 'get_json', lambda url, *a, **k: {'data': [{'id': 'my-alias'}]})
    setup('scalar', '--base-url', 'http://localhost:1/v1')
    assert json.loads((setup.path / 'out.csv.meta.json').read_text())['settings']['model'] == 'my-alias'


def test_unreachable_server_fails_at_once_without_default_model_warning(setup, caplog):
    with pytest.raises(SystemExit, match='Cannot get the model'):
        setup('scalar', '--base-url', 'http://localhost:1/v1')
    assert 'default model' not in caplog.text


def test_spot_checks_off_by_default(tmp_path):
    (tmp_path / 'p.yaml').write_text(templates.template_yaml(templates.TEMPLATE_SCALAR))
    assert not cli.parse_args(['--prompt', str(tmp_path / 'p.yaml')]).check
    assert cli.parse_args(['--prompt', str(tmp_path / 'p.yaml'), '--do-spot-checks']).check


def test_cli_input_with_columns_and_resume(setup, monkeypatch):
    path = setup.path
    prompt = dict(templates.TEMPLATE_SCALAR, prompt_format='{title}: {item}{label_hint}:',
                  examples=[{'item': 'bat', 'title': 'Zoo', 'target_value': 1.0}])
    (path / 'prompt.yaml').write_text(templates.template_yaml(prompt))
    (path / 'items.csv').write_text('id,item,title,n\n' + ''.join(f'{i},word{i},T{i},u\n' for i in range(10)))
    seen = []

    def run(*extra, fail_after=None):
        backend = FakeBackend(['1', '2', '3', '4', '5'], fail_after)
        original = backend.probs
        backend.probs = lambda prompt, labels=None: seen.append(prompt) or original(prompt, labels)
        monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: backend)
        cli.main([str(path / 'items.csv'), '--prompt', str(path / 'prompt.yaml'), '-o', str(path / 'out.csv'), *extra])
        with open(path / 'out.csv', newline='') as f:
            return list(csv.DictReader(f))

    rows = run()
    assert list(rows[0])[:5] == ['target_id', 'id', 'item', 'title', 'n'] and 'target' not in rows[0]
    assert [r['item'] for r in rows] == [f'word{i}' for i in range(10)]
    assert seen[3].endswith('Zoo: bat (on scale 1-5): 5\n\nT3: word3 (on scale 1-5):')
    with pytest.raises(KeyboardInterrupt):
        run(fail_after=4)
    assert run('--resume') == rows


def test_cli_with_examples_csv_and_resume_after_changing_it(setup, monkeypatch):
    seen = []
    backend = FakeBackend(['1', '2', '3', '4', '5'], None)
    original = backend.probs
    backend.probs = lambda prompt, labels=None: seen.append(prompt) or original(prompt, labels)
    monkeypatch.setattr(cli, 'make_backend', lambda model, labels, **kw: backend)
    (setup.path / 'fewshot.csv').write_text('item,animal,tool,emotion,include-in\nblackbird,1,,,\nhammer,,1,,tool\n')
    prompt = dict(templates.TEMPLATE_CATEGORICAL_MULTI, examples='fewshot.csv')
    (setup.path / 'prompt.yaml').write_text(templates.template_yaml(prompt))
    run = lambda *extra: cli.main([str(setup.path / 'items.txt'), '--prompt', str(setup.path / 'prompt.yaml'),
                                   '-o', str(setup.path / 'out.csv'), *extra])
    (setup.path / 'items.txt').write_text('word1\nword2\n')
    run()
    assert len(seen) == 2 * 3 and seen[0].endswith('Word/phrase: blackbird\n\nRating (on scale 1-5): 5\n\n'
                                                   '## Example 2.\n\nWord/phrase: word1\n\nRating (on scale 1-5):')
    assert 'hammer' in seen[1] and 'hammer' not in seen[0]
    with open(setup.path / 'fewshot.csv', 'a') as f:
        f.write('joy,,,1,\n')
    with pytest.raises(SystemExit, match='prompt_sha256'):
        run('--resume')


@pytest.mark.parametrize('mode', ['scalar', 'categorical', 'multiple_choice', 'categorical_multi'])
def test_item_too_large_stops_the_run_and_resume_with_skip_oom_leaves_its_row_empty(setup, mode, monkeypatch, caplog):
    monkeypatch.setattr(FakeBackend, 'too_large', r'\bword3\b')
    with pytest.raises(SystemExit, match='--resume --skip-oom'):
        setup(mode)
    rows = setup(mode, '--resume', '--skip-oom')
    assert rows == setup(mode, '--skip-oom')
    empty = [r for r in rows if 'word3' in [v for k, v in r.items() if k == 'target' or k.startswith('option')]]
    assert empty and 'Skipped item' in caplog.text
    result_columns = [c for c in rows[0] if c not in ('target_id', 'comparison_id', 'position', 'target')
                      and not c.startswith('option')]
    assert all(r[c] == '' for r in empty for c in result_columns)
    assert all(r[c] != '' for r in rows if r not in empty for c in result_columns)


def test_input_formats(setup, caplog):
    assert len(setup('scalar', '--csv')) == 20
    assert '--csv is not needed' in caplog.text
    plain = 'a, b\n"c"d\n'
    with pytest.raises(ValueError, match='--input-lines'):
        setup('scalar', items=plain)
    assert [row['target'] for row in setup('scalar', '--input-lines', items=plain)] == ['a, b', '"c"d']
    rows = setup('scalar', items='{"item": "a, b", "id": 7}\n{"item": "c", "id": 8}\n')
    assert [(row['id'], row['item']) for row in rows] == [('7', 'a, b'), ('8', 'c')]


def test_resuming_a_run_from_before_input_lines(setup):
    setup('scalar')
    meta_path = setup.path / 'out.csv.meta.json'
    meta = json.loads(meta_path.read_text())
    del meta['settings']['input_lines']   # (as written by choicellm <= 0.4.3, without --csv: plain text)
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(SystemExit, match='input_lines'):
        setup('scalar', '--resume')
    setup('scalar', '--resume', '--input-lines')
