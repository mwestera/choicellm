"""Run info next to the output (<output>.meta.json): what produced the results, and what --resume needs."""
import datetime
import hashlib
import json
import logging
import os

from . import __version__

# Settings that must not change when resuming (they determine which items there are, and how they're scored).
RESUME_SETTINGS = ('model', 'prompt_sha256', 'categories_subset', 'input', 'input_bytes', 'input_lines', 'csv', 'compare_to',
                   'n_comparisons', 'all_positions', 'compare_deterministic')


def path_for(output: str) -> str:
    return output + '.meta.json'


def settings(args) -> dict:
    """The command-line settings that matter for the results."""
    input_name = getattr(args.file, 'name', '<stdin>')
    comparative = {   # (only for these kinds of prompt file, see cli.parse_args)
        'compare_to': getattr(args.compare_to, 'name', None),
        'n_comparisons': args.n_comparisons,
        'all_positions': args.all_positions,
        'compare_deterministic': args.compare_deterministic,
        'seed': args.seed,
    } if hasattr(args, 'n_comparisons') else {}
    multi_label = {'categories_subset': args.categories_subset} if hasattr(args, 'categories_subset') else {}
    return {
        'model': args.model,
        'base_url': args.base_url,
        'openai': args.openai,
        'tokenizer': args.tokenizer,
        'dtype': args.dtype,
        'batch_size': args.batch_size,
        'check': args.check,
        'skip_oom': args.skip_oom,
        'prompt': args.prompt.name,
        'prompt_sha256': _sha256(*_prompt_files(args.prompt.name)),
        'input': input_name,
        'input_bytes': os.path.getsize(input_name) if os.path.isfile(input_name) else None,
        'input_lines': args.input_lines,
        'csv': args.csv,
        **comparative,
        **multi_label,
    }


def read(output: str) -> dict:
    try:
        with open(path_for(output)) as f:
            return json.load(f)
    except FileNotFoundError:
        raise SystemExit(f'Cannot resume: {path_for(output)} not found (it records the settings and seed).')


def check_resumable(previous: dict, args) -> int:
    """The previous run's seed, after checking that the settings that matter haven't changed."""
    before, now = previous['settings'], settings(args)
    if 'input_lines' not in before:   # (choicellm <= 0.4.3: plain text unless --csv)
        before = {**before, 'input_lines': not before.get('csv')}
    unused = {k: v for k, v in before.items() if k not in now and v not in (None, False)}
    if unused:
        logging.warning('WARNING: Settings of the interrupted run that are not used (anymore), so ignored: '
                        + ', '.join(f'{k}={v!r}' for k, v in unused.items()))
    changed = [k for k in RESUME_SETTINGS if k in now and before.get(k) != now[k]]   # (k not in now: not this kind)
    if changed:
        raise SystemExit('Cannot resume: settings differ from the interrupted run: '
                         + ', '.join(f'{k} ({before.get(k)!r} -> {now.get(k)!r})' for k in changed))
    if getattr(args, 'seed', None) is not None and args.seed != before.get('seed'):
        raise SystemExit(f'Cannot resume with a different --seed (the interrupted run used {before.get("seed")}).')
    return before.get('seed')


def start(args, template, backend, previous=None) -> dict:
    """Write the run info (or, when resuming, add this session to it); returns it, for `finish`."""
    now = _now()
    if previous:
        info = previous
    else:
        info = {
            'choicellm_version': __version__,
            'started': now,
            'settings': settings(args),
            'mode': template.mode,
            'labels': 'options' if getattr(template, 'options_as_labels', False) else template.labels_for_logits,
            'backend': backend_info(backend),
        }
    if args.output:
        _write(args.output, info)
    return info


def finish(output: str, info: dict, n_items: int, session: dict, backend=None):
    """Record the total items done, and this session's timing (and the backend's counters)."""
    info['n_items_done'] = n_items
    if backend is not None and hasattr(backend, 'stats'):
        session = {**session, **backend.stats()}
    info.setdefault('sessions', []).append(session)
    _write(output, info)


def backend_info(backend) -> dict:
    info = {'class': type(backend).__name__, 'batch_size': getattr(backend, 'batch_size', None)}
    if getattr(backend, 'self_hosted', False):
        from .backends.tokenizers import server_info
        info['server'] = server_info(str(backend.client.base_url), backend.client.api_key)
    if hasattr(backend, 'model'):
        info['dtype'] = str(backend.model.dtype)
        info['device'] = str(backend.model.device)
    return info


def _write(output, info):
    tmp = path_for(output) + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(info, f, indent=2)
    os.replace(tmp, path_for(output))   # atomic, so an interruption can't leave a broken file


def _sha256(*paths) -> str:
    sha = hashlib.sha256()
    for path in paths:
        with open(path, 'rb') as f:
            sha.update(f.read())
    return sha.hexdigest()


def _prompt_files(path) -> list:
    """The prompt file, and the CSV file of examples it refers to, if any."""
    from .templates import parse
    with open(path) as f:
        examples = parse(f.read(), path).get('examples')
    return [path] + ([os.path.join(os.path.dirname(path), examples)] if isinstance(examples, str) else [])


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec='seconds')
