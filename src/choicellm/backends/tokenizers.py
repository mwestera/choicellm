"""Finding an API model's tokenizer: explicit (Huggingface), the server's own, tiktoken, or the model name."""
import functools
import json
import logging
import urllib.error
import urllib.request
from typing import Optional

from .base import with_retries


class Tokenizer:
    """Minimal common interface over Huggingface tokenizers, tiktoken encodings and server endpoints."""

    def __init__(self, encode, decode_one, decode=None):
        self.encode, self._decode_one = encode, decode_one
        self.decode = decode or (lambda ids: ''.join(decode_one(i) for i in ids))

    def decode_after(self, context: str, ids) -> str:
        """The text of `ids` when following `context` (decoded alone, sentencepiece's '▁' would lose its space)."""
        context_ids = self.encode(context)
        return self.decode(context_ids + list(ids))[len(self.decode(context_ids)):]

    def pieces(self, ids_or_list):
        if ids_or_list and isinstance(ids_or_list[0], list):
            return [self.pieces(ids) for ids in ids_or_list]
        return [self._decode_one(i) for i in ids_or_list]


def make_tokenizer(model_name, tokenizer_name=None, base_url=None, api_key=None) -> Optional[Tokenizer]:
    """In order of preference: explicit `tokenizer_name` (Huggingface); the server's own (llama.cpp, vLLM);
    tiktoken (genuine OpenAI models); `model_name` as a Huggingface repo id. None if none of these works."""
    if tokenizer_name:
        return _from_hf(tokenizer_name)
    if base_url and (server := _server_tokenizer(base_url, model_name, api_key)):
        return server
    import tiktoken
    try:
        enc = tiktoken.encoding_for_model(model_name)
        return Tokenizer(enc.encode, lambda i: enc.decode([i]))
    except KeyError:
        pass
    try:
        tokenizer = _from_hf(model_name)
        logging.info(f'Using the Huggingface tokenizer for {model_name!r}.')
        return tokenizer
    except Exception:   # not an HF id, offline, or transformers not installed
        return None


def _from_hf(name) -> Tokenizer:
    import transformers
    tok = transformers.AutoTokenizer.from_pretrained(name)
    return Tokenizer(lambda s: tok.encode(s, add_special_tokens=False), lambda i: tok.decode([i]), tok.decode)


# Request/response formats of /tokenize and /detokenize (at the server root, not under /v1).
_SERVER_FORMATS = {
    'llama.cpp': dict(
        tokenize=lambda text, model: {'content': text, 'add_special': False, 'parse_special': False},
        detokenize=lambda ids, model: {'tokens': ids},
        text_field='content',
    ),
    'vLLM': dict(
        tokenize=lambda text, model: {'model': model, 'prompt': text, 'add_special_tokens': False},
        detokenize=lambda ids, model: {'model': model, 'tokens': ids},
        text_field='prompt',
    ),
}


def _server_tokenizer(base_url, model_name, api_key=None) -> Optional[Tokenizer]:
    root = server_root(base_url)
    for server, fmt in _SERVER_FORMATS.items():
        try:
            tokens = post_json(f'{root}/tokenize', fmt['tokenize']('a 1', model_name), api_key, retry=False)['tokens']
        except Exception:   # endpoint missing, other format, server down, ...
            continue
        if not (tokens and all(isinstance(t, int) for t in tokens)):
            continue

        @functools.lru_cache(maxsize=4096)
        def encode(text, fmt=fmt):
            return tuple(post_json(f'{root}/tokenize', fmt['tokenize'](text, model_name), api_key)['tokens'])

        def decode(ids, fmt=fmt):
            return post_json(f'{root}/detokenize', fmt['detokenize'](list(ids), model_name), api_key)[fmt['text_field']]

        logging.info(f'Using the tokenizer of the {server} server at {root}.')
        return Tokenizer(lambda text: list(encode(text)), lambda i: decode([i]), decode)
    return None


def llamacpp_slots(base_url, api_key=None) -> int:
    """The number of parallel slots of a llama.cpp server (from /props), or 1 if unknown."""
    try:
        return max(int(get_json(f'{server_root(base_url)}/props', api_key).get('total_slots') or 1), 1)
    except Exception:
        return 1


def server_info(base_url, api_key=None) -> dict:
    """Build, slots and model of a llama.cpp server, for the run metadata; {} if unavailable."""
    try:
        props = get_json(f'{server_root(base_url)}/props', api_key)
    except Exception:
        return {}
    return {k: props.get(k) for k in ('build_info', 'total_slots', 'model_path') if props.get(k) is not None}


class _Loading(Exception):
    pass


def server_model(base_url, api_key=None, wait_seconds=120) -> str:
    """The model a self-hosted server serves (from /models), waiting while it loads (503). SystemExit if the server
    can't be reached, or serves several models."""
    def call():
        try:
            return get_json(f'{base_url.rstrip("/")}/models', api_key)
        except urllib.error.HTTPError as e:
            if e.code == 503:
                raise _Loading(e) from e
            raise

    try:
        data = with_retries(call, retriable=(_Loading,), what=f'The server at {base_url}', max_seconds=wait_seconds)
    except (OSError, ValueError, _Loading) as e:   # (urllib errors are OSErrors)
        raise SystemExit(f'Cannot get the model from the server at {base_url} ({e}). Is it running, and listening '
                         f'on that address?') from e
    ids = [m.get('id') for m in data.get('data') or [] if m.get('id')]
    if len(ids) != 1:
        raise SystemExit(f'The server at {base_url} serves {len(ids)} models{": " + ", ".join(ids) if ids else ""}; '
                         f'pick one with --model.')
    return ids[0]


def server_root(base_url) -> str:
    return base_url.rstrip('/').removesuffix('/v1')


def _headers(api_key):
    return {'Authorization': f'Bearer {api_key}'} if api_key and api_key != 'no-key-required' else {}


def get_json(url, api_key=None, timeout=10) -> dict:
    with urllib.request.urlopen(urllib.request.Request(url, headers=_headers(api_key)), timeout=timeout) as response:
        return json.loads(response.read())


def post_json(url, payload, api_key=None, timeout=60, retry=True) -> dict:
    headers = {'Content-Type': 'application/json', **_headers(api_key)}
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)

    def call():
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())

    if not retry:
        return call()
    return with_retries(call, retriable=(urllib.error.URLError, ConnectionError, TimeoutError), what=url)
