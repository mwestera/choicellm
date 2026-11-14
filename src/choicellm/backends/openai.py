"""OpenAI-compatible chat API backend (requires the 'openai' extra: openai + tiktoken).

Works against the OpenAI API itself or any OpenAI-compatible server (llama.cpp, vLLM, Ollama, ...)
by pointing `base_url` at it. Torch-free: probabilities come from the API's top_logprobs, softmaxed
with the stdlib softmax in base.py.
"""
import functools
import json
import logging
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import os
from typing import Optional

from openai import BadRequestError, OpenAI

from .base import describe_step, log_item, logsumexp, needs_space, plan_label_tokens, softmax


class OpenAICompatibleBackend:
    """
    Reads the choice probabilities from the API's top_logprobs. Works with chat prompts (message
    lists, via /chat/completions) and plain-text prompts (via /completions, for base models on e.g.
    llama.cpp or vLLM; OpenAI itself no longer serves base models).

    If a tokenizer is available (see _make_tokenizer: explicit, the server's own, tiktoken, or the model name
    as a Huggingface repo id), the label tokens are
    anticipated per prompt (see base.plan_label_tokens). E.g. if the tokenizer splits ' 3' into ' ' + '3',
    the ' ' is appended to a plain-text prompt and '3' is read from the logprobs. The planned label tokens
    must be single tokens, and get a `logit_bias` so they surely appear among the top_logprobs. (logit_bias
    adds the same constant to each label, so it doesn't change their relative probabilities; and we
    subtract it back.) Note: llama.cpp reports the logprobs from *before* the logit_bias -- harmless for the
    relative label probabilities, but then the bias doesn't help get labels into the top_logprobs. That's why
    self-hosted servers are asked for many more top_logprobs (see TOP_LOGPROBS_SELF_HOSTED).

    Without a tokenizer (e.g. some other server, serving a model under a non-Huggingface name), labels are matched in the top_logprobs with or
    without a leading space; and if a plain-text prompt's next token is likely a lone ' ', a second
    request is made with the space appended.
    """

    LOGIT_BIAS = 10
    # How many top logprobs to request: as many as the server allows. llama.cpp has no cap (1000 take ~0.1s);
    # OpenAI's chat API and vLLM (default --max-logprobs) allow 20; OpenAI's legacy /completions allows 5.
    # We start high and step down whenever the server refuses, remembering what worked.
    TOP_LOGPROBS_SELF_HOSTED = 1000
    TOP_LOGPROBS_FALLBACKS = (20, 5)
    MISSING_LOGPROB = -90
    CONTEXT_CHARS = 200
    SPACE_FOLLOWUP_MARGIN = math.log(100)   # (no tokenizer only) follow up on ' ' unless >100x less likely than the best label

    def __init__(self, model_name, labels, base_url=None, api_key=None, tokenizer_name=None, batch_size=8):
        self.model_name = model_name
        self.batch_size = batch_size   # max concurrent requests; servers batch these (llama.cpp: per slot, -np N)
        self.top_logprobs = self.TOP_LOGPROBS_SELF_HOSTED if base_url else self.TOP_LOGPROBS_FALLBACKS[0]
        self.labels = [l.strip() for l in labels]    # tokens are matched after stripping whitespace

        api_key = api_key or os.environ.get('OPENAI_API_KEY') or ('no-key-required' if base_url else None)
        self.client = OpenAI(api_key=api_key, base_url=base_url)

        # Non-standard request fields for self-hosted servers (vLLM, llama.cpp): no 'thinking' before the answer.
        # Sent via extra_body, since the openai client rejects unknown keyword arguments.
        self.extra_body = {'chat_template_kwargs': {'enable_thinking': False}} if base_url else None

        self.tokenizer = _make_tokenizer(model_name, tokenizer_name, base_url, api_key)
        if self.tokenizer is None:
            logging.warning(f'WARNING: No tokenizer found for {model_name!r} (neither from the server nor as a Huggingface '
                            'name), so label tokens cannot be anticipated '
                            '(plain-text prompts may need a second request per item) and logit_bias is not used. '
                            'Pass --tokenizer <hf-name> to fix that.')
        self._last_plan = None

    def probs_batch(self, prompts) -> list[list[float]]:
        """Send the requests concurrently (results in input order); the server batches them."""
        if self.batch_size <= 1 or len(prompts) <= 1:
            return [self.probs(p) for p in prompts]
        with ThreadPoolExecutor(max_workers=min(self.batch_size, len(prompts))) as pool:
            return list(pool.map(self.probs, prompts))

    def probs(self, prompt) -> list[float]:
        steps = []   # a description of each request made, for the log
        if self.tokenizer is not None:
            label_logprobs = self._planned_label_logprobs(prompt, steps)
        else:
            label_logprobs = self._unplanned_label_logprobs(prompt, steps)

        if not label_logprobs:
            logging.warning(f'WARNING: None of the labels {self.labels} occur among the top {self.top_logprobs} '
                            'tokens; returning a uniform distribution. Check the prompt format, '
                            'or pass --tokenizer to enable logit_bias.')
        logits = [label_logprobs.get(label, self.MISSING_LOGPROB) for label in self.labels]
        probs = softmax(logits)

        log_item(prompt, steps)
        return probs

    def _planned_label_logprobs(self, prompt, steps: list) -> dict[str, float]:
        is_chat = isinstance(prompt, list)
        # for chat prompts we don't have the rendered template; a newline is what typically precedes the answer
        context = '\n' if is_chat else prompt[-self.CONTEXT_CHARS:]
        suffix, labels_tokenized = plan_label_tokens(self.tokenizer.encode, context, self.labels, needs_space(prompt))
        if (suffix and is_chat) or any(len(t) != 1 for t in labels_tokenized):
            raise ValueError(f'The choice labels {self.labels} do not map onto single tokens for your selected '
                             f'model/tokenizer ({[self.tokenizer.pieces(t) for t in labels_tokenized]}), '
                             'which the API backend requires.')
        if suffix:
            prompt = prompt + self.tokenizer.decode_after(context, suffix)
        label_ids = [t[0] for t in labels_tokenized]
        if (plan := (tuple(suffix), tuple(label_ids))) != self._last_plan:
            self._last_plan = plan
            message = f'Label tokens {self.tokenizer.pieces(labels_tokenized)} (ids {label_ids})'
            if suffix:
                message += f', after appending {self.tokenizer.decode_after(context, suffix)!r} to the prompt'
            logging.info(message + '.')

        top = self._top_logprobs(prompt, logit_bias={i: self.LOGIT_BIAS for i in label_ids})
        steps.append(describe_step(top, appended=self.tokenizer.decode_after(context, suffix) if suffix else ''))
        found = {}
        for token, logprob in top:   # the biased (planned) variant dominates any unbiased one, so take the max
            label = token.strip()
            if label in self.labels:
                found[label] = max(found.get(label, -math.inf), logprob - self.LOGIT_BIAS)
        return found

    def _unplanned_label_logprobs(self, prompt, steps: list) -> dict[str, float]:
        top = self._top_logprobs(prompt)
        steps.append(describe_step(top))
        label_logprobs = _sum_by_label(top, self.labels)
        if isinstance(prompt, str):
            space_logprob = dict(top).get(' ')
            best_label = max(label_logprobs.values(), default=-math.inf)
            if space_logprob is not None and space_logprob > best_label - self.SPACE_FOLLOWUP_MARGIN:
                # A separate space token carries non-negligible mass (e.g. ':' -> ' ' -> '3'); look one token further.
                top_after_space = self._top_logprobs(prompt + ' ')
                steps.append(describe_step(top_after_space, appended=' '))
                after_space = _sum_by_label(top_after_space, self.labels)
                if after_space:
                    normalizer = logsumexp(after_space.values())
                    for label, logprob in after_space.items():
                        combined = space_logprob + logprob - normalizer    # log P(' ') + log P(label | ' ')
                        label_logprobs[label] = logsumexp([label_logprobs.get(label, -math.inf), combined])
        return label_logprobs

    def _top_logprobs(self, prompt, logit_bias=None) -> list[tuple[str, float]]:
        """(token, logprob) pairs for the first generated token."""
        request = dict(model=self.model_name, temperature=0)
        if logit_bias:
            request['logit_bias'] = logit_bias
        if self.extra_body:
            request['extra_body'] = self.extra_body

        if isinstance(prompt, list):   # chat-style messages
            completion = self._create(self.client.chat.completions, 'top_logprobs',
                                      messages=prompt, logprobs=True, max_completion_tokens=1, **request)   # only the first token matters
            top = [(item.token, item.logprob) for item in completion.choices[0].logprobs.content[0].top_logprobs]
        else:                          # plain text, for base models
            completion = self._create(self.client.completions, 'logprobs', prompt=prompt, max_tokens=1, **request)
            top = parse_completion_top_logprobs(completion.choices[0].logprobs)
        return top

    def _create(self, endpoint, top_logprobs_param, **request):
        """Call the endpoint, stepping down the number of top logprobs for as long as the server refuses it."""
        while True:
            try:
                return endpoint.create(**{top_logprobs_param: self.top_logprobs}, **request)
            except BadRequestError as e:
                smaller = [n for n in self.TOP_LOGPROBS_FALLBACKS if n < self.top_logprobs]
                if not smaller:
                    raise
                logging.info(f'Server refused {self.top_logprobs} top logprobs ({e}); trying {smaller[0]}.')
                self.top_logprobs = smaller[0]


def _sum_by_label(top, labels) -> dict[str, float]:
    """Log-probability per label, adding up its variants with and without a leading space."""
    found = {}
    for token, logprob in top:
        label = token.strip()
        if label in labels:
            found.setdefault(label, []).append(logprob)
    return {label: logsumexp(lps) for label, lps in found.items()}


def parse_completion_top_logprobs(logprobs) -> list[tuple[str, float]]:
    """
    The /completions endpoint's top logprobs for the first token, in either of two formats:
    - OpenAI's legacy format: `top_logprobs` is a list (per position) of {token: logprob} dicts;
    - llama.cpp's server: `content` is a list (per position) of {'token', 'logprob', 'top_logprobs': [...]}.
    The openai client keeps unknown fields like `content` as plain dicts/attributes, so we accept both.
    """
    content = getattr(logprobs, 'content', None)
    if content is None and getattr(logprobs, 'model_extra', None):
        content = logprobs.model_extra.get('content')
    if content:
        first = content[0]
        top = first['top_logprobs'] if isinstance(first, dict) else first.top_logprobs
        return [(_get(item, 'token'), _get(item, 'logprob')) for item in top]

    top_logprobs = getattr(logprobs, 'top_logprobs', None)
    if top_logprobs:
        return list(top_logprobs[0].items())
    raise ValueError(f'Could not find top logprobs in the API response: {logprobs!r}')


def _get(item, key):
    return item[key] if isinstance(item, dict) else getattr(item, key)


class _Tokenizer:
    """Minimal common interface over Huggingface tokenizers and tiktoken encodings."""

    def __init__(self, encode, decode_one, decode=None):
        self.encode, self._decode_one = encode, decode_one
        self.decode = decode or (lambda ids: ''.join(decode_one(i) for i in ids))

    def decode_after(self, context: str, ids) -> str:
        """The text of `ids` when following `context`. Decoding them in isolation can lose a leading space:
        sentencepiece tokenizers (Mistral, Llama-2) decode a lone '▁' token as ''."""
        context_ids = self.encode(context)
        return self.decode(context_ids + list(ids))[len(self.decode(context_ids)):]

    def pieces(self, ids_or_list):
        if ids_or_list and isinstance(ids_or_list[0], list):
            return [self.pieces(ids) for ids in ids_or_list]
        return [self._decode_one(i) for i in ids_or_list]


def _make_tokenizer(model_name, tokenizer_name, base_url=None, api_key=None) -> Optional[_Tokenizer]:
    """The model's tokenizer, or None if we can't find one. In order of preference: an explicit `tokenizer_name`
    (Huggingface); the server's own (llama.cpp, vLLM); tiktoken (genuine OpenAI models); `model_name` as a
    Huggingface repo id."""
    def from_hf(name):
        import transformers
        tok = transformers.AutoTokenizer.from_pretrained(name)
        return _Tokenizer(lambda s: tok.encode(s, add_special_tokens=False), lambda i: tok.decode([i]), tok.decode)

    if tokenizer_name:  # explicit override
        return from_hf(tokenizer_name)

    if base_url and (server := _server_tokenizer(base_url, model_name, api_key)):
        return server

    import tiktoken
    try:  # genuine OpenAI models
        enc = tiktoken.encoding_for_model(model_name)    # for o1, mind https://github.com/openai/tiktoken/issues/367
        return _Tokenizer(enc.encode, lambda i: enc.decode([i]))
    except KeyError:
        pass

    try:  # the model name as a Huggingface repo id
        tokenizer = from_hf(model_name)
        logging.info(f'Using the Huggingface tokenizer for {model_name!r}.')
        return tokenizer
    except Exception:  # not an HF id, offline, or transformers not installed
        return None


# Request/response formats of the /tokenize and /detokenize endpoints (at the server root, not under /v1).
_SERVER_TOKENIZE_FORMATS = {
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


def _server_tokenizer(base_url, model_name, api_key=None) -> Optional[_Tokenizer]:
    """The served model's own tokenizer, via the server's /tokenize and /detokenize endpoints, if it has them."""
    root = base_url.rstrip('/').removesuffix('/v1')
    post = functools.partial(_post_json, api_key=api_key)
    for server, fmt in _SERVER_TOKENIZE_FORMATS.items():
        try:
            tokens = post(f'{root}/tokenize', fmt['tokenize']('a 1', model_name))['tokens']
            if not (tokens and all(isinstance(t, int) for t in tokens)):
                continue
        except Exception:   # endpoint missing, other format, server down, ...
            continue

        @functools.lru_cache(maxsize=4096)
        def encode(text, fmt=fmt):
            return tuple(post(f'{root}/tokenize', fmt['tokenize'](text, model_name))['tokens'])

        def decode(ids, fmt=fmt):
            return post(f'{root}/detokenize', fmt['detokenize'](list(ids), model_name))[fmt['text_field']]

        logging.info(f'Using the tokenizer of the {server} server at {root}.')
        return _Tokenizer(lambda text: list(encode(text)), lambda i: decode([i]), decode)
    return None


def _post_json(url, payload, api_key=None, timeout=10) -> dict:
    headers = {'Content-Type': 'application/json'}
    if api_key and api_key != 'no-key-required':
        headers['Authorization'] = f'Bearer {api_key}'
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())
