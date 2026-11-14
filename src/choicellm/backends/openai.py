"""OpenAI-compatible chat API backend (requires the 'openai' extra: openai + tiktoken).

Works against the OpenAI API itself or any OpenAI-compatible server (llama.cpp, vLLM, Ollama, ...)
by pointing `base_url` at it. Torch-free: probabilities come from the API's top_logprobs, softmaxed
with the stdlib softmax in base.py.
"""
import functools
import json
import logging
import math
import os
import random
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from openai import BadRequestError, OpenAI

from .base import (LOGPROB_MISSING, _warn_once, describe_step, label_logprobs, log_item, logsumexp, needs_space,
                   plan_label_tokens, softmax)


class OpenAICompatibleBackend:
    """
    Reads the choice probabilities from the API's top_logprobs. Works with chat prompts (message
    lists, via /chat/completions) and plain-text prompts (via /completions, for base models on e.g.
    llama.cpp or vLLM; OpenAI itself no longer serves base models).

    If a tokenizer is available (see _make_tokenizer: explicit, the server's own, tiktoken, or the model name
    as a Huggingface repo id), the label tokens are anticipated per prompt (see base.plan_label_tokens): e.g.
    if the tokenizer splits ' 3' into ' ' + '3', the ' ' is appended to a plain-text prompt and '3' is read from
    the logprobs. Labels may be several tokens long ('concrete' as ' con' + 'crete'): then one request is made
    per token-prefix the labels need (see base.label_logprobs), with the prefix appended to a plain-text
    prompt, or pre-filled as the start of the assistant's reply for chat (self-hosted servers only; OpenAI
    doesn't support that, so there labels must differ in their first token, which is then used as estimate).

    Self-hosted servers are asked for many top_logprobs, so the candidates will be among them. Genuine OpenAI
    allows at most 20, so there the candidates get a `logit_bias`; OpenAI reports logprobs *after* the bias,
    which we correct for exactly (see _unbias). (llama.cpp would report them before the bias -- hence no bias.)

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
    CONTEXT_CHARS = 200
    SPACE_FOLLOWUP_MARGIN = math.log(100)   # (no tokenizer only) follow up on ' ' unless >100x less likely than the best label

    # Max difference in any label probability between sequential and concurrent results. Batching on a GPU changes
    # the rounding a bit (seen: up to ~0.05 with llama.cpp); the bug this guards against gave differences of ~0.8.
    CONCURRENCY_TOLERANCE = 0.1

    def __init__(self, model_name, labels, base_url=None, api_key=None, tokenizer_name=None, batch_size=None):
        self.model_name = model_name
        # Max concurrent requests (servers batch them). OpenAI: 8. Self-hosted servers: one at a time unless asked
        # otherwise, and then checked (see probs_batch): llama.cpp has been seen to give wrong results for concurrent
        # requests, intermittently.
        if batch_size:
            self.batch_size = batch_size
        elif base_url:
            self.batch_size = 1
            if (slots := _llamacpp_slots(base_url, api_key)) > 1:
                logging.info(f'The llama.cpp server has {slots} slots; for concurrent requests, pass e.g. --batch-size '
                             f'{2 * slots} (choicellm then checks the results, since llama.cpp with several slots has '
                             'been seen to give wrong results for concurrent requests).')
        else:
            self.batch_size = 8
        self._concurrency_checked = not base_url
        self._rng = random.Random(0)   # for picking spot checks
        self.top_logprobs = self.TOP_LOGPROBS_SELF_HOSTED if base_url else self.TOP_LOGPROBS_FALLBACKS[0]
        self.labels = [l.strip() for l in labels]    # tokens are matched after stripping whitespace

        api_key = api_key or os.environ.get('OPENAI_API_KEY') or ('no-key-required' if base_url else None)
        self.client = OpenAI(api_key=api_key, base_url=base_url)

        # Non-standard request fields for self-hosted servers (vLLM, llama.cpp): no 'thinking' before the answer.
        # Sent via extra_body, since the openai client rejects unknown keyword arguments.
        self.extra_body = {'chat_template_kwargs': {'enable_thinking': False}} if base_url else None

        self.self_hosted = bool(base_url)
        self.use_logit_bias = not self.self_hosted   # see the class docstring
        self.tokenizer = _make_tokenizer(model_name, tokenizer_name, base_url, api_key)
        if self.tokenizer is None:
            logging.warning(f'WARNING: No tokenizer found for {model_name!r} (neither from the server nor as a Huggingface '
                            'name), so label tokens cannot be anticipated '
                            '(plain-text prompts may need a second request per item) and logit_bias is not used. '
                            'Pass --tokenizer <hf-name> to fix that.')
        self._last_plan = None

    def probs_batch(self, prompts) -> list[list[float]]:
        """
        Results in input order. With batch_size > 1 the requests are sent concurrently (the server batches them).
        On self-hosted servers this is checked, since llama.cpp with several slots has been seen to give wrong
        results for concurrent requests, intermittently: the first batch is compared in full with sequential
        results, and every later batch is spot-checked (one random item recomputed on its own). If the results
        differ, we warn, redo the batch one request at a time, and continue that way. (A spot check only catches
        errors that affect the item it picks; the llama.cpp bug tends to affect many items at once.)
        """
        if self.batch_size <= 1 or len(prompts) <= 1:
            return [self.probs(p) for p in prompts]
        if not self.self_hosted:
            return self._concurrent(prompts)

        if not self._concurrency_checked:   # first batch: full comparison
            self._concurrency_checked = True
            sequential = [self.probs(p) for p in prompts]
            concurrent = self._concurrent(prompts)
            difference = _max_difference(sequential, concurrent)
            if difference > self.CONCURRENCY_TOLERANCE:
                self._fall_back_to_sequential(difference)
            else:
                logging.info(f'Concurrent requests give the same results as sequential ones (max difference '
                             f'{difference:.4f}); continuing with {self.batch_size} concurrent requests, spot-checked.')
            return sequential

        concurrent = self._concurrent(prompts)
        i = self._rng.randrange(len(prompts))   # spot check, with no other requests in flight
        difference = _max_difference([self.probs(prompts[i])], [concurrent[i]])
        if difference > self.CONCURRENCY_TOLERANCE:
            self._fall_back_to_sequential(difference)
            return [self.probs(p) for p in prompts]
        return concurrent

    def _fall_back_to_sequential(self, difference):
        logging.warning(f'WARNING: The server gives different results for concurrent requests than for the same '
                        f'requests one at a time (label probabilities differ by up to {difference:.2f}). That is a '
                        f'server problem (e.g. llama.cpp with several slots); continuing one request at a time. '
                        f'Try a single slot (llama.cpp: -np 1), other server flags, or another server version.')
        self.batch_size = 1

    def _concurrent(self, prompts) -> list[list[float]]:
        with ThreadPoolExecutor(max_workers=min(self.batch_size, len(prompts))) as pool:
            return list(pool.map(self.probs, prompts))

    def probs(self, prompt) -> list[float]:
        steps = []   # a description of each request made, for the log
        if self.tokenizer is not None:
            logprobs = self._planned_label_logprobs(prompt, steps)
        else:
            found = self._unplanned_label_logprobs(prompt, steps)
            logprobs = [found.get(label, LOGPROB_MISSING) for label in self.labels]

        if all(lp <= LOGPROB_MISSING for lp in logprobs):
            logging.warning(f'WARNING: None of the labels {self.labels} occur among the top {self.top_logprobs} '
                            'tokens; returning a uniform distribution. Check the prompt format.')
        log_item(prompt, steps)
        return softmax(logprobs)

    def _planned_label_logprobs(self, prompt, steps: list) -> list[float]:
        is_chat = isinstance(prompt, list)
        # for chat prompts we don't have the rendered template; a newline is what typically precedes the answer
        context = '\n' if is_chat else prompt[-self.CONTEXT_CHARS:]
        suffix, labels_tokenized = plan_label_tokens(self.tokenizer.encode, context, self.labels, needs_space(prompt))
        self._log_plan(context, suffix, labels_tokenized)

        if is_chat and not self.self_hosted and (suffix or any(len(t) > 1 for t in labels_tokenized)):
            # OpenAI can't continue a pre-filled assistant reply; estimate each label by its first token.
            first_tokens = [t[0] for t in labels_tokenized]
            if suffix or len(set(first_tokens)) < len(first_tokens):
                raise ValueError(f'The choice labels {self.labels} share their first token(s) for this model '
                                 f'({self.tokenizer.pieces(list(suffix) + [t[0] for t in labels_tokenized])}); with '
                                 'OpenAI chat models that is not supported. Use labels that start differently.')
            _warn_once('Note: with OpenAI chat models, multi-token labels are estimated by their first token.')
            labels_tokenized = [t[:1] for t in labels_tokenized]

        def logprobs_after(prefix, candidates):
            appended = self.tokenizer.decode_after(context, list(suffix) + list(prefix)) if suffix or prefix else ''
            if not appended:
                request_prompt = prompt
            elif is_chat:   # pre-fill the start of the assistant's reply
                request_prompt = prompt + [{'role': 'assistant', 'content': appended}]
            else:
                request_prompt = prompt + appended
            bias = {c: self.LOGIT_BIAS for c in candidates} if self.use_logit_bias else None
            top = self._top_logprobs(request_prompt, logit_bias=bias)
            steps.append(describe_step(top, appended))
            found = self._match(top, candidates, context + appended)
            return _unbias(found, self.LOGIT_BIAS) if bias else found

        return label_logprobs(labels_tokenized, logprobs_after)

    def _match(self, top, candidates, context) -> dict[int, float]:
        """The candidate tokens' logprobs among the top logprobs: by token id if the server reports ids
        (llama.cpp does), otherwise by their text (exactly, else ignoring surrounding whitespace)."""
        if all(token_id is not None for _, _, token_id in top):
            wanted = set(candidates)
            return {token_id: logprob for _, logprob, token_id in top if token_id in wanted}
        text_of = {c: self.tokenizer.decode_after(context, [c]) for c in candidates}
        by_text = {}
        for token, logprob, _ in top:
            by_text.setdefault(token, logprob)
        by_stripped = {}
        for token, logprob, _ in top:
            by_stripped.setdefault(token.strip(), logprob)
        found = {}
        for c, text in text_of.items():
            if text in by_text:
                found[c] = by_text[text]
            elif text.strip() in by_stripped:
                found[c] = by_stripped[text.strip()]
        return found

    def _log_plan(self, context, suffix, labels_tokenized):
        if (plan := (tuple(suffix), tuple(map(tuple, labels_tokenized)))) != self._last_plan:
            self._last_plan = plan
            message = f'Label tokens {self.tokenizer.pieces(labels_tokenized)}'
            if suffix:
                message += f', after appending {self.tokenizer.decode_after(context, suffix)!r} to the prompt'
            logging.info(message + '.')

    def _unplanned_label_logprobs(self, prompt, steps: list) -> dict[str, float]:
        top = self._top_logprobs(prompt)
        steps.append(describe_step(top))
        label_logprobs = _sum_by_label(top, self.labels)
        if isinstance(prompt, str):
            space_logprob = next((lp for token, lp, _ in top if token == ' '), None)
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

    def _top_logprobs(self, prompt, logit_bias=None) -> list[tuple[str, float, Optional[int]]]:
        """(token, logprob, token id or None) for the first generated token, most likely first."""
        request = dict(model=self.model_name, temperature=0)
        if logit_bias:
            request['logit_bias'] = logit_bias
        if self.extra_body:
            request['extra_body'] = dict(self.extra_body)

        top = [(token, logprob, token_id) for token, logprob, token_id in self._request_top_logprobs(prompt, request)
               if logprob is not None]   # llama.cpp sends null for -inf, or for everything if the model output is NaN
        if not top:
            raise RuntimeError('The server returned no valid logprobs at all (all null/NaN): the model or server '
                               'seems broken. Check it with a simple prompt, and consider restarting it.')
        return top

    def _request_top_logprobs(self, prompt, request) -> list[tuple[str, Optional[float], Optional[int]]]:
        if isinstance(prompt, list):   # chat-style messages
            if prompt[-1]['role'] == 'assistant' and self.extra_body:
                # continue the pre-filled reply (vLLM needs this spelled out; llama.cpp does it by itself)
                request['extra_body'].update(continue_final_message=True, add_generation_prompt=False)
            completion = self._create(self.client.chat.completions, 'top_logprobs',
                                      messages=prompt, logprobs=True, max_completion_tokens=1, **request)   # only the first token matters
            return [(item.token, item.logprob, (getattr(item, 'model_extra', None) or {}).get('id'))
                    for item in completion.choices[0].logprobs.content[0].top_logprobs]
        completion = self._create(self.client.completions, 'logprobs', prompt=prompt, max_tokens=1, **request)
        return parse_completion_top_logprobs(completion.choices[0].logprobs)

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


def _unbias(found: dict[int, float], bias: float) -> dict[int, float]:
    """
    True logprobs of the candidate tokens, from the logprobs reported after adding `bias` to all of them.
    With P the candidates' total true probability, biasing multiplies their probabilities by e^bias / Z,
    where Z = 1 + (e^bias - 1) P; and P follows from their reported total P_b as P = P_b / (e^bias - (e^bias - 1) P_b).
    (Simply subtracting the bias is only correct up to a constant per request: fine for single-token labels,
    but not when labels need different numbers of requests.)
    """
    if not found:
        return found
    e = math.exp(bias)
    p_biased = min(sum(math.exp(lp) for lp in found.values()), 1 - 1e-12)
    p_true = p_biased / (e - (e - 1) * p_biased)
    correction = math.log(1 + (e - 1) * p_true) - bias
    return {token: lp + correction for token, lp in found.items()}


def _sum_by_label(top, labels) -> dict[str, float]:
    """Log-probability per label, adding up its variants with and without a leading space."""
    found = {}
    for token, logprob, _ in top:
        label = token.strip()
        if label in labels:
            found.setdefault(label, []).append(logprob)
    return {label: logsumexp(lps) for label, lps in found.items()}


def parse_completion_top_logprobs(logprobs) -> list[tuple[str, float, Optional[int]]]:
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
        return [(_get(item, 'token'), _get(item, 'logprob'), _get(item, 'id', None)) for item in top]

    top_logprobs = getattr(logprobs, 'top_logprobs', None)
    if top_logprobs:
        return [(token, logprob, None) for token, logprob in top_logprobs[0].items()]
    raise ValueError(f'Could not find top logprobs in the API response: {logprobs!r}')


def _get(item, key, *default):
    return item.get(key, *default) if isinstance(item, dict) else getattr(item, key, *default)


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


def _max_difference(results_a, results_b) -> float:
    return max(abs(a - b) for xs, ys in zip(results_a, results_b) for a, b in zip(xs, ys))


def _llamacpp_slots(base_url, api_key=None) -> int:
    """The number of parallel slots of a llama.cpp server (from its /props), or 1 if unknown."""
    root = base_url.rstrip('/').removesuffix('/v1')
    try:
        headers = {'Authorization': f'Bearer {api_key}'} if api_key and api_key != 'no-key-required' else {}
        with urllib.request.urlopen(urllib.request.Request(f'{root}/props', headers=headers), timeout=10) as response:
            slots = int(json.loads(response.read()).get('total_slots') or 1)
    except Exception:
        return 1
    return max(slots, 1)


def _post_json(url, payload, api_key=None, timeout=10) -> dict:
    headers = {'Content-Type': 'application/json'}
    if api_key and api_key != 'no-key-required':
        headers['Authorization'] = f'Bearer {api_key}'
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())
