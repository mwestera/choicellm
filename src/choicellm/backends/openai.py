"""OpenAI-compatible API backend (requires the 'openai' extra): OpenAI itself, or llama.cpp / vLLM / ... via `base_url`.

Label probabilities come from the API's top logprobs. Plain-text prompts use /completions (base models on
self-hosted servers), chat prompts /chat/completions.
"""
import logging
import math
import os
from typing import Iterable, Iterator, Optional

import openai
from openai import BadRequestError, OpenAI

from .base import (LOGPROB_MISSING, Counter, _warn_once, describe_step, label_logprobs, log_item, needs_space,
                   plan_label_tokens, retries, softmax, with_retries)
from .dispatch import Dispatcher
from .tokenizers import llamacpp_slots, make_tokenizer

_RETRIABLE = (openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError, openai.RateLimitError)


class OpenAICompatibleBackend:
    """
    Label tokens are anticipated per prompt with the model's tokenizer (see base.plan_label_tokens). Multi-token
    labels take one request per token prefix (base.label_logprobs): appended to a plain-text prompt, or pre-filled
    as the start of the assistant's reply for chat (self-hosted servers only; for OpenAI chat models, labels must
    differ in their first token, which then serves as estimate).

    Self-hosted servers are asked for many top logprobs. OpenAI allows at most 20, so there the candidates get a
    logit_bias, corrected for exactly (_unbias); llama.cpp reports logprobs before the bias, so it gets none.

    Concurrency (`batch_size`): 8 for OpenAI; the slots + 2 for llama.cpp; else 1. On self-hosted servers, results
    are spot-checked (see dispatch.Dispatcher), since llama.cpp (ROCm, several slots) gave wrong results.
    """

    LOGIT_BIAS = 10
    # Top logprobs: as many as the server allows (llama.cpp: no cap; OpenAI chat and vLLM: 20; OpenAI legacy
    # /completions: 5). We step down whenever the server refuses.
    TOP_LOGPROBS_SELF_HOSTED = 1000
    TOP_LOGPROBS_FALLBACKS = (20, 5)
    CONTEXT_CHARS = 200
    # Max difference in a label probability between sequential and concurrent results. Batching noise on a GPU:
    # up to ~0.1 (comparative, 4 options); the llama.cpp ROCm bug: 0.28-0.8.
    CONCURRENCY_TOLERANCE = 0.2

    def __init__(self, model_name, labels, base_url=None, api_key=None, tokenizer_name=None, batch_size=None,
                 check=True):
        self.model_name = model_name
        self.labels = [l.strip() for l in labels]
        self.self_hosted = bool(base_url)
        self.use_logit_bias = not self.self_hosted
        self.top_logprobs = self.TOP_LOGPROBS_SELF_HOSTED if base_url else self.TOP_LOGPROBS_FALLBACKS[0]
        api_key = api_key or os.environ.get('OPENAI_API_KEY') or ('no-key-required' if base_url else None)
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        # Self-hosted servers (llama.cpp, vLLM): no 'thinking' before the answer. (Unknown fields go in extra_body.)
        self.extra_body = {'chat_template_kwargs': {'enable_thinking': False}} if base_url else None

        if base_url:
            self._wait_for_server(base_url)
        self.tokenizer = make_tokenizer(model_name, tokenizer_name, base_url, api_key)
        if self.tokenizer is None:
            raise ValueError(f'No tokenizer found for {model_name!r} (not from the server, tiktoken, or as a '
                             f'Huggingface name). Pass --tokenizer <huggingface-name>.')

        if not batch_size:   # OpenAI: 8; llama.cpp: its slots + 2 (keeps them busy); other servers (slots unknown): 1
            slots = llamacpp_slots(base_url, api_key) if base_url else 6
            batch_size = slots + 2 if slots > 1 else 1
        if batch_size > 1:
            logging.info(f'Sending up to {batch_size} requests concurrently.')
        self.dispatcher = Dispatcher(lambda query: self.probs(*query), batch_size,
                                     check=check and self.self_hosted, tolerance=self.CONCURRENCY_TOLERANCE)
        self._last_plan = None
        self.n_requests = Counter()

    def stats(self) -> dict:
        return {'requests': self.n_requests.value, 'concurrency': self.dispatcher.concurrency,
                'spot_checks': self.dispatcher.n_spot_checks, 'fallbacks_to_sequential': self.dispatcher.n_fallbacks,
                'retries': retries.value}

    SERVER_WAIT_SECONDS = 120

    def _wait_for_server(self, base_url):
        """Fail clearly if a self-hosted server can't be reached (after waiting a bit, in case it's starting)."""
        try:
            with_retries(lambda: self.client.models.list(), retriable=_RETRIABLE, what=f'The server at {base_url}',
                         max_seconds=self.SERVER_WAIT_SECONDS)
        except _RETRIABLE as e:
            raise SystemExit(f'Cannot reach the server at {base_url} ({type(e).__name__}). Is it running, and '
                             f'listening on that address?') from e

    @property
    def batch_size(self) -> int:
        return self.dispatcher.concurrency

    def probs_iter(self, queries: Iterable[tuple]) -> Iterator[list[float]]:
        """For (prompt, labels or None) pairs, the label probabilities, in order (requests sent concurrently)."""
        return self.dispatcher.map(queries)

    def probs_batch(self, prompts, labels=None) -> list[list[float]]:
        return list(self.probs_iter((prompt, labels) for prompt in prompts))

    def probs(self, prompt, labels=None) -> list[float]:
        labels = [l.strip() for l in labels] if labels else self.labels
        steps = []   # a description of each request, for the log
        logprobs = self._label_logprobs(prompt, labels, steps)
        if all(lp <= LOGPROB_MISSING for lp in logprobs):
            logging.warning(f'WARNING: None of the labels {labels} occur among the top {self.top_logprobs} tokens; '
                            'returning a uniform distribution. Check the prompt format.')
        log_item(prompt, steps)
        return softmax(logprobs)

    def _label_logprobs(self, prompt, labels, steps: list) -> list[float]:
        is_chat = isinstance(prompt, list)
        context = '\n' if is_chat else prompt[-self.CONTEXT_CHARS:]   # for chat, '\n' typically precedes the answer
        suffix, labels_tokenized = plan_label_tokens(self.tokenizer.encode, context, labels, needs_space(prompt))
        self._log_plan(context, suffix, labels_tokenized)

        if is_chat and not self.self_hosted and (suffix or any(len(t) > 1 for t in labels_tokenized)):
            first_tokens = [t[0] for t in labels_tokenized]   # OpenAI can't continue a pre-filled reply
            if suffix or len(set(first_tokens)) < len(first_tokens):
                raise ValueError(f'The choice labels {labels} share their first token(s) for this model '
                                 f'({self.tokenizer.pieces(list(suffix) + first_tokens)}), which OpenAI chat models '
                                 'do not support. Use labels that start differently.')
            _warn_once('Note: with OpenAI chat models, multi-token labels are estimated by their first token.')
            labels_tokenized = [t[:1] for t in labels_tokenized]

        def logprobs_after(prefix, candidates):
            appended = self.tokenizer.decode_after(context, list(suffix) + list(prefix)) if suffix or prefix else ''
            if not appended:
                request_prompt = prompt
            elif is_chat:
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
        """Candidates' logprobs among the top logprobs: by token id if reported (llama.cpp), else by text."""
        if all(token_id is not None for _, _, token_id in top):
            wanted = set(candidates)
            return {token_id: logprob for _, logprob, token_id in top if token_id in wanted}
        by_text, by_stripped = {}, {}
        for token, logprob, _ in top:
            by_text.setdefault(token, logprob)
            by_stripped.setdefault(token.strip(), logprob)
        found = {}
        for c in candidates:
            text = self.tokenizer.decode_after(context, [c])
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

    def _top_logprobs(self, prompt, logit_bias=None) -> list[tuple[str, float, Optional[int]]]:
        """(token, logprob, token id or None) for the first generated token, most likely first."""
        request = dict(model=self.model_name, temperature=0)
        if logit_bias:
            request['logit_bias'] = logit_bias
        if self.extra_body:
            request['extra_body'] = dict(self.extra_body)
        # llama.cpp sends null for -inf, or for everything if the model's output is NaN
        self.n_requests.increment()
        top = [t for t in self._request_top_logprobs(prompt, request) if t[1] is not None]
        if not top:
            raise RuntimeError('The server returned no valid logprobs (all null/NaN): the model or server seems '
                               'broken. Check it with a simple prompt, and consider restarting it.')
        return top

    def _request_top_logprobs(self, prompt, request) -> list[tuple[str, Optional[float], Optional[int]]]:
        if isinstance(prompt, list):   # chat
            if prompt[-1]['role'] == 'assistant' and self.extra_body:   # continue a pre-filled reply (vLLM needs this)
                request['extra_body'].update(continue_final_message=True, add_generation_prompt=False)
            completion = self._create(self.client.chat.completions, 'top_logprobs',
                                      messages=prompt, logprobs=True, max_completion_tokens=1, **request)
            return [(item.token, item.logprob, (getattr(item, 'model_extra', None) or {}).get('id'))
                    for item in completion.choices[0].logprobs.content[0].top_logprobs]
        completion = self._create(self.client.completions, 'logprobs', prompt=prompt, max_tokens=1, **request)
        return parse_completion_top_logprobs(completion.choices[0].logprobs)

    def _create(self, endpoint, top_logprobs_param, **request):
        """Call the endpoint: retrying while the server is unreachable, and stepping down the number of top
        logprobs while the server refuses it."""
        while True:
            try:
                return with_retries(lambda: endpoint.create(**{top_logprobs_param: self.top_logprobs}, **request),
                                    retriable=_RETRIABLE)
            except BadRequestError as e:
                smaller = [n for n in self.TOP_LOGPROBS_FALLBACKS if n < self.top_logprobs]
                if not smaller:
                    raise
                logging.info(f'Server refused {self.top_logprobs} top logprobs ({e}); trying {smaller[0]}.')
                self.top_logprobs = smaller[0]


def _unbias(found: dict[int, float], bias: float) -> dict[int, float]:
    """
    True logprobs of the candidates from those reported after adding `bias` to all of them: biasing multiplies
    their probabilities by e^bias / (1 + (e^bias - 1) P), with P their true total, which follows from their reported
    total P_b as P = P_b / (e^bias - (e^bias - 1) P_b).
    """
    if not found:
        return found
    e = math.exp(bias)
    p_biased = min(sum(math.exp(lp) for lp in found.values()), 1 - 1e-12)
    p_true = p_biased / (e - (e - 1) * p_biased)
    correction = math.log(1 + (e - 1) * p_true) - bias
    return {token: lp + correction for token, lp in found.items()}


def parse_completion_top_logprobs(logprobs) -> list[tuple[str, float, Optional[int]]]:
    """First-token top logprobs from /completions: OpenAI's legacy format (`top_logprobs`: [{token: logprob}]) or
    llama.cpp's (`content`: [{'token', 'logprob', 'top_logprobs': [{'id', 'token', 'logprob'}]}])."""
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
