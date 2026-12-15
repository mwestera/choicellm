"""Backend abstraction and the pure (dependency-free) logit/probability maths.

Nothing here imports torch, transformers or openai, so it can be imported and unit-tested
without any of the heavy optional dependencies installed.
"""
import functools
import logging
import math
import threading
import time
from typing import Callable, Iterable, Iterator, Optional, Protocol, Union, runtime_checkable

# A prompt is either a plain string (base models) or an OpenAI-style list of message dicts (chat models).
Prompt = Union[str, list[dict]]


@runtime_checkable
class Backend(Protocol):
    """Anything that can turn a prompt into a probability distribution over the choice labels."""

    def probs(self, prompt: Prompt, labels: Optional[list[str]] = None) -> list[float]:
        ...


class ItemTooLarge(RuntimeError):
    """An item that can't be scored even on its own: out of memory (local), or longer than the server's context.
    With `skip_oom`, backends return None for it instead."""


RETRY_SECONDS = 900   # how long to keep retrying while a server is unreachable (e.g. being restarted)


class Counter:
    """A thread-safe counter, for run stats."""

    def __init__(self):
        self.value, self._lock = 0, threading.Lock()

    def increment(self, n=1):
        with self._lock:
            self.value += n


retries = Counter()   # total retries so far


def with_retries(call: Callable, retriable: tuple, what: str = 'the server', max_seconds: float = RETRY_SECONDS):
    """Call `call()`, retrying with exponential backoff (up to 60s apart) while it raises a `retriable` exception."""
    start, wait = time.monotonic(), 1.0
    while True:
        try:
            return call()
        except retriable as e:
            if time.monotonic() - start + wait > max_seconds:
                raise
            logging.warning(f'WARNING: {what} unavailable ({type(e).__name__}: {e}); retrying in {wait:.0f}s.')
            retries.increment()
            time.sleep(wait)
            wait = min(wait * 2, 60)


def probs_iter(backend: Backend, queries) -> Iterator[list[float]]:
    """Label probabilities for (prompt, labels or None) pairs, in order: batched/concurrent if the backend can."""
    if hasattr(backend, 'probs_iter'):
        return backend.probs_iter(queries)
    return (backend.probs(prompt, labels) if labels else backend.probs(prompt) for prompt, labels in queries)


def describe_step(top: list[tuple], appended: str = '', n: int = 5) -> str:
    """For the log, e.g. "+' ' -> '5' 0.61, '4' 0.30": what was appended to the prompt, and the most likely
    next tokens, from (token, logprob, ...) tuples, most likely first."""
    tokens = ', '.join(f'{token!r} {math.exp(logprob):.2f}' for token, logprob, *_ in top[:n])
    return f'+{appended!r} -> {tokens}' if appended else f'-> {tokens}'


def log_item(prompt: Prompt, steps: list[str], tail_chars: int = 50) -> None:
    """One log line per item: the end of the prompt (quoted, so trailing spaces show) and each step's description."""
    tail = (prompt[-1]['content'] if isinstance(prompt, list) else prompt)[-tail_chars:]
    logging.info(f'...{tail!r} {" | ".join(steps)}')


def softmax(logits: list[float]) -> list[float]:
    """Numerically stable softmax over a list of logits (stdlib only)."""
    largest = max(logits)
    exps = [math.exp(x - largest) for x in logits]
    total = sum(exps)
    return [e / total for e in exps]


def logsumexp(values: Iterable[float]) -> float:
    values = list(values)
    largest = max(values)
    return largest + math.log(sum(math.exp(v - largest) for v in values))


def needs_space(prompt) -> bool:
    """A plain-text prompt like 'Rating:' is continued with ' 3'; a chat turn, or a prompt ending in whitespace, with '3'."""
    return isinstance(prompt, str) and not prompt[-1:].isspace()


def plan_label_tokens(encode: Callable[[str], list[int]], context: str, labels: list[str], space: bool
                      ) -> tuple[list[int], list[list[int]]]:
    """
    Anticipate how the tokenizer will tokenize each label right after the prompt, so we can score
    exactly those tokens -- without extra forward passes for a separate space token.

    Each label is tokenized in context, as `context + (' ' if space else '') + label`, minus the tokens of the
    context itself. (`context` need only be the tail of the prompt as text.) Whether the space merges with the
    label depends on the tokenizer: Llama-3 has a single token ' A', but splits ' 3' into ' ' + '3', as do Qwen
    and Gemma. Any token prefix shared by all labels -- typically that lone ' ' -- is split off and returned
    separately, to be appended to the prompt; the labels are then scored from the token after it.

    Returns (prompt_suffix_tokens, label_tokens).
    """
    context_tokens = encode(context)
    labels_tokenized = []
    for label in labels:
        text = (' ' if space else '') + label.strip()
        full = encode(context + text)
        if full[:len(context_tokens)] == context_tokens and len(full) > len(context_tokens):
            labels_tokenized.append(full[len(context_tokens):])
        else:   # the label merged with the end of the context; best effort: tokenize it on its own
            labels_tokenized.append(encode(text))

    n_common = 0   # keep at least one token per label
    while (all(len(t) > n_common + 1 for t in labels_tokenized)
           and len({t[n_common] for t in labels_tokenized}) == 1):
        n_common += 1
    prefix = labels_tokenized[0][:n_common]
    labels_tokenized = [t[n_common:] for t in labels_tokenized]
    return prefix, labels_tokenized


@functools.cache
def _warn_once(message):
    logging.warning(message)


LOGPROB_MISSING = -90.0   # for a token whose probability we don't know (e.g. not among an API's top logprobs)


@functools.lru_cache(maxsize=4096)   # bounded: with per-item labels there can be millions of distinct label sets
def label_prefixes(labels_tokenized: tuple[tuple[int, ...], ...]) -> list[tuple[tuple[int, ...], list[int], list[int]]]:
    """
    The token-prefix tree ('trie') of the labels: every prefix after which some label continues, with the
    indices of those labels and the next token each of them wants. Each prefix needs one next-token
    distribution (one forward pass, or one API request); single-token labels only need the empty prefix.
    Sorted by length (then tokens), so the root comes first.
    """
    result = []
    prefixes = {label[:n] for label in labels_tokenized for n in range(len(label))}
    for prefix in sorted(prefixes, key=lambda p: (len(p), p)):
        continuing = [(i, label[len(prefix)]) for i, label in enumerate(labels_tokenized)
                      if label[:len(prefix)] == prefix and len(label) > len(prefix)]
        result.append((prefix, [i for i, _ in continuing], [t for _, t in continuing]))
    return result


def label_logprobs(
    labels_tokenized: list[list[int]],
    logprobs_after: Callable[[tuple[int, ...], list[int]], dict[int, float]],
) -> list[float]:
    """
    The log-probability of each (possibly multi-token) label: the sum of its tokens' log-probabilities.

    `logprobs_after(prefix, candidate_ids)` must return, for the prompt followed by `prefix`, a mapping from
    (at least) the candidate token ids to their log-probabilities over the whole vocabulary; candidates it
    leaves out count as very unlikely. This is the only part that needs an actual model, so it is injected.

    If a label is a token-prefix of another (e.g. '1' and '10' when digits are separate tokens), saying the
    shorter label means *not* continuing into the longer one, so it also gets log(1 - P(continuing)). This
    needs no knowledge of what follows an answer (a newline, an end-of-turn token, ...).
    """
    labels = tuple(tuple(t) for t in labels_tokenized)
    candidates = {prefix: set(next_ids) for prefix, _, next_ids in label_prefixes(labels)}
    table = {prefix: logprobs_after(prefix, sorted(ids)) for prefix, ids in candidates.items()}
    result = []
    for label in labels:
        total = sum(table[label[:k]].get(label[k], LOGPROB_MISSING) for k in range(len(label)))
        if label in table:   # some other label continues after this one
            p_continue = sum(math.exp(table[label].get(t, LOGPROB_MISSING)) for t in candidates[label])
            total += math.log(max(1.0 - p_continue, 1e-12))
        result.append(total)
    return result
