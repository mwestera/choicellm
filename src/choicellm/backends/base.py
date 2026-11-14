"""Backend abstraction and the pure (dependency-free) logit/probability maths.

Nothing here imports torch, transformers or openai, so it can be imported and unit-tested
without any of the heavy optional dependencies installed.
"""
import functools
import logging
import math
from typing import Callable, Iterable, Protocol, Union, runtime_checkable

# A prompt is either a plain string (base models) or an OpenAI-style list of message dicts (chat models).
Prompt = Union[str, list[dict]]


@runtime_checkable
class Backend(Protocol):
    """Anything that can turn a prompt into a probability distribution over the choice labels."""

    def probs(self, prompt: Prompt) -> list[float]:
        ...


def probs_batch(backend: Backend, prompts: list[Prompt]) -> list[list[float]]:
    """Label probabilities for several prompts, in order: batched if the backend supports it."""
    if hasattr(backend, 'probs_batch'):
        return backend.probs_batch(prompts)
    return [backend.probs(prompt) for prompt in prompts]


def describe_step(top: list[tuple[str, float]], appended: str = '', n: int = 5) -> str:
    """For the log, e.g. "+' ' -> '5' 0.61, '4' 0.30": what was appended to the prompt, and the most likely
    next tokens given (token, logprob) pairs, most likely first."""
    tokens = ', '.join(f'{token!r} {math.exp(logprob):.2f}' for token, logprob in top[:n])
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
    _warn_if_prefix_ambiguous(labels, labels_tokenized)
    return prefix, labels_tokenized


def _warn_if_prefix_ambiguous(labels, labels_tokenized):
    """E.g. scale 1..10 with a digit-splitting tokenizer: '1' is a prefix of '10', so P('1') is overestimated."""
    for a, label_a in zip(labels_tokenized, labels):
        for b, label_b in zip(labels_tokenized, labels):
            if len(a) < len(b) and b[:len(a)] == a:
                _warn_once(f'WARNING: Choice label {label_a!r} is a token-prefix of label {label_b!r} for this '
                           f'tokenizer, so the probability of {label_a!r} will be overestimated. '
                           f'Consider labels that do not overlap (e.g. a 0-9 scale, or letters).')
                return


@functools.cache
def _warn_once(message):
    logging.warning(message)


@functools.cache
def label_prefixes(labels_tokenized: tuple[tuple[int, ...], ...]) -> list[tuple[tuple[int, ...], list[int], list[int]]]:
    """
    Group the choice labels by their shared token prefixes, for computing probabilities of
    multi-token labels (e.g. the two-token string '-1' for negative sentiment).

    Ordinary beam search isn't suitable, so we effectively run one beam per possible prefix.
    For each shared prefix this yields the prefix, the indices of the labels that share it, and
    the respective 'next token' each of those labels wants after the prefix. Multiplying the
    conditional next-token probabilities along each label's path gives that label's probability.
    """
    max_length = max(len(t) for t in labels_tokenized)
    unique_prefixes = {l[:n] for n in range(max_length) for l in labels_tokenized}
    result = []
    for prefix in unique_prefixes:
        label_ids = []
        next_token_ids = []
        for i, l in enumerate(labels_tokenized):
            if l[:len(prefix)] == prefix and len(l) > len(prefix):
                label_ids.append(i)
                next_token_ids.append(l[len(prefix)])
        result.append((prefix, label_ids, next_token_ids))
    return result


def combine_label_probs(
    labels_tokenized: list[list[int]],
    prob_for_prefix: Callable[[tuple[int, ...], list[int]], dict[int, float]],
) -> list[float]:
    """
    Compute the probability of each (possibly multi-token) label as the product of its
    conditional next-token probabilities.

    `prob_for_prefix(prefix, next_token_ids)` must return, for the prompt followed by `prefix`,
    a mapping from each candidate next token id to its probability (softmaxed over the candidates).
    This is the only part that needs an actual model, so it is injected -- which makes the
    combination logic here pure and unit-testable with a stub.
    """
    choice_probabilities = [1.0 for _ in labels_tokenized]
    for prefix, label_ids, next_token_ids in label_prefixes(tuple(tuple(t) for t in labels_tokenized)):
        token_to_prob = prob_for_prefix(prefix, next_token_ids)
        for label_id, next_token_id in zip(label_ids, next_token_ids):
            choice_probabilities[label_id] *= token_to_prob[next_token_id]
    return choice_probabilities
