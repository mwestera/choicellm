"""Local transformers backend, on a tiny random-weight model (a few MB; downloaded on first run).

Skipped if torch/transformers aren't installed, or the model can't be downloaded.
"""
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from choicellm.backends.hf import TransformersBackend  # noqa: E402

TINY = "hf-internal-testing/tiny-random-LlamaForCausalLM"


@pytest.fixture(scope="module")
def make_backend():
    def make(labels, cache_start=None):
        try:
            return TransformersBackend(TINY, labels, prompt_start_for_cache=cache_start)
        except OSError as e:   # offline
            pytest.skip(f"could not load {TINY}: {e}")
    return make


START = "Rate things from 1 to 3.\n\nItem: sun\nRating: 3\n\nItem: idea\nRating: 1"
PROMPT = START + "\n\nItem: spoon\nRating:"


def test_probs_sum_to_one(make_backend):
    probs = make_backend(["1", "2", "3"]).probs(PROMPT)
    assert len(probs) == 3 and abs(sum(probs) - 1) < 1e-6


def test_cache_gives_same_probs_as_no_cache(make_backend):
    cached = make_backend(["1", "2", "3"], cache_start=START)
    assert len(cached.caches) == 1
    with_cache = cached.probs(PROMPT)
    cached.caches = []
    without = cached.probs(PROMPT)
    assert max(abs(a - b) for a, b in zip(with_cache, without)) < 1e-4


def test_cache_that_is_not_a_prefix_is_partially_used(make_backend):
    b = make_backend(["1", "2", "3"], cache_start=START + " (but this part differs)")
    with_cache = b.probs(PROMPT)
    b.caches = []
    without = b.probs(PROMPT)
    assert max(abs(x - y) for x, y in zip(with_cache, without)) < 1e-4


def test_multi_token_labels(make_backend):
    probs = make_backend(["-1", "0", "1"]).probs(PROMPT)
    assert len(probs) == 3 and abs(sum(probs) - 1) < 1e-6


def test_chat_prompt(make_backend):
    b = make_backend(["1", "2", "3"])
    if not b.tokenizer.chat_template:
        pytest.skip("tiny model has no chat template")
    probs = b.probs([{"role": "user", "content": "Rate spoon 1-3."}])
    assert abs(sum(probs) - 1) < 1e-6


PROMPTS = [START + f"\n\nItem: {w}\nRating:" for w in ("spoon", "a much longer item description here", "x", "idea")]


@pytest.mark.parametrize("labels", [["1", "2", "3"], ["-1", "0", "1"]])
@pytest.mark.parametrize("use_cache", [False, True])
def test_batched_equals_one_at_a_time(make_backend, labels, use_cache):
    # prompts of different lengths -> left padding; multi-token labels -> extra prefix sequences in the batch
    b = make_backend(labels, cache_start=START if use_cache else None)
    b.batch_size = 8
    batched = b.probs_batch(PROMPTS)
    b.batch_size = 1
    single = [b.probs(p) for p in PROMPTS]
    assert max(abs(x - y) for bs, ss in zip(batched, single) for x, y in zip(bs, ss)) < 1e-5


def test_log_line_has_one_step_per_label_prefix(make_backend, caplog):
    import logging
    from choicellm.backends.base import label_prefixes, plan_label_tokens
    caplog.set_level(logging.INFO)
    b = make_backend(["-1", "0", "1"])
    b.probs(PROMPT)
    _, labels_tokenized = plan_label_tokens(b.encode, PROMPT, b.labels, space=True)
    n_prefixes = len(label_prefixes(tuple(tuple(t) for t in labels_tokenized)))
    line = [r.message for r in caplog.records if r.message.startswith("...")][-1]
    assert line.startswith("...'") and len(line.split(" | ")) == n_prefixes


def test_several_cached_prompt_starts_match_no_cache(make_backend):
    # multi-label: one prompt start per category; prompts of both kinds in one batch
    start_a = "Rate concreteness from 1 to 3.\n\nItem: sun\nRating: 3"
    start_b = "Rate how positive, from 1 to 3.\n\nItem: joy\nRating: 3"
    prompts = [f"{start}\n\nItem: {w}\nRating:" for w in ("spoon", "idea") for start in (start_a, start_b)]
    b = make_backend(["1", "2", "3"])
    from choicellm.backends.hf import create_cache
    b.caches = [create_cache(b.model, b.tokenizer, start) for start in (start_a, start_b)]
    b._best_cache.cache_clear()
    with_caches = b.probs_batch(prompts)
    b.caches = []
    without = b.probs_batch(prompts)
    assert max(abs(x - y) for ws, ns in zip(with_caches, without) for x, y in zip(ws, ns)) < 1e-4


def test_probs_iter_batches_similar_lengths_across_items_in_order(make_backend):
    # alternating short/long items: batches should pair short with short (less padding); results in input order
    b = make_backend(["1", "2", "3"], cache_start=START)
    b.batch_size = 2
    words = ["x", "a much longer item description here", "y", "another long item description, also long"]
    prompts = [START + f"\n\nItem: {w}\nRating:" for w in words]
    batches, last_logits = [], b.last_logits
    b.last_logits = lambda seqs: batches.append(sorted(len(s) for s in seqs)) or last_logits(seqs)
    out = list(b.probs_iter((p, None) for p in prompts))
    del b.last_logits
    assert all(max(lengths) - min(lengths) <= 2 for lengths in batches), batches
    single = [b.probs(p) for p in prompts]
    assert max(abs(x - y) for os, ss in zip(out, single) for x, y in zip(os, ss)) < 1e-5


def _max_difference(a, b):
    return max(abs(x - y) for xs, ys in zip(a, b) for x, y in zip(xs, ys))


def _oom_when(b, too_large):
    """Make last_logits raise a (simulated) GPU out-of-memory error when too_large(sequences)."""
    import torch
    attempts, last_logits = [], b.last_logits

    def failing(sequences):
        attempts.append(len(sequences))
        if too_large(sequences):
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return last_logits(sequences)
    b.last_logits = failing
    return attempts


def test_out_of_memory_splits_batches_and_remembers_the_size(make_backend, caplog):
    b = make_backend(["-1", "0", "1"], cache_start=START)
    b.batch_size = 8
    expected = b.probs_batch(PROMPTS)
    attempts = _oom_when(b, lambda seqs: len(seqs) > 2)
    assert _max_difference(b.probs_batch(PROMPTS), expected) < 1e-5
    assert "Out of memory on a batch of" in caplog.text and b.n_oom == 2   # 8 -> 4 -> 2
    attempts.clear()
    assert _max_difference(b.probs_batch(PROMPTS), expected) < 1e-5
    assert max(attempts) <= 2 and b.n_oom == 2   # split right away now
    del b.last_logits


def test_item_out_of_memory_even_alone_stops_or_is_skipped(make_backend):
    from choicellm.backends.base import ItemTooLarge
    b = make_backend(["1", "2", "3"], cache_start=START)
    longest = max(len(b.encode(p)) for p in PROMPTS)
    _oom_when(b, lambda seqs: max(map(len, seqs)) >= longest)
    with pytest.raises(ItemTooLarge):
        b.probs_batch(PROMPTS)
    b.skip_oom = True
    out = b.probs_batch(PROMPTS)
    assert out[1] is None and all(abs(sum(p) - 1) < 1e-6 for i, p in enumerate(out) if i != 1)
    assert b.stats()['skipped_oom'] == 1
    del b.last_logits


def test_compressed_tensors_models_are_decompressed_right_away_or_fail_clearly():
    import torch
    from choicellm.backends.hf import decompress_now, decompressed_on_first_forward
    assert decompressed_on_first_forward({'quant_method': 'compressed-tensors', 'format': 'pack-quantized'})
    assert not decompressed_on_first_forward({'quant_method': 'compressed-tensors', 'format': 'dense'})
    assert not decompressed_on_first_forward({'quant_method': 'bitsandbytes', 'load_in_4bit': True})

    calls = []
    decompress_now(lambda **kwargs: calls.append(kwargs), 'some/model')
    assert len(calls) == 1 and calls[0]['input_ids'].shape == (1, 1)

    def out_of_memory(**kwargs):
        raise torch.OutOfMemoryError('CUDA out of memory. Tried to allocate 222.00 MiB.')
    with pytest.raises(SystemExit, match='Out of memory decompressing some/model.*vLLM'):
        decompress_now(out_of_memory, 'some/model')
