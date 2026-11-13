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
    assert cached.cache is not None
    with_cache = cached.probs(PROMPT)
    cached.cache = None
    without = cached.probs(PROMPT)
    assert max(abs(a - b) for a, b in zip(with_cache, without)) < 1e-4


def test_cache_that_is_not_a_prefix_is_partially_used(make_backend):
    b = make_backend(["1", "2", "3"], cache_start=START + " (but this part differs)")
    with_cache = b.probs(PROMPT)
    b.cache = None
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
