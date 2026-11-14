"""Pure logit/probability maths -- no torch needed."""
import math

from choicellm.backends.base import Backend, label_logprobs, label_prefixes, softmax


def test_softmax_sums_to_one():
    out = softmax([1.0, 2.0, 3.0])
    assert abs(sum(out) - 1.0) < 1e-12
    assert out[2] > out[1] > out[0]


def test_softmax_is_shift_invariant():
    a = softmax([0.0, 1.0, 2.0])
    b = softmax([10.0, 11.0, 12.0])
    assert all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def test_label_prefixes_single_tokens():
    assert label_prefixes(((2,), (3,))) == [((), [0, 1], [2, 3])]


def lookup(table):
    """A stub for logprobs_after: full-vocabulary probabilities per prefix, from a table."""
    def logprobs_after(prefix, candidates):
        return {t: math.log(table[tuple(prefix)][t]) for t in candidates if t in table[tuple(prefix)]}
    return logprobs_after


def test_label_prefixes_multi_token():
    # 'con' 'crete' / 'con' 'ceptual' / 'abstract'
    assert label_prefixes(((1, 2), (1, 3), (4,))) == [((), [0, 1, 2], [1, 1, 4]), ((1,), [0, 1], [2, 3])]


def test_single_token_labels_are_their_token_logprobs():
    out = label_logprobs([[5], [6], [7]], lookup({(): {5: 0.2, 6: 0.3, 7: 0.4}}))   # 0.1 elsewhere in the vocab
    assert [round(math.exp(x), 9) for x in out] == [0.2, 0.3, 0.4]


def test_multi_token_label_multiplies_full_vocab_probs():
    # label 0 = tokens (1, 2); label 1 = token (3,). After 1, token 2 has only 0.5: the rest of the vocab
    # is *not* renormalized away (the old per-step renormalization would have given label 0 0.4 * 1.0).
    out = label_logprobs([[1, 2], [3]], lookup({(): {1: 0.4, 3: 0.6}, (1,): {2: 0.5}}))
    assert math.isclose(math.exp(out[0]), 0.4 * 0.5) and math.isclose(math.exp(out[1]), 0.6)


def test_label_that_is_a_prefix_of_another_gets_the_not_continuing_mass():
    # scale 1..10 with digit tokens: '1' = (1,), '10' = (1, 0), '2' = (2,)
    out = label_logprobs([[1], [1, 0], [2]], lookup({(): {1: 0.5, 2: 0.3}, (1,): {0: 0.2}}))
    p1, p10, p2 = (math.exp(x) for x in out)
    assert math.isclose(p1, 0.5 * 0.8) and math.isclose(p10, 0.5 * 0.2) and math.isclose(p2, 0.3)


def test_missing_tokens_count_as_very_unlikely():
    out = softmax(label_logprobs([[1], [2]], lookup({(): {1: 0.5}})))
    assert out[0] > 0.999


def test_fake_backend_satisfies_protocol():
    class Fake:
        def probs(self, prompt):
            return [1.0]

    assert isinstance(Fake(), Backend)


# --- anticipating the label tokenization ----------------------------------------------------------

from choicellm.backends.base import logsumexp, needs_space, plan_label_tokens  # noqa: E402


def make_encoder(vocab):
    """Greedy longest-match tokenizer over a toy vocabulary (string -> id)."""
    def encode(text):
        ids, i = [], 0
        while i < len(text):
            piece = max((p for p in vocab if text.startswith(p, i)), key=len)
            ids.append(vocab[piece])
            i += len(piece)
        return ids
    return encode


CHARS = {c: ord(c) for c in 'Rating: \n'}


def test_logsumexp():
    import math
    assert abs(logsumexp([math.log(0.2), math.log(0.3)]) - math.log(0.5)) < 1e-12


def test_needs_space():
    assert needs_space('Rating:')
    assert not needs_space('Rating: ')
    assert not needs_space('Rating:\n')
    assert not needs_space([{'role': 'user', 'content': 'x'}])


def test_plan_uses_merged_space_label_tokens():
    # Llama-3-like for letters: ' A' is a single token
    encode = make_encoder({**CHARS, 'A': 1, 'B': 2, ' A': 11, ' B': 12})
    assert plan_label_tokens(encode, 'Rating:', ['A', 'B'], space=True) == ([], [[11], [12]])


def test_plan_moves_separate_space_into_prompt():
    # Qwen-like for digits: no ' 3' token, so ' ' goes to the prompt and '3' is scored
    encode = make_encoder({**CHARS, '1': 1, '2': 2})
    assert plan_label_tokens(encode, 'Rating:', ['1', '2'], space=True) == ([ord(' ')], [[1], [2]])


def test_plan_chat_no_space():
    encode = make_encoder({**CHARS, 'A': 1, 'B': 2, ' A': 11, ' B': 12})
    assert plan_label_tokens(encode, '\n', ['A', 'B'], space=False) == ([], [[1], [2]])


def test_plan_multi_token_labels_keep_one_token_each():
    # '-1', '0', '1': no common prefix beyond the space
    encode = make_encoder({**CHARS, '-': 3, '0': 4, '1': 5})
    assert plan_label_tokens(encode, ':', ['-1', '0', '1'], space=True) == ([ord(' ')], [[3, 5], [4], [5]])


def test_plan_keeps_overlapping_labels_and_shares_the_space():
    encode = make_encoder({**CHARS, '1': 1, '0': 0})
    assert plan_label_tokens(encode, ':', ['1', '10'], space=True) == ([ord(' ')], [[1], [1, 0]])


def test_plan_moves_shared_first_token_of_names_into_prompt():
    # 'concrete' / 'conceptual' share ' con': a constant factor for both labels, so it goes to the prompt
    encode = make_encoder({**CHARS, ' con': 5, 'crete': 6, 'ceptual': 7})
    assert plan_label_tokens(encode, ':', ['concrete', 'conceptual'], space=True) == ([5], [[6], [7]])
