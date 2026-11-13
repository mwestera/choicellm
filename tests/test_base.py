"""Pure logit/probability maths -- no torch needed."""
from choicellm.backends.base import Backend, combine_label_probs, label_prefixes, softmax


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


def test_combine_single_token_labels():
    def prob_for_prefix(prefix, next_token_ids):
        table = {5: 0.2, 6: 0.3, 7: 0.5}
        return {t: table[t] for t in set(next_token_ids)}

    assert combine_label_probs([[5], [6], [7]], prob_for_prefix) == [0.2, 0.3, 0.5]


def test_combine_multi_token_label_multiplies_conditionals():
    # label 0 = tokens (1, 2); label 1 = token (3,)
    table = {(): {1: 0.4, 3: 0.6}, (1,): {2: 0.5}}

    def prob_for_prefix(prefix, next_token_ids):
        return {t: table[tuple(prefix)][t] for t in set(next_token_ids)}

    out = combine_label_probs([[1, 2], [3]], prob_for_prefix)
    assert out[0] == 0.4 * 0.5
    assert out[1] == 0.6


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


def test_plan_warns_on_prefix_ambiguity(caplog):
    encode = make_encoder({**CHARS, '1': 1, '0': 0})
    prefix, labels = plan_label_tokens(encode, ':', ['1', '10'], space=True)
    assert prefix == [ord(' ')] and labels == [[1], [1, 0]]
    assert 'token-prefix' in caplog.text
