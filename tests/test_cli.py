from choicellm.backends.base import probs_batch
from choicellm.cli import _chunks


def test_chunks():
    assert list(_chunks(iter(range(5)), 2)) == [[0, 1], [2, 3], [4]]
    assert list(_chunks([], 3)) == []


def test_probs_batch_falls_back_to_probs_for_simple_backends():
    class OnlyProbs:
        def probs(self, prompt):
            return [len(prompt)]

    assert probs_batch(OnlyProbs(), ["a", "bb"]) == [[1], [2]]
