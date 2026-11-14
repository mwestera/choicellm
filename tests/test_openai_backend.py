import math
import types

import pytest

pytest.importorskip("openai")
pytest.importorskip("tiktoken")

from choicellm.backends.openai import OpenAICompatibleBackend, _Tokenizer, parse_completion_top_logprobs

ns = types.SimpleNamespace


def _fake_chat_completion(top):
    content0 = ns(top_logprobs=[ns(token=t, logprob=lp) for t, lp in top])
    return ns(choices=[ns(logprobs=ns(content=[content0]), message=ns(content="x"))])


def _fake_llamacpp_completion(top):
    content = [{'token': top[0][0], 'logprob': top[0][1],
                'top_logprobs': [{'token': t, 'logprob': lp} for t, lp in top]}]
    return ns(choices=[ns(logprobs=ns(content=content), text=top[0][0])])


class Recorder:
    """Stands in for client.chat.completions / client.completions; returns canned responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return self.responses.pop(0)


def _backend(labels, model="gpt-4o", **kw):
    return OpenAICompatibleBackend(model, labels, api_key="dummy", **kw)


def _local(labels=("1", "2")):
    """A backend for a self-hosted server whose tokenizer can't be found (e.g. a .gguf name)."""
    return OpenAICompatibleBackend("some.gguf", list(labels), base_url="http://localhost:1/v1", api_key="x")


def test_openai_model_gets_tiktoken_tokenizer():
    b = _backend([" 1", " 2", " 3"])
    assert b.labels == ["1", "2", "3"]
    assert b.tokenizer is not None


def test_unresolvable_model_has_no_tokenizer():
    assert _local().tokenizer is None


def test_probs_reads_top_logprobs_and_softmaxes():
    b = _backend([" a", " b"])
    # with logit_bias on, the API logprobs come back shifted by +LOGIT_BIAS; the backend subtracts it back
    chat = Recorder(_fake_chat_completion([("a", -1.0 + b.LOGIT_BIAS), ("b", -2.0 + b.LOGIT_BIAS)]))
    b.client = ns(chat=ns(completions=chat))
    probs = b.probs([{"role": "user", "content": "pick"}])
    assert abs(sum(probs) - 1.0) < 1e-9
    assert probs[0] > probs[1]
    kw = chat.calls[0]
    assert kw["top_logprobs"] == 20   # genuine OpenAI: start at its chat maximum
    assert sorted(kw["logit_bias"]) == sorted(b.tokenizer.encode("a") + b.tokenizer.encode("b"))
    assert "chat_template_kwargs" not in kw and "extra_body" not in kw   # genuine OpenAI: no custom fields


def _toy_tokenizer(vocab):
    from test_base import make_encoder
    inverse = {i: p for p, i in vocab.items()}
    return _Tokenizer(make_encoder(vocab), inverse.__getitem__)


CHARS = {c: ord(c) for c in "Rating: "}


def test_planned_completion_appends_space_when_tokenizer_splits_it():
    b = _local()
    b.tokenizer = _toy_tokenizer({**CHARS, "1": 1, "2": 2})   # Qwen-like: no ' 1' token
    comp = Recorder(_fake_llamacpp_completion([("2", math.log(0.6) + 10), ("1", math.log(0.2) + 10)]))
    b.client = ns(completions=comp)
    probs = b.probs("Rating:")
    assert len(comp.calls) == 1
    assert comp.calls[0]["prompt"] == "Rating: "
    assert comp.calls[0]["logit_bias"] == {1: 10, 2: 10}
    assert abs(probs[1] - 0.75) < 1e-9


def test_planned_completion_uses_merged_space_token():
    b = _local(["A", "B"])
    b.tokenizer = _toy_tokenizer({**CHARS, "A": 1, "B": 2, " A": 11, " B": 12})   # Llama-3-like letters
    comp = Recorder(_fake_llamacpp_completion([(" A", -0.5 + 10), (" B", -1.0 + 10), ("A", -9.0)]))
    b.client = ns(completions=comp)
    probs = b.probs("Rating:")
    assert comp.calls[0]["prompt"] == "Rating:"
    assert comp.calls[0]["logit_bias"] == {11: 10, 12: 10}
    assert probs[0] > probs[1]


def test_planned_multi_token_labels_are_rejected():
    b = _local(["-1", "1"])
    b.tokenizer = _toy_tokenizer({**CHARS, "-": 3, "1": 1})
    with pytest.raises(ValueError, match="single tokens"):
        b.probs("Rating:")


def test_unplanned_spaced_and_bare_tokens_are_summed():
    b = _local()
    chat = Recorder(_fake_chat_completion([("1", math.log(0.3)), (" 1", math.log(0.3)), ("2", math.log(0.4))]))
    b.client = ns(chat=ns(completions=chat))
    probs = b.probs([{"role": "user", "content": "pick"}])
    assert abs(probs[0] - 0.6) < 1e-9 and abs(probs[1] - 0.4) < 1e-9
    assert "logit_bias" not in chat.calls[0]


def test_self_hosted_server_disables_thinking_via_extra_body():
    b = _local()
    chat = Recorder(_fake_chat_completion([("1", -0.1), ("2", -2.0)]))
    b.client = ns(chat=ns(completions=chat))
    b.probs([{"role": "user", "content": "pick"}])
    assert chat.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_unplanned_completions_follow_up_on_separate_space_token():
    # no tokenizer; base model continuing 'Rating:' wants ' ' first (Qwen-style digit tokenization)
    b = _local()
    first = _fake_llamacpp_completion([(" ", math.log(0.8)), ("1", math.log(0.1)), ("\n", math.log(0.1))])
    second = _fake_llamacpp_completion([("2", math.log(0.6)), ("1", math.log(0.2)), ("0", math.log(0.2))])
    comp = Recorder(first, second)
    b.client = ns(completions=comp)
    probs = b.probs("Rating:")
    assert [c["prompt"] for c in comp.calls] == ["Rating:", "Rating: "]
    # P(1) = 0.1 + 0.8 * 0.25 ; P(2) = 0.8 * 0.75   (P(label | ' ') renormalized over the labels)
    p1, p2 = 0.1 + 0.8 * 0.25, 0.8 * 0.75
    assert abs(probs[0] - p1 / (p1 + p2)) < 1e-9


def test_unplanned_completions_no_follow_up_when_space_negligible():
    b = _local()
    comp = Recorder(_fake_llamacpp_completion([(" 1", -0.2), (" 2", -2.0), (" ", -12.0)]))
    b.client = ns(completions=comp)
    probs = b.probs("Rating:")
    assert len(comp.calls) == 1 and probs[0] > probs[1]


def test_no_labels_found_warns_and_is_uniform(caplog):
    b = _local()
    b.client = ns(chat=ns(completions=Recorder(_fake_chat_completion([("Sure", -0.1)]))))
    assert b.probs([{"role": "user", "content": "pick"}]) == [0.5, 0.5]
    assert "None of the labels" in caplog.text


def test_parse_completion_logprobs_openai_legacy_format():
    lp = ns(top_logprobs=[{" 1": -0.5, " 2": -1.0}])
    assert parse_completion_top_logprobs(lp) == [(" 1", -0.5), (" 2", -1.0)]


def test_parse_completion_logprobs_real_client_object_llamacpp():
    from openai.types.completion_choice import Logprobs
    lp = Logprobs.model_validate({'content': [{'token': ' 1', 'logprob': -0.1,
                                               'top_logprobs': [{'token': ' 1', 'logprob': -0.1}]}]})
    assert parse_completion_top_logprobs(lp) == [(' 1', -0.1)]


def test_top_logprobs_steps_down_while_refused():
    from openai import BadRequestError

    b = _local()
    assert b.top_logprobs == b.TOP_LOGPROBS_SELF_HOSTED
    refusal = BadRequestError.__new__(BadRequestError)   # skip the constructor: its HTTP-response type varies by version
    Exception.__init__(refusal, 'max_logprobs exceeded')

    class Refusing(Recorder):
        def create(self, **kw):
            if kw['top_logprobs'] > 5:
                self.calls.append(kw)
                raise refusal
            return super().create(**kw)

    chat = Refusing(_fake_chat_completion([("1", -0.1), ("2", -2.0)]), _fake_chat_completion([("1", -0.1)]))
    b.client = ns(chat=ns(completions=chat))
    b.probs([{"role": "user", "content": "pick"}])
    b.probs([{"role": "user", "content": "pick"}])
    assert [c['top_logprobs'] for c in chat.calls] == [1000, 20, 5, 5]   # stepped down, then remembered


def test_probs_batch_is_concurrent_and_keeps_order():
    import threading
    import time

    b = _local(["1", "2"])
    active, peak, lock = [0], [0], threading.Lock()

    class Slow:
        def create(self, **kw):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            word = kw["messages"][-1]["content"]
            time.sleep(0.05 if word == "first" else 0.01)   # the first request finishes last
            with lock:
                active[0] -= 1
            top = [("1", -0.1), ("2", -3.0)] if word == "first" else [("2", -0.1), ("1", -3.0)]
            return _fake_chat_completion(top)

    b.client = ns(chat=ns(completions=Slow()))
    out = b.probs_batch([[{"role": "user", "content": w}] for w in ["first", "b", "c", "d"]])
    assert out[0][0] > out[0][1] and all(p[1] > p[0] for p in out[1:])   # results in input order
    assert peak[0] > 1                                                  # requests overlapped


def _fake_llamacpp_server(monkeypatch, vocab):
    """Patch the HTTP calls to /tokenize and /detokenize with a llama.cpp-style toy server."""
    from test_base import make_encoder
    import choicellm.backends.openai as api
    encode, inverse = make_encoder(vocab), {i: p for p, i in vocab.items()}

    def post(url, payload, api_key=None, timeout=10):
        if url.endswith('/tokenize') and 'content' in payload:
            return {'tokens': encode(payload['content'])}
        if url.endswith('/detokenize'):
            return {'content': ''.join(inverse[i] for i in payload['tokens'])}
        raise OSError('404')   # e.g. the vLLM-format probe

    monkeypatch.setattr(api, '_post_json', post)


def test_tokenizer_from_llamacpp_server_for_alias_model_name(monkeypatch):
    _fake_llamacpp_server(monkeypatch, {**CHARS, "a": 97, "1": 1, "2": 2})
    b = OpenAICompatibleBackend("my-alias", ["1", "2"], base_url="http://localhost:8080/v1", api_key="x")
    assert b.tokenizer is not None
    comp = Recorder(_fake_llamacpp_completion([("2", math.log(0.6)), ("1", math.log(0.2))]))
    b.client = ns(completions=comp)
    b.probs("Rating:")
    assert comp.calls[0]["prompt"] == "Rating: "            # space anticipated via the server's tokenizer
    assert comp.calls[0]["logit_bias"] == {1: 10, 2: 10}


def test_log_line_shows_all_steps(caplog):
    import logging
    caplog.set_level(logging.INFO)
    b = _local()
    first = _fake_llamacpp_completion([(" ", math.log(0.8)), ("1", math.log(0.1))])
    second = _fake_llamacpp_completion([("2", math.log(0.6)), ("1", math.log(0.2))])
    b.client = ns(completions=Recorder(first, second))
    b.probs("Word: hammer\nRating:")
    line = [r.message for r in caplog.records if r.message.startswith('...')][-1]
    assert line == "...'Word: hammer\\nRating:' -> ' ' 0.80, '1' 0.10 | +' ' -> '2' 0.60, '1' 0.20"
