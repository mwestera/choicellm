import math
import types

import pytest

pytest.importorskip("openai")
pytest.importorskip("tiktoken")

import choicellm.backends.openai as api  # noqa: E402
from choicellm.backends.openai import OpenAICompatibleBackend, _unbias, parse_completion_top_logprobs  # noqa: E402
from choicellm.backends.tokenizers import Tokenizer  # noqa: E402
from test_base import make_encoder  # noqa: E402

ns = types.SimpleNamespace
CHARS = {c: ord(c) for c in "Rating: \n"}
DIGITS = {**CHARS, "1": 1, "2": 2, "0": 0}   # Qwen-like: no ' 1' token


def toy_tokenizer(vocab):
    inverse = {i: p for p, i in vocab.items()}
    return Tokenizer(make_encoder(vocab), inverse.__getitem__)


def _fake_chat_completion(top):
    content0 = ns(top_logprobs=[ns(token=t, logprob=lp) for t, lp in top])
    return ns(choices=[ns(logprobs=ns(content=[content0]), message=ns(content="x"))])


def _fake_completion(top):
    """llama.cpp's /completions format (without token ids, so tokens are matched by text)."""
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


def _local(labels=("1", "2"), vocab=DIGITS, monkeypatch=None, **kw):
    """A backend for a self-hosted server, with a toy tokenizer."""
    original, original_wait = api.make_tokenizer, OpenAICompatibleBackend._wait_for_server
    api.make_tokenizer = lambda *a, **k: toy_tokenizer(vocab)
    OpenAICompatibleBackend._wait_for_server = lambda self, base_url: None
    try:
        return OpenAICompatibleBackend("some-model", list(labels), base_url="http://localhost:1/v1", api_key="x", **kw)
    finally:
        api.make_tokenizer, OpenAICompatibleBackend._wait_for_server = original, original_wait


def _openai(labels):
    return OpenAICompatibleBackend("gpt-4o", labels, api_key="dummy")


def test_openai_model_gets_tiktoken_tokenizer():
    b = _openai([" 1", " 2", " 3"])
    assert b.labels == ["1", "2", "3"] and b.tokenizer is not None and b.batch_size == 8


def test_no_tokenizer_is_a_clear_error(monkeypatch):
    monkeypatch.setattr(OpenAICompatibleBackend, '_wait_for_server', lambda self, base_url: None)
    with pytest.raises(ValueError, match="--tokenizer"):
        OpenAICompatibleBackend("not a real model", ["1", "2"], base_url="http://localhost:1/v1", api_key="x")


def test_openai_chat_uses_logit_bias_and_corrects_for_it():
    b = _openai(["a", "b"])
    e = math.exp(b.LOGIT_BIAS)
    z = 1 + (e - 1) * 0.3   # true probabilities a: 0.2, b: 0.1, biased by +LOGIT_BIAS
    chat = Recorder(_fake_chat_completion([("a", math.log(0.2 * e / z)), ("b", math.log(0.1 * e / z))]))
    b.client = ns(chat=ns(completions=chat))
    probs = b.probs([{"role": "user", "content": "pick"}])
    assert math.isclose(probs[0], 2 / 3)
    kw = chat.calls[0]
    assert kw["top_logprobs"] == 20 and sorted(kw["logit_bias"]) == sorted(b.tokenizer.encode("a") + b.tokenizer.encode("b"))
    assert "extra_body" not in kw   # genuine OpenAI: no custom fields


def test_unbias_recovers_true_logprobs():
    true = {1: 0.05, 2: 0.15}
    e = math.exp(10)
    z = 1 + (e - 1) * sum(true.values())
    recovered = _unbias({t: math.log(p * e / z) for t, p in true.items()}, 10)
    assert all(math.isclose(math.exp(recovered[t]), p, rel_tol=1e-9) for t, p in true.items())


def test_completion_appends_space_when_tokenizer_splits_it():
    b = _local()
    comp = Recorder(_fake_completion([("2", math.log(0.6)), ("1", math.log(0.2))]))
    b.client = ns(completions=comp)
    probs = b.probs("Rating:")
    assert [c["prompt"] for c in comp.calls] == ["Rating: "]
    assert "logit_bias" not in comp.calls[0]   # self-hosted: many top logprobs instead
    assert math.isclose(probs[1], 0.75)


def test_completion_uses_merged_space_token():
    b = _local(["A", "B"], vocab={**CHARS, "A": 1, "B": 2, " A": 11, " B": 12})   # Llama-3-like letters
    comp = Recorder(_fake_completion([(" A", -0.5), (" B", -1.0), ("A", -9.0)]))
    b.client = ns(completions=comp)
    assert b.probs("Rating:")[0] > 0.5 and comp.calls[0]["prompt"] == "Rating:"


def test_multi_token_labels_one_request_per_prefix():
    # scale 1..10 with digit tokens: requests after 'Rating: ' and after 'Rating: 1'
    b = _local(["1", "2", "10"])
    comp = Recorder(_fake_completion([("1", math.log(0.5)), ("2", math.log(0.3))]),
                    _fake_completion([("\n", math.log(0.7)), ("0", math.log(0.25))]))
    b.client = ns(completions=comp)
    probs = b.probs("Rating:")
    assert [c["prompt"] for c in comp.calls] == ["Rating: ", "Rating: 1"]
    p1, p2, p10 = 0.5 * 0.75, 0.3, 0.5 * 0.25   # '1' = '1' and then *not* '0'
    assert all(math.isclose(a, b_ / (p1 + p2 + p10)) for a, b_ in zip(probs, [p1, p2, p10]))


def test_labels_can_be_given_per_call():
    b = _local(["1", "2"])
    comp = Recorder(_fake_completion([("2", math.log(0.6)), ("1", math.log(0.2))]))
    b.client = ns(completions=comp)
    assert math.isclose(b.probs("Rating:", labels=["2", "1"])[0], 0.75)


def test_shared_first_token_goes_into_the_prompt():
    b = _local(["concrete", "conceptual"], vocab={**CHARS, " con": 5, "crete": 6, "ceptual": 7})
    comp = Recorder(_fake_completion([("crete", math.log(0.6)), ("ceptual", math.log(0.2))]))
    b.client = ns(completions=comp)
    assert math.isclose(b.probs("Rating:")[0], 0.75) and comp.calls[0]["prompt"] == "Rating: con"


def test_chat_multi_token_labels_prefill_the_reply_on_self_hosted_servers():
    b = _local(["concrete", "abstract"], vocab={**CHARS, "con": 5, "crete": 6, "abstract": 7})
    chat = Recorder(_fake_chat_completion([("con", math.log(0.6)), ("abstract", math.log(0.3))]),
                    _fake_chat_completion([("crete", math.log(0.9))]))
    b.client = ns(chat=ns(completions=chat))
    probs = b.probs([{"role": "user", "content": "Concrete or abstract?"}])
    assert chat.calls[1]["messages"][-1] == {"role": "assistant", "content": "con"}
    assert chat.calls[1]["extra_body"]["continue_final_message"] is True
    assert chat.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert math.isclose(probs[0], 0.6 * 0.9 / (0.6 * 0.9 + 0.3))


def test_openai_chat_rejects_labels_sharing_first_token():
    b = _openai(["concrete", "conceptual"])
    b.tokenizer = toy_tokenizer({**CHARS, "con": 5, "crete": 6, "ceptual": 7})
    b.client = ns(chat=ns(completions=Recorder()))
    with pytest.raises(ValueError, match="share their first token"):
        b.probs([{"role": "user", "content": "?"}])


def test_no_labels_found_warns_and_is_uniform(caplog):
    b = _local()
    b.client = ns(completions=Recorder(_fake_completion([("Sure", -0.1)])))
    assert b.probs("Rating:") == [0.5, 0.5] and "None of the labels" in caplog.text


def test_null_logprobs_are_skipped_and_all_null_is_a_clear_error():
    b = _local()
    b.client = ns(completions=Recorder(_fake_completion([("1", math.log(0.6)), ("x", None), ("2", math.log(0.2))]),
                                       _fake_completion([("!", None), ('"', None)])))
    assert math.isclose(b.probs("Rating: ")[0], 0.75)
    with pytest.raises(RuntimeError, match="no valid logprobs"):
        b.probs("Rating: ")


def test_top_logprobs_step_down_while_refused():
    from openai import BadRequestError
    b = _local()
    refusal = BadRequestError.__new__(BadRequestError)   # its HTTP-response type varies by openai version
    Exception.__init__(refusal, 'max_logprobs exceeded')

    class Refusing(Recorder):
        def create(self, **kw):
            if kw['logprobs'] > 5:
                self.calls.append(kw)
                raise refusal
            return super().create(**kw)

    comp = Refusing(_fake_completion([("1", -0.1)]), _fake_completion([("1", -0.1)]))
    b.client = ns(completions=comp)
    b.probs("Rating: ")
    b.probs("Rating: ")
    assert [c['logprobs'] for c in comp.calls] == [1000, 20, 5, 5]   # stepped down, then remembered


def test_unreachable_server_is_retried(monkeypatch):
    import openai
    monkeypatch.setattr('time.sleep', lambda s: None)
    b = _local()
    down = openai.APIConnectionError.__new__(openai.APIConnectionError)
    Exception.__init__(down, 'connection refused')

    class Flaky(Recorder):
        def create(self, **kw):
            if len(self.calls) < 2:
                self.calls.append(kw)
                raise down
            return super().create(**kw)

    comp = Flaky(_fake_completion([("1", -0.1)]))
    b.client = ns(completions=comp)
    assert b.probs("Rating: ")[0] > 0.5 and len(comp.calls) == 3


def test_parse_completion_logprobs_openai_legacy_format():
    lp = ns(top_logprobs=[{" 1": -0.5, " 2": -1.0}])
    assert parse_completion_top_logprobs(lp) == [(" 1", -0.5, None), (" 2", -1.0, None)]


def test_parse_completion_logprobs_real_client_object_llamacpp():
    from openai.types.completion_choice import Logprobs
    lp = Logprobs.model_validate({'content': [{'token': ' 1', 'logprob': -0.1,
                                               'top_logprobs': [{'id': 16, 'token': ' 1', 'logprob': -0.1}]}]})
    assert parse_completion_top_logprobs(lp) == [(' 1', -0.1, 16)]


def test_tokenizer_from_llamacpp_server_for_alias_model_name(monkeypatch):
    import choicellm.backends.tokenizers as tok
    vocab = {**DIGITS, "a": 97}
    encode, inverse = make_encoder(vocab), {i: p for p, i in vocab.items()}

    def post(url, payload, api_key=None, timeout=60, retry=True):
        if url.endswith('/tokenize') and 'content' in payload:
            return {'tokens': encode(payload['content'])}
        if url.endswith('/detokenize'):
            return {'content': ''.join(inverse[i] for i in payload['tokens'])}
        raise OSError('404')

    monkeypatch.setattr(tok, 'post_json', post)
    monkeypatch.setattr(OpenAICompatibleBackend, '_wait_for_server', lambda self, base_url: None)
    monkeypatch.setattr(tok, 'get_json', lambda url, api_key=None, timeout=10: {'total_slots': 4})
    b = OpenAICompatibleBackend("my-alias", ["1", "2"], base_url="http://localhost:8080/v1", api_key="x")
    assert b.batch_size == 6   # llama.cpp: its slots + 2
    comp = Recorder(_fake_completion([("2", math.log(0.6)), ("1", math.log(0.2))]))
    b.client = ns(completions=comp)
    b.probs("Rating:")
    assert comp.calls[0]["prompt"] == "Rating: "   # space anticipated via the server's tokenizer


def test_log_line_shows_all_steps(caplog):
    import logging
    caplog.set_level(logging.INFO)
    b = _local(["1", "10"])
    b.client = ns(completions=Recorder(_fake_completion([("1", math.log(0.8)), ("2", math.log(0.1))]),
                                       _fake_completion([("0", math.log(0.6)), ("\n", math.log(0.3))])))
    b.probs("Rating:\nRating:")
    line = [r.message for r in caplog.records if r.message.startswith('...')][-1]
    assert line == "...'Rating:\\nRating:' +' ' -> '1' 0.80, '2' 0.10 | +' 1' -> '0' 0.60, '\\n' 0.30"


def test_probs_iter_sends_requests_concurrently_in_order():
    import threading
    import time
    b = _local(batch_size=4)
    b.dispatcher.check = False
    active, peak, lock = [0], [0], threading.Lock()

    class Slow:
        def create(self, **kw):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.05 if kw["messages"][-1]["content"] == "first" else 0.01)
            with lock:
                active[0] -= 1
            top = [("1", -0.1), ("2", -3.0)] if kw["messages"][-1]["content"] == "first" else [("2", -0.1), ("1", -3.0)]
            return _fake_chat_completion(top)

    b.client = ns(chat=ns(completions=Slow()))
    out = list(b.probs_iter(([{"role": "user", "content": w}], None) for w in ["first", "b", "c", "d"]))
    assert out[0][0] > out[0][1] and all(p[1] > p[0] for p in out[1:]) and peak[0] > 1


def test_unreachable_server_at_startup_is_a_clear_error(monkeypatch):
    monkeypatch.setattr('time.sleep', lambda s: pytest.fail('should not wait when nothing listens'))
    with pytest.raises(SystemExit, match='Cannot reach the server'):
        OpenAICompatibleBackend("m", ["1", "2"], base_url="http://localhost:1/v1", api_key="x")


LETTERS = {**DIGITS, **{c: ord(c) for c in "CategoryABItmOh"}}


def test_slot_groups():
    assert api.slot_groups(2, 4) == [[0, 2], [1, 3]]
    assert api.slot_groups(3, 4) == [[0, 3], [1], [2]]
    assert api.slot_groups(5, 2) == [[0], [1], [0], [1], [0]]
    assert api.slot_groups(2, 1) is None


@pytest.mark.parametrize("pin", ["1", None])
def test_llamacpp_categories_are_pinned_to_their_own_slots_only_if_asked(monkeypatch, pin):
    monkeypatch.setattr(api, 'llamacpp_slots', lambda *a, **k: 4)
    if pin:
        monkeypatch.setenv('CHOICELLM_PIN_SLOTS', pin)
    else:
        monkeypatch.delenv('CHOICELLM_PIN_SLOTS', raising=False)
    b = _local(vocab=LETTERS, prompt_starts_for_cache=["Category A\n\n", "Category B\n\n"])
    comp = Recorder(*[_fake_completion([("1", math.log(0.5)), ("2", math.log(0.5))]) for _ in range(3)])
    b.client = ns(completions=comp)
    for prompt in ["Category A\n\nItem 1\nRating: ", "Category B\n\nItem 1\nRating: ", "Other\nRating: "]:
        b.probs(prompt)
    slots = [c["extra_body"].get("id_slot") for c in comp.calls]
    if pin:
        assert slots[0] in (0, 2) and slots[1] in (1, 3) and slots[2] is None
    else:
        assert slots == [None, None, None]
    assert b.stats()['slots_pinned'] == bool(pin)   # recorded in <output>.meta.json


def test_single_prompt_start_is_not_pinned(monkeypatch):
    monkeypatch.setattr(api, 'llamacpp_slots', lambda *a, **k: 4)
    monkeypatch.setenv('CHOICELLM_PIN_SLOTS', '1')
    b = _local(vocab=LETTERS, prompt_starts_for_cache=["Category A\n\n"])
    comp = Recorder(_fake_completion([("1", math.log(0.5)), ("2", math.log(0.5))]))
    b.client = ns(completions=comp)
    b.probs("Category A\n\nItem 1\nRating: ")
    assert "id_slot" not in comp.calls[0]["extra_body"]


def test_openai_chat_gets_prompt_cache_key_per_prompt_start():
    start_a = [{"role": "system", "content": "A"}]
    start_b = [{"role": "system", "content": "B"}]
    b = OpenAICompatibleBackend("gpt-4o", ["a", "b"], api_key="dummy", prompt_starts_for_cache=[start_a, start_b])
    chat = Recorder(*[_fake_chat_completion([("a", -1.0), ("b", -1.0)]) for _ in range(3)])
    b.client = ns(chat=ns(completions=chat))
    for start in (start_a, start_a, start_b):
        b.probs(start + [{"role": "user", "content": "item"}])
    keys = [c["prompt_cache_key"].rsplit("-", 1)[0] for c in chat.calls]
    assert keys[0] == keys[1] != keys[2]


def test_cached_prompt_tokens_are_counted():
    b = _local()
    response = _fake_completion([("1", math.log(0.5)), ("2", math.log(0.5))])
    response.model_extra = {"timings": {"cache_n": 90, "prompt_n": 10}}
    b.client = ns(completions=Recorder(response))
    b.probs("Rating: ")
    assert (b.stats()["prompt_tokens"], b.stats()["prompt_tokens_cached"]) == (100, 90)


def _bad_request(message):
    from openai import BadRequestError
    error = BadRequestError.__new__(BadRequestError)   # (see above)
    Exception.__init__(error, message)
    return error


class _RefusingLongPrompts(Recorder):
    def create(self, **kw):
        self.calls.append(kw)
        if len(kw['prompt']) > 20:
            raise _bad_request("Error code: 400 - {'error': {'code': 400, 'message': 'the request exceeds the "
                               "available context size, try increasing it', 'type': 'exceed_context_size_error'}}")
        return self.responses.pop(0)


@pytest.mark.parametrize('skip_oom', [False, True])
def test_prompt_too_long_for_the_server_stops_or_is_skipped_without_lowering_top_logprobs(skip_oom):
    from choicellm.backends.base import ItemTooLarge
    b = _local(skip_oom=skip_oom)
    b.client = ns(completions=_RefusingLongPrompts(_fake_completion([("1", -0.1)])))
    if skip_oom:
        assert b.probs("Rating: " * 4) is None and b.stats()['skipped_too_long'] == 1
    else:
        with pytest.raises(ItemTooLarge):
            b.probs("Rating: " * 4)
    assert b.top_logprobs == 1000
    assert b.probs("Rating: ")[0] > 0.5
