import math

from oattt.llm.openai_server import OpenAIServerBackend, _first_token_safe, match_option
from oattt.llm.qwen3 import add_no_think, strip_think


def test_strip_think():
    assert strip_think("<think>\n\n</think>\n\nAction: look") == "Action: look"
    assert strip_think("<think>long reasoning cut off") == ""
    assert strip_think("Action: look") == "Action: look"


def test_no_think():
    m = add_no_think([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}])
    assert m[1]["content"].endswith("/no_think") and m[0]["content"] == "s"


def test_match_option():
    opts = [str(i) for i in range(1, 15)]
    assert match_option("12", opts) == "12"
    assert match_option("Step 12 was the mistake", opts) == "12"
    assert match_option("Yes.", ["yes", "no"]) == "yes"
    assert match_option("maybe", ["yes", "no"]) is None


def test_first_token_safe():
    assert _first_token_safe(["yes", "no"])
    assert not _first_token_safe([str(i) for i in range(1, 12)])


def make_backend(monkeypatch, responses):
    cfg = {"llm": {"enable_thinking": False, "openai_server": {
        "base_url": "http://x/v1", "model": "qwen3-8b", "supports_logprobs": True,
        "choice_method": "auto", "choice_samples": 4}}}
    b = OpenAIServerBackend(cfg)
    calls = []

    def fake(messages, max_tokens=256, temperature=0.0, seed=None, logprobs=False, top_logprobs=0):
        calls.append(dict(logprobs=logprobs, seed=seed))
        return responses(logprobs, seed)
    monkeypatch.setattr(b, "raw_chat", fake)
    return b, calls


def test_first_token_choice(monkeypatch):
    def resp(lp, seed):
        return {"choices": [{"message": {"content": "yes"}, "logprobs": {"content": [{"token": "yes",
                "logprob": math.log(0.6), "top_logprobs": [{"token": "yes", "logprob": math.log(0.6)},
                                                           {"token": "no", "logprob": math.log(0.2)}]}]}}]}
    b, calls = make_backend(monkeypatch, resp)
    out = b.choice_logprobs([{"role": "user", "content": "q"}], ["yes", "no"])
    assert math.exp(out["yes"]) == __import__("pytest").approx(0.75)
    assert calls[0]["logprobs"]


def test_sample_choice(monkeypatch):
    answers = {1000: "3", 1001: "3", 1002: "Step 2", 1003: "3"}
    def resp(lp, seed):
        return {"choices": [{"message": {"content": answers[seed]}}]}
    b, calls = make_backend(monkeypatch, resp)
    opts = [str(i) for i in range(1, 13)]          # multi-digit -> sampling path
    out = b.choice_logprobs([{"role": "user", "content": "q"}], opts)
    p = {k: math.exp(v) for k, v in out.items()}
    assert p["3"] > p["2"] > p["1"] and abs(sum(p.values()) - 1) < 1e-9
    assert len(calls) == 4 and not any(c["logprobs"] for c in calls)
