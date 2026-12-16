"""The OpenRouter backend (open-weight models, e.g. DeepSeek V4 Flash): request body, routing pins, response and
usage parsing, failures, the spec string, and that the key never leaks. No network: urlopen is replaced."""
import io
import json
import urllib.error

import pytest

from advevolve.designer import llm
from advevolve.designer.llm import OpenRouterClient, make_client

KEY = "sk-or-test-not-a-real-key"


class Resp:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps(self.payload).encode()


def fake(payload, seen):
    def urlopen(req, timeout):
        seen.update(url=req.full_url, headers=dict(req.header_items()), body=json.loads(req.data), timeout=timeout)
        return Resp(payload)
    return urlopen


OK = {"id": "gen-1", "model": "deepseek/deepseek-v4-flash-0731",
      "choices": [{"message": {"content": "```python\ndef f():\n    pass\n```", "reasoning": "long thoughts"},
                   "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 18000, "completion_tokens": 25000, "cost": 0.0123,
                "completion_tokens_details": {"reasoning_tokens": 20000},
                "prompt_tokens_details": {"cached_tokens": 100}},
      "openrouter_metadata": {"endpoints": {"available": [{"provider": "Fireworks"},
                                                          {"provider": "DeepInfra", "selected": True}]}}}


def test_request_and_parsing():
    seen = {}
    c = OpenRouterClient("deepseek/deepseek-v4-flash-0731", effort="high", provider="deepinfra", quant="fp8",
                         key=KEY, urlopen=fake(OK, seen)).complete("SYSTEM", "USER")
    b = seen["body"]
    assert seen["url"] == llm.OPENROUTER_URL and seen["headers"]["Authorization"] == f"Bearer {KEY}"
    assert b["model"] == "deepseek/deepseek-v4-flash-0731" and b["reasoning"] == {"effort": "high"}
    assert b["messages"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "USER"}]
    assert b["provider"] == {"data_collection": "deny", "require_parameters": True, "order": ["deepinfra"],
                             "allow_fallbacks": False, "quantizations": ["fp8"]}
    assert "seed" not in b and "temperature" not in b and "max_tokens" not in b
    assert "def f()" in c.text and c.model == "deepseek/deepseek-v4-flash-0731"
    assert c.usage["input"] == 18000 and c.usage["output"] == 25000 and c.usage["thinking"] == 20000
    assert c.usage["cost_usd"] == 0.0123 and c.usage["provider"] == "DeepInfra" and c.usage["generation"] == "gen-1"


def test_defaults_route_without_data_collection():
    seen = {}
    OpenRouterClient(key=KEY, urlopen=fake(OK, seen)).complete("s", "u")
    assert seen["body"]["provider"] == {"data_collection": "deny", "require_parameters": True}
    assert seen["body"]["model"] == "deepseek/deepseek-v4-flash"


@pytest.mark.parametrize("payload", [
    {"error": {"code": 402, "message": "insufficient credits"}},
    {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]},
    {"choices": []},
])
def test_failures_raise(payload):
    with pytest.raises(RuntimeError):
        OpenRouterClient(key=KEY, urlopen=fake(payload, {})).complete("s", "u")


def test_http_error_raises_without_the_key():
    def urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"error":"bad key"}'))
    with pytest.raises(RuntimeError) as e:
        OpenRouterClient(key=KEY, urlopen=urlopen).complete("s", "u")
    assert "401" in str(e.value) and KEY not in str(e.value)


def test_missing_key_fails_at_construction(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(llm, "OPENROUTER_KEY_FILE", str(tmp_path / "none"))
    with pytest.raises(RuntimeError, match="no OpenRouter key"):
        OpenRouterClient()


def test_key_file_and_repr(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    f = tmp_path / "key"
    f.write_text(KEY + "\n")
    monkeypatch.setattr(llm, "OPENROUTER_KEY_FILE", str(f))
    c = OpenRouterClient()
    assert c._key == KEY and KEY not in repr(c) and KEY not in str(vars(c).get("model"))


def test_make_client_spec(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    c = make_client("openrouter:deepseek/deepseek-v4-flash-0731?effort=medium&provider=deepinfra,fireworks&zdr=1"
                    "&temperature=0.6")
    assert isinstance(c, OpenRouterClient) and c.model == "deepseek/deepseek-v4-flash-0731"
    assert c.effort == "medium" and c.provider == ["deepinfra", "fireworks"] and c.zdr and c.temperature == 0.6
    assert make_client("openrouter:").model == "deepseek/deepseek-v4-flash"
    with pytest.raises(ValueError):
        make_client("openrouter:deepseek/deepseek-v4-flash?seed=1")
