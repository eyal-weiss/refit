"""The Antigravity (Gemini) backend: command line, JSON parsing, and failures that the retry loop must see."""
import json
import subprocess

import pytest

from advevolve.designer import llm
from advevolve.designer.llm import AntigravityCLIClient, make_client

FULL = lambda: {"weekly": 1.0, "five_hour": 1.0}


class Done:
    def __init__(self, payload, returncode=0):
        self.stdout = json.dumps(payload).encode()
        self.stderr = b""
        self.returncode = returncode


def test_parses_response_and_usage(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen["cmd"], seen["cwd"] = cmd, kw["cwd"]
        return Done({"status": "SUCCESS", "response": "```python\ndef f():\n    pass\n```",
                     "conversation_id": "c1", "usage": {"input_tokens": 12, "output_tokens": 3, "thinking_tokens": 4}})

    monkeypatch.setattr(subprocess, "run", run)
    c = AntigravityCLIClient(quota=FULL).complete("SYSTEM", "USER")
    assert "def f()" in c.text and c.model == "gemini-4-neon-high"
    assert c.usage["input"] == 12 and c.usage["thinking"] == 4 and c.usage["conversation"] == "c1"
    cmd = seen["cmd"]
    assert cmd[:2] == ["agy", "-p"] and cmd[2] == "SYSTEM\n\nUSER"
    assert "--sandbox" in cmd and cmd[cmd.index("--model") + 1] == "gemini-4-neon-high"


@pytest.mark.parametrize("payload, code", [({"status": "ERROR", "response": "x"}, 0),
                                           ({"status": "SUCCESS", "response": "  "}, 0),
                                           ({"status": "SUCCESS", "response": "x"}, 1)])
def test_failures_raise(monkeypatch, payload, code):
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: Done(payload, code))
    with pytest.raises(RuntimeError):
        AntigravityCLIClient(quota=FULL).complete("s", "u")


def test_make_client_spec():
    c = make_client("agy:gemini-4-neon-medium")
    assert isinstance(c, AntigravityCLIClient) and c.model == "gemini-4-neon-medium"


class Out:
    def __init__(self, text):
        self.stdout, self.stderr, self.returncode = text.encode(), b"", 0


def test_quota_parsing(monkeypatch):
    text = ("Gemini Models\tWeekly Limit Remaining\t98%\t2026-12-03T07:05:27Z\n"
            "Gemini Models\tFive Hour Limit Remaining\t94%\t2026-11-26T12:05:27Z\n"
            "Claude and GPT models\tWeekly Limit Remaining\t100%\t1970-01-01T00:00:00Z\n")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: Out(text))
    assert llm.gemini_quota() == {"weekly": 0.98, "five_hour": 0.94}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: Out("Error: not logged in\n"))
    assert llm.gemini_quota() is None


def test_quota_guard_waits_below_the_floors(monkeypatch):
    readings = iter([{"weekly": 0.29, "five_hour": 0.9}, None, {"weekly": 0.6, "five_hour": 0.05},
                     {"weekly": 0.6, "five_hour": 0.5}])
    slept, calls = [], []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: calls.append(cmd) or Done({"status": "SUCCESS", "response": "ok"}))
    c = AntigravityCLIClient(quota=lambda: next(readings), sleep=slept.append, weekly_floor=0.30, five_hour_floor=0.10)
    assert c.complete("s", "u").text == "ok"
    assert slept == [600, 600, 600] and len(calls) == 1      # three waits, then exactly one model call


def test_quota_floors_from_environment(monkeypatch):
    monkeypatch.setenv("ADVEVOLVE_GEMINI_WEEKLY_FLOOR", "0.4")
    c = AntigravityCLIClient(quota=FULL)
    assert c.weekly_floor == 0.4 and c.five_hour_floor == 0.10
