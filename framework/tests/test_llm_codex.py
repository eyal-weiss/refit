"""The Codex backend: prompt on stdin, per-call usage and plan limits from the call's session file, the plan guard,
and the spec string. No Codex calls: subprocess.run is replaced and the session files are written here."""
import json
import os
import time
from types import SimpleNamespace

from advevolve.designer import llm
from advevolve.designer.llm import CodexCLIClient, codex_call_usage, codex_limits, codex_plan, make_client

WEEK = 10080


def token_count(used, window=WEEK, resets=None, secondary=None, inp=22933, cached=13696, out=13100, reasoning=10983):
    return {"timestamp": "<date>.909Z", "type": "event_msg", "payload": {
        "type": "token_count",
        "info": {"total_token_usage": {"input_tokens": inp, "cached_input_tokens": cached, "output_tokens": out,
                                       "reasoning_output_tokens": reasoning, "total_tokens": inp + out}},
        "rate_limits": {"primary": {"used_percent": used, "window_minutes": window,
                                    "resets_at": resets or time.time() + 86400},
                        "secondary": secondary, "plan_type": "sci"}}}


def write_session(root, cwd, events, name="rollout-x.jsonl", sid="sess-1"):
    d = os.path.join(root, time.strftime("%Y/%m/%d"))
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, name)
    with open(path, "w") as f:
        f.write(json.dumps({"type": "session_meta", "payload": {"id": sid, "cwd": cwd}}) + "\n")
        f.write(json.dumps({"type": "event_msg", "payload": {"type": "agent_message", "message": "hi"}}) + "\n")
        for e in events:
            f.write(json.dumps(e) + "\n")
    return path


def test_limits_weekly_and_five_hour():
    p = token_count(1.0, resets=111)["payload"]
    assert codex_limits(p) == {"weekly": 0.01, "weekly_resets_at": 111, "plan": "sci"}
    p = token_count(40.0, window=300, resets=5, secondary={"used_percent": 12.0, "window_minutes": WEEK,
                                                           "resets_at": 9})["payload"]
    lim = codex_limits(p)
    assert lim["five_hour"] == 0.40 and lim["five_hour_resets_at"] == 5 and lim["weekly"] == 0.12
    assert codex_limits({"type": "token_count"}) is None


def test_plan_reads_newest_session(tmp_path):
    old = write_session(str(tmp_path), "/a", [token_count(5.0)], name="old.jsonl")
    os.utime(old, (time.time() - 100, time.time() - 100))
    write_session(str(tmp_path), "/b", [token_count(7.0)], name="new.jsonl")
    write_session(str(tmp_path), "/c", [], name="newest-no-limits.jsonl")      # no token_count yet: skipped
    p = codex_plan(str(tmp_path))
    assert p["weekly"] == 0.07 and p["read_from"] == "new.jsonl"


def test_call_usage_matches_the_calls_directory(tmp_path):
    t0 = time.time()
    write_session(str(tmp_path), "/tmp/other-call", [token_count(3.0, out=1)], name="a.jsonl", sid="other")
    write_session(str(tmp_path), "/tmp/this-call", [token_count(2.0), token_count(3.0)], name="b.jsonl", sid="this")
    u = codex_call_usage("/tmp/this-call", t0, str(tmp_path))
    assert u["session"] == "this" and u["output"] == 13100 and u["thinking"] == 10983
    assert u["input"] == 22933 - 13696 and u["cache_read"] == 13696
    assert u["plan_weekly"] == 0.03 and u["plan_plan"] == "sci" and u["tool_calls"] == 0
    assert codex_call_usage("/tmp/none", t0, str(tmp_path)) == {}


def test_complete_prompt_on_stdin_and_usage(tmp_path, monkeypatch):
    seen = {}

    def run(cmd, cwd, input, capture_output, timeout):
        seen.update(cmd=cmd, input=input)
        with open(cmd[cmd.index("-o") + 1], "w") as f:
            f.write("```python\ndef f():\n    pass\n```")
        write_session(str(tmp_path), os.path.realpath(cwd), [token_count(4.0)])
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(llm.subprocess, "run", run)
    c = CodexCLIClient("gpt-6.2-sol", "high", plan=lambda: None, sessions=str(tmp_path)).complete("SYS", "USER")
    assert seen["cmd"][-1] == "-" and seen["input"] == b"SYS\n\nUSER"
    assert seen["cmd"][seen["cmd"].index("-m") + 1] == "gpt-6.2-sol"
    assert "model_reasoning_effort=high" in seen["cmd"]
    disabled = {seen["cmd"][i + 1] for i, x in enumerate(seen["cmd"]) if x == "--disable"}
    assert {"shell_tool", "unified_exec", "code_mode_host", "multi_agent"} <= disabled
    assert "def f()" in c.text and c.model == "gpt-6.2-sol"
    assert c.usage["output"] == 13100 and c.usage["plan_weekly"] == 0.04 and c.usage["effort"] == "high"


def test_complete_failure_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(llm.subprocess, "run",
                        lambda cmd, cwd, input, capture_output, timeout: SimpleNamespace(returncode=1, stderr=b"limit"))
    try:
        CodexCLIClient(plan=lambda: None, sessions=str(tmp_path)).complete("s", "u")
    except RuntimeError as e:
        assert "limit" in str(e)
    else:
        raise AssertionError("no error raised")


def test_guard_blocks_until_the_window_resets():
    now = time.time()
    c = CodexCLIClient(weekly_floor=0.30, five_hour_floor=0.10, plan=lambda: None)
    assert c.blocking({"weekly": 0.65, "weekly_resets_at": now + 10}, now) == []
    assert c.blocking({"weekly": 0.75, "weekly_resets_at": now + 10}, now)              # 25% left < 30%
    assert c.blocking({"weekly": 0.75, "weekly_resets_at": now - 10}, now) == []        # reset since the reading
    assert c.blocking({"weekly": 0.1, "five_hour": 0.95, "five_hour_resets_at": now + 10}, now)
    assert c.blocking(None, now) == []                                                  # no reading yet: go


def test_guard_waits_then_goes():
    now = time.time()
    readings = iter([{"weekly": 0.8, "weekly_resets_at": now + 600}, {"weekly": 0.8, "weekly_resets_at": now + 600},
                     {"weekly": 0.02, "weekly_resets_at": now + 7 * 86400}])
    slept = []
    CodexCLIClient(plan=lambda: next(readings), sleep=slept.append).wait_for_plan()
    assert slept == [600, 600]


def test_make_client_spec():
    c = make_client("codex:gpt-6.2-sol@high")
    assert isinstance(c, CodexCLIClient) and c.model == "gpt-6.2-sol" and c.effort == "high"
    c = make_client("codex:gpt-5.6-sol@medium")
    assert c.model == "gpt-5.6-sol" and c.effort == "medium"
    assert make_client("codex:").model == "gpt-6.1-sol" and make_client("codex:").effort == "high"
