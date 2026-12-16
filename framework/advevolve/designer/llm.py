"""LLM backends for the designer. All share one method: ``complete(system, user) -> str``.

* :class:`AnthropicClient` — Claude through the official ``anthropic`` SDK.
* :class:`OpenAICompatClient` — any OpenAI-compatible endpoint, e.g. a local
  vLLM server with a fixed open-weight model (for reproducible main results).
* :class:`CodexCLIClient` — the ``codex exec`` CLI (uses a ChatGPT plan; usage and plan limits logged, plan guard).
* :class:`AntigravityCLIClient` — Gemini through the Antigravity CLI ``agy -p`` (uses the user's Antigravity plan).
* :class:`OpenRouterClient` — open-weight models (DeepSeek V4 Flash) through OpenRouter, pay per token.
* :class:`ScriptedClient` — returns canned responses; for tests and dry runs.

Every call is logged by the designer (prompt, response, model, latency), so a
run can be audited and replayed.
"""
from __future__ import annotations

import itertools
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

def _excerpt(text: str, n: int = 500, tail: bool = True) -> str:
    """The last (or first) n characters of a client's diagnostic text, for an error message. Credentials are removed
    BEFORE the cut: a cut through a credential would leave a piece that no longer matches it. All clients call
    this function when they turn diagnostics into an error message."""
    text = redact(text)
    return text[-n:] if tail else text[:n]


# ---- credentials never reach an error message, a log or a run record -------------------------------------------
# Two places enforce this for every client. A credential is accepted only if it consists of the characters that
# keys and tokens are made of (letters, digits and . _ ~ + / = : -) and is refused otherwise, before a client is
# built: white space or a control character would make the HTTP libraries quote it in their error, and a quote or a
# backslash would change its form when an error is serialized (JSON, repr), so that it could no longer be found.
# And the one function that turns a client's failure into text (complete_with_retry) removes every credential of
# this process from it.
_CREDENTIAL_ENV = re.compile(r"(API_KEY|AUTH_TOKEN|ACCESS_TOKEN|SECRET)$")
_CREDENTIAL_OK = re.compile(r"[A-Za-z0-9._~+/=:-]+")


def check_credential(value: Optional[str], where: str) -> None:
    if value and not _CREDENTIAL_OK.fullmatch(value):
        raise RuntimeError(f"{where} holds a character that no key or token uses (white space, a line break at the "
                           "end, a quote copied with it?): fix it and start again (the value is not shown)")


def _credentials() -> List[str]:
    vals = [v for k, v in os.environ.items() if v and _CREDENTIAL_ENV.search(k)]
    vals.append(openrouter_key() or "")
    return [v for v in vals if v]


def redact(text: str, fallback: str = "(details withheld: they could not be checked for credentials)") -> str:
    """Return `text` with this process's credentials taken out: each complete value of any length, plus any part of
    a value that white space separates when the part has six characters or more. Fails closed: when reading the
    credentials or scanning `text` raises, the result is `fallback`, never the unchecked text."""
    try:
        for v in sorted(_credentials(), key=len, reverse=True):
            for part in [v] + sorted((p for p in v.split() if len(p) >= 6 and p != v), key=len, reverse=True):
                text = text.replace(part, "<credential>").replace(repr(part)[1:-1], "<credential>")
        return text
    except Exception:  # noqa: BLE001 - any failure here must not let the unchecked text through
        return fallback


@dataclass
class Completion:
    text: str
    model: str
    seconds: float
    usage: dict = field(default_factory=dict)


class LLMClient:
    model: str = "unknown"

    def complete(self, system: str, user: str) -> Completion:
        raise NotImplementedError


class AnthropicClient(LLMClient):
    """Claude via the Anthropic SDK. Credentials come from the environment
    (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an ``ant auth login`` profile).

    The system prompt (slot contract + API docs, identical for every call of a
    run) is marked for prompt caching. Refusal fallback is enabled server-side.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "medium", max_tokens: int = 16000,
                 fallback: bool = True):
        import anthropic  # lazy: only needed when this backend is used
        for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
            check_credential(os.environ.get(name), name)
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.fallback = fallback

    def complete(self, system: str, user: str) -> Completion:
        t0 = time.time()
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
        )
        if self.fallback:
            resp = self.client.beta.messages.create(betas=["server-side-fallback-2026-07-01"],
                                                    fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        if resp.stop_reason == "refusal":
            text = ""
        else:
            text = "".join(b.text for b in resp.content if b.type == "text")
        u = resp.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,
                 "cache_read": getattr(u, "cache_read_input_tokens", 0) or 0,
                 "cache_write": getattr(u, "cache_creation_input_tokens", 0) or 0,
                 "stop_reason": resp.stop_reason}
        return Completion(text, resp.model, time.time() - t0, usage)


class OpenAICompatClient(LLMClient):
    """OpenAI-compatible chat endpoint (vLLM, llama.cpp server, OpenAI, ...)."""

    def __init__(self, model: str, base_url: Optional[str] = None, api_key_env: str = "OPENAI_API_KEY",
                 temperature: float = 0.8, max_tokens: int = 8000):
        from openai import OpenAI  # lazy
        check_credential(os.environ.get(api_key_env), api_key_env)
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env, "EMPTY"))
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, system: str, user: str) -> Completion:
        t0 = time.time()
        r = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature, max_tokens=self.max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        u = getattr(r, "usage", None)
        usage = {"input": getattr(u, "prompt_tokens", 0), "output": getattr(u, "completion_tokens", 0)} if u else {}
        return Completion(r.choices[0].message.content or "", self.model, time.time() - t0, usage)


CODEX_SESSIONS = os.path.expanduser("~/.codex/sessions")


def _codex_day_dirs(root: str, times: Iterable[float]) -> List[str]:
    # the CLI files sessions under YYYY/MM/DD (local date); UTC dates too, in case that ever changes
    days = {time.strftime("%Y/%m/%d", st) for t in times for st in (time.localtime(t), time.gmtime(t))}
    return [os.path.join(root, d) for d in sorted(days) if os.path.isdir(os.path.join(root, d))]


def _codex_last_token_count(path: str, tail_bytes: int = 262144) -> Optional[dict]:
    """The payload of the last ``token_count`` event of a Codex session file (token totals and the plan's limits)."""
    import json
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            for start in ((max(0, size - tail_bytes), 0) if size > tail_bytes else (0,)):
                f.seek(start)
                lines = f.read().decode(errors="replace").splitlines()[1 if start else 0:]
                for line in reversed(lines):
                    if '"token_count"' not in line:
                        continue
                    try:
                        p = json.loads(line).get("payload") or {}
                    except ValueError:
                        continue
                    if p.get("type") == "token_count":
                        return p
    except OSError:
        return None
    return None


def codex_limits(payload: Optional[dict]) -> Optional[dict]:
    """The plan's windows in a token_count payload, as used shares: ``{"weekly": 0.01, "weekly_resets_at": epoch,
    "five_hour": ..., "five_hour_resets_at": ..., "plan": "sci"}`` (a window the plan lacks is absent); None if none."""
    rl = (payload or {}).get("rate_limits") or {}
    out = {}
    for w in (rl.get("primary"), rl.get("secondary")):
        if not w or w.get("used_percent") is None:
            continue
        m = w.get("window_minutes") or 0
        k = "weekly" if m >= 7 * 1440 - 60 else "five_hour" if 200 <= m <= 400 else f"window_{m}m"
        out[k] = float(w["used_percent"]) / 100
        out[k + "_resets_at"] = w.get("resets_at")
    if out:
        out["plan"] = rl.get("plan_type")
    return out or None


def codex_plan(root: str = CODEX_SESSIONS, days: int = 8) -> Optional[dict]:
    """The latest reading of the Codex plan's limits (see codex_limits), from the newest session file that has one:
    every ``codex`` call, ours or any other, logs the plan's used share after each turn. No model call."""
    now = time.time()
    dirs = _codex_day_dirs(root, [now - 86400 * i for i in range(days)])
    files = [os.path.join(d, f) for d in dirs for f in os.listdir(d) if f.endswith(".jsonl")]
    for path in sorted(files, key=lambda p: os.path.getmtime(p), reverse=True)[:50]:
        lim = codex_limits(_codex_last_token_count(path))
        if lim:
            lim["read_from"] = os.path.basename(path)
            return lim
    return None


def codex_call_usage(cwd: str, since: float, root: str = CODEX_SESSIONS) -> dict:
    """Token use and the plan's limits after one ``codex exec`` call, from its session file (found by the call's own
    working directory, a fresh temporary directory, so calls running at the same time are told apart)."""
    import json
    for d in _codex_day_dirs(root, [since, time.time()]):
        for f in os.listdir(d):
            path = os.path.join(d, f)
            if not f.endswith(".jsonl") or os.path.getmtime(path) < since - 60:
                continue
            try:
                with open(path) as fh:
                    meta = json.loads(fh.readline()).get("payload") or {}
            except (OSError, ValueError):
                continue
            if meta.get("cwd") != cwd:
                continue
            p = _codex_last_token_count(path) or {}
            with open(path) as fh:                       # tool calls the model attempted (refused: CODEX_DISABLE)
                tool_calls = sum(1 for line in fh if '"custom_tool_call"' in line or '"function_call"' in line)
            t = (p.get("info") or {}).get("total_token_usage") or {}
            lim = codex_limits(p) or {}
            # "input" excludes cached input, as in the Claude log (Anthropic's convention); Codex counts it inside
            usage = {"input": t.get("input_tokens", 0) - t.get("cached_input_tokens", 0),
                     "cache_read": t.get("cached_input_tokens", 0), "output": t.get("output_tokens", 0),
                     "thinking": t.get("reasoning_output_tokens", 0), "tool_calls": tool_calls,
                     "session": meta.get("id")}
            usage.update({f"plan_{k}": v for k, v in lim.items()})
            return usage
    return {}


# Codex's agent tools, switched off for designer calls: in the first GPT-6.2 Sol runs, 7 of 35 calls
# wrote mock tests and ran them (shell commands through the code-mode `exec` tool) before answering, while the Claude
# designer has no tools. With these off, the `exec` tool is still listed but refuses ("code-mode host is disabled"), so
# nothing runs; attempts are counted in the call's usage ("tool_calls").
CODEX_DISABLE = ("shell_tool", "unified_exec", "code_mode_host", "multi_agent", "apps", "plugins", "image_generation",
                 "view_image", "browser_use", "computer_use", "skill_search", "tool_suggest", "sleep_tool", "goals",
                 "hooks")


class CodexCLIClient(LLMClient):
    """``codex exec`` in a read-only sandbox, in an empty temporary directory, with its tools off (CODEX_DISABLE: no
    commands run, as the Claude designer has no tools). Each call is a separate session. The
    CLI has no system-prompt option, so the system prompt is prepended to the user prompt; the prompt goes on stdin
    (a single argument is capped at 128 KB on Linux).

    Usage: each call's token use and the plan's used shares (weekly; five-hour when the plan has one) are read from
    the call's session file and logged with the call (the designer's llm_log.jsonl).

    Plan guard (concurrent Codex calls are allowed, within the five-hour
    and weekly limits): before each call the client waits, checking every 10 minutes, while the latest reading of
    the plan (any Codex session's) leaves less than ``weekly_floor`` of the weekly or
    ``five_hour_floor`` of the five-hour window and that window has not reset since. Defaults 30% and 10% (env
    ADVEVOLVE_CODEX_WEEKLY_FLOOR, ADVEVOLVE_CODEX_FIVE_HOUR_FLOOR), as for Gemini. The plan ("sci") had only a weekly
    window.
    """

    def __init__(self, model: str = "gpt-6.1-sol", effort: str = "high", timeout: int = 1800,
                 weekly_floor: Optional[float] = None, five_hour_floor: Optional[float] = None, plan=codex_plan,
                 sleep=None, sessions: str = CODEX_SESSIONS):
        self.model = model
        self.effort = effort
        self.timeout = timeout
        env = os.environ.get
        self.weekly_floor = float(env("ADVEVOLVE_CODEX_WEEKLY_FLOOR", "0.30")) if weekly_floor is None else weekly_floor
        self.five_hour_floor = (float(env("ADVEVOLVE_CODEX_FIVE_HOUR_FLOOR", "0.10")) if five_hour_floor is None
                                else five_hour_floor)
        self.plan = plan
        self.sleep = sleep or time.sleep
        self.sessions = sessions

    def blocking(self, p: Optional[dict], now: float) -> List[str]:
        """The plan windows that block a call now: too little left, and not reset since the reading."""
        out = []
        for k, floor in (("weekly", self.weekly_floor), ("five_hour", self.five_hour_floor)):
            if p and k in p and 1 - p[k] < floor and (p.get(k + "_resets_at") or now + 1) > now:
                out.append(f"{k} {1 - p[k]:.0%} left (floor {floor:.0%})")
        return out

    def wait_for_plan(self) -> None:
        said = None
        while True:
            block = self.blocking(self.plan(), time.time())
            if not block:
                return
            state = ", ".join(block)
            if state != said:
                print(time.strftime("%m-%d %H:%M ") + f"codex: waiting for the plan's limits ({state})",
                      file=sys.stderr, flush=True)
                said = state
            self.sleep(600)

    def complete(self, system: str, user: str) -> Completion:
        self.wait_for_plan()
        t0 = time.time()
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out.md")
            cmd = ["codex", "exec", "--skip-git-repo-check", "-s", "read-only", "-m", self.model,
                   "-c", f"model_reasoning_effort={self.effort}", "-o", out]
            cmd += [x for f in CODEX_DISABLE for x in ("--disable", f)] + ["-"]
            r = subprocess.run(cmd, cwd=d, input=(system + "\n\n" + user).encode(), capture_output=True,
                               timeout=self.timeout)
            text = open(out).read() if os.path.exists(out) else ""
            try:
                usage = codex_call_usage(os.path.realpath(d), t0, self.sessions) or codex_call_usage(d, t0, self.sessions)
            except OSError:
                usage = {}
            if r.returncode != 0 or not text.strip():
                tail = _excerpt((r.stderr or b"").decode(errors="replace"))
                raise RuntimeError(f"codex exited with {r.returncode}; stderr tail: {tail}")
        usage["effort"] = self.effort
        return Completion(text, self.model, time.time() - t0, usage)


class ClaudeCLIClient(LLMClient):
    """Claude through the ``claude -p`` CLI (Claude Code, logged in with a Claude plan).

    No tools, no customizations (``--safe-mode``), our own system prompt, no saved session.
    ANTHROPIC_API_KEY is removed from the child's environment so the plan login is used.
    """

    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", timeout: int = 1800):
        self.model = model
        self.effort = effort
        self.timeout = timeout

    def complete(self, system: str, user: str) -> Completion:
        import json
        t0 = time.time()
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        cmd = ["claude", "-p", "--safe-mode", "--tools", "", "--model", self.model, "--effort", self.effort,
               "--output-format", "json", "--no-session-persistence", "--system-prompt", system]
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(cmd, cwd=d, input=user.encode(), capture_output=True, timeout=self.timeout, env=env)
        try:
            out = json.loads(r.stdout.decode(errors="replace"))
        except ValueError:
            out = {}
        text = out.get("result") or ""
        if r.returncode != 0 or out.get("is_error") or not text.strip():
            tail = _excerpt((r.stderr or b"").decode(errors="replace")) or _excerpt(r.stdout.decode(errors="replace"))
            raise RuntimeError(f"claude exited with {r.returncode}; tail: {tail}")
        u = out.get("usage") or {}
        usage = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0),
                 "cache_read": u.get("cache_read_input_tokens", 0),
                 "cache_write": u.get("cache_creation_input_tokens", 0), "cost_usd": out.get("total_cost_usd")}
        return Completion(text, self.model, time.time() - t0, usage)


def gemini_quota() -> Optional[dict]:
    """Shares left of the Gemini limits, from ``agy -p /quota`` (a CLI command, not a model call), e.g.
    ``{"weekly": 0.98, "five_hour": 0.94}``; None when the answer cannot be read."""
    try:
        r = subprocess.run(["agy", "-p", "/quota", "--print-timeout", "60s"], cwd=tempfile.gettempdir(),
                           stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    names = {"Weekly Limit Remaining": "weekly", "Five Hour Limit Remaining": "five_hour"}
    q = {}
    for line in r.stdout.decode(errors="replace").splitlines():
        f = [x.strip() for x in line.split("\t")]
        if len(f) >= 3 and f[0] == "Gemini Models" and f[1] in names and f[2].endswith("%"):
            try:
                q[names[f[1]]] = float(f[2][:-1]) / 100
            except ValueError:
                pass
    return q if len(q) == 2 else None


class AntigravityCLIClient(LLMClient):
    """Gemini through the Antigravity CLI (``agy -p``, logged in with the user's plan) for a second
    model family. Each call is a separate conversation, sandboxed, in an empty temporary directory (nothing to read,
    and print mode cannot change files without approval). The CLI has no system-prompt option, so the system prompt
    is prepended to the user prompt, as for Codex. The model id carries the effort (e.g. ``gemini-4-neon-high``).

    Quota guard: before each
    call the client waits, checking every 10 minutes for as long as it takes, while the weekly share left is below
    ``weekly_floor`` or the five-hour share below ``five_hour_floor`` (so no call meets an exhausted limit), or the
    quota cannot be read. One call took about 1% of the weekly and 3% of the five-hour limit, so the
    default floors (30%, 10%; env ADVEVOLVE_GEMINI_WEEKLY_FLOOR, ADVEVOLVE_GEMINI_FIVE_HOUR_FLOOR) leave room for the
    calls already running.
    """

    def __init__(self, model: str = "gemini-4-neon-high", timeout: int = 1800, weekly_floor: Optional[float] = None,
                 five_hour_floor: Optional[float] = None, quota=gemini_quota, sleep=None):
        self.model = model
        self.timeout = timeout
        env = os.environ.get
        self.weekly_floor = float(env("ADVEVOLVE_GEMINI_WEEKLY_FLOOR", "0.30")) if weekly_floor is None else weekly_floor
        self.five_hour_floor = (float(env("ADVEVOLVE_GEMINI_FIVE_HOUR_FLOOR", "0.10")) if five_hour_floor is None
                                else five_hour_floor)
        self.quota = quota
        self.sleep = sleep or time.sleep

    def wait_for_quota(self) -> None:
        said = None
        while True:
            q = self.quota()
            if q is not None and q["weekly"] >= self.weekly_floor and q["five_hour"] >= self.five_hour_floor:
                return
            state = "quota unreadable" if q is None else f"weekly {q['weekly']:.0%}, five-hour {q['five_hour']:.0%} left"
            if state != said:
                print(time.strftime("%m-%d %H:%M ") + f"agy: waiting for Gemini quota ({state}; floors: weekly "
                      f"{self.weekly_floor:.0%}, five-hour {self.five_hour_floor:.0%})", file=sys.stderr, flush=True)
                said = state
            self.sleep(600)

    def complete(self, system: str, user: str) -> Completion:
        import json
        self.wait_for_quota()
        t0 = time.time()
        cmd = ["agy", "-p", system + "\n\n" + user, "--model", self.model, "--sandbox", "--disable-slash-commands",
               "--output-format", "json", "--print-timeout", f"{self.timeout}s"]
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run(cmd, cwd=d, stdin=subprocess.DEVNULL, capture_output=True, timeout=self.timeout + 60)
        try:
            out = json.loads(r.stdout.decode(errors="replace"))
        except ValueError:
            out = {}
        text = out.get("response") or ""
        if r.returncode != 0 or out.get("status") != "SUCCESS" or not text.strip():
            tail = _excerpt((r.stderr or b"").decode(errors="replace")) or _excerpt(r.stdout.decode(errors="replace"))
            raise RuntimeError(f"agy exited with {r.returncode}, status {out.get('status')!r}; tail: {tail}")
        u = out.get("usage") or {}
        usage = {"input": u.get("input_tokens", 0), "output": u.get("output_tokens", 0),
                 "thinking": u.get("thinking_tokens", 0), "cache_read": u.get("cache_read_tokens", 0),
                 "conversation": out.get("conversation_id")}
        return Completion(text, self.model, time.time() - t0, usage)


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_KEY_FILE = os.path.expanduser("~/.config/advevolve/openrouter_key")


def openrouter_key() -> Optional[str]:
    """The OpenRouter API key: env OPENROUTER_API_KEY, else the first line of ~/.config/advevolve/openrouter_key.
    Laptop only (the designer runs there); never on the servers, never logged."""
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key and os.path.exists(OPENROUTER_KEY_FILE):
        with open(OPENROUTER_KEY_FILE) as f:
            key = f.readline().strip()
    return key or None


class OpenRouterClient(LLMClient):
    """An open-weight model through OpenRouter's chat-completions API (stdlib HTTP, no SDK) for
    a third model family (DeepSeek V4 Flash).

    Reproducibility (OpenRouter otherwise picks a provider at random per request, and providers differ in
    quantization): pass ``provider`` to pin one provider with no fallbacks, and ``quant`` to require its
    quantization. Always ``data_collection: deny`` (no providers that store data) and ``require_parameters`` (no
    provider that ignores the reasoning setting); ``zdr`` restricts to zero-data-retention endpoints. No seed: two
    children of a round can get the same prompt and must still differ. The served model, provider, generation id
    and cost (USD) go into ``usage``, which the designer logs per call. Spending is capped by the key's own credit
    limit (set when the key is created); a 401/402/403 is raised like any failure and the retry loop backs off.
    """

    def __init__(self, model: str = "deepseek/deepseek-v4-flash", effort: Optional[str] = "high",
                 provider: str = "", quant: str = "", zdr: bool = False, temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None, timeout: int = 1800, key: Optional[str] = None, urlopen=None):
        self.model = model
        self.effort = effort or None
        self.provider = [p for p in provider.split(",") if p]
        self.quant = [q for q in quant.split(",") if q]
        self.zdr = zdr
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._key = key or openrouter_key()
        if not self._key:   # fail at construction, not after hours of retries
            raise RuntimeError(f"no OpenRouter key: set OPENROUTER_API_KEY or write it to {OPENROUTER_KEY_FILE}")
        check_credential(self._key, f"the OpenRouter key (OPENROUTER_API_KEY or {OPENROUTER_KEY_FILE})")
        if urlopen is None:
            import urllib.request
            urlopen = urllib.request.urlopen
        self._urlopen = urlopen

    def __repr__(self) -> str:   # never show the key
        return f"OpenRouterClient({self.model!r}, effort={self.effort!r}, provider={self.provider}, quant={self.quant})"

    def body(self, system: str, user: str) -> dict:
        prov = {"data_collection": "deny", "require_parameters": True}
        if self.provider:
            prov.update(order=self.provider, allow_fallbacks=False)
        if self.quant:
            prov["quantizations"] = self.quant
        if self.zdr:
            prov["zdr"] = True
        b = {"model": self.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
             "provider": prov}
        if self.effort:
            b["reasoning"] = {"effort": self.effort}
        if self.temperature is not None:
            b["temperature"] = self.temperature
        if self.max_tokens:
            b["max_tokens"] = self.max_tokens
        return b

    def complete(self, system: str, user: str) -> Completion:
        import json
        import urllib.error
        import urllib.request
        t0 = time.time()
        req = urllib.request.Request(OPENROUTER_URL, data=json.dumps(self.body(system, user)).encode(), method="POST",
                                     headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                                              "X-OpenRouter-Metadata": "enabled", "X-Title": "advevolve-designer"})
        try:
            with self._urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read().decode(errors="replace"))
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"openrouter HTTP {e.code}: {_excerpt(e.read().decode(errors='replace'), tail=False)}") from None
        if "error" in out:
            raise RuntimeError(f"openrouter error: {_excerpt(json.dumps(out['error']), tail=False)}")
        ch = (out.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        text = msg.get("content") or ""
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        if not text.strip():
            raise RuntimeError(f"openrouter: empty response (finish_reason {ch.get('finish_reason')!r})")
        u = out.get("usage") or {}
        sel = [e.get("provider") for e in ((out.get("openrouter_metadata") or {}).get("endpoints") or {}).get("available", [])
               if e.get("selected")]
        usage = {"input": u.get("prompt_tokens", 0), "output": u.get("completion_tokens", 0),
                 "thinking": (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                 "cache_read": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                 "cost_usd": u.get("cost"), "finish_reason": ch.get("finish_reason"),
                 "provider": sel[0] if sel else out.get("provider"), "generation": out.get("id")}
        return Completion(text, out.get("model") or self.model, time.time() - t0, usage)


class ScriptedClient(LLMClient):
    """Cycles through fixed responses (each should contain a ```python block)."""

    def __init__(self, responses: Iterable[str], model: str = "scripted"):
        self._it = itertools.cycle(list(responses))
        self.model = model

    def complete(self, system: str, user: str) -> Completion:
        return Completion(next(self._it), self.model, 0.0)


def make_client(spec: str) -> LLMClient:
    """'anthropic:claude-opus-5-5[@effort]', 'claude-cli:claude-opus-5-5[@effort]', 'openai:<model>@<base_url>',
    'codex:gpt-6.2-sol[@effort]', 'agy:gemini-4-neon-high',
    'openrouter:deepseek/deepseek-v4-flash-0731?effort=high&provider=deepinfra&quant=fp8&zdr=1', 'scripted'."""
    kind, _, rest = spec.partition(":")
    if kind == "openrouter":
        from urllib.parse import parse_qs
        model, _, query = rest.partition("?")
        q = {k: v[-1] for k, v in parse_qs(query).items()}
        unknown = set(q) - {"effort", "provider", "quant", "zdr", "temperature", "max_tokens"}
        if unknown:
            raise ValueError(f"unknown openrouter options {sorted(unknown)} in {spec!r}")
        return OpenRouterClient(model or "deepseek/deepseek-v4-flash", effort=q.get("effort", "high"),
                                provider=q.get("provider", ""), quant=q.get("quant", ""), zdr=q.get("zdr") == "1",
                                temperature=float(q["temperature"]) if "temperature" in q else None,
                                max_tokens=int(q["max_tokens"]) if "max_tokens" in q else None)
    if kind == "anthropic":
        model, _, effort = rest.partition("@")
        return AnthropicClient(model or "claude-opus-5-5", effort or "medium")
    if kind == "claude-cli":
        model, _, effort = rest.partition("@")
        return ClaudeCLIClient(model or "claude-opus-5-5", effort or "high")
    if kind == "openai":
        model, _, url = rest.partition("@")
        return OpenAICompatClient(model, url or None)
    if kind == "codex":
        model, _, effort = rest.partition("@")
        return CodexCLIClient(model or "gpt-6.1-sol", effort or "high")
    if kind == "agy":
        return AntigravityCLIClient(rest or "gemini-4-neon-high")
    raise ValueError(f"unknown LLM spec {spec!r}")


class LLMUnavailable(RuntimeError):
    """The LLM kept failing past the retry budget (e.g. a subscription usage limit): stop the run rather than
    spend rounds that produce no programs."""


def complete_with_retry(llm: "LLMClient", system: str, user: str, max_wait: float = 19800.0, first_delay: float = 60.0,
                        sleep=None):
    """llm.complete with exponential backoff (first_delay, doubling, at most 10 min) for up to max_wait seconds in
    total; returns (completion, retries). Raises LLMUnavailable after that. Added <date>: during a usage-limit
    window every call failed and the runs went on with rounds that produced no programs. The default wait (5.5 h)
    outlasts a subscription's session limit, which resets within 5 hours: a 45-min wait gave up
    minutes before the reset and stopped all eight runs."""
    import time as _time
    sleep = sleep or _time.sleep
    delay, waited, retries = first_delay, 0.0, 0
    while True:
        try:
            return llm.complete(system, user), retries
        except Exception as e:  # noqa: BLE001 - any client failure: back off and retry
            if waited + delay > max_wait:
                # the text is redacted and the original exception is not chained: its traceback may quote a credential
                head = f"LLM still failing after {retries} retries ({waited:.0f} s): {type(e).__name__}"
                raise LLMUnavailable(redact(f"{head}: {e}", fallback=f"{head} (details withheld: they could not be "
                                                                      "checked for credentials)")) from None
            sleep(delay)
            waited += delay
            retries += 1
            delay = min(delay * 2, 600.0)
