"""Guards on values that name files or reach HTTP headers: instance ids, the OpenRouter key, the exporter's inputs."""
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from advevolve.designer import llm
from advevolve.designer.llm import LLMUnavailable, OpenRouterClient, complete_with_retry, make_client, redact
from advevolve.eval.store import InstanceStore, check_instance_id

FW = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("bad", ["../x", "/tmp/target", "~/.codex/auth", "0123456789abcdeg", "0123456789abcde",
                                 "0123456789ABCDEF", "0123456789abcdef0", "", None, 5])
def test_instance_ids_that_are_not_digests_are_refused(tmp_path, bad):
    with pytest.raises(ValueError):
        check_instance_id(bad)
    store = InstanceStore(tmp_path / "instances")
    with pytest.raises(ValueError):
        store.path(bad)


def test_a_digest_names_a_file_inside_the_store(tmp_path):
    store = InstanceStore(tmp_path / "instances")
    assert store.path("0123456789abcdef") == tmp_path / "instances" / "0123456789abcdef.json"
    assert "0123456789abcdef" not in store


def test_the_evaluation_server_refuses_an_id_that_is_a_path(tmp_path):
    target = tmp_path / "target"
    msg = {"type": "jobs", "batch": 0, "instances": {str(target): {"x": 1}}, "jobs": []}
    p = subprocess.run([sys.executable, "-m", "advevolve.eval.remote_server", "--workers", "1"], cwd=FW,
                       input=json.dumps(msg) + "\n", capture_output=True, text=True, timeout=120)
    assert not target.with_suffix(".json").exists() and not Path(str(target) + ".json").exists()
    assert "not an instance id" in p.stderr + p.stdout


def test_the_evaluation_server_refuses_a_job_whose_id_is_a_path(tmp_path):
    private = tmp_path / "private.json"
    private.write_text(json.dumps({"format": "marker-in-a-private-file"}))
    job = {"candidate": {"family": "pibt", "sources": {}, "params": {}}, "instance_id": str(private)[:-5], "seed": 0,
           "time_limit": 1.0}
    msg = {"type": "jobs", "batch": 0, "instances": {}, "jobs": [job]}
    p = subprocess.run([sys.executable, "-m", "advevolve.eval.remote_server", "--workers", "1"], cwd=FW,
                       input=json.dumps(msg) + "\n", capture_output=True, text=True, timeout=120)
    assert "marker-in-a-private-file" not in p.stdout + p.stderr
    assert "not an instance id" in p.stderr + p.stdout


@pytest.mark.parametrize("key", ["sk-or-abc\nnote", "sk-or-abc def", "sk-or-abc\rX", "sk-or-\x00abc"])
def test_an_openrouter_key_with_white_space_is_refused_without_being_shown(key):
    with pytest.raises(RuntimeError) as e:
        OpenRouterClient(key=key, urlopen=lambda *a, **k: None)
    assert "sk-or-abc" not in str(e.value) and "abc" not in str(e.value)


@pytest.mark.parametrize("spec, env", [("anthropic:claude-opus-5-5", "ANTHROPIC_API_KEY"),
                                       ("anthropic:claude-opus-5-5", "ANTHROPIC_AUTH_TOKEN"),
                                       ("openai:some-model@http://127.0.0.1:9", "OPENAI_API_KEY")])
def test_sdk_clients_refuse_a_key_with_a_line_break_without_showing_it(monkeypatch, spec, env):
    for name in ("anthropic", "openai"):
        fake = types.ModuleType(name)
        fake.Anthropic = fake.OpenAI = lambda *a, **k: object()
        monkeypatch.setitem(sys.modules, name, fake)
    monkeypatch.setenv(env, "sk-test-secret-123\nnote copied by accident")
    with pytest.raises(RuntimeError) as e:
        make_client(spec)
    assert "secret" not in str(e.value) and env in str(e.value)


def test_a_failure_message_never_quotes_a_credential(monkeypatch):
    monkeypatch.setenv("SOME_SERVICE_API_KEY", "sk-test-secret-123 tail-part-456")
    monkeypatch.setattr(llm, "openrouter_key", lambda: "or-key-from-file-789")

    class Failing:
        def complete(self, system, user):
            raise ValueError("Invalid header value b'Bearer sk-test-secret-123 tail-part-456' or-key-from-file-789")

    assert "secret" not in redact("x sk-test-secret-123 y") and "789" not in redact("or-key-from-file-789")
    with pytest.raises(LLMUnavailable) as e:
        complete_with_retry(Failing(), "s", "u", max_wait=0.0, sleep=lambda s: None)
    assert "secret" not in str(e.value) and "tail-part" not in str(e.value) and "789" not in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


@pytest.mark.parametrize("tail", [True, False])
def test_an_error_excerpt_removes_credentials_before_it_is_cut(monkeypatch, tail):
    key = "sk-test-" + "s3cr3t" * 6
    monkeypatch.setenv("SOME_SERVICE_API_KEY", key)
    monkeypatch.setattr(llm, "openrouter_key", lambda: None)
    for filler in range(470, 500, 3):                       # the cut falls at different places inside the key
        text = ("x" * 40 + key + "y" * filler) if tail else ("y" * filler + key + "x" * 40)
        out = llm._excerpt(text, tail=tail)
        assert "s3cr3t" not in out and len(out) <= 500


def test_every_client_error_text_goes_through_the_excerpt_function():
    src = (FW / "advevolve" / "designer" / "llm.py").read_text()
    body = src.replace(src[src.index("def _excerpt("):src.index("# ---- credentials never reach")], "")
    import re
    assert not re.search(r"(decode\([^)]*\)|json\.dumps\([^)]*\))\[-?:?\d+:?\]", body)


@pytest.mark.parametrize("bad", ['sk-test-abc"def-secret', "sk-test-abc\\def-secret", "'sk-test-secret-123'", "sk-test-secret-é"])
def test_a_key_with_a_quote_or_another_unusual_character_is_refused(monkeypatch, bad):
    fake = types.ModuleType("openai")
    fake.OpenAI = lambda *a, **k: object()
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.setenv("OPENAI_API_KEY", bad)
    with pytest.raises(RuntimeError) as e:
        make_client("openai:some-model@http://127.0.0.1:9")
    assert "secret" not in str(e.value)
    with pytest.raises(RuntimeError) as e:
        llm.check_credential(bad, "the OpenRouter key")
    assert "secret" not in str(e.value)


def test_an_accepted_key_is_found_in_serialized_error_text(monkeypatch):
    key = "sk-or-v1-Abc.def_123~x+y/z=:-secret"
    llm.check_credential(key, "key")                       # the whole accepted alphabet
    monkeypatch.setenv("SOME_SERVICE_API_KEY", key)
    monkeypatch.setattr(llm, "openrouter_key", lambda: None)
    for text in (json.dumps({"message": f"Invalid key {key}"}), repr(ValueError(f"bad {key}")), f"b'Bearer {key}'"):
        assert "secret" not in llm._excerpt(text, tail=False)


def test_a_short_credential_is_removed_too(monkeypatch):
    monkeypatch.setenv("LOCAL_ENDPOINT_API_KEY", "k9x2z")
    monkeypatch.setattr(llm, "openrouter_key", lambda: None)
    assert "k9x2z" not in redact("401: bad bearer k9x2z")


def test_redaction_fails_closed_when_the_credentials_cannot_be_read(monkeypatch):
    def broken():
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    monkeypatch.setattr(llm, "openrouter_key", broken)

    class Failing:
        def complete(self, system, user):
            raise ValueError("Invalid header value b'Bearer sk-test-secret-123'")

    assert "secret" not in redact("Bearer sk-test-secret-123")
    with pytest.raises(LLMUnavailable) as e:
        complete_with_retry(Failing(), "s", "u", max_wait=0.0, sleep=lambda s: None)
    assert "secret" not in str(e.value) and "ValueError" in str(e.value) and "withheld" in str(e.value)
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_the_exporter_keeps_the_data_when_the_run_outputs_are_incomplete(tmp_path):
    fw = tmp_path / "framework"
    (fw / "scripts").mkdir(parents=True)
    (fw / "scripts" / "export_v1_data.py").write_text((FW / "scripts" / "export_v1_data.py").read_text())
    (fw / "runs" / "exp" / "example-S2-pibt").mkdir(parents=True)      # what the quick check leaves behind
    data = tmp_path / "data" / "v1"
    (data / "results").mkdir(parents=True)
    (data / "results" / "x.json.gz").write_text("kept")
    p = subprocess.run([sys.executable, str(fw / "scripts" / "export_v1_data.py")], cwd=fw, capture_output=True,
                       text=True, timeout=120, env={"PYTHONPATH": f"{FW}:{FW / 'scripts'}", "PATH": "/usr/bin:/bin"})
    assert p.returncode != 0 and "Nothing was changed" in p.stderr
    assert (data / "results" / "x.json.gz").read_text() == "kept"
    assert not (tmp_path / "data" / "v1.partial").exists()


def test_the_training_launcher_makes_the_folder_of_its_log():
    src = (FW / "scripts" / "run_recipe.py").read_text()
    i, j = src.index('.mkdir(parents=True, exist_ok=True)\n    log = open('), src.index("subprocess.Popen(argv")
    assert 0 < i < j


def test_the_exporter_checks_its_inputs_before_deleting(tmp_path):
    fw = tmp_path / "framework"
    (fw / "scripts").mkdir(parents=True)
    src = (FW / "scripts" / "export_v1_data.py").read_text()
    (fw / "scripts" / "export_v1_data.py").write_text(src)
    data = tmp_path / "data" / "v1"
    data.mkdir(parents=True)
    (data / "runs.csv").write_text("kept\n")
    p = subprocess.run([sys.executable, str(fw / "scripts" / "export_v1_data.py")], cwd=fw, capture_output=True,
                       text=True, timeout=120, env={"PYTHONPATH": f"{FW}:{FW / 'scripts'}", "PATH": "/usr/bin:/bin"})
    assert p.returncode != 0 and "Nothing was changed" in p.stderr
    assert (data / "runs.csv").read_text() == "kept\n"
