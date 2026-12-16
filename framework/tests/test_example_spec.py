"""The example-spec cut and the result comparison (scripts/make_example_spec.py), and the LLM spec strings."""
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import make_example_spec as mes  # noqa: E402


def _spec():
    sets = {f"s{i}": {"n": 5, "rng_seed": i} for i in range(12)}
    return {"name": "full", "code_hash": "abc", "kind": "recipe-test", "skipped": ["x"], "sets": sets,
            "candidates": {"a": {"family": "pibt"}, "b": {"family": "pibt"}, "c": {"family": "lacam"}},
            "groups": [{"sets": [f"s{i}" for i in range(8)], "candidates": ["a", "b"], "time_limit": 120.0},
                       {"sets": [f"s{i}" for i in range(8, 12)], "candidates": ["c"], "time_limit": 60.0}]}


def test_cut_keeps_one_group_spread_and_no_hash():
    small = mes.cut(_spec(), 0, 4)
    assert list(small["sets"]) == ["s0", "s2", "s4", "s6"]
    assert list(small["candidates"]) == ["a", "b"]
    assert small["groups"] == [{"sets": ["s0", "s2", "s4", "s6"], "candidates": ["a", "b"], "time_limit": 120.0}]
    assert "code_hash" not in small and "skipped" not in small
    assert small["kind"] == "recipe-test" and small["name"] == "example-full"


def test_cut_more_sets_than_the_group_has():
    small = mes.cut(_spec(), 1, 50)
    assert list(small["sets"]) == ["s8", "s9", "s10", "s11"] and list(small["candidates"]) == ["c"]


def test_compare_counts():
    new = {"records": {"a": {"s0": {"i1": {"status": "solved"}, "i2": {"status": "failed"},
                                    "i3": {"status": "solved"}, "i9": {"status": "solved"}}}}}
    ref = {"records": {"a": {"s0": {"i1": {"status": "solved"}, "i2": {"status": "solved"},
                                    "i3": {"status": "timeout"}}}}}
    assert mes.compare(new, ref) == [("a", 3, 2, 2, 1, 1)]


def test_anthropic_spec_takes_an_effort(monkeypatch):
    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda: object()
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    from advevolve.designer.llm import make_client
    c = make_client("anthropic:claude-opus-5-5@high")
    assert (c.model, c.effort) == ("claude-opus-5-5", "high")
    assert make_client("anthropic:claude-opus-5-5").effort == "medium"
