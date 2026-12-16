"""The early stop check (scripts/watchdog.py) and the headroom regimes (scripts/headroom_gate.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from headroom_gate import regime  # noqa: E402
from watchdog import check  # noqa: E402


def entry(heldout=0.5, **kw):
    return {"champion": "x", "champion_heldout": heldout, **kw}


def test_regimes():
    assert regime(0.99, 1.0) == "ceiling"
    assert regime(0.90, 1.0) == "near ceiling"
    assert regime(0.60, 0.9) == "headroom"
    assert regime(0.10, 0.8) == "far below"
    assert regime(0.30, 0.3) == "too hard"


def test_ceiling_needs_every_run_and_enough_rounds():
    hist = {"a": [entry()] * 2, "b": [entry()] * 2}
    arms = {"a": "x", "b": "y"}
    assert check(hist, {"a": 1.0, "b": 0.96}, arms)[0][0] == "ceiling"
    assert check(hist, {"a": 1.0, "b": 0.80}, arms) == []
    assert check({"a": [entry()], "b": [entry()]}, {"a": 1.0, "b": 1.0}, arms) == []        # before --after-round


def test_no_hard_sets():
    sched = {"a": [entry(schedule="early", adversary_ran=True, hard_available=0)] * 3}
    assert [f for f, _ in check(sched, {"a": 0.5}, {"a": "early"})] == ["no-hard"]
    adv = {"a": [entry(new_adversarial=6), entry(new_adversarial=0), entry(new_adversarial=0)]}
    assert [f for f, _ in check(adv, {"a": 0.5}, {"a": "adv"})] == ["no-hard"]
    ok = {"a": [entry(new_adversarial=0), entry(new_adversarial=6)]}
    assert check(ok, {"a": 0.5}, {"a": "adv"}) == []


def test_indistinct_arms_is_soft_and_late():
    hist = {r: [entry(h)] * 4 for r, h in (("a1", 0.50), ("a2", 0.60), ("b1", 0.55), ("b2", 0.56))}
    arms = {"a1": "a", "a2": "a", "b1": "b", "b2": "b"}
    assert [f for f, _ in check(hist, {r: 0.5 for r in hist}, arms)] == ["indistinct"]
    early = {r: h[:3] for r, h in hist.items()}
    assert check(early, {r: 0.5 for r in hist}, arms) == []
