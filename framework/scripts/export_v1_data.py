#!/usr/bin/env python
"""Export the recipe-v1 results into the repository (data/v1/), so collaborators and their agents can analyse them
without access to the lab servers or the run outputs (framework/runs/ is not tracked). No planner runs.

    python scripts/export_v1_data.py            # writes ../data/v1/ (deterministic gzip, safe to re-run)

What it writes (data/v1/README.md, maintained by hand, describes it for readers):
- results/<name>.json.gz: results.json of every experiment behind the v1 tables and their setup (tests, check rows,
  selections, 600 s checks and their repairs, budget curves, tuning, density sweeps, structure calibration). The
  matching specs are in framework/experiments/<name>.json.
- runs/<run>/: args.json, coevo.json.gz (round history), designer.json.gz (every program the run generated, with its
  source and scores), system_prompt.txt.gz, llm_usage.csv (one row per Claude call: operator, seconds, tokens,
  API-equivalent dollars, error; the prompts and replies themselves are left out).
- programs/<cell>/: each run's program chosen by the frozen rule and its most-covering program on validation, as .py.
- runs.csv: one row per run (rounds, Claude calls, tokens, dollars, LLM hours, wall hours, chosen programs and their
  validation counts).
Superseded and failed runs (framework/runs/_superseded_*, _failed) are left out.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
import shutil
import sys
from pathlib import Path

FW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FW))
sys.path.insert(0, str(FW / "scripts"))

from select_final import choose  # noqa: E402

OUT = FW.parent / "data" / "v1"
RESULT_NAMES = re.compile(r"(^|-)v1([-+]|$)|^valc-|^(suite-sweep-1[ab]|pertype-sweep-1[ab]|structcal-2|cert-structcal-2[ab]|"
                          r"cert-structcal-2-fix|tune-v1b(-val)?|suite-sweep-H|pertype-sweep-H|tune-v1H(-val)?|"
                          r"tune-port-pibt(-val)?|hostcheck-lns2)$")
RUN_NAME = re.compile(r"^v1[^/]*-r[123]$")


def gz_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as f:   # deterministic: no timestamp
        f.write(data)
    path.write_bytes(buf.getvalue())


def picks(run: str):
    """(chosen key, its validation solved, most-covering key, its validation solved, validation sets) or None."""
    p = FW / "runs" / "exp" / f"sel-{run}" / "results.json"
    if not p.exists():
        return None
    res = json.loads(p.read_text())
    meta = res["spec_meta"]["runs"][run]
    progs = [lab for lab, c in res["candidates"].items() if c["meta"].get("run") == run]
    recs = {lab: {} for lab in progs}
    for lab in progs:
        for s in meta["val_sets"]:
            recs[lab].update(res["records"].get(lab, {}).get(s, {}))
    val = [i for s in meta["val_sets"] for i in res["sets"][s]]
    chosen, best, stats = choose(progs, recs, val)
    key = lambda lab: res["candidates"][lab]["meta"]["key"]
    return key(chosen), stats[chosen]["solved"], key(best), stats[best]["solved"], len(val)


def count(folder: Path) -> tuple:
    """(result files, runs) of an exported folder."""
    return (sum(1 for _ in (folder / "results").glob("*.json.gz")),
            sum(1 for p in (folder / "runs").glob("*") if p.is_dir()))


def main() -> None:
    """Build the export in a folder next to data/v1 and put it in place only when it is complete: the existing data
    is never deleted before the new export exists, and an export with fewer files than the existing one is refused
    unless --allow-fewer is given."""
    global OUT
    final = OUT
    if not (FW / "runs" / "exp").is_dir():
        raise SystemExit(f"{FW / 'runs' / 'exp'} not found: the export needs the run outputs under framework/runs/, "
                         "which are not tracked. Nothing was changed.")
    tmp = final.with_name(final.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    if (final / "README.md").exists():
        shutil.copy(final / "README.md", tmp / "README.md")
    OUT = tmp
    try:
        build()
        new, old = count(tmp), count(final) if final.exists() else (0, 0)
        if not new[0] or not new[1]:
            raise SystemExit(f"no result files or no runs found under {FW / 'runs'}. Nothing was changed.")
        if (new[0] < old[0] or new[1] < old[1]) and "--allow-fewer" not in sys.argv[1:]:
            raise SystemExit(f"the export would hold {new[0]} result files and {new[1]} runs, fewer than the "
                             f"{old[0]} and {old[1]} in {final}: run outputs are missing. Nothing was changed "
                             "(--allow-fewer overrides).")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        OUT = final
    backup = final.with_name(final.name + ".old")
    if backup.exists():
        shutil.rmtree(backup)
    if final.exists():
        final.rename(backup)
    tmp.rename(final)
    shutil.rmtree(backup, ignore_errors=True)
    print(f"{final}: {new[0]} result files, {new[1]} runs, "
          f"{sum(1 for _ in (final / 'programs').rglob('*.py'))} program files")


def build() -> None:
    n_res = 0
    for d in sorted((FW / "runs" / "exp").iterdir()):
        if RESULT_NAMES.search(d.name) and (d / "results.json").exists():
            gz_write(OUT / "results" / f"{d.name}.json.gz", (d / "results.json").read_bytes())
            n_res += 1
    rows = []
    for d in sorted((FW / "runs").iterdir()):
        if not (d.is_dir() and RUN_NAME.match(d.name) and (d / "coevo.json").exists()):
            continue
        run, R = d.name, OUT / "runs" / d.name
        R.mkdir(parents=True, exist_ok=True)
        shutil.copy(d / "args.json", R / "args.json")
        gz_write(R / "coevo.json.gz", (d / "coevo.json").read_bytes())
        gz_write(R / "designer.json.gz", (d / "designer" / "designer.json").read_bytes())
        if (d / "designer" / "system_prompt.txt").exists():
            gz_write(R / "system_prompt.txt.gz", (d / "designer" / "system_prompt.txt").read_bytes())
        usage = {"calls": 0, "input": 0, "cache_read": 0, "cache_write": 0, "output": 0, "usd": 0.0, "llm_s": 0.0}
        with open(R / "llm_usage.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "gen", "op", "seconds", "model", "input", "cache_read", "cache_write", "output", "cost_usd",
                        "retries", "error"])
            for line in (d / "designer" / "llm_log.jsonl").read_text().splitlines():
                e = json.loads(line)
                u = e.get("usage") or {}
                w.writerow([e.get("t"), e.get("gen"), e.get("op"), e.get("seconds"), e.get("model"), u.get("input"),
                            u.get("cache_read"), u.get("cache_write"), u.get("output"), u.get("cost_usd"),
                            e.get("retries"), (e.get("error") or "")[:200]])
                usage["calls"] += 1
                for k in ("input", "cache_read", "cache_write", "output"):
                    usage[k] += u.get(k) or 0
                usage["usd"] += u.get("cost_usd") or 0.0
                usage["llm_s"] += e.get("seconds") or 0.0
        args = json.loads((d / "args.json").read_text())
        hist = json.loads((d / "coevo.json").read_text())["history"]
        des = json.loads((d / "designer" / "designer.json").read_text())
        progs = {p["key"]: p for p in des["programs"]}
        pk = picks(run)
        cell = run.rsplit("-r", 1)[0]
        if pk:
            for tag, key, solved in (("chosen", pk[0], pk[1]), ("most-covering", pk[2], pk[3])):
                src = progs[key]["source"]
                head = (f"# {run}: program {key} ({tag} on validation: {solved} of {pk[4]} sets).\n"
                        f"# Slot {des['slot']} of family {des['family']}; recipe v1. Exported by scripts/export_v1_data.py.\n")
                p = OUT / "programs" / cell / f"r{run[-1]}-{tag}-{key[:8]}.py"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(head + src)
        rows.append({"run": run, "cell": cell, "setting": args.get("setting"), "family": des["family"],
                     "slot": des["slot"], "variant": cell.split("-")[0][2:] or "v1", "rounds": len(hist),
                     "claude_calls": usage["calls"], "input_tokens": usage["input"],
                     "cache_read_tokens": usage["cache_read"], "cache_write_tokens": usage["cache_write"],
                     "output_tokens": usage["output"], "api_equiv_usd": round(usage["usd"], 2),
                     "llm_hours": round(usage["llm_s"] / 3600, 2),
                     "wall_hours": round(sum(h["seconds"] for h in hist) / 3600, 2),
                     "chosen_key": pk[0] if pk else "", "chosen_val_solved": pk[1] if pk else "",
                     "most_covering_key": pk[2] if pk else "", "most_covering_val_solved": pk[3] if pk else "",
                     "val_sets": pk[4] if pk else ""})
    if not rows:
        return
    with open(OUT / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
