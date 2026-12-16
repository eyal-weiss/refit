# Recipe v1 results data

Everything behind the recipe-v1 results table, exported from the run outputs (which are not tracked) by
`framework/scripts/export_v1_data.py`. The script needs those run outputs, so it cannot be rerun from this repository.

## Layout

| Path | What it holds |
| --- | --- |
| `runs.csv` | One row per training run (63): setting, family, variant, rounds, Claude calls, tokens, API-equivalent dollars, LLM and wall hours, the program chosen by the frozen rule and the most-covering one, with their validation counts |
| `runs/<run>/` | `args.json` (the run's exact arguments), `coevo.json.gz` (round history: champion, in-run scores, probe), `designer.json.gz` (every program the run generated: source, operator, parents, scores, status), `system_prompt.txt.gz`, `llm_usage.csv` (one row per Claude call, in order; the prompts and replies are in `data/llm_logs/`) |
| `programs/<cell>/` | Per run, the chosen program and the most-covering program as `.py` files |
| `results/<name>.json.gz` | `results.json` of every experiment: tests (`test-v1*`), check rows (`*-cov`), selections (`sel-v1*`), 600 s checks (`cert-*`, with `-fix` repairs), budget curves (`curve-v1-*`), tuning (`tune-*`), density sweeps and structure calibration, and the two runs added for the analysis: the common validation of every run's programs (`valc-v1`) and the retest of seven programs (`noise-retest-v1`). The matching specs are in `framework/experiments/<name>.json` |

Run and cell names: `v1[variant]-<setting>-<family>[-r<k>]`. Variants: `+transfer` (seeded with the previous
setting's chosen program), `+notoolbox` and `+whrandom` (ablations: toolbox off; training on warehouse maps with
random tasks only), `+sampling` (independent sampling: every request shows only the start program). Settings: S1, S2, S3, R (squares reference), H (held out). Families: `pibt`, `lacam`, `pp_pibt`.

## Reading a result file

```python
import gzip, json
res = json.load(gzip.open("data/v1/results/test-v1-S2-pibt.json.gz"))
# res["groups"]: one per density ("S2-low", "S2-target", "S2-high"), with its sets and candidates
# res["sets"][set_name]: task-set ids; res["records"][candidate][set_name][id]: status, soc, lb, runtime, cpu_time, ...
```

The tables and figures of the analysis (`docs/analysis_v1/tables.md`, `docs/figures/analysis_v1/`) are built from this
folder alone by `framework/scripts/analysis/` (`v1_analysis.py`, then
`v1_tables.py` and `v1_figures.py`; system Python 3 with numpy, scipy and matplotlib).

Per-setting tables are built from these files by
`framework/scripts/table_report.py` (it reads `framework/runs/exp/`; to use this folder, decompress a file there
first). A run is solved when its record's `status` is `"solved"` (`advevolve.eval.compare.solved`).

## Caveats an analysis needs

- **Denominators:** the tables report shares of *solvable* test sets (solved within 120 s by some row, or by the
  strongest planners at 600 s). Adding rows can add solvable sets, so a row's share can move slightly between table
  versions. Shares of *all* sets are computed directly from the records.
- **Noise:** retested on the same sets (`noise-retest-v1`), the evolved PIBT and LaCAM programs give the same outcome on
  every set; pp_pibt (tuned and evolved), which runs close to the 120 s limit, changes on 10–11% of the sets and
  solved 4 points more on a less loaded server (the paper reports this check). Small differences between rows need
  confidence intervals.
- **Left out:** runs superseded by the worker-pool memory fix (LaCAM S2, first attempt), runs lost to a laptop
  suspend, and runs that failed for lack of Claude (usage limit).
- **LA-MAPF** (`test-v1-S1-published`) ran with the memory cap on resident memory (its driver crashes under an
  address-space cap); `stats.reason` starts with `memory:` when it was stopped at 3 GB.
