# Refit

Code and data of the paper

> **Refit: LLM-Driven Adaptation of MAPF Algorithms to New Agent Models**<br>
> Eyal Weiss, Yulun Zhang, Philip Huang, He Jiang and Jiaoyang Li, Carnegie Mellon University<br>
> [arXiv:2612.27557](https://arxiv.org/abs/2612.27557)<br>
> Accepted to the 8th International Workshop on Multi-Agent Path Finding (WoMAPF) at AAAI 2027

Multi-agent path finding (MAPF) algorithms assume agents that occupy one cell, whereas warehouse robots differ in
size, occupy several cells and sweep cells as they turn. Refit adapts a MAPF algorithm to such agents automatically:
given an implementation of the algorithm with one decision function left open and code that models the agents, a
large language model (LLM) writes that function inside a fixed evolutionary loop.

This repository holds Refit, the three algorithm implementations it was applied to (PIBT, LaCAM and `pp_pibt`, a
hybrid of prioritized planning and PIBT), the baselines, every result behind the paper's tables and figures, every
program the runs chose, and every LLM request and response of the runs.

## Contents

| Path | What it holds |
| --- | --- |
| `framework/advevolve/` | The Python package: geometry and validator (`core/`), hosts and baselines (`planners/`), slots, contracts and the toolbox (`slots/`), the loop, the prompts and the LLM clients (`designer/`, `coevo/`), instance and map generation (`adversary/`), evaluation (`eval/`), text drawings of instances for the prompts (`viz/`) |
| `framework/native/` | C++ sources: the reservation table and space-time A* (`stcore/`, pybind11) and the driver for the LA-MAPF solvers (`lamapf/`) |
| `framework/recipes/v1.json` | The fixed version v1 of Refit: every parameter of the loop, the selection and the tests |
| `framework/scripts/` | Command-line tools (see "Scripts" below) |
| `framework/experiments/` | The spec of every result file: instances, candidates (with their program sources) and limits |
| `framework/data/layouts/` | The maps: the nine 32x32 map types by seed (`suite/`) and their 64x64 versions (`suite64/`); one earlier warehouse map is the default of `make_specs.py` |
| `framework/tests/` | The test suite |
| `docs/metrics_reports/` | Three small files that the scripts read: the target densities of the benchmark (`headroom_suite.json`) and the tuned parameters of `pp_pibt` and of the LNS2 port |
| `data/v1/` | All results of the main study, with its own README: the 63 runs, the chosen programs, the result files |
| `data/gpt62sol/` | The programs chosen in the 39 runs with the second LLM |
| `data/llm_logs/` | One file per run: every LLM request in order (generation, operator, parents, model, token usage, user prompt and response); 4,940 requests |
| `data/checks/` | Further checks: the pick among the second LLM's runs, the swap test (each chosen PIBT program in the LaCAM host and the reverse), the LNS2 port with five times the time, MD-PIBT tuned, the LA-MAPF solvers on samples of three settings, and the 64x64 maps |

## Setup

Python 3.12 (3.9 or later works). The exact versions of the dependencies are in `framework/requirements-server.txt`.

```bash
cd framework
python3 -m venv .venv && .venv/bin/pip install -r requirements-server.txt
bash scripts/build_stcore.sh        # optional: the C++ search core; without it the Python version runs (slower)
.venv/bin/python -m pytest -q       # tests of solvers that are not installed are skipped
```

The published solvers are not included. They are fetched from their authors' repositories (MIT licenses):

- LA-MAPF solvers: `bash scripts/build_lamapf.sh` clones LayeredMAPF at the pinned commit and builds the driver
  (g++, Boost and Eigen headers).
- MD-PIBT: clone https://github.com/lunjohnzhang/MD-PIBT at commit 650da4d into `external/MD-PIBT` next to
  `framework/` (or set `ADVEVOLVE_MDPIBT` to its `oneshot/MDPIBT_bigagents/multi_size_MDPIBT.py`).

## Quick check

Three commands rerun a small part of one test, with no LLM calls, and compare the outcome with the published
records. Here, the three PIBT programs of setting S2 run on 40 test instances at the low density (a few minutes on
four cores):

```bash
.venv/bin/python scripts/make_example_spec.py experiments/test-v1-S2-pibt.json --sets 8 --out runs/example-S2-pibt.json
.venv/bin/python scripts/run_spec.py runs/example-S2-pibt.json --out runs/exp/example-S2-pibt --workers 4
.venv/bin/python scripts/make_example_spec.py --compare runs/exp/example-S2-pibt/results.json ../data/v1/results/test-v1-S2-pibt.json.gz
```

The last command prints, per program, the instances solved here and in the published file and the number with the
same outcome.

## Reproducing results

Any result file can be recomputed from its spec, with no LLM calls:

```bash
.venv/bin/python scripts/run_spec.py experiments/test-v1-S2-pibt.json --out runs/exp/test-v1-S2-pibt --workers 32 --any-code
```

- **Size.** The test of one algorithm in one setting is 4,320 planner runs (three programs on 1,440 instances), each
  in its own process with up to 120 s and 3 GB. A rerun resumes where the last one stopped.
- **Reading a published result.** The report scripts (`table_report.py`, `size_report.py`,
  `analysis/swap_analysis.py`) read `runs/exp/<name>/results.json`. To use a published file, decompress it there
  first: `mkdir -p runs/exp/<name> && zcat ../data/checks/<name>.json.gz > runs/exp/<name>/results.json` (or from
  `../data/v1/results/`).
- **`--any-code`.** Every spec records a hash of the planner code it was made for, and `run_spec.py` refuses to
  run a spec on other code unless this option is given. The specs carry the hashes of the versions that produced
  the results. This copy's hash differs from all of them, because comments were edited for the release.
- **Machine dependence.** Results depend on the machine's speed only near the time limit. Retesting the same
  programs on the same instances changes the outcome of a few instances; the paper reports this check.

To read a result file, see `data/v1/README.md`. The numbers of the paper's tables and figures are computed from
`data/` by `framework/scripts/analysis/v1_analysis.py`, then `v1_tables.py` and `v1_figures.py` (system Python 3
with numpy, scipy and matplotlib; they write to `docs/`). The definitions of every reported quantity (solvable
instances, the output of a pair, cost ratios, confidence intervals) are at the top of `v1_analysis.py`.

## Running Refit

A training run evolves the open function of one algorithm for one setting. It calls the LLM about 50 times (40 to
80) and evaluates the programs in parallel worker processes:

```bash
.venv/bin/python scripts/run_recipe.py train --setting S2 --family pibt --run 1 --host local:8 --frozen ..
```

- `--host local:8` evaluates on this machine with 8 workers. An ssh host name from `~/.ssh/config` evaluates
  there instead: the code is copied to `~/AdvEvolve` on that host with rsync, and the host needs a Python
  environment with the dependencies at `~/miniforge3/envs/advevolve/bin/python` (`RemoteHost` in
  `advevolve/eval/remote.py`).
- `--frozen DIR` names the copy of this repository whose code the run executes; `..` is this checkout. For a
  series of runs, use a separate copy (for example `git worktree add ../refit-frozen`, with the C++ core built
  there), so that edits made while a run is under way do not change it.
- The command starts the run in the background and returns. The run writes to `runs/v1-S2-pibt-r1/` and its log
  is `runs/v1-S2-pibt-r1.log`. Add `--dry` to print the full command without running it.

Refit's output for an algorithm and a setting is picked among three runs (`select`, then `test`;
`run_recipe.py --help`).

**The LLM.** Without `--llm`, the run uses the paper's setup: Claude Opus 5.5 at high reasoning effort through the
`claude` command-line tool, which must be installed and logged in. The second LLM of the paper ran through the
`codex` command-line tool (`--llm codex:gpt-6.2-sol@high --variant +gpt62sol`). Both tools run with their own
tools turned off and a fresh session per request. Their versions and system behavior change over time and are
outside this repository's control. For new work, the API clients are the stable route:

| `--llm` | Needs |
| --- | --- |
| `anthropic:claude-opus-5-5@high` | `pip install anthropic`, `ANTHROPIC_API_KEY` |
| `openai:<model>@<base_url>` | `pip install openai`, `OPENAI_API_KEY`; any OpenAI-compatible endpoint |
| `openrouter:<model>?effort=high` | `OPENROUTER_API_KEY` |
| `agy:<model>` | none: Gemini through the Antigravity command-line tool and its own login (no result of the paper uses it) |

A run with `--llm` needs a name suffix (`--variant +myllm`), so that it is not taken for a run of v1. The
paper's results were produced through the command-line tools, not through these clients.

**Cost.** The 63 Claude runs of the main study cost between 2 and 22 dollars each at API prices (10 on average);
`data/v1/runs.csv` has each run's requests, tokens and cost.

**The prompts.** `advevolve/designer/prompts.py` builds them. The system prompt of every run is in
`data/v1/runs/<run>/system_prompt.txt.gz`, and the user prompt and the response of every request are in
`data/llm_logs/`. The paper's appendix reproduces one system prompt and one user prompt.

## Safety

This is research code for reproducing the paper's experiments and for running Refit on your own machines with
your own inputs. It is not hardened for input from strangers, for shared services or for unattended use.

The evaluating Python process compiles and executes every program that the LLM writes, and every program source
that a spec file carries. A static check admits a short list of modules and rejects dynamic code, file access and
access to private attributes. It prevents accidents, and it is not a sandbox: a deliberately crafted program could
get around it. Planner runs are separate processes under a time limit and a memory cap; this bounds their
resources and nothing else.

- Run only specs and programs from this repository, or ones that you made.
- If you do not trust the LLM that writes the programs, run the evaluation in a container or under a separate
  account with no credentials.
- The API clients read keys from the environment (`OPENROUTER_API_KEY` may instead be the first line of
  `~/.config/advevolve/openrouter_key`). The code keeps them out of run records and
  removes them from error messages where it recognizes them; treat the error output and logs of your own runs as
  private all the same.
- `scripts/build_lamapf.sh` passes its paths through a shell: build in a directory whose path has no spaces or
  shell characters.

## Names in the code

The code and the data use the working names of the project, which differ from the paper's terms:

| In the paper | In the code and data |
| --- | --- |
| Refit | the package `advevolve` (the project's first name) |
| algorithm, host | `family`: `pibt`, `lacam`, `pp_pibt`; the hosts are in `planners/` |
| slot | `pibt.generator`, `lacam.generator`, `pp_pibt.replan` (`slots/spec.py`) |
| port (the start program) | the slot's built-in component, also called the baseline |
| the fixed version v1 | recipe v1 (`recipes/v1.json`) |
| generation | round |
| request | call |
| a pair of an algorithm and a setting | cell |
| the LNS2 port | `planners/lns2.py` |
| settings S1, S2, S3, R, H | the same names (`advevolve/settings.py`) |
| the two servers and the laptop | `host_a`, `host_b`, `host_c` in run records |

Runs are named `v1[variant]-<setting>-<family>-r<k>`. The variants are `+notoolbox` and `+whrandom` (ablations),
`+sampling` (independent sampling, no feedback), `+transfer` (a run started from another setting's program) and
`+gpt62sol` (the second LLM). A "task set" in a spec is a group of five instances on one map.

Three groups of result files are superseded and kept for the record; the analysis does not use them:
`test-v1-<setting>-lns2` (replaced by `-lns2b`), `tune-lns2-v1-*` (replaced by `tune-lns2b-v1-*`), and `tune-v1` with
`tune-v1-val` (replaced by `tune-v1b` and `tune-v1H`).

Some comments, and `data/v1/README.md`, cite working notes (files under `docs/`, a log) and scripts of earlier
experiments that are not part of this repository; the paper and this file replace them.

## Scripts

| Purpose | Scripts in `framework/scripts/` |
| --- | --- |
| Run | `run_spec.py` (evaluate a spec, no LLM), `run_recipe.py` (train, select, test, baselines), `run_coevo.py` (the loop itself, called by `run_recipe.py`), `make_example_spec.py` (the quick check) |
| Selection and tables | `select_final.py`, `table_report.py`, `size_report.py`, `analysis/` (`v1_analysis.py`, `v1_tables.py`, `v1_figures.py`, `swap_analysis.py`) |
| Specs of the paper's experiments | `make_specs.py`, `make_published_baselines.py`, `make_lns2_baseline.py`, `tune_baseline.py`, `make_port_tuned.py`, `make_budget_curve.py`, `make_cov_row.py`, `make_certification.py`, `make_long_budget.py`, `make_swap_test.py`, `make_size_eval.py`, `analysis/make_common_val.py`, `analysis/make_common_val_variant.py`, `analysis/make_noise_retest.py` |
| Benchmark construction | `make_suite_sweep.py`, `headroom_map.py`, `make_pertype_sweep.py`, `make_structure_calibration.py` |
| Build and data | `build_stcore.sh`, `build_lamapf.sh`, `lamapf_rss_cap.py`, `export_v1_data.py` |
| Earlier experiments, not in the paper | `make_arm_eval.py`, `run_curriculum.py`, `make_task_config.py`, `make_ablation.py` (an adversary that searches for hard instances, a curriculum over settings). They stay because the scripts above import parts of them; their own command lines need files and helpers that are not included. The same holds for `advevolve/adversary/qdmapper.py` and `bank.py`, which `run_coevo.py` imports and recipe v1 does not use |

## Citation

```bibtex
@misc{weiss2026refit,
  title  = {Refit: {LLM}-Driven Adaptation of {MAPF} Algorithms to New Agent Models},
  author = {Weiss, Eyal and Zhang, Yulun and Huang, Philip and Jiang, He and Li, Jiaoyang},
  year   = {2026},
  eprint = {2612.27557},
  archivePrefix = {arXiv},
}
```

## License

MIT (`LICENSE`). The published solvers that the build scripts fetch keep their own licenses.
`framework/native/lamapf/patches/` holds a one-line correction to LayeredMAPF, whose code is its authors' (MIT).
