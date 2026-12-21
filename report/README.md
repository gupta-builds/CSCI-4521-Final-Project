# report/

Figures, tables, equations and number checks for the final report. Everything here is derived from the experiment in this repository. The report text is not here.

## Regenerate everything

From the project root, with the `csci-4521` environment:

```
python scripts/make_report_assets.py
```

The script reads only `report/data/` and writes `report/figures/report/` (four report figures and one extra, each as a 300 dpi PNG and a vector PDF) and `report/tables/` (one CSV per table and `tables.md`, which pastes into Word). It needs no `data/` and no `results/` folder, and a rerun gives identical files.

To refresh `report/data/` from a results folder first (this needs the git-ignored `results/` from a full run):

```
python scripts/make_report_assets.py --collect-from results
```

## Contents

| Path | What it is |
| --- | --- |
| `data/` | The smallest set of inputs the figures and tables need (about 140 KB) |
| `figures/report/` | `fig1_schedule_and_correlations`, `fig2_network_and_loss`, `fig3_goodput_by_limit_and_arm`, `fig4_test_mae_and_scatter`, and `fig5_pilot_latency` |
| `figures/poster/` | The figures of the presented poster, copied unchanged from the git-ignored `results/figures` and `results/figures_s3` |
| `tables/` | `tables.md` and one CSV per table |
| `equations.md` | LaTeX of every equation, with the code each one matches |
| `NUMBERS_CHECK.md` | Every number, table, figure, equation and reference of the final report against the repository, and the earlier check of draft v9 |
| `REPORT_MAP.md` | Which file replaces which figure or table of the draft, and the handout checklist |

## Where each file in `data/` came from

| File | Source in a full run |
| --- | --- |
| `windows/train.csv`, `validation.csv`, `test.csv` | `results/windows/`, written by `scripts/build_windows.py` |
| `metrics.json`, `test_predictions.csv` | `results/models/`, written by `scripts/train_models.py --tabpfn` |
| `analysis.json` | `results/analysis.json`, written by `scripts/analyze_experiment.py` |
| `run_status.csv` | `results/run_status.csv` (one row per benchmark run) |
| `targets.json` | `results/targets.json`, written by `scripts/freeze_targets.py` |
| `pilot_summary.csv` | `results/pilot_support/summary.csv` |
| `environment.json`, `server_small.json`, `server_large.json` | the GPU job's records of its software and the two vLLM commands |
| `run_requests.csv`, `window_queue.csv`, `session_starts.csv` | counted from the per-request logs in `results/runs/` by `--collect-from`: requests, good requests and most outstanding per run; scheduled, finished, good and outstanding-at-start per window; and the session start times of the first training stretch (session ids are not kept) |

## Poster figures

`figures/poster/1_*` to `7_*` come from `scripts/make_figures.py` and can be redrawn from a full `results/` folder. The `s3*` files (five-seed table, loss curve, zero-marked scatter, per-run MAE and the architecture drawing) came from a script that is not in the repository, so they are kept as they were presented and `make_report_assets.py` does not regenerate them. Fig. 2 and Fig. 4 of `figures/report/` redraw the same content from the data.

## Licence and data

The trace is TraceLab v0.0.2 by Zhu et al., University of Washington, licensed CC BY 4.0 (https://github.com/uw-syfi/TraceLab). This folder holds only counts, timings and scores derived from it: no prompt text, no session ids and no part of the raw trace. The raw trace stays out of the repository.

## Why `results/` stays ignored

`results/` holds the raw request logs and every intermediate file of a full run, which is large and regenerable. `report/data/` is the curated copy that the report needs, so a clean clone can rebuild the figures and tables.
