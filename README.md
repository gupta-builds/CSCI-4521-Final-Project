# Does evenly spacing session starts change the best token limit?

CSCI 4521 (Applied Machine Learning, University of Minnesota) final project. Authors: Anant Gupta and Myan.

Setting up the GPU benchmark? Read [`HANDOFF.md`](HANDOFF.md) first: windows, token counts, splits, the CSV schedules in `handoff/`, who does what, and the Colab start.

## What this is

We test whether evenly spacing the start times of coding-agent sessions changes the best value of vLLM's `max_num_batched_tokens`, comparing 2,048 (small) with 8,192 (large) on `Qwen/Qwen3-0.6B`. "Best" means the highest goodput: requests per second that meet a first-token latency target and an inter-token latency target, both frozen from a pilot run. We also train a feed-forward network (PyTorch) and ridge regression (NumPy) to predict the goodput of a 30-second window from its schedule and the token limit, and judge both by MAE on test windows against a baseline that predicts the training mean. TabPFN is an optional extra-credit comparison.

**Status.** Nothing has run on a GPU yet. The code, the tests, the dry run and the notebook work, but there are no real latency or goodput results. Numbers from the dry run and the notebook come from a stub server that treats both limits alike, so they are not results.

**Data.** TraceLab v0.0.2 (Zhu et al., [arXiv:2606.30560](https://arxiv.org/abs/2606.30560), CC BY 4.0). The file is about 100 MB, so `data/` is git-ignored. Save it as `data/raw/syfi_coding_trace.jsonl.gz`; its SHA-256 is `11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65`, and `python scripts/check_data.py --hash` prints `match` or `mismatch`. Never commit it.

## Setup

Run everything from this folder in the conda environment `csci-4521` (Python 3.12, numpy, pandas, matplotlib, scikit-learn, Jupyter, CPU PyTorch). Its `environment.yml` lives in the course `Code` folder, outside this repository.

- `pip install -r requirements.txt` adds `httpx` (version 0.28.1 was used), the one package that environment lacks, and `tabpfn`, the last line, for the extra credit only. Nothing else imports `tabpfn`; delete that line for a lighter install.
- vLLM is needed only for the GPU runbook, on Linux or WSL 2 with CUDA. No file here installs it.
- Tested with Python 3.12.14, numpy 2.5.3, pandas 3.0.6, matplotlib 3.11.2, scikit-learn 1.9.1, torch 2.15.0 (CPU) and httpx 0.28.1.

## Run order, no GPU

Without the trace, the tests, the dry run and the notebook still work (they build a small synthetic trace). The commands marked "trace" need the real file.

```
python -m unittest discover -s tests     # about 80 s; tests that need the trace or tabpfn skip with a message
python tests/support/dry_run.py                  # every script against a stub server, about 3 minutes, writes results/dry_run
python scripts/check_data.py             # trace: counts next to the expected counts
python scripts/window_check.py           # trace: 30 s against 60 s windows, from the schedule alone
python scripts/export_requests.py        # trace: rewrites handoff/
jupyter nbconvert --to notebook --execute final_project.ipynb   # about 3 minutes, dry-run data
```

The dry run skips finished steps. To run it again from scratch, pass a new folder: `python tests/support/dry_run.py --results-dir results/dry_run_2`.

## Run order, with a GPU

Every script takes `--results-dir` (default `results/`). A pilot rung is the number of sessions replayed in a 10-minute pilot run; a benchmark stretch has `rung x 1200 / 600` sessions, which keeps the start rate of the pilot rung.

1. `python scripts/plan_capacity.py --vram-gb <GiB>`: KV cache size, sessions that fit, and a `suggested rungs:` line. Pass the same `--rungs` to steps 4, 5, 6 and 8, and leave `--pilot-size` at its default.
2. `bash scripts/serve_vllm.sh small` in its own terminal. It writes `results/server_small.json`, then starts `vllm serve` with `--max-model-len 32768`, prefix caching, `--max-num-batched-tokens 2048` and a fixed seed.
3. `python scripts/smoke_vllm.py`: all four checks must pass (first token arrives, prompt length matches, output length matches, a repeated prefix is served from the cache).
4. `python scripts/run_pilot.py --limit small`.
5. Stop the server, `bash scripts/serve_vllm.sh large`, then `python scripts/run_pilot.py --limit large`.
6. `python scripts/pick_operating_point.py`: prints the pilot table and picks the rung (at most 2% failed requests, highest rung with a small-limit first-token P90 under 30 s). `--rung N` overrides it.
7. `python scripts/freeze_targets.py`: writes `results/targets.json`; refuses to overwrite it without `--force`.
8. `python scripts/make_manifest.py`: every run with its estimated minutes, hours per tier, and the index of dispersion of starts in both arms. If N does not fit the splits it prints the largest N that does (340 on the real trace).
9. `python scripts/run_benchmark.py --limit large --tier A` for the server that is up. It refuses to run if `server_<limit>.json` is for another limit, and skips finished runs.
10. Stop the server, start the other limit, and run `python scripts/run_benchmark.py --limit small --tier A`.
11. Tier B (a third train and a third test stretch) is optional: repeat 9 and 10 with `--tier B`.
12. `python scripts/build_windows.py`
13. `python scripts/train_models.py` (add `--tabpfn` for the extra credit)
14. `python scripts/analyze_experiment.py`
15. `python scripts/make_figures.py`

Steps 12 to 15 need no GPU and no server. After step 13, set `USE_REAL = True` in `final_project.ipynb` to run its sections on the real results.

## Folder map

| Path | What it is |
|---|---|
| `README.md` | this file: setup, run order, folder map, limitations |
| `HANDOFF.md` | for Myan: window ids, token counts, splits, the files in `handoff/`, who does what, Colab start |
| `final_project.ipynb` | the pipeline step by step on dry-run data; one switch for real results |
| `config.py` | every number, each with its reason |
| `requirements.txt` | `httpx`, then `tabpfn` (extra credit only) |
| `.gitignore`, `.gitattributes` | keeps `data/` and `results/` out; LF line endings |
| `data/` | the trace (not in the repository) |
| `results/` | run logs, window tables, models, figures (not in the repository, see below) |
| `handoff/` | six CSV files: request schedules, split table and a sample, for the GPU benchmark |
| `goodput/traces.py` | load TraceLab, keep the early part of each session that fits the context window |
| `goodput/splits.py` | 70/15/15 split by session, seeded |
| `goodput/runs.py` | gap caps, stretches, the original and uniform arms, index of dispersion |
| `goodput/prompts.py` | token-id prompts that reproduce the recorded prefix reuse |
| `goodput/replay.py` | open-loop replay client: sends each request at its scheduled time and logs latencies |
| `goodput/serving.py` | server record and /metrics, replay with metrics, the smoke test |
| `goodput/capacity.py` | KV cache arithmetic for a GPU, suggested pilot rungs |
| `goodput/pilot.py` | pilot summaries, the default rule for the operating point, the table |
| `goodput/plan.py` | the manifest of runs, tiers, time estimates |
| `goodput/window_choice.py` | scheduled requests per window, used to choose the window length |
| `goodput/results.py` | paths and file readers and writers under `results/` |
| `goodput/windows.py` | windows: 14 features, goodput labels, latency targets, scaling |
| `goodput/dataset.py` | window tables on disk |
| `goodput/ridge.py` | ridge in NumPy: closed form, and gradient descent as a check |
| `goodput/mlp.py` | feed-forward network (`nn.Linear`, `F.relu`, `Dataset`, `DataLoader`, Adam, early stopping with `torch.save`) |
| `goodput/fitting.py` | ridge penalty choice, network grid, five seeds |
| `goodput/metrics.py` | MAE, baseline, per-run MAE and gaps, block bootstrap (extension), decision scores |
| `goodput/evaluation.py` | the test report |
| `goodput/training.py` | trains and scores every model |
| `goodput/analysis.py` | large minus small limit under each arm, per stretch |
| `goodput/figures.py` | the seven figures |
| `extra_credit/tabpfn_model.py` | zero-shot TabPFN, the only place a pre-trained model is allowed |
| `scripts/check_data.py`, `window_check.py`, `export_requests.py` | trace checks and the `handoff/` export (no GPU) |
| `scripts/plan_capacity.py`, `serve_vllm.sh`, `smoke_vllm.py` | GPU runbook steps 1 to 3 |
| `scripts/run_pilot.py`, `pick_operating_point.py`, `freeze_targets.py` | GPU runbook steps 4 to 7 |
| `scripts/make_manifest.py`, `run_benchmark.py` | GPU runbook steps 8 to 11 |
| `scripts/build_windows.py`, `train_models.py`, `analyze_experiment.py`, `make_figures.py` | runbook steps 12 to 15 (no GPU) |
| `tests/<area>/test_*.py` | unit tests, grouped by purpose: `data`, `schedule`, `serving`, `models`, `reporting`, `scripts` |
| `tests/support/helpers.py`, `stub_vllm.py` | synthetic sessions, trace records and window tables; a stub server that streams like vLLM |
| `tests/support/dry_run.py` | the whole pipeline against the stub and a synthetic trace |

Code under `goodput/` and `scripts/` imports only the standard library, NumPy, pandas, matplotlib, PyTorch and httpx; `tests/scripts/test_imports.py` checks this.

`results/` layout: `server_<limit>.json`, `pilot/`, `operating_point.json`, `targets.json`, `manifest.csv`, `plan.json`, `runs/<run_id>/{logs.csv,meta.json}`, `windows/{train,validation,test}.csv`, `models/{metrics.json,test_predictions.csv}`, `checkpoints/` (temporary best weights of a training run), `analysis.json`, `figures/`. In `metrics.json`, `run_mae_summary` and `run_gaps` hold the per-run comparison; keys ending in `_ext_block_bootstrap` hold the extension intervals.

## Limitations

- **Submit-time proxy.** The trace has no usable submit time for Codex rounds, so every round uses its earliest timing event.
- **Open-loop replay.** Real agents wait for an answer before the next request. We replay at recorded times, so a slow server does not slow the sessions down.
- **One model, two limits.** Results are for `Qwen/Qwen3-0.6B` on one GPU, at 2,048 and 8,192 only.
- **Truncated pool.** Each session is cut at its first call that has no time, a zero token count, or does not fit the context window. The pool holds 6,810 sessions and 36,296 calls, skews short, and about 38% of its sessions are Codex.
- **Session-level split.** Splits are by session, not by user. One user holds 24.8% of the pool, so test sessions share a user with training sessions.
- **Mild clumping.** On the real train stretches the original arm has an index of dispersion of about 1.3 to 2.0 per 60 s bin (1 is Poisson, 0 is perfectly even), so the two arms may differ little.
- **Small data.** A few hundred windows per split and 4 to 6 test runs: the per-run spreads and the bootstrap intervals are wide, and the models may not beat the baseline by much.
- **Window ids at the edge.** Window ids come from the exact scheduled time before rounding to milliseconds (see `HANDOFF.md`).

## References

Zhu et al., TraceLab v0.0.2, arXiv:2606.30560 (CC BY 4.0). Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023 (vLLM). Qwen3-0.6B model card (Hugging Face). TabPFN (Prior Labs): version 2 is Apache 2.0; the newer default model needs a license click-through or the `TABPFN_TOKEN` variable.
