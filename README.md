# Does Request Timing Change the Best GPU Batching Setting?

CSCI 4521 (Applied Machine Learning, University of Minnesota) final project. Authors: Anant Gupta and Myan Gupta.

Setting up the GPU benchmark? Read [`HANDOFF.md`](HANDOFF.md) first: windows, token counts, splits, the CSV schedules in `handoff/`, who does what, and how the benchmark was run on MSI.

## What this is

We test whether evenly spacing the start times of coding-agent sessions changes the best value of vLLM's `max_num_batched_tokens`, comparing 2,048 (small) with 8,192 (large) on `Qwen/Qwen3-0.6B`. "Best" means the highest goodput: requests per second that meet a first-token latency target and an inter-token latency target, both frozen from a pilot run. We also train a feed-forward network (PyTorch) and ridge regression (NumPy) to predict the goodput of a 30-second window from its schedule and the token limit, and judge both by MAE on test windows against a baseline that predicts the training mean. TabPFN is an optional extra-credit comparison.

**Status.** Tier A is finished: 16 of 16 runs on one NVIDIA A100-SXM4-40GB at the Minnesota Supercomputing Institute (MSI), in one Slurm job (10606036) inside an Apptainer container, with vLLM 0.18.1, torch 2.10.0+cu128, CUDA 12.8 and `--dtype half` (`results/environment.json`). The 16 runs sent 15,054 requests and none failed. The window tables hold 396 train, 188 validation and 208 test windows. The frozen latency targets are 1.100109 s for the first token and 0.051051 s between tokens, from the pilot at 60 sessions per 10 minutes. The benchmark ran through `scripts/run_msi.py` and `goodput/serving/msi.py`, which replay the exported CSV schedules in `handoff/`. `scripts/run_pilot.py`, `scripts/run_benchmark.py` and `goodput/schedule/replay.py` were not used for it and have been tested only against the stub server. The dry run and the notebook (without `USE_REAL`) use a stub server that treats both limits alike, so their numbers are not results.

**What the real results show** (`python scripts/analyze_experiment.py` and `python scripts/train_models.py --tabpfn` on the Tier A export). Goodput at 8,192 minus 2,048 tokens is +0.0117 requests per second under both arms. The 95% intervals are [-0.0050, +0.0284] over 5 stretches (original timing) and [-0.0227, +0.0462] over 3 (uniform timing), and the interaction is +0.0021 [-0.0042, +0.0083]. Every interval includes zero, so the data do not show that timing changes the best limit. Pooled test MAE in requests per second: training mean 0.3768, ridge 0.2773, network 0.2489 (seed 4521; mean over five seeds 0.2518, standard deviation 0.0074), TabPFN 0.2707. 30 of the 208 test windows have zero goodput, all in one stretch (`test-s0`), and they carry 59.3% of the ridge error and 57.9% of the network error. `results/` is git-ignored and not in the repository.

**Data.** TraceLab v0.0.2 (Zhu et al., [arXiv:2606.30560](https://arxiv.org/abs/2606.30560), CC BY 4.0). The file is about 100 MB, so `data/` is git-ignored. Save it as `data/raw/syfi_coding_trace.jsonl.gz`; its SHA-256 is `11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65`, and `python scripts/check_data.py --hash` prints `match` or `mismatch`. Never commit it.

## Setup

Run everything from this folder in the conda environment `csci-4521` (Python 3.12, numpy, pandas, matplotlib, scikit-learn, Jupyter, CPU PyTorch). Its `environment.yml` lives in the course `Code` folder, outside this repository.

- `pip install -r requirements.txt` adds `httpx` (version 0.28.1 was used), the one package that environment lacks, and `tabpfn`, the last line, for the extra credit only. Nothing else imports `tabpfn`; delete that line for a lighter install.
- vLLM is needed only for the GPU runbook, on Linux or WSL 2 with CUDA. No file here installs it, except `scripts/msi_a100.sbatch`, which installs vLLM 0.18.1 inside an MSI container.
- Tested with Python 3.12.14, numpy 2.5.3, pandas 3.0.6, matplotlib 3.11.2, scikit-learn 1.9.1, torch 2.15.0 (CPU) and httpx 0.28.1.

## Run order, no GPU

Without the trace, the tests, the dry run and the notebook still work (they build a small synthetic trace). The commands marked "trace" need the real file.

```
python -m unittest discover -s tests     # 335 tests, about 2 minutes; the 5 tests that need the trace skip with a message when data/raw/ is empty
python tests/support/dry_run.py                  # every script against a stub server, about 3 minutes, writes results/dry_run
python scripts/check_data.py             # trace: counts next to the expected counts
python scripts/window_check.py           # trace: 30 s against 60 s windows, from the schedule alone
python scripts/export_requests.py        # trace: rewrites handoff/
jupyter nbconvert --to notebook --execute final_project.ipynb   # about 4 minutes, dry-run data
```

The dry run skips finished steps. To run it again from scratch, pass a new folder: `python tests/support/dry_run.py --results-dir results/dry_run_2`.

## Run order, with a GPU

Every script from step 4 on takes `--results-dir` (default `results/`), and `serve_vllm.sh` reads the `RESULTS_DIR` environment variable. A pilot rung is the number of sessions replayed in a 10-minute pilot run; a benchmark stretch has `rung x 1200 / 600` sessions, which keeps the start rate of the pilot rung.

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

## How the benchmark was run on MSI

These files are the record of how the real runs were made. They are not the main path above, and they hard-code the real run (the 120-session schedule, pilot rungs 30, 60 and 120, 15,054 requests), so they do not replace steps 1 to 11.

- `scripts/msi_a100.sbatch pilot|benchmark`: a Slurm job on one A100 (partition `msigpu`, 12 hours) that pulls a `python:3.12-bookworm` Apptainer image, installs vllm 0.18.1, pandas 2.2.3 and httpx 0.28.1 under `results/msi_env`, runs `scripts/run_msi.py`, and for `benchmark` then runs `scripts/score_msi.py`.
- `scripts/run_msi.py`: checks that exactly one A100 is visible, starts a server for each limit through `goodput/serving/msi.py`, replays `handoff/pilot_requests.csv` or `handoff/benchmark_requests_n120.csv`, and writes under `results/msi/`. Pilot rungs 30, 60 and 120 ran; 240 did not.
- `goodput/serving/msi.py`: the server start, a replay client with strict completion checks, and `validate` for the CSV files.
- `scripts/score_msi.py`: rebuilds the window tables from a complete Tier A export, fits ridge, and writes the validation chart data and scores. It duplicates part of steps 12 to 14.
- Server flags, the same for both limits except `--max-num-batched-tokens` and the port (recorded in `results/server_<limit>.json`): `--dtype half --max-model-len 32768 --enable-prefix-caching --enable-chunked-prefill --enable-prompt-tokens-details --max-num-seqs 64 --gpu-memory-utilization 0.9 --seed 4521 --generation-config vllm --enforce-eager`. `scripts/serve_vllm.sh` differs: it passes `--dtype bfloat16` and leaves `--max-num-seqs`, `--enforce-eager` and `--generation-config` at the vLLM defaults.

Steps 12 to 15 read `results/` unless you pass `--results-dir results/msi`, the folder these scripts write.

## Folder map

| Path | What it is |
|---|---|
| `README.md`, `HANDOFF.md` | this file; the note for Myan (window ids, token counts, splits, the files in `handoff/`, who does what, how the benchmark was run on MSI) |
| `final_project.ipynb` | the pipeline step by step on dry-run data; one switch for real results |
| `config.py` | every number, each with its reason |
| `requirements.txt` | `httpx`, then `tabpfn` (extra credit only) |
| `.gitignore`, `.gitattributes` | keeps `data/` and `results/` out; LF line endings |
| `data/`, `results/` | the trace; run logs, window tables, models, figures (neither is in the repository) |
| `handoff/` | six CSV files: request schedules, split table and a sample, for the GPU benchmark |
| `goodput/data/` | `traces` (load TraceLab, keep the early part of each session that fits the context window), `splits` (70/15/15 by session, seeded), `prompts` (token-id prompts that reproduce the recorded prefix reuse) |
| `goodput/schedule/` | `runs` (gap caps, stretches, the original and uniform arms, index of dispersion), `plan` (manifest of runs, tiers, time estimates), `replay` (open-loop client: sends each request at its scheduled time, logs latencies), `window_choice`, `windows` (14 features, goodput labels, latency targets, scaling), `results` (paths and file readers and writers under `results/`) |
| `goodput/serving/` | `serving` (server record, /metrics, smoke test), `capacity` (KV cache arithmetic, suggested rungs), `pilot` (summaries, the rule for the operating point), `msi` (MSI server start and replay client, the record of the real runs) |
| `goodput/models/` | `dataset` (window tables on disk), `ridge` (NumPy: closed form, gradient descent as a check), `mlp` (`nn.Linear`, `F.relu`, `Dataset`, `DataLoader`, Adam, early stopping with `torch.save`), `fitting`, `metrics`, `evaluation`, `training`, and `tabpfn_model` (extra credit, the only pre-trained model) |
| `goodput/reporting/` | `analysis` (large minus small limit under each arm, per stretch), `figures` (the seven figures) |
| `scripts/` | `check_data`, `window_check`, `export_requests` (trace checks and the `handoff/` export); `plan_capacity`, `serve_vllm.sh`, `smoke_vllm`, `run_pilot`, `pick_operating_point`, `freeze_targets`, `make_manifest`, `run_benchmark` (GPU runbook steps 1 to 11); `build_windows`, `train_models`, `analyze_experiment`, `make_figures` (steps 12 to 15); `run_msi`, `score_msi` and `msi_a100.sbatch` (the record of the MSI run, see above) |
| `tests/` | unit tests grouped as `data`, `schedule`, `serving`, `models`, `reporting` and `scripts`; `support/` holds the synthetic fixtures, the stub server and `dry_run.py` |

Code under `goodput/` and `scripts/` imports only the standard library, NumPy, pandas, matplotlib, PyTorch and httpx, except `goodput/models/tabpfn_model.py`; `tests/scripts/test_imports.py` checks this.

`results/` layout: `server_<limit>.json`, `pilot/`, `operating_point.json`, `targets.json`, `manifest.csv`, `plan.json`, `runs/<run_id>/{logs.csv,meta.json}`, `windows/{train,validation,test}.csv`, `models/{metrics.json,test_predictions.csv}`, `checkpoints/` (temporary best weights of a training run), `analysis.json`, `figures/`. The MSI scripts write the same layout under `results/msi/`, plus `environment.json`, `pilot_summary.csv` and, from `score_msi.py`, `run_status.csv`, `chart_data.csv`, `validation_goodput.csv`, `ridge_predictions.csv`, `paired_goodput.csv`, `test_summary.csv`, `run_mae.csv` and `summary.json`. In `metrics.json`, `run_mae_summary` and `run_gaps` hold the per-run comparison; keys ending in `_ext_block_bootstrap` hold the extension intervals.

## Limitations

- **Submit-time proxy.** The trace has no usable submit time for Codex rounds, so every round uses its earliest timing event.
- **Open-loop replay.** Real agents wait for an answer before the next request. We replay at recorded times, so a slow server does not slow the sessions down.
- **One model, two limits.** Results are for `Qwen/Qwen3-0.6B` on one A100 (vLLM 0.18.1, `--enforce-eager`, `--max-num-seqs 64`), at 2,048 and 8,192 only.
- **Truncated pool.** Each session is cut at its first call that has no time, a zero token count, or does not fit the context window. The pool holds 6,810 sessions and 36,296 calls, skews short, and about 38% of its sessions are Codex.
- **Session-level split.** Splits are by session, not by user. One user holds 24.8% of the pool, so test sessions share a user with training sessions.
- **Mild clumping.** On the real train stretches the original arm has an index of dispersion of about 1.3 to 2.0 per 60 s bin (1 is Poisson, 0 is perfectly even), so the two arms may differ little.
- **Small data.** 396 train, 188 validation and 208 test windows, and 4 test runs (2 stretches, each at 2 limits): the per-run spreads and the bootstrap intervals are wide. Only `test-s0` saturated, so most of the per-run spread is the difference between the two stretches.
- **Ties in the pick accuracy.** In 64 of the 104 paired test windows the two limits have exactly the same goodput. `metrics.decision_scores` counts such a tie as a correct pick of the small limit, so the training-mean baseline, which always picks small, scores 0.79 mostly on ties.
- **Active sessions use the schedule.** The feature `active_sessions` counts a session as active from its first to its last scheduled send, so it uses schedule information known before the run and not an outcome of the server.
- **Window ids at the edge.** Window ids come from the exact scheduled time before rounding to milliseconds (see `HANDOFF.md`).

## References

Zhu et al., TraceLab v0.0.2, arXiv:2606.30560 (CC BY 4.0). Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023 (vLLM). Qwen3-0.6B model card (Hugging Face). TabPFN (Prior Labs): version 2 is Apache 2.0; the newer default model needs a license click-through or the `TABPFN_TOKEN` variable.
