# Does Request Timing Change the Best GPU Batching Setting?

Authors: Anant Gupta and Myan Gupta. Final project for CSCI 4521 (Applied Machine Learning) at the University of Minnesota. See [`HANDOFF.md`](HANDOFF.md) for the design, the request files that `scripts/export_requests.py` writes to `handoff/`, responsibilities and the MSI benchmark, and [`report/README.md`](report/README.md) for the report's figures, tables, equations and number checks.

## Overview

We investigate whether equally distributing the initiation times of code agent requests affects the optimal choice of vLLM’s `max_num_batched_tokens`, comparing small (2048) and large (8192) values, for model `Qwen/Qwen3-0.6B`. Optimal implies maximising ‘goodput’: requests/second satisfying both a first and inter-request latency requirement, which are fixed based on an initial (pilot) benchmark. We also develop two models, a feed-forward neural network (PyTorch) and ridge regression (NumPy), to predict goodput for a 30-second period, given a request schedule and maximum number of tokens, and compare them with a baseline that predicts the training-set mean. TabPFN is used for the extra-credit analysis.

## Results

Tier A has been completed: 16 runs on one NVIDIA A100-SXM4-40GB at the Minnesota Supercomputing Institute (MSI). No runs failed and 15,054 requests were processed. There are 396, 188 and 208 windows in the training, validation and test sets. The fixed first- and inter-request latency targets, 1.100109 and 0.051051 seconds, come from a pilot of 60 sessions per 10 minutes.

Goodput is +0.0117 requests/second greater for 8192 than 2048 tokens for both approaches. 95% confidence intervals are [-0.0050, +0.0284] (original timings) and [-0.0227, +0.0462] (uniform timings). The interaction effect is +0.0021 [-0.0042, +0.0083]. Since all intervals contain zero, there is no evidence that request scheduling affects the optimal token limit. Test set mean absolute errors (MAEs) in requests/second are: training set mean = 0.3768, ridge = 0.2773 and network (seed 4521) = 0.2489 (mean across 5 seeds = 0.2518, standard deviation 0.0074). TabPFN has MAE 0.2707. Of the 208 test windows, 30 have no goodput, all in one block labelled `test-s0`, and account for 59.3% and 57.9% of the ridge and network errors respectively.

`results/` is ignored by git. The dry-run and the notebook (with `USE_REAL` off) use a stub server that treats both token limits identically, so their numbers are not actual results.

## Data

TraceLab v0.0.2 (Zhu et al., arXiv:2606.30560, CC BY 4.0, GitHub `uw-syfi/TraceLab`), ~100MB and git-ignored. Download and store as `data/raw/syfi_coding_trace.jsonl.gz`. Its SHA-256 hash is 11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65; `python scripts/check_data.py --hash` indicates whether it matches.

## Setup

All commands run in the ‘csci-4521’ conda environment (Python 3.12.14, numpy, pandas, matplotlib, scikit-learn, Jupyter and CPU-based PyTorch; its `environment.yml` is in the course ‘Code’ directory). `pip install -r requirements.txt` adds httpx (0.28.1) and tabpfn (last line, extra credit only). vLLM is needed only for the GPU benchmark; only `scripts/msi_a100.sbatch` installs it.

## Running without a GPU

Without data, the tests, dry-run and notebook still run on a small artificial data-set. Commands labelled ‘trace’ need the data file.

```
python -m unittest discover -s tests     # 348 tests, 2 to 4 minutes
python tests/support/dry_run.py          # every script against a stub server, about 3 minutes
python scripts/check_data.py             # trace: counts next to the expected counts
python scripts/window_check.py           # trace: 30 s against 60 s windows
python scripts/export_requests.py        # trace: writes handoff/ (not in the repository)
jupyter nbconvert --to notebook --execute final_project.ipynb   # about 4 minutes, dry-run data
```

Five tests need the trace, two need `handoff/`, one needs `tabpfn` and two need a bash that can run Python; each skips with a message when its requirement is missing. None skip on the Windows laptop, where all four are present. On Myan’s macOS laptop (`handoff/` present) 8 skip.

## Running with a GPU

Scripts from step 3 take `--results-dir` (default `results/`). A benchmark has rung × 1200 / 600 sessions (a rung is the sessions in a 10 minute ‘pilot’).

1. `python scripts/plan_capacity.py --vram-gb <GiB>` suggests rungs for the pilot and manifest.
2. In a separate terminal, `bash scripts/serve_vllm.sh small`; then `python scripts/smoke_vllm.py` and `python scripts/run_pilot.py --limit small`. Stop the server and repeat with `large`.
3. `python scripts/pick_operating_point.py` selects a rung (at most 2% failed requests, small-limit first token P90 below 30 seconds); `--rung N` overrides.
4. `python scripts/freeze_targets.py`, then `python scripts/make_manifest.py` (prints the largest N that fits the splits, 340 for the real trace).
5. `python scripts/run_benchmark.py --limit large --tier A` on the running server; finished runs are skipped. Then restart the server with the other limit and run it with `--limit small`.
6. `python scripts/build_windows.py`, `python scripts/train_models.py` (`--tabpfn` for extra credit), `python scripts/analyze_experiment.py`, `python scripts/make_figures.py`. These need no GPU.

Set `USE_REAL = True` in `final_project.ipynb` to run it on the real results.

## Running the benchmark on MSI

The real jobs ran on one A100 in an Apptainer image (`python312-bookworm.sif`, from `docker://python:3.12-bookworm`, Python 3.12.16) with vLLM 0.18.1, torch 2.10.0+cu128, CUDA 12.8 and `--dtype half`, all with Myan’s `team_replay.py`. Job 10552606 ran `pilot.py` (30 sessions; sbatch options typed on the command line in the `.a100` container, so no `pilot.sbatch`), job 10570002 `continue_pilot.py` with `continue_pilot.sbatch` (60 and 120 sessions), and job 10606036 `benchmark.py` with `benchmark.sbatch`, `benchmark_tools.py` and `score_benchmark.py` (the 16 Tier A runs). None of these files is in this repository. `scripts/run_msi.py`, `goodput/serving/msi.py`, `scripts/score_msi.py` and `scripts/msi_a100.sbatch` are our later rewrite.

Myan found that `team_replay.py` and `goodput/serving/msi.py` agree on everything that affects a measurement: the success rule (HTTP 200, a first token, `[DONE]`, exact token count), prompts (3,593 rebuilt prompts were identical), seeds, timeouts, timestamps and vLLM options. They differ in `trust_env` (the jobs set `NO_PROXY`), a stricter smoke check, where failure counts are kept, progress printing and the end of metrics polling. `run_msi.py` adds a 2% failure rule that `benchmark.py` lacked (no request failed).

On each server the runs went train-s0, train-s1 and validation-s0 (each original, then uniform), then test-s0 and test-s1. 8192 ran first and the server restarted once, for 2048 (about 56 s). Within a limit there was no restart or cache reset, and runs were less than 1 s apart. `scripts/serve_vllm.sh` specifies `--dtype bfloat16`, which the MSI jobs did not use (see `results/server_<limit>.json`).

## Folder map

| Path | What it is |
|---|---|
| `config.py`, `final_project.ipynb` | every number with its reason; the pipeline on dry-run data |
| `goodput/` | `data`, `schedule`, `serving`, `models` (ridge, network, TabPFN) and `reporting`, one per pipeline stage |
| `scripts/`, `tests/` | the commands above; unit tests with `support/` fixtures and stub server |
| `data/`, `results/`, `handoff/` | the trace; run logs, windows, models, figures; the request schedules from `scripts/export_requests.py` (none is in the repository) |
| `report/` | the report's data, figures, tables, equations and number checks, rebuilt by `python scripts/make_report_assets.py` |

Code under `goodput/` and `scripts/` imports only the standard library, NumPy, pandas, matplotlib, PyTorch and httpx, except `goodput/models/tabpfn_model.py`; `tests/scripts/test_imports.py` checks this.

## Limitations

- **One model, two constraints.** Just one model (`Qwen/Qwen3-0.6B`) on a single A100 (`--enforce-eager`, `--max-num-seqs 64`), and only 2048 and 8192 tokens.
- **Open loop.** Real agents wait for a response before their next request; we re-play at specified times, so a slow server does not slow the sessions.
- **Truncated.** Sessions are cut at their first ‘timeless’, zero-length or non-fitting query, leaving 6,810 sessions and 36,296 queries from 8,058 in the raw file; around 38% of the pool is Codex type.
- **Per-session splits.** One user accounts for 24.8% of sessions, so some test sessions share users with training sessions.
- **Limited data.** There are four test runs (two stretches at two token limits, original timing only). Both the inter-experiment and bootstrapped ranges are large.
- **Equal goodputs.** For 64 of 104 test window pairs the two constraints produce identical goodputs. The baseline, which always chooses the smaller, gets 0.79 mostly through such ties.
- **Prefix cache.** The prefix cache was not reset between runs. The original arm always ran before the uniform arm on the same server with the same prompt seed, and all 8192 runs came before the one restart, so a warm cache for the second arm cannot be ruled out. Validation hit rates (original, then uniform): 0.582 and 0.733 (2048), 0.534 and 0.622 (8192); every run is in `report/tables/cache_hit_rates.csv`.

## References

Zhu et al., TraceLab v0.0.2, arXiv:2606.30560 (CC BY 4.0). Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023 (vLLM). Qwen3-0.6B model card (Hugging Face). TabPFN (Prior Labs): the version 2 weights are Apache 2.0 with an attribution requirement; the newer default weights need a licence click-through or the `TABPFN_TOKEN` variable.
