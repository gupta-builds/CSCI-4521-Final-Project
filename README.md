# Does evenly spacing session starts change the best token limit?

CSCI 4521 (Applied Machine Learning, University of Minnesota) final project.

Authors: Anant Gupta and Myan.

Setting up the GPU benchmark? Start with [`HANDOFF.md`](HANDOFF.md): window length, token counts, splits, the CSV schedules in `handoff/`, and who does what.

## Data and attribution

The data is TraceLab v0.0.2 (Zhu et al., [arXiv:2606.30560](https://arxiv.org/abs/2606.30560)), released under CC BY 4.0. The data is not in this repository: the trace file is about 100 MB, too large for a normal git repository, so `data/` is git-ignored. Download it from the TraceLab source linked above and put it in `data/raw/syfi_coding_trace.jsonl.gz` (see Setup).

## Status

Nothing has run on a GPU yet. The code, the unit tests and a dry run against a stub server all work, but there are no real latency or goodput results. Every number in this handout that comes from the trace was measured with `scripts/check_data.py`, `scripts/window_check.py` or `scripts/make_manifest.py` on the real data file. The GPU is not chosen yet, so the sizing scripts take the GPU memory as an argument.

## What this project does

We test whether evenly spacing the start times of coding-agent sessions changes the best value of vLLM's `max_num_batched_tokens` (the cap on tokens processed in one scheduler step). We compare two values, a small one (2,048) and a large one (8,192). "Best" means the highest goodput: requests per second that meet a first-token latency target and a mean inter-token latency target. Both targets are frozen from a pilot run, so every later run is judged by the same rule.

We also train two models that predict the goodput of a 30-second window from its request schedule and the token limit: a feed-forward network in PyTorch written from scratch, and ridge regression in NumPy. Both are judged by mean absolute error (MAE) on test windows against a baseline that always predicts the training mean. TabPFN is an optional extra-credit comparison.

The data is TraceLab v0.0.2. The served model is `Qwen/Qwen3-0.6B`, with a 32,768-token context window.

## What the models do (and do not do)

A model reads the features of one window (how many requests were sent, how bursty they were, how many new tokens they carried, which limit was used) and predicts the goodput of that window. This is a what-if model: it describes a window and predicts its goodput. It is not a forecast of the future. No feature uses a measured latency, a finish time or an outcome.

There are 14 features: `request_count`, `mean_arrival_gap`, `max_arrival_gap`, `peak_rate` (the busiest one-second bin), `mean_new_tokens`, `max_new_tokens`, `total_new_tokens`, `mean_input_tokens`, `mean_output_tokens`, `max_output_tokens`, `active_sessions`, `prev_total_new_tokens`, `token_limit`, `total_new_tokens_over_limit`.

## Layout

```
config.py              every number, each with its reason in a comment
goodput/
  traces.py            load TraceLab; keep the early part of each session that fits the context window
  splits.py            70/15/15 split by session, seeded
  uniform.py           evenly spaced session starts
  runs.py              gap caps, stretches, the original and uniform arms, index of dispersion
  prompts.py           token-id prompts that reproduce the recorded prefix reuse
  replay.py            open-loop replay client: sends each request at its scheduled time, logs latencies
  serving.py           /metrics reading, replay with metrics, check that the server matches the limit
  smoke.py             the four checks of the smoke test
  capacity.py          KV cache arithmetic for a given GPU, suggested pilot rungs
  pilot.py             pilot summaries, the default rule for the operating point, the table
  plan.py              the manifest of runs, tiers, time estimates
  window_choice.py     scheduled requests per window, used to choose the window length
  results.py           files under results/
  windows.py           30-second windows: 14 features, goodput labels, latency targets, scaling
  dataset.py           window tables on disk
  ridge.py             closed-form ridge regression in NumPy
  mlp.py               feed-forward network in PyTorch (nn.Linear and nn.ReLU, Adam)
  fitting.py           ridge penalty choice, network grid, five seeds
  metrics.py           MAE, baseline, moving-block bootstrap, per-run MAE, decision scores
  evaluation.py        the test report
  training.py          trains and scores everything
  analysis.py          the experiment question: large minus small under each arm
  figures.py           the seven figures
extra_credit/
  tabpfn_model.py      zero-shot TabPFN (the only place a pre-trained model is allowed)
scripts/               one script per step of the runbook below, plus export_requests.py (writes handoff/)
handoff/               CSV request schedules for the GPU benchmark (see HANDOFF.md)
tests/                 unit tests, a stub vLLM server, and dry_run.py
```

Code under `goodput/` and `scripts/` imports only the standard library, NumPy, pandas, matplotlib, PyTorch and httpx. `tests/test_extra_credit.py` checks this by reading the imports.

## Setup

Use the conda environment `csci-4521` (Python 3.12). The only extra package is `httpx`, listed in `requirements.txt`, and the environment already has it. Nothing here installs anything.

Put `syfi_coding_trace.jsonl.gz` in `data/raw/`. The folder is git-ignored. Never commit the data.

These commands need no GPU:

```
python -m unittest discover -s tests         # about 70 seconds; four tests need the real trace and skip without it
python scripts/check_data.py                 # counts from the trace next to the expected counts
python scripts/check_data.py --hash          # prints match or mismatch for the file's SHA-256
python scripts/window_check.py               # compares 30 s and 60 s windows using the request schedule only
python tests/dry_run.py                      # the whole pipeline against a stub server, about 3 minutes
```

## Choosing the window length

`scripts/window_check.py` counts scheduled requests per window inside the 20-minute start span, for rungs 30, 60, 120 and 240 and for 30 s and 60 s windows, in both arms. The rule is: keep 30 s if, at rung 60 in the original arm, the median window holds at least 8 requests and fewer than 25% of windows hold fewer than 3. On the real trace the median is 10.5 and 5% of windows are that sparse, so we keep 30 s windows, 44 per run. Clumped starts leave some windows nearly empty by design. That is the point of the original arm.

## GPU runbook

vLLM does not support Windows natively. Run the server in Linux or in WSL 2 with a CUDA GPU. Every script takes `--results-dir` (default `results/`).

A pilot rung is the number of sessions replayed in a 10-minute pilot run. The benchmark runs last 20 minutes of session starts, so a stretch has `rung x 1200 / 600` sessions, which keeps the start rate of the pilot rung.

1. Find out how much KV cache your GPU holds: `python scripts/plan_capacity.py --vram-gb <GPU memory in GiB>`. It reads the memory in GiB and the model weights (1.2) in decimal GB, and uses 90% of the memory. It prints the KV capacity in tokens, how many median sessions fit, the KV demand of each rung, and a line `suggested rungs: ...` whose demand is near 50%, 100%, 200% and 400% of capacity. `run_pilot.py`, `make_manifest.py` and `pick_operating_point.py` all accept the same `--rungs`. Leave `--pilot-size` at its default in all of them, so the pilot sessions are never reused in a stretch.
2. Start the server for the small limit in one terminal: `bash scripts/serve_vllm.sh small`. It writes `results/server_small.json` and then runs `vllm serve` with `--max-model-len 32768`, `--enable-prefix-caching`, `--max-num-batched-tokens 2048` and a fixed seed.
3. Smoke test: `python scripts/smoke_vllm.py`. All four checks must pass: the first-token chunk arrives, `usage.prompt_tokens` equals the length we sent, `completion_tokens` equals the length we asked for, and a repeated prefix is served from the cache.
4. Pilot, small limit: `python scripts/run_pilot.py --limit small` (add `--rungs ...` from step 1). Eight runs in total over both limits, 10 minutes each.
5. Stop the server. Start it for the large limit (`bash scripts/serve_vllm.sh large`), then `python scripts/run_pilot.py --limit large`.
6. Pick the operating point: `python scripts/pick_operating_point.py`. It prints the table for both limits. The default rule takes, among rungs with at most 2% failed requests, the highest rung whose small-limit first-token P90 is below 30 s. `--rung N` overrides it. If the KV cache is at least 95% full and the prefix hit rate is under 50% at every rung, the table footer says so, and nothing else happens.
7. Freeze the targets: `python scripts/freeze_targets.py`. It refuses to overwrite `results/targets.json` without `--force`.
8. Make the manifest: `python scripts/make_manifest.py`. It prints every run with its estimated minutes, the hours per tier, and the index of dispersion of session starts in both arms. If the stretch size does not fit the splits, it prints the largest N that does (340 on the real trace). `--n-sessions` sets N directly.
9. Run the benchmark for the server that is up: `python scripts/run_benchmark.py --limit large --tier A`. It refuses to run if the latest `server_<limit>.json` is for a different limit. Finished runs are skipped, so it can be started again after an interruption.
10. Stop the server, start the other limit, and run `python scripts/run_benchmark.py --limit small --tier A`.
11. Tier B (the third train stretch and the third test stretch) is optional and needs two more server starts: repeat steps 9 and 10 with `--tier B`.
12. Build the window tables: `python scripts/build_windows.py`.
13. Train and score: `python scripts/train_models.py`. For the extra credit, run `pip install -r requirements-extra.txt` and add `--tabpfn`.
14. Analyze the experiment: `python scripts/analyze_experiment.py`.
15. Draw the figures: `python scripts/make_figures.py`. It needs `results/plan.json` (written by `make_manifest.py`) and the trace for figure 7, and skips that figure with a message if either is missing.

## How a run works

- **Prompts.** The trace has token counts, not text. For each provider there is one fixed random token sequence. A session's first prompt starts with a slice of it (the recorded prefix length) followed by fresh random tokens (the recorded new tokens). Each later prompt keeps the previous prompt's leading tokens up to the recorded prefix length and adds fresh tokens. So the prefix cache sees the same sharing that the real trace had.
- **Open loop.** Every request is sent at its scheduled time whether or not earlier ones have finished.
- **Two arms.** The original arm keeps the recorded gaps between session starts (gaps over 3,600 s are capped), rescaled so a run spans 1,200 s. The uniform arm uses the same sessions in the same order, evenly spaced over the same span. Gaps inside a session are capped at 60 s in both arms.
- **Stretches.** A stretch is N consecutive sessions from one split. Stretches never overlap. All four configurations (two arms, two limits) use the same sessions for a stretch, and a repeat uses a different stretch.
- **Goodput.** The number of requests that finish inside a window and meet both targets, divided by the window length.

## Results layout

```
results/
  server_small.json, server_large.json   how each server was started
  pilot/<limit>_rung<N>.csv, .json       pilot request logs and summaries
  operating_point.json                   the chosen rung
  targets.json                           the frozen latency targets
  manifest.csv, plan.json                every run, and the settings used to make them
  runs/<run_id>/logs.csv, meta.json      one folder per benchmark run (meta.json marks it finished)
  windows/{train,validation,test}.csv    one row per window: labels, 14 features, goodput
  models/metrics.json, test_predictions.csv
  analysis.json
  figures/*.png                          figures 1 to 7
```

## Evaluation

The primary metric is MAE on the test windows against the training-mean baseline. Intervals come from a moving-block bootstrap (blocks of 5 neighbouring windows that never cross a run boundary, 2,000 resamples, seed 4521), because neighbouring windows are correlated. We report them for each MAE and for baseline MAE minus model MAE, and also print the MAE of every test run. Decision metrics are computed on paired windows (same stretch and window index under the small and large limit): how often the model picks the higher-goodput limit, and the mean goodput lost by its picks. The network's winning setting from the validation grid is retrained with seeds 4521 to 4525, and we report the mean and standard deviation of its test MAE.

## Limitations

- **Submit-time proxy.** The trace has no usable submit time for Codex rounds (many tool-result timestamps fall after the first model event), so for every round we use its earliest timing event as the submit time. This is a proxy.
- **Open-loop replay.** Real agents wait for an answer before sending the next request. We replay at recorded times, so a slow server does not slow the sessions down. A closed-loop replay would change the load under stress.
- **One model.** All results are for `Qwen/Qwen3-0.6B`, one small model on one GPU. They may not carry over to other models or hardware.
- **Two token limits.** We compare 2,048 and 8,192 only. The best value in between, or above, is not tested.
- **Truncated pool.** Each session is cut at its first call that is missing a time, has a zero token count, or does not fit the context window. The pool is therefore the early part of every session and skews short. It holds 6,810 sessions and 36,296 calls, and about 38% of its sessions (44% of its calls) are Codex.
- **Session-level split.** Splits are by session, not by user. One user holds 24.8% of the pool, so test sessions share a user with training sessions.
- **Mild clumping.** On the real train stretches the original arm has an index of dispersion of about 1.3 to 2.0 per 60 s bin (1 is a Poisson process, 0 is perfectly even), so the difference between the two arms may be small. `make_manifest.py` prints this number for the chosen N, and figure 7 shows the two schedules.
- **Small data for the models.** Only a few hundred windows per split. The test intervals are wide, and the network and ridge may not beat the baseline by much.

## References

- Zhu et al., TraceLab v0.0.2, arXiv:2606.30560 (data, CC BY 4.0).
- Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention", SOSP 2023 (vLLM).
- Qwen3-0.6B model card, Qwen team (Hugging Face).
- TabPFN (Prior Labs): version 2 is Apache 2.0 with attribution; the default newer model needs a license click-through or the `TABPFN_TOKEN` variable.
- James et al., An Introduction to Statistical Learning, Section 6.2 (ridge regression).
