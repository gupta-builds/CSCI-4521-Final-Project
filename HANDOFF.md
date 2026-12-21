# Handoff for the GPU benchmark

This note was written for Myan before the GPU benchmark. It answers four questions: what a window is, how token counts are made, how the sessions are split, and who writes which code. Everything here comes from the code in this repo or from a check run on the real trace. Tier A has since run on MSI (section 6). Setup, the run order and the folder map are in `README.md`; this note does not repeat them.

## 1. Windows

- A window is **30 seconds** (`config.WINDOW_SECONDS`).
- Window ids start at 0 at the start of each run, and are counted separately for each arm. `window_real = floor(real_s / 30)` and `window_smooth = floor(smooth_s / 30)`, computed from the exact scheduled time before it is rounded, which is the rule the analysis code uses. A time within half a millisecond of a multiple of 30 s could therefore differ by one from `floor(real_s / 30)`; no row in these files does.
- A run is planned as a 1,200 s span of session starts plus about 2 minutes to drain, so 22 minutes, which is **44 windows (ids 0 to 43)**. This is the nominal number. The code counts windows from the measured length of the run (`goodput/schedule/windows.py`, `count_windows`), so a run that lasts longer has more windows. In the 16 Tier A runs on MSI the windows per run range from 44 to 60 (`results/windows/*.csv`).
- Some requests are scheduled at or after 1,320 s (the start of window 44), because the last sessions keep sending after the last session starts. The request files hold these rows (the highest window id is 64):

| file | rows | rows at or after 1,320 s (original timing) | same, uniform timing |
|---|---|---|---|
| benchmark_requests_n60.csv | 3,375 | 65 | 22 |
| benchmark_requests_n120.csv | 5,502 | 93 | 18 |
| benchmark_requests_n240.csv | 9,804 | 61 | 22 |
| pilot_requests.csv | 6,936 | 0 | empty |

- The window ids in the CSV come from the scheduled send time. The goodput label of a window in `goodput/schedule/windows.py` counts the good requests that **finish** inside it.
- A run does not stop at 1,320 s. It lasts until the last request finishes, so those late requests are kept and fall in windows 44 and up. Only the final partial window of a run is dropped.

## 2. Token counts

- `input_tokens = prefix_tokens + new_tokens`. This holds on every row of every file (checked).
- `output_tokens` comes straight from the trace. Nothing is re-tokenized, because the trace has counts and no text.
- The replay client (`goodput/data/prompts.py`, `goodput/schedule/replay.py`) builds each prompt from random token ids. The first `prefix_tokens` ids repeat what an earlier prompt of the same session (or the provider's shared start) held, and `new_tokens` ids are fresh. So the prefix cache sees the sharing the real trace had. Each request asks for exactly `output_tokens` generated tokens (`max_tokens` and `min_tokens` are both set, and `ignore_eos` is on).
- `real_s` is a **compressed schedule, not raw trace time**. Gaps inside a session are capped at 60 s, gaps between session starts are capped at 3,600 s, and then the starts are rescaled so the first and last session start are 1,200 s apart. The uniform arm (`smooth_s`) keeps the same sessions, order and within-session gaps, with starts evenly spaced over the same 1,200 s.
- `real_s` and `smooth_s` are seconds after the start of the run, rounded to 3 decimals (whole milliseconds). Rounding changed no window id.
- Both token limits (2,048 and 8,192) replay the same schedule, so there is no limit column.

## 3. Splits

- The pool is 6,810 sessions and 36,296 requests (the early part of each session that fits the 32,768-token context).
- The split is 70/15/15 **by session**, random with seed 4521: 4,767 train, 1,022 validation, 1,021 test. No session is in two splits (checked).
- The pilot block is the first 240 train sessions in start order. So `session_splits.csv` shows 240 `pilot`, 4,527 `train`, 1,022 `validation` and 1,021 `test`.
- A pilot rung R replays the first R sessions of the pilot block over a 600 s span, original timing only (rungs 30, 60, 120, 240).
- A benchmark stretch is N consecutive sessions of one split. There are 3 train stretches, 1 validation stretch and 3 test stretches, and they never overlap. Train and validation are replayed in both arms. Test is replayed at original timing only, so `smooth_s` is empty for test rows. `run_id` is `train-s0`, `validation-s0`, `test-s2` and so on.
- N is twice the pilot rung (same start rate): 60, 120 or 240. N=480 is not written because the largest N that fits the splits is 340. The three benchmark files are **alternatives**, not parts of one dataset. The same `run_id` appears in each of them with different sessions. Choose one N. The real benchmark used N = 120 (pilot rung 60).

## 4. Files in `handoff/`

These files are not in the repository. `python scripts/export_requests.py` writes them from the trace (it needs `data/raw/`). The MSI jobs read their own copy on the cluster.

| file | rows | what it holds |
|---|---|---|
| `session_splits.csv` | 6,810 | every session once: `session_id, split, n_requests`, split is `pilot`, `train`, `validation` or `test` |
| `pilot_requests.csv` | 6,936 | the four pilot rungs, with a `rung` column, `run_id` like `pilot-r30` |
| `benchmark_requests_n60.csv` | 3,375 | all 7 stretches at N=60, with an `n_sessions` column |
| `benchmark_requests_n120.csv` | 5,502 | the same at N=120 |
| `benchmark_requests_n240.csv` | 9,804 | the same at N=240 |
| `sample_requests.csv` | 292 | whole sessions of stretch `train-s0` from the N=60 file, to start without opening a large file |

Columns of every request file, in order: `session_id, request_id, real_s, smooth_s, input_tokens, output_tokens, prefix_tokens, new_tokens, provider, split, run_id, window_real, window_smooth`, then `rung` or `n_sessions`. `request_id` is the position of the call in its session. `(session_id, request_id, run_id)` is unique inside each file. `smooth_s` and `window_smooth` are empty for pilot and test rows. The files are about 3.2 MB in total and each is under 1.1 MB. Regenerate them with `python scripts/export_requests.py` (needs the trace in `data/raw/`).

## 5. Who does what

- **The replay client sends the requests.** `goodput/schedule/replay.py` sends each request at its scheduled time to a vLLM-style `/v1/completions` endpoint, and `scripts/run_pilot.py` and `scripts/run_benchmark.py` run it. Those scripts rebuild the schedule from the trace (they do not read the CSV files), so the trace must be on the machine that runs them. The CSV files are a readable copy of the same schedule, for checking and for sizing runs. That client, with `run_pilot.py` and `run_benchmark.py`, has been tested only against the stub server in `tests/support/stub_vllm.py`. The real runs used Myan's own `pilot.py`, `continue_pilot.py`, `benchmark.py` and `team_replay.py` instead (not in this repo; see `README.md`). `goodput/serving/msi.py` and `scripts/run_msi.py` are our rewrite of them, added afterwards, and reuse `PromptBuilder`, `completion_payload`, `parse_stream_line` and `RequestLog` from this repo.
- **Anant** owns the data path, the schedules, and `goodput/schedule/replay.py`.
- **Myan** ran the benchmark on MSI and wrote the MSI scripts and `scripts/score_msi.py` (ridge scores and the validation chart). `git log` shows who committed what.
- **The neural network, TabPFN and the analysis** start from the processed results, meaning each run folder's `logs.csv` and `meta.json` under `results/runs/<run_id>/`, or the window CSVs from `scripts/build_windows.py`, and run through `scripts/train_models.py`, `scripts/analyze_experiment.py` and `scripts/make_figures.py`.

## 6. How the benchmark was run, and a generic GPU start

The real runs used MSI, not Colab: one A100-SXM4-40GB, Slurm job 10606036, Apptainer, vLLM 0.18.1, torch 2.10.0+cu128, CUDA 12.8 and `--dtype half` (`results/environment.json`). `README.md` describes them under "Running the benchmark on MSI". The commands below are the generic start that the repo's own scripts support; they were not the path of the real runs.

```
git clone https://github.com/gupta-builds/CSCI-4521-Final-Project.git
cd CSCI-4521-Final-Project
# put the trace in data/raw/ (TraceLab v0.0.2, https://arxiv.org/abs/2606.30560)
sha256sum data/raw/syfi_coding_trace.jsonl.gz
#   expected 11ce51ec0a25e3d1d95b025bca2f7d1647e47571eb7cc968acd5fc64d4b4fb65
pip install -r requirements.txt
python -m unittest discover -s tests
nvidia-smi
python scripts/plan_capacity.py --vram-gb <GPU memory in GiB>
bash scripts/serve_vllm.sh small        # in its own terminal, then the same with: large
python scripts/smoke_vllm.py
```

The README has the rest of the runbook (pilot, operating point, targets, manifest, benchmark).

- `requirements.txt` lists `httpx` and, as its last line, `tabpfn` (extra credit; it pulls in huggingface_hub, pydantic, lightgbm, skrub and more, so delete that line for a lighter install). numpy, pandas, matplotlib, scikit-learn and torch come from the course conda environment, and vLLM is not listed at all; `scripts/msi_a100.sbatch` installs vllm 0.18.1, pandas 2.2.3 and httpx 0.28.1 inside the MSI container. Install what is missing elsewhere. The results come from MSI only (`results/environment.json`).
- The server must keep running while the client runs, so start it in the background (for example `nohup bash scripts/serve_vllm.sh small > server.log 2>&1 &`) or in a second terminal. This is a suggestion and has not been tried.
- There are 348 tests. The 5 that need the real trace skip with a message when `data/raw/` is empty, and the 2 in `tests/scripts/test_run_msi.py` skip until `handoff/` exists. Two more need a bash that can run python and skip without one. The real TabPFN test runs once `tabpfn` is installed (it is in `requirements.txt`) and downloads its weights on first use.
- **`scripts/serve_vllm.sh` passes `--dtype bfloat16`; the MSI run used `--dtype half`** (float16, see `results/environment.json` and `results/server_<limit>.json`). `config.WEIGHTS_GB` and the capacity arithmetic in `config.py` are written for bf16 weights; float16 weights also take 2 bytes each.
- `results/` is git-ignored and not in the repository. `README.md` states the Tier A numbers and the commands that make them.
