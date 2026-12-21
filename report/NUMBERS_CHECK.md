# Numbers check: final report against the repository, and draft v9 as history

Two checks are in this file. The first, "Final report", covers `CSCI4521_Report_human.docx` (checked 2026-12-20 against repository commit 9797cab, the one tagged `final-submission`). The second, "Draft v9 (history)", is the earlier check of draft v9, kept as it was apart from the verdict cells of rows 9, 10, 12 and 91. Verdicts: MATCH (the repo value rounds to the report value), MISMATCH (it does not), UNVERIFIED (the repo cannot reproduce it; the closest value is given), MISSING (the report needs a number or source that is not available).

Sources: `report/data/`, `report/tables/`, `report/equations.md`, `config.py`, the code, the four figure files in `report/figures/report/`, and for the session and user counts `scripts/check_data.py` and `goodput/data/` run on the TraceLab v0.0.2 file. The online checks are dated 2026-12-20. No number in `results/` was changed.

## Final report

Counts: 36 MATCH, 0 MISMATCH, 2 UNVERIFIED, 0 MISSING (38 rows).

| # | Place | Claim | Repo source and value | Verdict |
| --- | --- | --- | --- | --- |
| F1 | Table 1, three rows | stretches 3, 3, 5; 0.564, 0.574, +0.010, -0.019 to 0.038; 0.576, 0.587, +0.012, -0.023 to 0.046; 0.488, 0.500, +0.012, -0.005 to 0.028 | tables/table1_goodput_by_timing.csv: 0.5638, 0.5735, +0.0097, -0.0186 to 0.0379; 0.5757, 0.5874, +0.0117, -0.0227 to 0.0462; 0.4884, 0.5001, +0.0117, -0.0050 to 0.0284 | MATCH |
| F2 | Table 2, MAE, interval, per-run column | 0.377, 0.329 to 0.424, 0.365 +/- 0.085; 0.277, 0.167 to 0.448, 0.249 +/- 0.211; 0.271, 0.165 to 0.441, 0.244 +/- 0.204; 0.249, 0.156 to 0.394, 0.223 +/- 0.193 | tables/table2_test_mae.csv, same to three decimals | MATCH |
| F3 | Table 2, Test 0 and Test 1 columns | 0.439, 0.292; 0.431, 0.067; 0.420, 0.067; 0.390, 0.056 | tables/table2_test_mae.csv: 0.4390, 0.2920; 0.4315, 0.0672; 0.4201, 0.0671; 0.3900, 0.0564 | MATCH |
| F4 | Section 5.3 | "between 0.056 and 0.067" on test stretch 1, baseline 0.292 | 0.0564 (network) to 0.0672 (ridge); 0.2920 | MATCH |
| F5 | Introduction, 5.2, 6 | network 0.249, about 34% below the baseline 0.377 | 0.2489; (0.3768 - 0.2489) / 0.3768 = 33.9% | MATCH |
| F6 | Section 2 | 665,453 calls, 8,058 sessions, 52 users; 1,555 whole sessions; 36,296 calls from 6,810 sessions | release page of v0.0.2 (665,453 steps, 8,058 sessions, 52 users); scripts/check_data.py (1,555 and 6,810 sessions, 36,296 calls) | MATCH |
| F7 | Section 2 | split 4,767 / 1,022 / 1,021 (70/15/15), seed 4521, first 240 training sessions for the pilot, five stretches of 120 sessions (two train, one validation, two test) | metrics.json split sizes; config.SEED; plan and manifest code | MATCH |
| F8 | Section 2 | 32,768 tokens for prompt and reply | config.CONTEXT_WINDOW = 32768 | MATCH |
| F9 | Section 3 | start gaps capped at one hour, rescaled to 20 minutes, first and last starts fixed with 118 others spaced evenly, pauses capped at 60 s | config.MAX_START_GAP = 3600, MAX_WITHIN_SESSION_GAP = 60; 120 sessions per stretch | MATCH |
| F10 | Section 3 | vLLM 0.18.1, FP16, chunked prefill, prefix caching, up to 64 sequences, one A100 (40 GB) | data/environment.json, data/server_small.json, server_large.json | MATCH |
| F11 | Section 3, pilot | rungs 30, 60, 120; up to 2% failures; P90 first token below 30 s at 2,048; 21.9% and 19.9% failed at 120; 980 requests at 60; 1.10 s and 51 ms; 120 sessions in 20 minutes | config.PILOT_MAX_FAILED = 0.02, PILOT_FIRST_TOKEN_CEILING = 30; tables/pilot.csv: 0.219003, 0.198551, 980, 1.100109, 0.051051 | MATCH |
| F12 | Section 3, window rule | median 19.5 scheduled requests, minimum 8; 4 of 80 windows (5%) with fewer than 3 requests, cutoff 25% | first 40 windows of train stretches 0 and 1, original arm, from data/windows/train.csv: median 19.5 and 4 of 80 at both limits; config.WINDOW_RULE_MIN_MEDIAN = 8, SPARSE_WINDOW_REQUESTS = 3, WINDOW_RULE_MAX_SPARSE_SHARE = 0.25 | MATCH |
| F13 | Section 3 | 15,054 requests, 16 runs of about 22 to 30 minutes, 396 / 188 / 208 windows | data/run_status.csv; metrics.json | MATCH |
| F14 | Section 3, features | 14 features; correlations 0.98, 0.82, 0.81, gap correlation 0.97; token counts above 150,000 | tables/features.csv: 0.9804, 0.8158, 0.8084; gap correlation 0.9685; maximum total_new_tokens 200,727 | MATCH |
| F15 | Section 4 | baseline 0.571; ridge 13 values of lambda from 0.001 to 1,000, lowest validation MAE 0.210 at 10 | metrics.json: 0.5712; config.RIDGE_PENALTIES; 0.2095 at 10.0 | MATCH |
| F16 | Section 4.2 | 14-64-32-1, 3,073 parameters, 36 settings, winner 0.190 at rate 0.003 and batch 16, patience 5, at most 100 epochs, stopped at epoch 10, kept epoch 5, seeds 4521 to 4525 | metrics.json network (grid of 36, winner 0.19005, best epoch 5, 10 epochs of loss); config.PATIENCE = 5, MAX_EPOCHS = 100 | MATCH |
| F17 | Section 5.1 | 0.564 to 0.574 (real) and 0.576 to 0.587 (even); interaction +0.002, 95% interval -0.004 to 0.008; five-stretch gain 0.012 (about 2%); all three Table 1 intervals include zero | tables/two_by_two_and_interaction.csv: +0.0021, -0.0042 to 0.0083; 0.0117 / 0.4884 = 2.4% | MATCH |
| F18 | Section 5.1, Figure 3 text | at least 97% of requests met both targets in five of eight comparisons; three largest gains 0.023 to 0.029 (validation and test stretch 0); test stretch 1 tied | tables/stretch_goodput.csv: five of eight above 0.977 at both limits; gains 0.0227, 0.0277, 0.0294; test 1 gain 0 | MATCH |
| F19 | Section 5.2 | seeds: range 0.244 to 0.264, mean 0.252, SD 0.007; Ridge 0.277, TabPFN 0.271 | tables/network_five_seeds.csv: 0.2443 to 0.2642, 0.2518, 0.0074; tables/table2_test_mae.csv | MATCH |
| F20 | Section 5.2, 6 | 64 of 104 pairs equal; 40 others; network 24 (60%), ridge 22 (55%), always 8,192 22 | tables/picking_the_limit.csv | MATCH |
| F21 | Section 5.2 | 2,000 resamples, five-window blocks; reduction 0.128 with interval 0.002 to 0.203; ridge and TabPFN intervals include zero; network lower bound 0.037 at three, -0.025 at eight | tables/gain_over_baseline.csv: 0.1279, 0.0018 to 0.2028, ridge -0.0516 to 0.1925, TabPFN -0.0401 to 0.1939; tables/block_length_sensitivity.csv: 0.0366, -0.0252 | MATCH |
| F22 | Section 5.3 | about 90% of network error from stretch 0; 30 zero windows; mean prediction 0.998; 58% of its error | tables/zero_goodput_windows.csv: 0.904, 30, 0.9983, 0.5785 | MATCH |
| F23 | Section 5.3 | windows 11 and 21 of test stretch 0 at 8,192: 47 scheduled each, 47 finished on time (goodput 1.567), 26 finished and none good, predictions 1.331 and 1.312, 10 and 114 unfinished | tables/example_windows.csv | MATCH |
| F24 | Section 5.3 | at most 19 unfinished in training, 96 in validation, 183 on test stretch 0; correlation 0.98 in training and 0.30 on that stretch | tables/outstanding_requests.csv: 19, 96, 183; correlation 0.9804 and 0.304 | MATCH |
| F25 | Section 6 | cache hit rate on validation at 2,048 rose from 58% to 73% | tables/cache_hit_rates.csv: 0.5816 to 0.7327 | MATCH |
| F26 | Section 6 | the recorded schedule ran first and all runs at 8,192 came before the restart for 2,048 | not recorded in the repo (no run start times); README states it from the benchmark author | UNVERIFIED |
| F27 | Section 6 | one user is 25% of cleaned sessions; of the 23 test users, 18 also appeared in training | 24.8% from the cleaned pool; 18 of 23 hold for the two training stretches, 23 of 23 for the whole training split | UNVERIFIED (depends on what "training" means) |
| F28 | Code | the notebook's default settings give test MAE 0.313; the 36-setting search is in scripts/train_models.py | final_project.ipynb run with USE_REAL = True: 0.3132 (row 99 below); the search is goodput/models/fitting.py grid_search, called from scripts/train_models.py | MATCH |
| F29 | Equation, goodput | g_w = (1/30) sum over i in w of the indicator F_i <= 1.10 s and G_i <= 0.051 s | equations.md and goodput/schedule/windows.py: the same with the exact targets 1.1001 s and 0.05105 s and the completion flag; the text states that finished requests count | MATCH |
| F30 | Equation image 5 | beta-hat = (X^T X + lambda I)^-1 X^T y | read from the image; equations.md has the same form on centred X and y, as the text says | MATCH |
| F31 | Images 1 to 4 | files fig1 to fig4 at 6.3 in by 2.71 in | SHA-256 of each embedded PNG equals the file in report/figures/report/ (4 of 4); the alt text of Figure 1 says training stretch 0 | MATCH |
| F32 | Captions, Figures 1 to 4 | panels as described | viewed: Figure 1 starts (stretch 0) and 14 correlations (396 windows); Figure 2 architecture and loss for seed 4521; Figure 3 goodput and share of requests meeting both targets; Figure 4 MAE in four test runs and network predictions with the dotted line | MATCH |
| F33 | Citation markers | [1] to [9] | all nine are cited in the text and all nine are in the list; first appearance is not in numerical order ([8], [9], [5] in sections 4.1 and 4.2) | MATCH |
| F34 | References [1], [4] | vLLM optimization page, Qwen3 report and model | the v0.18.1 page exists and says smaller max_num_batched_tokens gives better inter-token latency; arXiv:2505.09388 and the model page exist | MATCH |
| F35 | References [2], [3] | ServeGen, NSDI 2026, pp. 1845-1859, arXiv:2505.09999; TraceLab arXiv:2606.30560, v0.0.2, CC BY 4.0 | arXiv page and USENIX proceedings listing give pp. 1845-1859; first author Kan Zhu; release v0.0.2 exists | MATCH |
| F36 | References [5], [6], [7] | Adam, arXiv:1412.6980, ICLR 2015; Nature 637, pp. 319-326, 2025; Annals of Statistics 17(3), pp. 1217-1241, 1989 | arXiv page (San Diego 2015); Nature DOI 10.1038/s41586-024-08328-6; JSTOR 2241719 with the author spelled Künsch | MATCH |
| F37 | References [8], [9] | Nature 585, pp. 357-362, 2020, doi 10.1038/s41586-020-2649-2; NeurIPS 2019, pp. 8024-8035 | Nature page and DOI; NeurIPS proceedings page and DBLP | MATCH |
| F38 | Section 1 and reference [2] | "underestimate the number of servers needed by 50%" | the abstract of arXiv:2505.09999 says "avoids 50% under-provisioning compared to naive workload generation"; the report words it differently (wording note only) | MATCH |

Wording notes (no change to any number): in F27 the answer depends on whether "training" means the two training stretches (18 of 23) or the whole training split (23 of 23). In F38 the report does not use the abstract's words. In F33 the numbering follows a different order from first appearance.

## Draft v9 (history)

The rows below are the check of draft v9 as it stood on 2026-12-20, apart from the verdict cells of rows 9, 10, 12 and 91. Counts for v9: 92 MATCH, 3 MISMATCH, 3 UNVERIFIED, 1 MISSING (99 rows). Rows 9, 10 and 12 are corrected in the final report and row 91 is resolved by references [8] and [9]. Row 52 does not apply to the final report, which words the TabPFN description differently, and rows 77 and 78 correspond to F26.

## Tables

| # | v9 place | Claim | Repo source | Repo value | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1 | Table 1, "Real, matched" | 3 stretches, 0.564, 0.574, +0.010, -0.019 to 0.038 | tables/table1_goodput_by_timing.csv | 3; 0.5638; 0.5735; +0.0097; -0.0186 to 0.0379 | MATCH |
| 2 | Table 1, "Even, matched" | 3, 0.576, 0.587, +0.012, -0.023 to 0.046 | same | 3; 0.5757; 0.5874; +0.0117; -0.0227 to 0.0462 | MATCH |
| 3 | Table 1, "Real, all" | 5, 0.488, 0.500, +0.012, -0.005 to 0.028 | same; analysis.json arms.original | 5; 0.4884; 0.5001; +0.0117; -0.0050 to 0.0284 | MATCH |
| 4 | 5.1 | interaction 0.002, "-0.004 to 0.008" | analysis.json interaction | +0.0021; -0.0042 to 0.0083 | MATCH |
| 5 | 5.1 | average gain 0.012, "about 2%" | table1 | 0.0117 on 0.4884 (2.4 percent) and 0.5001 (2.3 percent) | MATCH |
| 6 | Table 2, Training mean | 0.377; 0.329 to 0.424; 0.365 ± 0.085; 0.439; 0.292 | tables/table2_test_mae.csv | 0.3768; 0.3295 to 0.4243; 0.3655 ± 0.0850; 0.4390; 0.2920 | MATCH |
| 7 | Table 2, Ridge | 0.277; 0.167 to 0.448; 0.249 ± 0.211; 0.431; 0.067 | same | 0.2773; 0.1675 to 0.4479; 0.2493 ± 0.2105; 0.4315; 0.0672 | MATCH |
| 8 | Table 2, TabPFN, MAE, interval, per run | 0.271; 0.165 to 0.441; 0.244 ± 0.204 | same | 0.2707; 0.1645 to 0.4396; 0.2436 ± 0.2041 | MATCH |
| 9 | Table 2, TabPFN, Test 0 | 0.421 | same (mean of the two runs and pooled over the stretch agree) | 0.4201 | MISMATCH in v9, corrected in the final report (0.420) |
| 10 | Table 2, TabPFN, Test 1 | 0.068 | same | 0.0671 | MISMATCH in v9, corrected in the final report (0.067) |
| 11 | Table 2, Neural network | 0.249; 0.156 to 0.394; 0.223 ± 0.193; 0.390; 0.056 | same | 0.2489; 0.1559 to 0.3937; 0.2232 ± 0.1928; 0.3900; 0.0564 | MATCH |
| 12 | 5.3 | "all three models had errors between 0.056 and 0.068" on test stretch 1 | same | ridge 0.0672, network 0.0564, TabPFN 0.0671 | MISMATCH in v9, corrected in the final report (0.056 to 0.067) |
| 13 | 5.3 | baseline 0.292 on test stretch 1 | same | 0.2920 | MATCH |

## Figures

| # | v9 place | Claim | Repo source | Repo value | Verdict |
| --- | --- | --- | --- | --- | --- |
| 14 | Fig. 1 left (image) | session starts of "the first training stretch", panel title "train stretch 1" | tables via data/session_starts.csv | the first training stretch is stretch 0 in every repo file; the drawn curves are the same stretch (120 sessions, 20 minutes) | MATCH (label differs: "stretch 1" in the image, "stretch 0" in the repo and in Fig. 3 and Fig. 4) |
| 15 | Fig. 1 right | correlations 0.98, 0.82, 0.81 for requests, peak rate, active sessions | tables/features.csv | 0.980, 0.816, 0.808 | MATCH |
| 16 | 3, features paragraph | request count r = 0.98, "followed by peak rate (0.82) and number of active sessions (0.81)" | same | same | MATCH |
| 17 | 3 | mean and longest gap correlated "0.97" | windows/train.csv | 0.9685 | MATCH |
| 18 | 3 | "token counts exceeded 150,000" | windows/*.csv | largest total_new_tokens in a window 200,727 | MATCH |
| 19 | Fig. 2 left | 14, 64, 32, 1, ReLU, 3,073 parameters | metrics.json network.layer_sizes; goodput/models/mlp.py | 14, 64, 32, 1; 960 + 2,080 + 33 = 3,073 | MATCH |
| 20 | Fig. 2 right | loss for seed 4521, kept epoch 5, 10 epochs | metrics.json network.train_loss, validation_loss, best_epoch | 10 epochs, best epoch 5, validation 1.374 at epoch 1 to 0.839 at epoch 5 | MATCH |
| 21 | Fig. 3 left | goodput per stretch, timing and limit (0.606/0.608, 0.599/0.602, 0.534/0.538, 0.530/0.535, 0.551/0.574, 0.598/0.626, 0.369/0.398, 0.382/0.382) | tables/stretch_goodput.csv | same to 3 decimals | MATCH |
| 22 | Fig. 3 right | share meeting both targets (99/99, 100/100, 98/99, 99/100, 72/75, 78/81, 47/50, 99/99) | same | 98.9/99.2, 99.6/100, 97.7/98.5, 99.1/100, 71.8/74.7, 77.9/81.5, 46.7/50.5, 99.4/99.4 | MATCH |
| 23 | Fig. 4 left | MAE per test run, four models, mean of 4 runs | tables/per_run_mae.csv | network 0.3981, 0.3819, 0.0506, 0.0623; ridge 0.4421, 0.4209, 0.0659, 0.0684; TabPFN 0.4328, 0.4074, 0.0672, 0.0670; baseline 0.4432, 0.4347, 0.2934, 0.2906 | MATCH |
| 24 | Fig. 4 right | network predictions, 208 test windows, dotted line predicted = measured | data/test_predictions.csv | 208 rows, column pred_network | MATCH |
| 25 | Fig. 4 right | "the points along the vertical axis" are 30 windows | tables/zero_goodput_windows.csv | 30 windows with zero goodput (16 at 2,048 and 14 at 8,192, all in test stretch 0) | MATCH |

## Data and pilot

| # | v9 place | Claim | Repo source | Repo value | Verdict |
| --- | --- | --- | --- | --- | --- |
| 26 | 2 | 665,453 calls, 8,058 sessions | scripts/check_data.py on the trace | 665,453 rounds, 8,058 sessions, SHA-256 matches the release | MATCH |
| 27 | 2 | 52 users | TraceLab v0.0.2 release page | 52 users on the release page; the 6,810-session pool has 51 users (check_data.py) | MATCH (52 for the full trace) |
| 28 | 2 | only 1,555 sessions if every session with a problem were discarded | goodput/data/traces.py with truncate=False | 1,555 sessions (8,244 calls) | MATCH |
| 29 | 2 | 36,296 calls from 6,810 sessions | check_data.py | 36,296; 6,810 | MATCH |
| 30 | 2 | 4,767 / 1,022 / 1,021 sessions, 70/15/15, seed 4521 | goodput/data/splits.py | 4,767 / 1,022 / 1,021 | MATCH |
| 31 | 2 | "first 240 training sessions" for the pilot | config.PILOT_RUNGS max 240; plan_stretches | 240 reserved. The pilot ran rungs 30, 60 and 120 only (rung 240 was not run). | MATCH |
| 32 | 2 | two groups of 120 for training, one validation, two test | plan.plan_stretches | train 120 x 3 planned, 2 used; validation 1; test 3 planned, 2 used | MATCH |
| 33 | 6 | "one user accounted for 25% of the cleaned sessions" | check_data.py | 24.8 percent of the 6,810 pool sessions (one of 51 users) | MATCH |
| 34 | 6 | "18 of the 23 test users also appeared in training" | goodput/data/splits.py, plan_stretches | 23 users in the two test stretches; 18 of them appear in the two training stretches. 19 with the unused third training stretch, 20 with the pilot block, 23 of 23 in the whole training split of 4,767 sessions. | MATCH (depends on "training" meaning the two training stretches) |
| 35 | 3 | gaps capped at an hour, calls kept in order, at most 60 s between calls | config.MAX_START_GAP, MAX_WITHIN_SESSION_GAP | 3,600 s and 60 s | MATCH |
| 36 | 3 | vLLM 0.18.1, FP16, chunked prefill, prefix caching, 64 sequences | data/server_small.json, data/server_large.json, data/environment.json | `--dtype half --max-num-batched-tokens 2048 --enable-chunked-prefill --enable-prefix-caching --max-num-seqs 64` (and 8192 for the large server) | MATCH (vLLM 0.18.1, CUDA 12.8, torch 2.10.0+cu128, A100-SXM4-40GB in data/environment.json) |
| 37 | 3 | pilot: 30, 60, 120 sessions in ten minutes | tables/pilot.csv | rungs 30, 60, 120 | MATCH |
| 38 | 3 | "approximately one fifth" failed at 120; all finished at 60 | same | 21.9 percent (2,048) and 19.9 percent (8,192) failed at 120; 0.0 at 30 and 60 | MATCH |
| 39 | 3 | rule: at most 2 percent failed, P90 first-token under 30 s at 2,048 | config.PILOT_MAX_FAILED, PILOT_FIRST_TOKEN_CEILING | 0.02; 30.0 s | MATCH |
| 40 | 3 | 980 requests at 60 sessions and 2,048 tokens | data/targets.json | completed_requests 980 | MATCH |
| 41 | 3 | cutoffs 1.10 s and 51 ms | data/targets.json | 1.1001 s and 0.05105 s | MATCH |
| 42 | 3 | 15,054 requests in 16 runs (8 train, 4 validation, 4 test), 22 to 30 minutes | data/run_status.csv | 15,054; 16 runs; 8, 4, 4; 22.3 to 30.3 minutes | MATCH |
| 43 | 3 | 396, 188, 208 windows | data/windows/ | 396, 188, 208 | MATCH |
| 44 | 3 | goodput formula with "Fi ≤ 1.10 s and Gi ≤ 0.051 s", 30-second window | equations.md; goodput/schedule/windows.py | per-request first-token latency and per-request mean inter-token latency, finish time in the window | MATCH |
| 45 | 3 | worked example "12 of 15 ... 12/30 or 0.4" | arithmetic | 12/30 = 0.4 | MATCH |

## Models

| # | v9 place | Claim | Repo source | Repo value | Verdict |
| --- | --- | --- | --- | --- | --- |
| 46 | 4 | training mean 0.571 | metrics.json train_mean_goodput | 0.5712 | MATCH |
| 47 | 4.1 | 13 values of lambda, 0.001 to 1,000; lambda = 10; validation MAE 0.210 | config.RIDGE_PENALTIES; metrics.json ridge | 13 values; 10.0; 0.2095 | MATCH |
| 48 | 4.2 | up to 100 epochs, stop after 5 epochs without improvement, Adam, MSE | config.MAX_EPOCHS, PATIENCE; mlp.py | 100; 5; torch Adam; nn.MSELoss | MATCH |
| 49 | 4.2 | 36 combinations; hidden sizes (16), (32, 16), (64, 32), (64, 32, 16); rates 0.001, 0.003, 0.01; batches 16, 32, 64 | config.GRID_*; tables/network_grid.csv | 4 x 3 x 3 = 36 | MATCH |
| 50 | 4.2 | winner 0.003, batch 16, validation MAE 0.190; epoch five; ten epochs; seeds 4522 to 4525 | metrics.json network.winner, seeds | 0.003; 16; 0.1901; best epoch 5; 10 epochs; seeds 4521 to 4525 | MATCH |
| 51 | 4.3 | TabPFN version 2 regressor, default settings, inputs not standardized by us | goodput/models/tabpfn_model.py | `create_default_for_version(ModelVersion.V2)`, raw features | MATCH |
| 52 | 4.3 | TabPFN is "a transformer trained on millions of synthetic tables" | not in the repo | not checked against the article text | UNVERIFIED |

## Results

| # | v9 place | Claim | Repo source | Repo value | Verdict |
| --- | --- | --- | --- | --- | --- |
| 53 | 5.1 | averages 0.564 and 0.574 (real), 0.576 and 0.587 (even) | table1 | 0.5638, 0.5735; 0.5757, 0.5874 | MATCH |
| 54 | 5.1 | test stretch 0 gain 0.029; test stretch 1 gain nothing | tables/stretch_goodput.csv | +0.0294; -0.0000 | MATCH |
| 55 | 5.1 | "at least 97%" met both cutoffs at either limit on test stretch 1 and in four of the other seven comparisons | same | five of the eight stretch-and-timing rows have at least 97.7 percent at both limits (test 1, train 0 real and even, train 1 real and even) | MATCH |
| 56 | 5.1 | "three largest gains (0.023 to 0.029)" are validation and test stretch 0 | same | 0.0227 (validation real), 0.0277 (validation even), 0.0294 (test 0) | MATCH |
| 57 | 5.2 | network 0.249, "34% less than the 0.377" | table2 | 0.2489 against 0.3768 (33.9 percent) | MATCH |
| 58 | 5.2 | five seeds 0.244 to 0.264, mean 0.252, std 0.007 | tables/network_five_seeds.csv | 0.2443 to 0.2642; 0.2518; 0.0074 | MATCH |
| 59 | 5.2 | 104 pairs, 64 ties | tables/picking_the_limit.csv | 104; 64 | MATCH |
| 60 | 5.2 | of 40 untied pairs: network 24 (60%), ridge 22 (55%) | same | 24 of 40 (0.60; 95% Clopper-Pearson 0.433 to 0.751); ridge 22 of 40 (0.55; 0.385 to 0.707) | MATCH |
| 61 | 5.2 | "correct 22 times had we chosen 8,192 for every window" | same | always 8,192: 22 of 40 (0.55) | MATCH |
| 62 | 5.2 | blocks of five, 2,000 resamples | config.BLOCK_LENGTH, BOOTSTRAP_RESAMPLES | 5; 2000 | MATCH |
| 63 | 5.2 | decrease 0.128; interval 0.002 to 0.203 | tables/gain_over_baseline.csv | 0.1279; 0.0018 to 0.2028 | MATCH |
| 64 | 5.2 | ridge and TabPFN intervals "both included zero" | same | ridge -0.0516 to 0.1925; TabPFN -0.0401 to 0.1939 (at blocks of five) | MATCH |
| 65 | 5.2 | network lower end "0.037 using three windows per block and -0.025 using eight" | tables/block_length_sensitivity.csv | 0.0366 and -0.0252. For reference, TabPFN's lower end at three windows is +0.0008 and ridge's is -0.0119. | MATCH |
| 66 | 5.3 | "approximately 90% of the absolute error of the neural network came from test stretch 0" | tables/zero_goodput_windows.csv | 0.904 (ridge 0.898, TabPFN 0.895, baseline 0.672) | MATCH |
| 67 | 5.3 | 30 zero windows, average prediction 0.998, "58% of the total absolute error" | same | 30; network 0.9983; 57.9 percent (ridge 1.141 and 59.3 percent; TabPFN 1.136 and 60.5 percent; training mean 0.571 and 21.9 percent) | MATCH |
| 68 | 5.3 | 47 requests scheduled from 5½ to 6 minutes, 47 finished within both limits, goodput 1.567 | tables/example_windows.csv | window 11: 47 scheduled, 47 finished, 47 good, goodput 1.5667 | MATCH |
| 69 | 5.3 | 47 scheduled from 10½ to 11, 26 finished, none good | same | window 21: 47 scheduled, 26 finished, 0 good | MATCH |
| 70 | 5.3 | predictions 1.331 and 1.312 | same | 1.3314 and 1.3122 | MATCH |
| 71 | 5.3 | 10 and 114 outstanding at the start of the two windows | same | 10 and 114 (a request is outstanding from its send time until its finish time) | MATCH |
| 72 | 5.3 | "from 9 to 9½ minutes ... finished 54 requests without a single one meeting both cutoffs" | same | window 18: 54 finished, 0 good (46 scheduled; 97 outstanding at its start) | MATCH |
| 73 | 5.3 | most outstanding 19 in training, 96 in validation, 183 on test stretch 0 | tables/outstanding_requests.csv | 19 (train-s1-original-small), 96 (validation-s0-original-small), 183 (test-s0-original-small) | MATCH |
| 74 | 5.3 | correlation of request count with goodput 0.98 in training and 0.30 on test stretch 0 | windows/train.csv, test.csv | 0.980 and 0.304 | MATCH |
| 75 | 6 | "only two more of the 40 untied cases than ... always choosing 8,192" | tables/picking_the_limit.csv | 24 against 22 | MATCH |
| 76 | 6 | validation at 2,048, cache hit rate "58% to 73%" | tables/cache_hit_rates.csv | 0.5816 and 0.7327 (original and uniform) | MATCH |
| 77 | 6 | recorded schedule ran first, prefix cache not cleared | not recorded in the repo (no run start times) | statement by the benchmark's author; run_status.csv shows only the hit rates | UNVERIFIED |
| 78 | 6 | all runs at 8,192 before the server restart for 2,048 | not recorded in the repo | statement by the benchmark's author | UNVERIFIED |
| 79 | 6 | "The network overestimated how many requests could be answered in time" when users waited longest | tables/zero_goodput_windows.csv | mean network prediction 0.998 on the 30 zero windows; see rows 67 and 72 | MATCH |
| 80 | 6 | "We tested one model on one GPU" | data/environment.json | Qwen3-0.6B, one A100 | MATCH |

## References (online check, 2026-12-20)

| # | Reference | Finding | Verdict |
| --- | --- | --- | --- |
| 81 | [1] vLLM Optimization and Tuning, v0.18.1 | page exists; smaller max_num_batched_tokens favours inter-token latency, larger favours time to first token | MATCH |
| 82 | [2] Kwon et al., SOSP 2023, pp. 611-626, doi 10.1145/3600006.3613165 | ACM record gives pages 611-626, 23 Oct 2023 | MATCH |
| 83 | [3] Agrawal et al., Sarathi-Serve, OSDI 2024, pp. 117-134 | ACM record gives pages 117-134; the abstract states 2.6x serving capacity for Mistral-7B on single A100 GPUs | MATCH |
| 84 | [4] Zhong et al., DistServe, OSDI 2024, pp. 193-210 | ACM proceedings give pages 193-210; abstract states 7.4x more requests within latency constraints for more than 90 percent of requests | MATCH |
| 85 | [5] Xiang et al., ServeGen, NSDI 2026, pp. 1845-1859, arXiv:2505.09999 | dblp and arXiv agree. The abstract says ServeGen "avoids 50% under-provisioning compared to naive workload generation" in a production use case; the draft says "a simplified workload ... 50% too few servers" in "one of their examples". | MATCH (reference); wording of the 50 percent claim differs from the abstract |
| 86 | [6] Zhu et al., TraceLab, arXiv:2606.30560, 2026, dataset v0.0.2 CC BY 4.0 | the arXiv title is "TraceLab: Characterizing Coding Agent Workloads for LLM Serving"; first author Kan Zhu; the arXiv abstract describes roughly 4,300 sessions and 350,000 steps, while the v0.0.2 release holds 8,058 sessions and 665,453 steps (the release page and the file check agree with the draft) | MATCH |
| 87 | [7] Yang et al., Qwen3 Technical Report, arXiv:2505.09388, 2025; model page | arXiv record and model page exist | MATCH |
| 88 | [8] Hollmann et al., Nature 637, pp. 319-326, 2025 | Nature 637(8045), 319-326, 2025 | MATCH |
| 89 | [9] Kingma and Ba, Adam, ICLR 2015 | dblp: ICLR 2015 (poster); arXiv:1412.6980 | MATCH |
| 90 | [10] Künsch, Annals of Statistics 17(3), 1989 | JSTOR gives pages 1217-1241; the author's name is spelled with an umlaut in the record, the draft has "Kunsch" | MATCH (spelling) |
| 91 | v9 cites no source for PyTorch, NumPy, pandas, scikit-learn, matplotlib or httpx | the handout asks for references for any code, models or approaches discussed or borrowed | MISSING in v9, resolved in the final report by references [8] (NumPy) and [9] (PyTorch); the final report does not mention pandas, scikit-learn, matplotlib or httpx |

## Claims from the earlier poster pass that v9 repeats or avoids

| # | Item | Repo value | Verdict |
| --- | --- | --- | --- |
| 92 | v9 says the network had "the lowest MAE" (not "best") | pooled MAE 0.2489 against 0.2773 (ridge) and 0.2707 (TabPFN). Decision regret is lower for ridge (0.0074) than for the network (0.0115). Gain intervals: network +0.0018 to +0.2028, ridge -0.0516 to +0.1925. | MATCH |
| 93 | "24 (60%)" against a coin | 95 percent Clopper-Pearson interval 0.433 to 0.751 (includes 0.5); TabPFN 20 of 40, training mean 18 of 40 | MATCH (the interval is in tables/picking_the_limit.csv) |
| 94 | "calm stretch" ratios "4 to 5 times" | not in v9 | MATCH (no such claim; for reference the training-mean-to-model ratios on test stretch 1 are 4.25 to 5.80) |
| 95 | "8 stretches" | not in v9; Table 1 counts 5 and 3 | MATCH |
| 96 | "+8.5% from uniform timing" (benchmark author's document) and "+8.8%" (earlier note) | validation uniform over original: +8.49 percent at 2,048 tokens (0.5511 to 0.5979), +9.02 percent at 8,192 (0.5738 to 0.6255), +8.76 percent with both limits pooled (1.1248 to 1.2234, rounds to 8.8). The poster says "about +9%". The three figures use different bases. Hit rates rose at the same time: 0.582 to 0.733 (2,048) and 0.534 to 0.622 (8,192). See tables/timing_effect_validation.csv. | MATCH (each figure is right for its own base) |
| 97 | Train stretches change under uniform timing | -1.2 percent and -0.8 percent at 2,048; -1.1 and -0.7 percent at 8,192 (stretch 0 and 1) | MATCH |
| 98 | Fig. 1 label "train stretch 1" and the text's "first training stretch" | see row 14 | MATCH |

## Notebook

| # | Item | Repo value | Verdict |
| --- | --- | --- | --- |
| 99 | `final_project.ipynb` run with `USE_REAL = True` | its network uses default settings with no grid: test MAE 0.3132 (per-run 0.2942 ± 0.1430); baseline 0.3768 and ridge 0.2773 equal the report values. The report network (0.2489, seed 4521; 0.2518 over five seeds) comes from `scripts/train_models.py` with the 36-setting grid. | MATCH (two different network settings; the notebook states "no grid search here") |
