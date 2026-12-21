# Tables

Written by scripts/make_report_assets.py from report/data. Values are in requests per second unless a column says otherwise.

## Table 1: average goodput (requests per second) by timing, across stretches; gain is 8,192 minus 2,048 with a 95% t interval

| timing | stretches | small_2048 | large_8192 | gain | low | high |
| --- | --- | --- | --- | --- | --- | --- |
| Real, matched | 3 | 0.5638 | 0.5735 | 0.0097 | -0.0186 | 0.0379 |
| Even, matched | 3 | 0.5757 | 0.5874 | 0.0117 | -0.0227 | 0.0462 |
| Real, all | 5 | 0.4884 | 0.5001 | 0.0117 | -0.0050 | 0.0284 |

## Table 2: MAE on the 208 test windows (requests per second); interval is a block bootstrap; per-run columns are mean and std over four runs; the two stretch columns are given as mean of the stretch's two runs and as pooled over its windows

| model | mae | low | high | per_run_mean | per_run_std | test0_mean_of_runs | test1_mean_of_runs | test0_pooled | test1_pooled |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training mean | 0.3768 | 0.3295 | 0.4243 | 0.3655 | 0.0850 | 0.4390 | 0.2920 | 0.4390 | 0.2920 |
| Ridge | 0.2773 | 0.1675 | 0.4479 | 0.2493 | 0.2105 | 0.4315 | 0.0672 | 0.4315 | 0.0672 |
| Neural network | 0.2489 | 0.1559 | 0.3937 | 0.2232 | 0.1928 | 0.3900 | 0.0564 | 0.3900 | 0.0564 |
| TabPFN | 0.2707 | 0.1645 | 0.4396 | 0.2436 | 0.2041 | 0.4201 | 0.0671 | 0.4201 | 0.0671 |

## MAE of each model in each test run

| run_id | replay_run | stretch | limit | windows | baseline | ridge | network | tabpfn |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test-s0-original-small | 22 | 0 | small | 60 | 0.4432 | 0.4421 | 0.3981 | 0.4328 |
| test-s1-original-small | 24 | 1 | small | 44 | 0.2934 | 0.0659 | 0.0506 | 0.0672 |
| test-s0-original-large | 23 | 0 | large | 60 | 0.4347 | 0.4209 | 0.3819 | 0.4074 |
| test-s1-original-large | 25 | 1 | large | 44 | 0.2906 | 0.0684 | 0.0623 | 0.0670 |

## Network test MAE over seeds 4521 to 4525

| seed | test_mae |
| --- | --- |
| 4521 | 0.2489 |
| 4522 | 0.2443 |
| 4523 | 0.2513 |
| 4524 | 0.2500 |
| 4525 | 0.2642 |
| mean | 0.2518 |
| median | 0.2500 |
| std (n-1) | 0.0074 |

## Paired per-run MAE gaps, first minus second, over the four test runs

| pair | gap_over_within_std | mean_gap | n_runs | runs_first_above_second | std_gap |
| --- | --- | --- | --- | --- | --- |
| baseline minus network | 1.0244 | 0.1422 | 4 | 4 | 0.1079 |
| baseline minus ridge | 0.7862 | 0.1162 | 4 | 4 | 0.1256 |
| baseline minus tabpfn | 0.8435 | 0.1219 | 4 | 4 | 0.1191 |
| network minus tabpfn | -0.1026 | -0.0204 | 4 | 0 | 0.0128 |
| ridge minus network | 0.1294 | 0.0261 | 4 | 4 | 0.0182 |
| ridge minus tabpfn | 0.0277 | 0.0057 | 4 | 3 | 0.0069 |

## Pooled MAE gain over the training mean, with the block bootstrap interval (blocks of 5 windows)

| model | gain | low | high |
| --- | --- | --- | --- |
| Ridge | 0.0994 | -0.0516 | 0.1925 |
| Neural network | 0.1279 | 0.0018 | 0.2028 |
| TabPFN | 0.1060 | -0.0401 | 0.1939 |

## Gain-over-baseline interval at three block lengths

| block_length | model | low | high |
| --- | --- | --- | --- |
| 3 | Ridge | -0.0119 | 0.1833 |
| 3 | Neural network | 0.0366 | 0.1939 |
| 3 | TabPFN | 0.0008 | 0.1839 |
| 5 | Ridge | -0.0516 | 0.1925 |
| 5 | Neural network | 0.0018 | 0.2028 |
| 5 | TabPFN | -0.0401 | 0.1939 |
| 8 | Ridge | -0.0927 | 0.2039 |
| 8 | Neural network | -0.0252 | 0.2131 |
| 8 | TabPFN | -0.0774 | 0.2068 |

## Goodput by timing and limit across stretches, and the interaction

| timing | stretches | small_2048 | large_8192 | gain | low | high | stretches_large_better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | 5 | 0.4884 | 0.5001 | 0.0117 | -0.0050 | 0.0284 | 4.0000 |
| uniform | 3 | 0.5757 | 0.5874 | 0.0117 | -0.0227 | 0.0462 | 3.0000 |
| interaction (uniform minus original gain) | 3 | nan | nan | 0.0021 | -0.0042 | 0.0083 | nan |

## Goodput at each limit and share of requests that met both targets, per stretch and timing

| split | stretch | arm | goodput_2048 | goodput_8192 | gain | requests | met_both_2048 | met_both_8192 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | 0 | original | 0.3689 | 0.3983 | 0.0294 | 1425 | 0.4674 | 0.5046 |
| test | 1 | original | 0.3818 | 0.3818 | -0.0000 | 508 | 0.9941 | 0.9941 |
| train | 0 | original | 0.6064 | 0.6083 | 0.0019 | 958 | 0.9885 | 0.9916 |
| train | 0 | uniform | 0.5994 | 0.6019 | 0.0025 | 958 | 0.9958 | 1.0000 |
| train | 1 | original | 0.5341 | 0.5384 | 0.0043 | 755 | 0.9775 | 0.9854 |
| train | 1 | uniform | 0.5298 | 0.5348 | 0.0050 | 755 | 0.9907 | 1.0000 |
| validation | 0 | original | 0.5511 | 0.5738 | 0.0227 | 1084 | 0.7177 | 0.7472 |
| validation | 0 | uniform | 0.5979 | 0.6255 | 0.0277 | 1084 | 0.7786 | 0.8146 |

## The 30 test windows with zero measured goodput

| model | zero_windows | zero_at_2048 | zero_at_8192 | mean_prediction_on_zero | share_of_error_on_zero | share_of_error_in_stretch0 |
| --- | --- | --- | --- | --- | --- | --- |
| Training mean | 30 | 16 | 14 | 0.5712 | 0.2187 | 0.6722 |
| Ridge | 30 | 16 | 14 | 1.1406 | 0.5932 | 0.8976 |
| Neural network | 30 | 16 | 14 | 0.9983 | 0.5785 | 0.9041 |
| TabPFN | 30 | 16 | 14 | 1.1359 | 0.6051 | 0.8952 |

## Choosing the better limit on the 104 test window pairs; correct picks among the untied pairs with a 95% Clopper-Pearson interval

| chooser | pairs | ties | untied | correct_untied | share | low | high | accuracy_all_pairs | mean_regret |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Training mean | 104 | 64 | 40 | 18 | 0.4500 | 0.2926 | 0.6151 | 0.7885 | 0.0244 |
| Ridge | 104 | 64 | 40 | 22 | 0.5500 | 0.3849 | 0.7074 | 0.3269 | 0.0074 |
| Neural network | 104 | 64 | 40 | 24 | 0.6000 | 0.4333 | 0.7514 | 0.4135 | 0.0115 |
| TabPFN | 104 | 64 | 40 | 20 | 0.5000 | 0.3380 | 0.6620 | 0.2788 | 0.0083 |
| Always 8,192 | 104 | 64 | 40 | 22 | 0.5500 | 0.3849 | 0.7074 | 0.8269 | 0.0074 |

## Pilot: failed share and 90th percentile latencies per rung (sessions per 10 minutes) and limit

| rung | limit | requests | failed_fraction | first_token_p90 | inter_token_p90 | job_id |
| --- | --- | --- | --- | --- | --- | --- |
| 30 | 2,048 | 547 | 0.0000 | 0.3981 | 0.0219 | 10552606 |
| 30 | 8,192 | 547 | 0.0000 | 0.2918 | 0.0215 | 10552606 |
| 60 | 2,048 | 980 | 0.0000 | 1.1001 | 0.0511 | 10570002 |
| 60 | 8,192 | 980 | 0.0000 | 0.6154 | 0.0434 | 10570002 |
| 120 | 2,048 | 2347 | 0.2190 | 599.3471 | 0.0833 | 10570002 |
| 120 | 8,192 | 2347 | 0.1986 | 598.2031 | 0.0743 | 10570002 |

## The 14 features and their Pearson correlation with goodput over the 396 training windows

| feature | label | meaning | correlation_with_goodput |
| --- | --- | --- | --- |
| request_count | Requests | Requests scheduled in the window | 0.9804 |
| mean_arrival_gap | Mean gap | Mean seconds between consecutive scheduled sends (30 when fewer than two) | -0.5902 |
| max_arrival_gap | Longest gap | Longest seconds between consecutive scheduled sends (30 when fewer than two) | -0.6402 |
| peak_rate | Peak rate | Most requests scheduled in any one second | 0.8158 |
| mean_new_tokens | Mean new tokens | Mean new prompt tokens per request | -0.1757 |
| max_new_tokens | Longest new prompt part | Largest new prompt token count of one request | 0.2414 |
| total_new_tokens | Total new tokens | Sum of new prompt tokens | 0.6948 |
| mean_input_tokens | Mean input tokens | Mean whole prompt length, cached prefix included | -0.0241 |
| mean_output_tokens | Mean output tokens | Mean generated tokens per request | -0.2030 |
| max_output_tokens | Longest output | Largest generated token count of one request | 0.1900 |
| active_sessions | Active sessions | Sessions with a send in the window or whose first and last sends surround its start | 0.8084 |
| prev_total_new_tokens | New tokens, previous window | total_new_tokens of the previous window, 0 for the first | 0.4282 |
| token_limit | Token limit | max_num_batched_tokens of the run (2,048 or 8,192) | 0.0040 |
| total_new_tokens_over_limit | New tokens / limit | total_new_tokens divided by token_limit | 0.4888 |

## Example windows of test-s0-original-large

| run_id | window_index | start_minutes | scheduled | finished | finished_good | outstanding_at_start | measured_goodput | network_prediction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test-s0-original-large | 11 | 5.5000 | 47 | 47 | 47 | 10 | 1.5667 | 1.3314 |
| test-s0-original-large | 18 | 9.0000 | 46 | 54 | 0 | 97 | 0.0000 | 1.3585 |
| test-s0-original-large | 21 | 10.5000 | 47 | 26 | 0 | 114 | 0.0000 | 1.3121 |

## Most requests outstanding at one moment, per run

| run_id | split | stretch | arm | limit | requests | max_outstanding |
| --- | --- | --- | --- | --- | --- | --- |
| train-s0-original-small | train | 0 | original | small | 958 | 13 |
| train-s0-uniform-small | train | 0 | uniform | small | 958 | 11 |
| train-s1-original-small | train | 1 | original | small | 755 | 19 |
| train-s1-uniform-small | train | 1 | uniform | small | 755 | 11 |
| validation-s0-original-small | validation | 0 | original | small | 1084 | 96 |
| validation-s0-uniform-small | validation | 0 | uniform | small | 1084 | 52 |
| test-s0-original-small | test | 0 | original | small | 1425 | 183 |
| test-s1-original-small | test | 1 | original | small | 508 | 14 |
| train-s0-original-large | train | 0 | original | large | 958 | 13 |
| train-s0-uniform-large | train | 0 | uniform | large | 958 | 12 |
| train-s1-original-large | train | 1 | original | large | 755 | 19 |
| train-s1-uniform-large | train | 1 | uniform | large | 755 | 10 |
| validation-s0-original-large | validation | 0 | original | large | 1084 | 77 |
| validation-s0-uniform-large | validation | 0 | uniform | large | 1084 | 47 |
| test-s0-original-large | test | 0 | original | large | 1425 | 164 |
| test-s1-original-large | test | 1 | original | large | 508 | 14 |

## Prefix cache hit rate per run

| run_id | split | stretch | arm | limit | prefix_hit_rate |
| --- | --- | --- | --- | --- | --- |
| train-s0-original-small | train | 0 | original | small | 0.8294 |
| train-s0-uniform-small | train | 0 | uniform | small | 0.8290 |
| train-s1-original-small | train | 1 | original | small | 0.8562 |
| train-s1-uniform-small | train | 1 | uniform | small | 0.8627 |
| validation-s0-original-small | validation | 0 | original | small | 0.5816 |
| validation-s0-uniform-small | validation | 0 | uniform | small | 0.7327 |
| test-s0-original-small | test | 0 | original | small | 0.6825 |
| test-s1-original-small | test | 1 | original | small | 0.8101 |
| train-s0-original-large | train | 0 | original | large | 0.8293 |
| train-s0-uniform-large | train | 0 | uniform | large | 0.8289 |
| train-s1-original-large | train | 1 | original | large | 0.8564 |
| train-s1-uniform-large | train | 1 | uniform | large | 0.8627 |
| validation-s0-original-large | validation | 0 | original | large | 0.5340 |
| validation-s0-uniform-large | validation | 0 | uniform | large | 0.6216 |
| test-s0-original-large | test | 0 | original | large | 0.5459 |
| test-s1-original-large | test | 1 | original | large | 0.8102 |

## Validation goodput, uniform against original timing, with cache hit rates

| limit | original | uniform | change_percent | hit_rate_original | hit_rate_uniform |
| --- | --- | --- | --- | --- | --- |
| 2,048 tokens | 0.5511 | 0.5979 | 8.4942 | 0.5816 | 0.7327 |
| 8,192 tokens | 0.5738 | 0.6255 | 9.0235 | 0.5340 | 0.6216 |
| both limits pooled | 1.1248 | 1.2234 | 8.7642 | nan | nan |

## The 36 network settings tried, validation MAE of each

| hidden_sizes | learning_rate | batch_size | best_epoch | validation_mae |
| --- | --- | --- | --- | --- |
| 16 | 0.0010 | 16 | 3 | 0.2980 |
| 16 | 0.0010 | 32 | 6 | 0.2821 |
| 16 | 0.0010 | 64 | 11 | 0.2804 |
| 16 | 0.0030 | 16 | 1 | 0.2930 |
| 16 | 0.0030 | 32 | 2 | 0.2805 |
| 16 | 0.0030 | 64 | 3 | 0.3037 |
| 16 | 0.0100 | 16 | 9 | 0.1933 |
| 16 | 0.0100 | 32 | 5 | 0.2045 |
| 16 | 0.0100 | 64 | 1 | 0.2913 |
| 32x16 | 0.0010 | 16 | 2 | 0.2590 |
| 32x16 | 0.0010 | 32 | 3 | 0.2756 |
| 32x16 | 0.0010 | 64 | 6 | 0.2589 |
| 32x16 | 0.0030 | 16 | 5 | 0.1962 |
| 32x16 | 0.0030 | 32 | 1 | 0.2795 |
| 32x16 | 0.0030 | 64 | 2 | 0.2620 |
| 32x16 | 0.0100 | 16 | 5 | 0.1949 |
| 32x16 | 0.0100 | 32 | 10 | 0.1909 |
| 32x16 | 0.0100 | 64 | 2 | 0.2284 |
| 64x32 | 0.0010 | 16 | 1 | 0.2687 |
| 64x32 | 0.0010 | 32 | 2 | 0.2576 |
| 64x32 | 0.0010 | 64 | 4 | 0.2465 |
| 64x32 | 0.0030 | 16 | 5 | 0.1901 |
| 64x32 | 0.0030 | 32 | 5 | 0.1966 |
| 64x32 | 0.0030 | 64 | 1 | 0.2724 |
| 64x32 | 0.0100 | 16 | 5 | 0.1991 |
| 64x32 | 0.0100 | 32 | 10 | 0.1945 |
| 64x32 | 0.0100 | 64 | 5 | 0.1981 |
| 64x32x16 | 0.0010 | 16 | 13 | 0.1933 |
| 64x32x16 | 0.0010 | 32 | 3 | 0.2983 |
| 64x32x16 | 0.0010 | 64 | 5 | 0.3096 |
| 64x32x16 | 0.0030 | 16 | 5 | 0.2018 |
| 64x32x16 | 0.0030 | 32 | 1 | 0.3134 |
| 64x32x16 | 0.0030 | 64 | 2 | 0.2996 |
| 64x32x16 | 0.0100 | 16 | 2 | 0.2034 |
| 64x32x16 | 0.0100 | 32 | 3 | 0.2007 |
| 64x32x16 | 0.0100 | 64 | 5 | 0.2021 |
