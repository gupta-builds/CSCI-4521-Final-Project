# Report map

The final report's four figures are the PNG files in `figures/report/` named below, and its tables and numbers match `tables/` and `data/` (see `NUMBERS_CHECK.md`, section "Final report"). The sentences about the report folder in the top-level `README.md` (the pointer in its first paragraph and its folder-map row) match this folder. The map below was written for draft v9 and names which file replaces which part of it, and which handout items each serves. Figure widths assume 1 inch page margins, so 6.5 inches fills the text width.

## Figures

| v9 | Replacement file (PNG and PDF) | Panels | Width in Word | Handout item |
| --- | --- | --- | --- | --- |
| Fig. 1 | `figures/report/fig1_schedule_and_correlations` | Left: sessions started against minutes for training stretch 0, real and even timing. Right: Pearson correlation of each of the 14 features with goodput over the 396 training windows, all bars labelled. | 6.5 in | Dataset description, feature engineering and correlation analysis; a graph of data |
| Fig. 2 | `figures/report/fig2_network_and_loss` | Left: network drawn from the layer sizes 14, 64, 32, 1 with ReLU after each hidden layer, linear output, 960 + 2,080 + 33 = 3,073 parameters. Right: training and validation MSE per epoch for seed 4521, kept epoch 5. | 6.5 in | Network architecture image (needed for full credit); training details |
| Fig. 3 | `figures/report/fig3_goodput_by_limit_and_arm` | Left: mean window goodput for each stretch, timing and limit. Right: percent of requests that met both targets. | 6.5 in | Numerical results; a graph of results |
| Fig. 4 | `figures/report/fig4_test_mae_and_scatter` | Left: MAE of each model in each of the four test runs, bar at the mean of the four. Right: network prediction against measured goodput for the 208 test windows, dotted line predicted = measured. | 6.5 in | Numerical results per model; a graph of results |
| none | `figures/report/fig5_pilot_latency` | Left: first-token wait (90th percentile, log scale) per pilot rung and limit with the 1.10 s target. Right: failed share per rung and limit. | 6.5 in | Measurement setup; hyperparameter and load choice |

All five use one colour per model (training mean grey, ridge blue, neural network orange, TabPFN green), 2,048 tokens in light blue and 8,192 tokens in vermillion with hatching, and a colour-blind-safe palette. The v9 Fig. 1 image names its stretch "train stretch 1"; the files here and in Fig. 3 and Fig. 4 name the same stretch "0". The old poster figures are in `figures/poster/`.

## Tables

| v9 | Replacement | Contents |
| --- | --- | --- |
| Table 1 | `tables/table1_goodput_by_timing.csv`, `tables/tables.md` | Real matched, even matched and real all: stretches, goodput at 2,048 and 8,192, gain, 95% t interval |
| Table 2 | `tables/table2_test_mae.csv` | MAE, block-bootstrap interval, per-run mean and std, test stretch 0 and 1 (mean of runs and pooled; identical to four decimals) |
| none | `tables/per_run_mae.csv` | MAE of each model in each of the four test runs |
| none | `tables/network_five_seeds.csv`, `network_grid.csv` | Five-seed results and the 36 tuning settings |
| none | `tables/paired_gaps.csv`, `gain_over_baseline.csv`, `block_length_sensitivity.csv` | Per-run paired gaps, bootstrap gain intervals, and the same at blocks of 3, 5 and 8 windows |
| none | `tables/two_by_two_and_interaction.csv`, `stretch_goodput.csv` | Timing by limit and the interaction; goodput and share of good requests per stretch |
| none | `tables/zero_goodput_windows.csv` | The 30 zero-goodput windows: counts, mean prediction, share of error |
| none | `tables/picking_the_limit.csv` | 64 ties of 104; untied picks with a 95% Clopper-Pearson interval; always 8,192; decision regret |
| none | `tables/pilot.csv`, `features.csv`, `example_windows.csv`, `outstanding_requests.csv`, `cache_hit_rates.csv`, `timing_effect_validation.csv` | Pilot, the 14 features, the three example windows, outstanding requests per run, cache hit rates, validation timing effect |

## Equations

`equations.md` holds the LaTeX of the goodput and ridge equations of v9, plus standardisation, the training-mean baseline, the network, MSE and MAE, the timing effect and interaction, the t interval, the bootstrap gain, the limit choice and regret, and the exact interval.

## Handout checklist for the report

Source: `Final Project.docx.pdf`, section 2 and the extra credit. "v9" is the draft; "report/" is this folder; "neither" means the students must supply it.

| Requirement | Covered by | Note |
| --- | --- | --- |
| Key driving question or task | v9 | Introduction |
| Datasets used for training and testing, source and collection | v9 | Sections 2 and 3 |
| Data manipulation and feature engineering (selection, correlation analysis, normalization, balancing) | v9, report/ | v9 has the 14 features, correlations and z-scores; `tables/features.csv` and Fig. 1 hold the numbers |
| Note on current cutting-edge approaches and results (5 pts) | v9 | Introduction cites four works; the reference check is in `NUMBERS_CHECK.md` |
| Models used and why | v9 | Section 4 |
| Image of the neural network architecture (for full credit) | report/ | `fig2_network_and_loss`; v9 has an image |
| Training approach per model: epochs, batch size, loss, layers, activation | v9, report/ | v9 section 4.2; `tables/network_grid.csv`, `equations.md` |
| Hyperparameter tuning, detailed enough to re-implement | v9, report/ | v9 gives the grid and winner; the 36 results are in `tables/network_grid.csv` |
| Numerical breakdown per model, convincing metrics | v9, report/ | Table 2 and `tables/` |
| Statistical significance | v9, report/ | Block bootstrap, per-run spread, t intervals; `tables/block_length_sensitivity.csv` |
| At least one graph beyond the architecture diagram | v9, report/ | Figs. 1, 3, 4 |
| Limitations, real-world use, ethics, harms, biases | v9 | Discussion has limitations and use; ethics and bias are two sentences in v9 |
| References for any code, models or approaches discussed or borrowed | final report | the final report lists references [1] to [9], including [8] NumPy and [9] PyTorch; it does not mention pandas, scikit-learn, matplotlib or httpx (v9 had none of these) |
| About 5 pages, in full English text | neither | Not measurable from here; v9 has about 3,400 words, four figures, two tables |
| Extra credit: pre-trained model, its architecture, training procedure and results, compared with the scratch models | v9, report/ | v9 section 4.3 and Table 2; TabPFN is pre-trained on synthetic tabular data and used without updating the weights |
| AI use cited with the exact place | neither | v9 has a "Use of AI" paragraph; the students check that it names places |
| Notebook with run instructions and libraries | repo | `final_project.ipynb`, `requirements.txt`; submission route to ask the TA |
| Report PDF, poster PDF and printed poster, feedback form PDF, 5-minute talk by both | neither | Students |
