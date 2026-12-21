# Equations

LaTeX source of every equation in the draft, plus the ones the code uses that the draft does not show. Each block names the code it matches. To paste one into Word: press Alt and = to open an equation box, paste the LaTeX without the dollar signs, press Enter. Test one equation first; Word may need the box switched to LaTeX input with the Convert to Professional button.

Symbols: window $w$ of length $L = 30$ s; request $i$ with first-token latency $F_i$, mean inter-token latency $G_i$, finish time $t_i$ and completion flag $c_i$.

## Goodput of a window (goodput/schedule/windows.py: `good_requests`, `goodput`)

The targets are frozen from the pilot (results/targets.json): $F^\* = 1.1001$ s and $G^\* = 0.05105$ s. $G_i$ is the mean of the gaps between the tokens of request $i$. A request counts in the window where it finishes.

$$g_w = \frac{1}{L}\sum_{i:\ t_i \in w} \mathbf{1}\left[\, c_i \ \wedge\ F_i \le F^\* \ \wedge\ G_i \le G^\* \,\right]$$

## Standardisation (goodput/schedule/windows.py: `Standardizer`)

Training statistics only. The standard deviation divides by $n$ (NumPy default), and a column with zero spread keeps $\sigma = 1$.

$$z_j = \frac{x_j - \mu_j^{\mathrm{train}}}{\sigma_j^{\mathrm{train}}}$$

## Training-mean baseline (goodput/models/metrics.py: `mean_baseline`)

$$\hat{y}_i = \bar{y}_{\mathrm{train}} = 0.5712$$

## Ridge regression (goodput/models/ridge.py: `RidgeRegression.fit`)

Closed form on centred data, with $X_c$ the standardised training features minus their column means and $y_c = y - \bar{y}$. The intercept is not penalised. Labels are not scaled for ridge. Chosen penalty $\lambda = 10$.

$$\hat{\beta} = \left(X_c^{\top} X_c + \lambda I\right)^{-1} X_c^{\top} y_c, \qquad \hat{b} = \bar{y} - \bar{x}^{\top}\hat{\beta}, \qquad \hat{y} = x^{\top}\hat{\beta} + \hat{b}$$

Penalty grid (config.RIDGE_PENALTIES), 13 values:

$$\lambda_k = 10^{k/2}, \qquad k = -6, -5, \dots, 6$$

## Neural network (goodput/models/mlp.py: `FeedForward`)

Inputs are the 14 standardised features. Layer sizes 14, 64, 32, 1. The label is standardised for training and the prediction is converted back.

$$h_1 = \mathrm{ReLU}(W_1 z + b_1), \qquad h_2 = \mathrm{ReLU}(W_2 h_1 + b_2), \qquad \tilde{y} = W_3 h_2 + b_3, \qquad \hat{y} = \sigma_y \tilde{y} + \mu_y$$

Trainable parameters:

$$(14 \cdot 64 + 64) + (64 \cdot 32 + 32) + (32 \cdot 1 + 1) = 960 + 2080 + 33 = 3073$$

## Loss and error metric (goodput/models/mlp.py: `nn.MSELoss`; goodput/models/metrics.py: `mean_absolute_error`)

$$\mathcal{L}_{\mathrm{MSE}} = \frac{1}{n}\sum_{i=1}^{n}\left(\tilde{y}_i - \tilde{t}_i\right)^2, \qquad \mathrm{MAE} = \frac{1}{n}\sum_{i=1}^{n}\left|y_i - \hat{y}_i\right|$$

Here $\tilde{t}_i$ is the standardised goodput of window $i$ and $y_i$ the measured goodput in requests per second.

## Timing effect and interaction (goodput/reporting/analysis.py: `stretch_differences`, `arm_summary`, `interaction`)

For stretch $s$ and timing $a$, $\bar{g}_{a,s}^{(\ell)}$ is the mean window goodput at limit $\ell$. The effect of the larger limit, its mean over the stretches, and the interaction over the stretches that ran under both timings:

$$d_{a,s} = \bar{g}_{a,s}^{(8192)} - \bar{g}_{a,s}^{(2048)}, \qquad D_a = \frac{1}{S_a}\sum_{s} d_{a,s}, \qquad I = \frac{1}{S}\sum_{s}\left(d_{\mathrm{uniform},s} - d_{\mathrm{original},s}\right)$$

95 percent t interval over $S$ stretches, with $t_{S-1}$ the 0.975 quantile of Student's t:

$$\bar{d} \ \pm\ t_{S-1}\,\frac{s_d}{\sqrt{S}}$$

## Gain over the baseline and block bootstrap (goodput/models/metrics.py: `block_gain_interval`)

$$\Delta_m = \mathrm{MAE}_{\mathrm{baseline}} - \mathrm{MAE}_m$$

The interval is the 2.5th to 97.5th percentile of $\Delta_m$ over 2,000 resamples. Each resample joins randomly drawn blocks of 5 consecutive windows from one run until it has 208 windows, then cuts to 208.

## Choosing the limit (goodput/models/metrics.py: `decision_scores`)

For each window pair (same stretch, timing and window index) with measured goodputs $g^{(2048)}$, $g^{(8192)}$ and predictions $\hat{y}^{(2048)}$, $\hat{y}^{(8192)}$. A tie in the prediction goes to 2,048.

$$\text{pick} = \begin{cases} 8192 & \hat{y}^{(8192)} > \hat{y}^{(2048)} \\ 2048 & \text{otherwise} \end{cases}, \qquad \mathrm{regret} = \max\left(g^{(2048)}, g^{(8192)}\right) - g^{(\text{pick})}$$

## Exact interval for a share (scripts/make_report_assets.py: `clopper_pearson`)

For $k$ correct picks out of $n$ untied pairs, with $B(q; a, b)$ the $q$ quantile of the Beta distribution. The table uses $\alpha = 0.05$.

$$\left[\, B\!\left(\tfrac{\alpha}{2};\ k,\ n-k+1\right),\ \ B\!\left(1-\tfrac{\alpha}{2};\ k+1,\ n-k\right)\right]$$

## Pearson correlation (report/tables/features.csv)

$$r = \frac{\sum_{w}(x_w - \bar{x})(g_w - \bar{g})}{\sqrt{\sum_{w}(x_w - \bar{x})^2}\ \sqrt{\sum_{w}(g_w - \bar{g})^2}}$$
