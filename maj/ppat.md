# Active testing with the PPAT authors’ estimator

We adapted [Ashouritaklimi et al. (2026)](https://arxiv.org/abs/2607.08347) to the [PRICE fixed-panel evaluation](transfer_results.md). Each method uses a cheap proxy for every question, then samples a fixed number of questions without replacement to complete all 32 votes. This post hoc study examines whether our results depend on the proxy reading the same number of votes on every question.

| Estimator | Proxy | Savings at budget setting | RMSE (pp) | Savings at error setting | RMSE (pp) |
|---|---|---:|---:|---:|---:|
| LURE, Eq. 4 | Fixed | 60.10% | 2.074 | 10.16% | 0.471 |
| PPAT, Eq. 9 | Fixed | 60.05% | 1.618 | 15.50% | 0.457 |
| PPAT, Eq. 23 | Fixed | 60.04% | 1.204 | 34.58% | 0.465 |
| PPAT, Eq. 23 | Variable | 59.68% | 1.112 | 39.81% | 0.460 |

Each setting chooses the prefix and number of acquisitions using calibration data. The budget setting minimizes estimated MSE subject to spending at most 40% of full generation tokens. The error setting minimizes cost subject to an estimated RMSE of at most 0.45 percentage points. Test costs and errors can differ from these targets. We average savings and MSE over 48 correlated conditions, taking the square root after averaging MSE. As a reference, the fixed combined rule with correction saves 59.46% at 0.431 pp. All comparisons concern the same 32-vote score. They use automatic grades as soon as a response is read.

## Implementation

The [authors’ code](https://github.com/kiaashour/PPAT/blob/ca8f0f0202999221051163ca9c442d9e4faa6522/acquisitions/acquisition_functions.py) supplies the estimator and sampling checks. The [driver](ppat.py) verifies the source digest before loading four NumPy functions. We replace the authors’ tabular and image predictors with a frozen vote-based lookup table. We use a fixed coefficient of one for both PPAT versions. These experiments cover selected adaptations of the estimators. They leave open how online surrogate updates or different acquisition scores would perform.

The 1,000 calibration questions for each model use only slots 1–32. The first 500 fit the proxy with 128 permutations per question. The next 500 determine the prefix rule and acquisition count using 512 permutations and acquisition orders. No test question enters either step. Fixed prefixes take 2, 4, 6, 8, 10, 12, 14, 16, 20 or 24 votes. The [variable prefix](ppat_prefix.py) stops when the lead reaches 2, 3, 4 or 5 votes and the runner-up has fewer than three. The cap is 4, 6, 8, 10, 12, 16, 20 or 24 votes and must exceed the lead threshold. The two models select separately among all 30 pairs. At the error setting Qwen selects a five-vote lead, a cap of 16 and 213 completions. Llama selects a four-vote lead, a cap of 16 and 157 completions.

The proxy groups questions by the largest counts of matching correct and matching incorrect answers. Variable prefixes also distinguish whether the lead threshold fired. For a stratum of size $n$ with full question scores $Y_i$, use $h=(0.5+\sum_iY_i)/(n+1)$ and $s^2=(0.025+\sum_i(Y_i-h)^2)/(n+1)$. Each permutation contributes weight $1/128$ to these statistics.

Write $z_i=Y_i-c_i$. LURE uses $c_i=0$. PPAT Eq. 9 uses $c_i=h_i-\bar h$. The alternative from Eq. 23 in Appendix D.4 uses $c_i=h_i$ and adds $\bar h$ outside the weighted estimate. This distinction matters because LURE weights need not sum to the number of acquisitions. The score for sampling is $w_i=\sqrt{s_i^2+(h_i-c_i)^2}$, following Eq. 13 with the corresponding residual. Smoothing makes every score positive. Independent exponential clocks with rates $w_i$ implement successive sampling with probability proportional to the remaining scores. Only acquired questions incur the additional completion cost. Every prefix counts toward the bill and is reused on completion.

The table excludes calibration costs. Charging all 1,000 calibration questions against the first 6,000 test questions reduces variable-prefix PPAT savings at the error setting to 17.80% for Qwen and 29.02% for Llama. The reported cost is expected generation tokens. No deployment latency or hard budget guarantee follows.

## Checks and uncertainty

We evaluate 512 trials per condition and setting. Each reported policy uses the original `lure_risk_estimate` for every direct trial, 196,608 estimates in total. We also replay the ordered draws of one trial per distinct prefix and method in each condition through the authors’ categorical routines, forcing the chosen positions to compare the conditional probabilities. An independent dictionary implementation checks the stopping features and charges for 7,680 synthetic prefixes.

To reduce simulation noise we average the predictable variance of the estimator. Let $N=500$, $M$ be the acquisition count, $S_j$ the remaining pool before draw $j$, and $q_j(i)=w_i/\sum_{k\in S_j}w_k$. For $M<N$, the MSE equals the expected value of

$$
\left(\frac{N-M}{M}\right)^2
\sum_{j=1}^{M}
\frac{\sum_{i\in S_j}z_i^2/q_j(i)-(\sum_{i\in S_j}z_i)^2}
{(N-j)^2(N-j+1)^2}.
$$

This follows by writing the LURE estimate as a weighted average of the conditionally unbiased estimates $(z_{I_j}/q_j(I_j)+\sum_{t<j}z_{I_t})/N$ with weights $N(N-M)/(M(N-j)(N-j+1))$. The centered terms are martingale differences. Full acquisition gives zero error. Hidden losses in the variance diagnostic are used only for retrospective evaluation after ordering the complete race.

We checked the mean and variance identities by enumerating all 120 orders and five budgets on a signed toy pool. The largest discrepancy was below $2\times10^{-16}$. For variable-prefix PPAT the direct Monte Carlo RMSEs were 1.121 and 0.461 pp. The corresponding variance-based RMSEs were 1.112 and 0.460 pp with simulation standard errors of 0.00092 and 0.00050 pp. These quantify integration noise conditional on the fitted policies and observed answer pools. They exclude variation across tasks, model draws and calibration samples.

[Fixed-prefix results](../results/maj/ppat.json) · [Variable-prefix results](../results/maj/ppat_adaptive.json)

## Reproduction

Run from the repository root with the [PRICE dependencies](reproduction.md). Add `--cache` to point to an existing PRICE mirror. After the source and data are cached, add `--offline`. The first command checks the upstream functions and the synthetic example without loading the response data.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m maj.ppat --adaptive --check-only
python3 -B -m maj.ppat
python3 -B -m maj.ppat --adaptive
~~~
