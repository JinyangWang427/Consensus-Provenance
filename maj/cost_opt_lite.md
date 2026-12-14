# Active audits on SuperGPQA

We ran the [adaptive audit](cost_opt.md) and [variable-prefix PPAT](ppat.md) after seeing the original SuperGPQA results. The [supplementary plan](cost_opt_lite_protocol.md) preserves all 56 published-score conditions from [Scorio Lite](holdout.md). It uses the previously excluded 100 UUIDs for calibration. The first 70 fit each proxy and the next 30 set its operating point. Only responses 0–31 on these questions are used. No calibration question appears in any test group.

| Method | Calibration target | Gross savings | Net savings per 3,500 | RMSE (pp) | Pass |
|---|---|---:|---:|---:|---:|
| Adaptive audit | 40% cost | 54.29% | 51.45% | 1.129 | 14/56 |
| Variable-prefix PPAT | 40% cost | 57.34% | 54.51% | 1.242 | 0/56 |
| Adaptive audit | 0.45 pp RMSE | 34.22% | 31.35% | 0.482 | 35/56 |
| Variable-prefix PPAT | 0.45 pp RMSE | 31.40% | 28.56% | 0.520 | 16/56 |
| Fitted pooled correction | 0.45 pp RMSE | 61.56% | 58.65% | 0.498 | 28/56 |
| Fixed combined rule | None | 66.94% | 66.85% | 0.660 | 0/56 |
| ASC90 | None | 63.22% | 63.12% | 0.482 | 43/56 |
| Corrected four-vote lead | None | 58.50% | 58.40% | 0.422 | 56/56 |

The final four rows come from the [separate calibration analysis](../results/maj/holdout_cal.json). The four-vote lead variant was studied after viewing the fixed rule's results. Its result is exploratory. The fixed combined rule missed the error goal on all 56 conditions. ASC90 has lower RMSE than the fitted pooled rule despite lacking the latter's unbiasedness guarantee.

We report savings relative to generating every response in the 32-slot panel. Gross savings average the 56 percentages. Net savings weight token costs within each 3,500-question evaluation, charge the entire calibration bill once per evaluation and average over four configurations and two seed blocks. The two weighting schemes differ even without calibration. RMSE takes the square root after averaging condition MSEs. Passing requires at least 25% savings and RMSE at most 0.5 percentage points.

## Cost of limited calibration

The settings were chosen on calibration data, so neither cost nor risk is matched exactly on test. For example, on Qwen3.6-35B-A3B the adaptive audit selected a policy predicted to spend 40% of tokens. It actually spent 58.50%. The small validation sample can miss rare or expensive prefixes. The 100-prompt budget has a different effect on each method. The fitted pooled rule uses all 100 prompts directly to optimize its mixture. The two external controls split the same budget between training and selection.

| Configuration | Audit savings | Audit RMSE (pp) | PPAT savings | PPAT RMSE (pp) |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | 45.35% | 0.480 | 50.58% | 0.643 |
| gpt-oss-20b high | 33.33% | 0.459 | 29.47% | 0.478 |
| gpt-oss-20b low | 25.52% | 0.439 | 18.76% | 0.419 |
| gpt-oss-20b medium | 32.67% | 0.542 | 26.81% | 0.515 |

These configuration-level figures use the 0.45 pp selection criterion and gross savings. Higher reasoning effort changes both generation cost and vote patterns. The gpt-oss rows share a model and should be interpreted as different inference settings.

## Implementation checks

The adaptive control uses 128 prefix orders per question and integrates the independent Bernoulli audit coin exactly. For the 500-item error prediction it divides average validation item variance by 500. The fitted stopping recursion approximates continuation values using the two grade-specific maximum vote counts. We compare the first trial in each test group against GLIDE's active estimator.

PPAT uses the authors' estimator for 512 trials per condition and operating point. The number of acquisitions depends on pool size, so validation uses three balanced synthetic 500-item pools constructed from the 30 held-out validation questions, with 16 or 17 copies each per pool. Every copy has its own random reveal order. These are Monte Carlo approximations on only 30 independent validation IDs. Test groups always use 500 distinct questions. We checked 49,000 conditional draw probabilities against the authors' sampling functions. Direct simulation gave RMSEs of 1.236 and 0.521 pp for the cost and error settings. The table uses the lower-noise predictable variance calculation described in [the PPAT comparison](ppat.md).

The [checks](../results/maj/cost_opt_lite_checks.json) verify that all calibration and test token totals match the independent calibration analysis. Paired intervals use 10,000 bootstrap draws over seven question groups, preserving all repeated configurations and seed blocks. They describe the observed calibration, responses and Monte Carlo paths. They exclude fresh calibration and generation uncertainty. Seven groups offer limited evidence about the wider population.

## Reproduction

Prepare the [GLIDE wheel and local SciPy](cost_opt.md), [PPAT](ppat.md) and [Scorio Lite cache](holdout.md). The verifier requires the saved holdout calibration results.

~~~bash
export PYTHONPATH="$PWD/data/maj/cost_opt/scipy" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m maj.cost_opt_lite --offline
python3 -B -m maj.cost_opt_lite_checks
~~~

[Replay](cost_opt_lite.py) · [Calibration traces and all 56 results](../results/maj/cost_opt_lite.json) · [Verification](cost_opt_lite_checks.py)
