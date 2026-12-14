# Transferring the PRICE calibrator to SuperGPQA

This [diagnostic](holdout_cal_protocol.md) was added after the [frozen combined rule](holdout.md) missed the error target on all 56 SuperGPQA conditions. It uses the same test questions. Separate calibration data prevent test-label fitting but cannot undo the post hoc choice of comparison.

## Design

Per configuration, the only inputs to the [PRICE calibrator](price_transfer.py) are the first 32 slots on 100 remaining UUIDs excluded from the original test. The source has 3,600 UUIDs per configuration. The [new loader](holdout_cal.py) reads labels, grades, fees and keys, verifies the old split hash and matches the earlier full-score targets, token bills and four reference policies on every test group. The solver retains its original 0.45 pp target for a predicted group of 500. It projects moments measured on 100 questions onto 500. This projection can miss the target on unseen groups. Each configuration uses its own fixed policy across 14 test conditions.

We compare learned mixtures that permit correction on all completed paths (pooled) or only on proactively selected full reads (active). The raw calibration control selects the highest-saving ASC or F2R setting satisfying the calibration constraint, with full reads as fallback. It selected ASC90 for Qwen and gpt-oss low, ASC95 for medium and high. We also report two parameter-free operating points already included in the PRICE menu. At a fixed margin of four or five votes, exit on a lead at least that large when the runner-up remains below the margin. This check runs through slot 31. There is no all-negative checkpoint.

## Results

Rows average the 56 test conditions. RMSE is the square root of their mean squared error in percentage points. The pass count uses RMSE at most 0.5 pp and gross savings at least 25%. Net 500 charges a separate full calibration set for one 500-question evaluation. Net 3,500 charges calibration once for all seven groups, weighting savings by full token bills within a 3,500-question deployment. The two blocks and four configurations receive equal weight. The small differences between gross and net 3,500 for fixed rules come from that weighting.

| Policy | Gross saved | Net 500 | Net 3,500 | RMSE (pp) | Passes |
|---|---:|---:|---:|---:|---:|
| Voluntary correction | 55.44% | 35.68% | 52.52% | 0.542 | 15 |
| Pooled correction | 61.56% | 41.81% | 58.65% | 0.498 | 28 |
| Calibrated raw ASC or F2R | 58.10% | 38.35% | 55.17% | 0.381 | 50 |
| Margin 4, raw | 58.50% | 58.50% | 58.40% | 0.403 | 55 |
| Margin 4, corrected | 58.50% | 58.50% | 58.40% | 0.422 | 56 |
| Margin 5, raw | 53.50% | 53.50% | 53.39% | 0.264 | 56 |
| Margin 5, corrected | 53.50% | 53.50% | 53.39% | 0.271 | 56 |

Pooled correction saved more than voluntary correction in all 56 conditions, on average by 6.13 percentage points. It also had lower RMSE in 50. Their independently optimized mixtures differ, so this contrast includes changes in allocation. The raw ASC control had lower aggregate RMSE than either learned correction. The uncalibrated ASC90 control in the original replay also saved more tokens than the pooled fit, at 63.22% and 0.482 pp RMSE.

Both fixed margins met the descriptive target everywhere when corrected. Margin 4 was close to the cutoff, with a worst RMSE of 0.49891 pp. At identical stops, correction reduced RMSE in only 7 of 56 conditions for margin 4 and 6 for margin 5. Its advantage is exact conditional unbiasedness. The raw rules' mean absolute conditional biases were 0.093 and 0.045 pp.

## Reproduction

Run after the [SuperGPQA replay](holdout.md). The stored-results check needs no data downloads. Use the replay option for an additional integration of terminal outcomes with exact rational probabilities for each margin.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m maj.holdout_cal --offline --jobs 4
python3 -B -m maj.holdout_cal_verify
python3 -B -m maj.holdout_cal_verify --offline --replay
~~~

[Results per configuration and test group](../results/maj/holdout_cal.json) · [Accounting checks](holdout_cal_verify.py)
