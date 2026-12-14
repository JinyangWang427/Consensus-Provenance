# Replaying Adaptive-Consistency at the original task sizes

This is a robustness analysis on previously examined questions. All 8,886 distinct normalized question keys occurred in the earlier 40-response analysis, which included the four-vote margin. The [analysis plan](asc_transfer_protocol.md) and [duplicate sensitivity plan](asc_transfer_addendum.md) describe the scope.

## First 32 responses on every eligible row

Each of the 76 files contributes equally, regardless of size (146–2,279 questions). A pass requires at least 25% fewer expected calls and RMSE at most 0.5 percentage points (pp) on the file's own full-panel mean. The estimates integrate over independent permutations of the observed slots per question. Each attempted response costs one call, including 287,944 invalid outputs in 1,597,120 slots. No token counts or wall-clock savings are inferred.

| Rule | Calls saved | Root mean MSE (pp) | Files passing |
| --- | ---: | ---: | ---: |
| Margin four, raw | 59.31% | 0.547 | 29 |
| Margin four, corrected | 59.31% | 0.565 | 29 |
| 16/32, raw | 67.26% | 0.981 | 9 |
| 16/32, corrected | 67.26% | 0.944 | 23 |
| ASC 0.90 | 63.82% | 0.694 | 22 |
| ASC 0.95 | 54.47% | 0.342 | 61 |
| First to repeat | 87.79% | 3.579 | 0 |

The margin rule stops when the leading count exceeds the second count by at least four and the second count is below four. The 16/32 rule uses the analogous margin of three through call 16. If still undecided with no positive grades at call 16, it returns zero. Otherwise it finishes the panel. Only the latter rule needs access to prefix grades. Each correction changes the contribution of completed panels at unchanged cost. It reduces RMSE in 19/76 and 42/76 files, respectively. ASC 0.95 has the most passes. The methods differ in cost, so these pass counts do not measure superiority at equal cost.

### Uniform subsets of eligible files

Each subset targets its own full-vote score. The columns report root mean MSE (pp) across files with enough questions. The file composition changes at 250 and 500. The same 23 files contribute at 500 and 1,000. The effect of correction depends on the stopping rule as well as the sample size.

| Questions | Files | Four raw | Four corrected | 16/32 raw | 16/32 corrected | ASC 0.90 | ASC 0.95 | F2R |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 | 76 | 1.628 | 1.712 | 2.641 | 2.886 | 2.010 | 1.029 | 6.511 |
| 100 | 76 | 0.896 | 0.938 | 1.502 | 1.581 | 1.115 | 0.565 | 4.377 |
| 250 | 61 | 0.561 | 0.580 | 1.014 | 0.979 | 0.710 | 0.352 | 3.636 |
| 500 | 23 | 0.350 | 0.356 | 0.733 | 0.625 | 0.446 | 0.219 | 2.899 |
| 1,000 | 23 | 0.256 | 0.252 | 0.620 | 0.442 | 0.337 | 0.157 | 2.768 |

## Source and limitations

The [pinned ASC code](https://github.com/Pranjal2041/AdaptiveConsistency/tree/899ab565ebc561c8c16a2217b98224031f1ff1c0) supplies the parser and grader through [asc_data.py](asc_data.py). The archive contains 45,165 rows with 40 answers, 4,745 with 64 and 281 excluded singletons. Across 13 tasks and both source directories, all prior 1,996,400 parsed slots matched the original local arrays. A separate release-order check matched upstream calls and grades for full voting and both ASC thresholds on every panel in all three windows. Our randomized evaluation averages grades across tied terminal leaders. In the first window this changes 788 full, 622 ASC 0.90 and 724 ASC 0.95 release-order grades compared with selecting the first leader.

ASDiv seed 3, GSM seed 3 and Tracking Three seed 1 are byte-identical between directories. Removing both copies and all other repeated question plus ordered generation vectors leaves 43,146 rows in 70 files. Four-vote RMSE changes from 0.558 to 0.576 and 16/32 RMSE from 1.005 to 0.965. Shared questions, repeated seeds and uncertain model attribution preclude treating files as independent replications.

Seven files have 64 responses. On slots 33–64 the four-vote correction changes RMSE from 0.616 to 0.626. On slots 41–64, outside the prior 40-slot analysis, it changes RMSE from 0.529 to 0.536. These windows overlap by 24 responses and the questions are reused. Excluding both copies of Tracking Three leaves five Codex files. No inference about fresh decoding is warranted.

## Reproduction

Use the project dependencies and tqdm. The first command builds the local arrays and caches upstream bytes. For an external archive mirror add the same `--cache PATH` to all three replay commands. The final check only needs the standard library and stored JSON.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m maj.asc_data
python3 -B -m maj.asc_transfer --offline
python3 -B -m maj.asc_transfer_duplicates --offline
python3 -S -B -m maj.asc_transfer_verify
```

The [complete replay](../results/maj/asc_transfer.json) and [duplicate analysis](../results/maj/asc_transfer_duplicates.json) contain per-file and per-task results, including all adverse results. The archive checker verifies hashes, file arithmetic, subset curves, pass counts and summaries. Rechecking the raw parser and stopping criteria requires the full replay.
