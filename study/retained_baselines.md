# Estimating outside support on the same retained comparisons

This retrospective check holds the release policy, source panels, outside voters and prompt weights fixed across estimators. It evaluates the average outside endorsement of the published majority. Each Reddit split uses an entirely separate group of workers for the reference. Percentages below integrate over all five-vote source panels and release coins in the archive.

| Prompt fold | Pairs | Retained | Outside support | Hidden ballot | Raw five-vote share | Ordinary leave-one-out | Beta-binomial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Complementary Reddit fold | 867 | 85.68% | 82.24% | 82.26% | 88.95% | 85.61% | 82.54% |
| Original Reddit fold | 1,051 | 85.53% | 81.45% | 82.62% | 89.38% | 86.00% | 82.53% |
| CoVal | 701 | 79.16% | 76.46% | 73.09% | 83.63% | 78.36% | 72.94% |

Ordinary leave-one-out assigns half credit when the other four voters tie. Conditioning leave-one-out on a strict majority of the other four gives the manuscript's hidden-ballot estimator. The beta-binomial estimates a symmetric prior using only source votes on the other prompt fold.

We also simulated 2,000 finite releases per cohort. Each draws a panel, a release coin and a single reserved vote per comparison. Against those realized outside votes, batch RMSE in percentage points on the two Reddit folds was 1.53 and 1.78 for the hidden ballot, compared with 1.36 and 1.60 for the beta-binomial. These simulations condition on the observed items and worker pools. The two Reddit folds share a worker partition. The theoretical guarantee concerns population identification and coverage. Finite-batch prediction error also depends on variance and on how accurately a fitted model represents the population.

From the repository root, run the [main reproduction](run.py) and pass its output directory to the following command.

```bash
python study/retained_baselines.py --data data/reproduction --out data/retained_baselines.json
```

The [complete output](../results/retained_baselines.json) includes nine previously evaluated cohorts, the prompt-only uncertainty of the signed estimates, and the size of each source-only fitting fold. The [original audit](../results/retention_audit.json) also includes the crossed prompt and target-worker sensitivity for the Reddit hidden-ballot estimator.
