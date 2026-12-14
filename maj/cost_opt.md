# Active audits with a fixed or adaptive prefix

We added these comparisons after viewing the [PRICE evaluation](transfer_results.md). The question is whether an evaluator that explicitly audits uncertain prefixes can match the fixed combination. Both sides have the same immediate grades, can reuse every paid vote and target the same score for a particular pool of 32 responses. We use the original 12 groups of 500 shared prompts, two models and two 32-slot blocks. Within each group the reference score is the average full-panel plurality grade. Invalid responses incur their full generation cost.

| Procedure | Selection on calibration | Tokens saved | Score RMSE (pp) | Groups passing both thresholds |
|---|---|---:|---:|---:|
| GLIDE | 40% cost cap | 59.64% | 1.234 | 0/48 |
| GLIDE | 0.45 pp RMSE cap | 27.92% | 0.449 | 18/48 |
| Adaptive prefix | 40% cost cap | 58.44% | 0.971 | 0/48 |
| Adaptive prefix | 0.45 pp RMSE cap | 47.33% | 0.464 | 39/48 |
| Fixed combination | No fitting | 59.46% | 0.431 | 48/48 |

Each operating point is frozen on calibration, so test costs and errors differ. We average expected savings across groups and take the root of their mean squared errors. The engineering thresholds are at least 25% savings and at most 0.5 pp RMSE. The first four rows exclude calibration costs. Charging the complete 1,000 calibration prompts to a first deployment of 6,000 prompts reduces savings for the adaptive error-targeted policy from 43.67% to 27.20% on Qwen and from 50.98% to 34.62% on Llama. The gross numbers average both blocks. Net costs charge only the first block and weight by token counts.

Under the error-based choice, the fixed combination saves 12.13 percentage points more than the adaptive prefix (paired 95% percentile interval 11.95 to 12.33) and has 0.034 pp lower RMSE (0.022 to 0.046). We bootstrap 12 prompt groups, keeping both models and both blocks together in 10,000 paired resamples. The intervals describe variation across these groups conditional on the calibration data, observed responses and replayed orders. They exclude model selection, fresh generation and multiple comparisons. These exploratory results do not establish universal dominance.

## What we reused

[Angelopoulos et al. (2025), Proposition 2](https://arxiv.org/pdf/2506.07949#page=4) optimize a weak/strong rating policy for a population in which the number of examples can vary. We used the unmodified [GLIDE](https://github.com/EmertonData/glide) 0.7.0 implementation of this rule, an independent Apache-2.0 library. We found no author release in the paper or public repository search. Our fixed population and reused prefixes differ from the original study.

* For each possible depth in {2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28}, the weak rating uses the first k grades and agreement counts. The strong rating reuses the prefix and finishes all 32 votes. A uniformly ordered prefix costs k/32 of the expected full bill. We supply cost units k and 32−k to GLIDE and measure actual token lengths in replay. Conditional remaining costs may vary by state.
* We call `CostOptimalSampler.fit` on the first 700 full ratings. Each call to `sample` sees only the current group's prefix uncertainties. The ceiling of 32 times the group size keeps every example eligible. The objective is expected spend, so using the library's optional hard cutoff to discard questions would change the target. We allow GLIDE to choose its own scale and threshold. A separate 300 prompts select the depth with the best error within the cost cap, or the lowest spend within the error cap. We average 16 validation orders. The selected depths for the cost and error criteria were 6 and 24 on Qwen, 2 and 10 on Llama.
* To check the residual correction directly, we also use the library's `ASIMeanEstimator.estimate(..., power_tuning=False)` with missing observations masked on the first test permutation per group and method. The multiplier is fixed to one to avoid fitting on the test scores.

## Stronger fixed-population control

A prefix state records depth, maximum correct-vote multiplicity and maximum incorrect-vote multiplicity, with class counts computed separately by grade. Invalid answers increment neither maximum. We fit conditional score h, residual second moment U and remaining token cost C with the same one-prompt regularizer as the [fixed-depth comparison](price_phase2.py). We treat each of 128 random orderings of a calibration question as 1/128 of a training point.

For a terminal prefix, the score is $h+I(Y-h)/p$ where $I$ is the Bernoulli audit indicator. Conditional on any prefix and complete panel, the mean is $Y$ and the variance is $(Y-h)^2(1/p-1)$. For a trial token price $\lambda$ and costs normalized by the mean full training bill, the estimated objective for stopping to make an audit decision is

$$
U (1/p-1) + \lambda p C,
\qquad p=\operatorname{clip}\!\left(\sqrt{U/(\lambda C)},0.001,1\right).
$$

We compare this to paying for one more vote and using the next state's fitted value. The empirical transition matrix comes from the 700 fitting prompts. Backward recursion starts with zero remaining cost and error at depth 32. Unobserved states force another read. State compression discards history, so this recursion approximates a stopping policy. We do not claim optimality. The 300 validation prompts select among 25 log-spaced token prices from 0.003 to 10, with the final audit scale readjusted by bisection for each candidate. All 128 validation orders are used for this variant. This extra search favors the adaptive control. The procedure is our own extension for this benchmark.

## Checks and reproduction

For testing, we integrate out the audit coin exactly and sample 128 independent response orders per question. This remains valid when GLIDE chooses probabilities jointly from all 500 prefixes because the coins are conditionally independent and the conditional expectation equals each full score. The Monte Carlo standard errors for RMSE are below 0.003 pp in all four aggregate rows. The check script independently evaluates the GLIDE allocation on 20 discrete examples, verifies 96,000 adaptive stopping paths with scalar prefix counters and recomputes both [earlier two-phase](price_estimation_controls.md) baselines using a different counter and Brent root solver. Maximum disagreement with the earlier archived results was below 1.1e-12 pp.

Use the [PRICE cache instructions](reproduction.md) first. With Python 3.12 and the repository dependencies, isolate the newer SciPy requirement in a local directory to keep the main experiments unchanged. The script checks the wheel's SHA-256 before importing. Replace the cache path with your local mirror or drop both flags to fetch the source data.

~~~bash
mkdir -p data/maj/cost_opt
python3 -m pip download --only-binary=:all: --no-deps --dest data/maj/cost_opt glide-py==0.7.0
python3 -m pip install --only-binary=:all: --no-deps --target data/maj/cost_opt/scipy scipy==1.17.1
export PYTHONPATH="$PWD/data/maj/cost_opt/scipy" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m maj.cost_opt --offline --cache ../exp_idea4_gp_condorcet/data
python3 -B -m maj.cost_opt_checks --offline --cache ../exp_idea4_gp_condorcet/data
~~~

[Implementation](cost_opt.py) · [Per-group results and calibration trials](../results/maj/cost_opt.json) · [Audit code](cost_opt_checks.py) · [Audit and paired intervals](../results/maj/cost_opt_checks.json)
