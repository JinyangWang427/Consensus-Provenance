# Two-person disagreement study

[Protocol](panel_protocol.md) · [Sealed source forecast](../results/wiki_predictions.json) · [Held-out audit](../results/wiki_audit.json) · [Independent recomputation](../results/wiki_crosscheck.json) · [Paper source](../paper/main.tex)

## What the publisher learns

Each five-person comparison has a winner and a minority count of 0, 1 or 2. We predict the frequencies with which zero, one or both members of a new pair will oppose that original winner. The frequencies apply to all retained records as a group.

- With all items retained, the sharp population TV radius is 3/512 under a mixture of item-specific iid Bernoulli preferences. If all seven votes are only jointly exchangeable, the corresponding minimax radius is 3/35. The published all-data linear rule assumes the former model.
- For exact identification, keep 5–0, 4–1 and 3–2 with probabilities 1, 0.4 and 0.1. The proportions of these margins among retained records are exactly the desired frequencies in the population, even under joint exchangeability. This equality follows by hiding two people and releasing when the remaining three are unanimous.
- For intermediate uniform TV budgets under conditional iid voting, use [the coverage curve](../paper/frontier.tex) and [linear decoder](../theory/curve_decoder.py). The optimality comparison fixes policies before observing the histogram. Error bounds exclude uncertainty in the observed histogram, realized releases and population shifts. No method gives per-item confidence from these counts.

A publisher with counts of 60, 30 and 10 can evaluate a 0.25 percentage point budget locally. This uses only NumPy.

~~~bash
python3 theory/forecast.py 60 30 10 --budget-pp 0.25
~~~

The expected coverage is 83.80%. The predicted opposition distribution is 81.12%, 17.25%, 1.63%. A zero budget requests the exact design. Omitting the budget keeps everything. For populations that differ across annotation pools, collect independent outcomes in the target population before using these forecasts.

## What was measured

The Wikimedia test used a local protocol and a separately committed source forecast before the reserved outcomes were scored. This is a retrospective public-data study. The earlier experiments had already exposed Reddit and SummEval results. The intermediate budgets, full-release two-person comparisons, additional flexible calibration tables and single-release simulations were added after the primary test. They cannot be counted as fresh confirmations.

TV values below are in percentage points. The last column gives the median and 95th percentile over 2,000 releases with exactly five observed source votes and two held-out votes per item. The integrated column averages over voters and coins before calculating TV.

| Cohort | Policy | Expected coverage | Integrated TV | Fitted Beta TV | Single-release TV |
|---|---|---:|---:|---:|---:|
| Wikipedia, 19,995 comments | Exact | 77.79% | 0.32 | 0.99 | 0.36 / 0.79 |
| Same archive | 0.25 points | 86.10% | 0.33 | 0.49 | 0.36 / 0.73 |
| Same archive | Full | 100% | 0.36 | 0.75 | 0.38 / 0.71 |
| Reddit, 806 pairs from 189 posts | Exact | 58.83% | 1.97 | 4.72 | 2.56 / 5.91 |
| Same archive | 0.25 points | 73.18% | 1.47 | 4.14 | 2.10 / 4.67 |
| Same archive | Full | 100% | 0.60 | 3.17 | 1.43 / 3.20 |

The primary Wikipedia forecast was 88.24%, 10.31%, 1.45%. Distinct reserved people yielded 87.92%, 10.60%, 1.48%. The 95th percentiles of TV were 0.61 and 0.76 points in the original comment and crossed comment/worker procedures, both below the fixed two-point gate. Only this task had this primary gate. [Extra training supervision](../results/wiki_calibration.json) gave 0.35 points by training on 30,095 comments with at least seven source labels. The paired range of its difference from the analytic rule included zero. No significant universal advantage over learned priors is claimed.

Every policy targets its own retained population. The [119 cells](../results/curve_replay.json) include intersecting cohorts, subgroups and reuse of the same workers. The [single-release experiment](../results/finite_two.json) keeps the archive fixed. Its quantiles do not represent generalization to newly recruited people. The Wikipedia task concerns binary personal-attack judgments. Reddit is the direct summary preference test. Under crowd-to-expert transfer, the exact policy has 44.14 points TV on SummEval at threshold four.

A [fixed-gradient audit](../results/gradient_audit.json) uses a separate one-voter release and the same reference initialization as the [36 DPO fits](../downstream/README.md). At 40% close retention, the aggregate relative errors are 0.325 for raw fractions, 0.322 for the analytic correction, and 0.292 for the fitted prior. The paired difference between corrected and raw has a 95% prompt range of [−0.091, 0.093]. These are gradient measurements only. The training experiments show higher support for selected labels without reliable improvements in validation rankings.

## Additional diagnostics for the manuscript

All of the following checks were added after the primary Wikipedia results were known.

- [The pooled-rate check](../results/opposition.json) compares the two-person rejection frequency with the square of the observed marginal rejection rate. Squaring the marginal misses 3.91 points on full Reddit and 2.48 on Wikipedia. Both statistics use held-out votes. The actual forecasting formulas see only the source margins.
- [The finite-exchangeability rule](../theory/exchangeable.py) minimizes the worst-case population error at full coverage under a larger model class. At a fixed budget it maximizes minimum coverage across vote totals. Use the optional flag `--exchangeable` with theory/forecast.py. The iid and finite-exchangeability bounds correspond to different estimators. Using the iid estimator on an arbitrary exchangeable population does not give the 8.57-point guarantee.
- [Deduplication](../results/wiki_duplicates.json) excludes every occurrence of duplicated text in the combined eligible train and test comments. The remaining 19,957 test examples still gave 0.32 points TV under the exact rule.
- [The threshold analysis](../results/threshold_two.json) compares the exact two-voter rule to a widest-majority-first policy at matched expected coverage. The threshold increases single-voter support by 0.66 points on Reddit and 0.30 points on Wikipedia, with larger population ambiguity in two-voter dissent. The threshold is determined from source frequencies only.

## Retrospective comparisons added after the primary study

[Design notes](revision_design.md) record the size and mixture comparisons. The point estimates of the pilot mixtures for the exact rule were already known. These are exploratory checks with overlapping cohorts.

- [Mixtures and analytic alternatives](../results/mixture_replay.json) adapt the EM fitting stage of [Liu et al. 2019, model M](https://doi.org/10.1609/hcomp.v7i1.5286). The five-component model had TV 0.04 points on Wikipedia and 4.84 on Reddit under the exact rule. This file includes every three-, five- and nine-component result, both fixed-histogram midpoints, prompt subsets, and the exact scalar audit. TV and ranges here use probability units.
- [Post and worker reweighting](../results/reddit_two_workers.json) uses percentage points for TV. The paired Reddit difference from EM5 had a central 95% range from −4.80 to +0.69 points. The raw public comparison files support a separate reconstruction of voter counts and 200 worker repartitions.
- [Operational audit](../results/operational_audit.json) reports two directions of transfer between validation workers who appear in the official training file and those who do not. On 35 common posts both paired difference ranges span zero. The same output reports what share of objections fall inside each release. The exact distribution rule kept 26.67% of joint objections on Reddit.
- [Score groups](../results/reddit_score_groups.json) reuse the frozen Qwen and Skywork predictions in the data archive. The full-release Reddit TV of 0.60 points contrasts with a weighted 4.34 by Qwen score gap and 0.64 by Skywork gap. All predictions pooled linearly without projection. These analyses do not estimate individual item reliability.
- [Exchangeability diagnostic](../results/panel_diagnostic.json) checks five constraints using held-out labels. Joint-table residual TV is measured at fixed seven-voter totals. The script checks the exact-policy error decomposition across 17 rows and 8,000 additional resamples. The rows overlap.

## Reproduction

From the repository root with Python 3.12 and the CPU requirements in [requirements.txt](../requirements.txt), the following commands work offline with the bundled results.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 study/check_panels.py
python3 theory/check_panel_depth.py --check
python3 theory/check_exchangeable_two.py
python3 theory/exchangeable.py
python3 theory/check_frontier.py --out /tmp/coverage_checks.json
python3 theory/curve_decoder.py
python3 theory/check_joint_audit.py --out /tmp/judge_checks.json
~~~

For the full CPU replay, prepare the archives in the following order. Public data downloads may take time and need the original publishers' endpoints. Do not distribute the contents of the data directory. The local driver takes paths for the base study, DPO inputs, Community packets, raw Wikipedia TSVs, replay output and raw public comparison files, in that order. All paths have defaults as below.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 study/community_packets.py --data data/community-transfer --out data/community-replay
python3 study/run.py --data data/public --packets data/community-replay --out data/reproduction
python3 downstream/prepare.py --public data/public --data data/reproduction --out data/dpo --seeds 17 43 89
bash study/replay_panels.sh data/reproduction data/dpo data/community-replay data/wiki-public data/two-replay data/public
~~~

The driver checks source and reserved separation, the original prediction digest, both endpoints, 119 policy cells, 51 mixture fits, the worker, group and objection capture results, and agreement with the archived values. It reconstructs the gradient analysis with the supplied Gram matrices. To recompute the matrices on one accelerator, use the [DPO environment](../downstream/README.md) and the pinned checkpoint.

~~~bash
python3 downstream/download.py data/dpo/model
OPENBLAS_NUM_THREADS=6 python3 downstream/jacobians.py --out data/dpo/rebuilt.npz
OPENBLAS_NUM_THREADS=1 python3 downstream/gradient_audit.py --source data/reproduction/independent-source.jsonl --gram data/dpo/rebuilt.npz --out data/dpo/gradient-replay.json
~~~

One device used 18.77 GiB peak for this stage. Low-precision forward and backward passes can differ between runs. The Gram matrices are accumulated in double precision on CPU. We check nine single-loss gradients and eight batch gradients against autograd. The other scripts and their caveats are in the [human vote study](../HUMAN_VOTES.md).

## Attribution and use

The intended use is research on annotation reliability and comparison filtering. The supplementary calculations include aggregate results and derived model scores. We exclude the underlying archived text and individual ballot files. Hashed identifiers and derived statistics should still be treated as linkable to the original public data. User comments and source texts can contain personal information, abuse and other sensitive material. The analysis neither identifies users nor attempts to infer their characteristics.

- Ellery Wulczyn, Nithum Thain and Lucas Dixon, [Wikipedia Talk Labels, Personal Attacks v6](https://doi.org/10.6084/m9.figshare.4054689.v6). Wikimedia describes the research release as [CC0](https://meta.wikimedia.org/wiki/Research:Detox/Data_Release#License). The analysis partitions participants and aggregates the existing binary votes.
- [OpenAI summary comparisons](https://huggingface.co/datasets/openai/summarize_from_feedback) and [SummEval](https://github.com/Yale-LILY/SummEval) are read from upstream. Use the original archives and respect third-party text rights. No general license for underlying user content is inferred from software terms.
- [CoVal](https://huggingface.co/datasets/openai/coval), [DICES](https://github.com/google-research-datasets/dices-dataset#license) and [Community Alignment](https://huggingface.co/datasets/facebook/community-alignment-dataset) specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis converts rankings, safety votes or focal menu choices to binary comparisons, applies worker and eligibility splits, then reports aggregate results. Creator references are in the manuscript.
- The [Qwen checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) specifies Apache 2.0. Model weights and raw third-party data are omitted from the review package. Other source revisions and links are listed in [the input manifest](inputs.json) and the [earlier pilot manifest](../confirmation/manifest.json).
