# Can the same voting correction work on short answers?

**The strongest transfer is for the original 16/32 rule on the larger groups.** We generated 288,000 completions on one accelerator using Qwen2.5-0.5B-Instruct and SmolLM2-1.7B-Instruct. The collection cost was 2,388,922 generated tokens. Costs below are expected savings if answers are requested sequentially and their values stay fixed under rescheduling. The full collections were necessary to compute the targets. We did not measure a serving speedup.

## Held-out questions

Each of the four evaluations below uses a model and 1,500 questions. For each question we have 32 fixed answers. The full target is the mean of the grades of the most frequent answer classes, with ties averaged. An invalid answer costs tokens and casts no vote. RMSE is measured in percentage points (pp) over independent uniform reveal orders. Both models see the same questions. The comparisons use two distinct tasks.

The fixed rule tests for a three-vote lead with fewer than three runner-up votes through response 16. If undecided and all 16 grades are zero it stops at zero. Otherwise it finishes all 32. The adjusted estimate changes only the score on completed questions. It uses no fitted coefficients or extra audit calls.

| Model | Task | Full score | Tokens saved | Raw RMSE | Adjusted RMSE | Fitted audit savings | Audit RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | NQ-Open | 3.09% | 51.37% | 0.112 | 0.099 | 49.98% | 0.213 |
| Qwen | SQuAD | 59.81% | 63.84% | 0.354 | 0.315 | 63.71% | 0.851 |
| SmolLM2 | NQ-Open | 7.06% | 52.19% | 0.178 | 0.138 | 51.08% | 0.357 |
| SmolLM2 | SQuAD | 44.79% | 55.51% | 0.618 | 0.333 | 54.15% | 0.779 |
| Equal weight | All four | — | 55.73% | 0.372 | 0.245 | 54.73% | 0.613 |

The [stratified audit](fresh_adaptive.md) is exploratory. It learns a prefix length and audit probabilities using only 500 earlier questions per task and model. Budgets match in the pilot. The table reports actual expected costs on test and excludes the pilot. The fixed rule saves more tokens and has lower RMSE in all four comparisons. The gap in savings is as small as 0.13 pp. The 16/32 rule needs no pilot unless using it to predict the benefit of correction. If we bill the pilot to both methods, the rule saves 16.88%, 31.60%, 18.49% and 22.02%, respectively. Only one group still clears the 25% cost target.

### Direct comparisons

Each row is evaluated on exactly the same fixed panels. Different rows have different token costs. We average the four savings fractions and take the square root of the mean of the four MSEs. A pass combines savings of at least 25% with RMSE at most 0.5 pp. The last column splits the same test data into consecutive groups of 500 and scores each group separately.

| Method | Tokens saved | RMSE | Passes at 1,500 | Passes at 500 |
|---|---:|---:|---:|---:|
| First-to-Repeat | 62.56% | 1.468 | 2/4 | 2/12 |
| Adaptive-Consistency 0.90 | 28.69% | 0.182 | 2/4 | 6/12 |
| Adaptive-Consistency 0.95 | 22.67% | 0.080 | 2/4 | 6/12 |
| Four-vote lead, raw | 26.88% | 0.147 | 2/4 | 6/12 |
| Four-vote lead, adjusted | 26.88% | 0.137 | 2/4 | 6/12 |
| 16/32, raw | 55.73% | 0.372 | 3/4 | 7/12 |
| 16/32, adjusted | 55.73% | 0.245 | 4/4 | 6/12 |

The four-vote schedule uses no prefix grades to decide whether to stop. The original schedule does. ASC at 0.95 has lower error, while F2R uses fewer tokens. The 16/32 rule passes all six smaller NQ-Open groups and none of the six smaller SQuAD groups. Raw scoring passes one more small group. The two sizes reuse questions. No method dominates across cost, fidelity and sample size.

The [paired bootstrap](qa_resample.py) resamples questions 10,000 times within each task, pairing models and schedules. The central 95% range for raw minus adjusted aggregate RMSE is [0.059, 0.211] pp for 16/32 and [−0.005, 0.037] pp for margin four. The [saved results](../results/maj/qa_resample.json) also report all four cells separately. The ranges describe question composition under fixed models, tasks and slot panels. New tasks and new generations can behave differently.

## What was decided when?

1. After the earlier SuperGPQA analysis we chose margin four as the primary transfer test. The [initial plan](fresh_qa_protocol.md) covered Qwen. We recorded the [second model](fresh_smol_protocol.md) before scoring. Each model answered 500 NQ-Open validation questions, 500 SQuAD validation questions with distinct contexts, and the entire 500-question OpenBookQA test set. Both models used common random uniforms indexed by task, source row, slot and token. The primary protocol requires EOS within 16 tokens. A separate analysis retains parseable capped outputs.
2. In this first stage the adjusted margin passes 3/6 and improves RMSE on only 1/6. The 16/32 rule passes 3/6. For matched-cost unbiased alternatives, the [fixed-rate comparison](fresh_controls.md) favors adjustment at all 12 budgets. An [oracle with stratum-specific rates](fresh_adaptive.md) beats adjustment at two, both for margin four on NQ-Open. These controls were added to investigate why costs and RMSE differed.
3. After examining the first groups we recorded the [follow-up plan](followup_protocol.md) and [eight numerical forecasts](../results/maj/forecast.json) before generating 192,000 more answers. NQ-Open and SQuAD had room for 1,500 disjoint questions each. OpenBookQA was exhausted. We kept the hash ordering and deduplication sets, using the next 1,500 questions in each task. These were local commitments. There was no external registration.
4. Both forecasts correctly predicted the sign in 5/8 cases, matching always predicting that adjustment helps. Always predicting harm achieved 3/8. The first forecast estimates a product from distinct pilot questions. The second squares the pilot mean bias. Neither justifies automatic selection. The fitted audit, bootstrap and comparisons of cost versus error were exploratory.

The primary failure on the initial six groups and all results at 500 questions remain relevant. The 1,500-question result is a follow-up, and few NQ-Open slots are correct. A small absolute error on a low score can still have large relative impact. These studies do not show a gain in model ability or establish a universal ranking.

## Evidence and audit trail

- The [source manifest](fresh_qa_sources.json) includes pinned questions and hashes. Direct prompts, sampling, cap handling and parsing are in the [collector](fresh_qa_generate.py) and [scorer](fresh_qa.py).
- Initial results and compact votes are available for [Qwen](../results/maj/fresh_qa.json), [Qwen votes](../results/maj/fresh_qa_votes.json), [SmolLM2](../results/maj/fresh_qa_smol.json) and [SmolLM2 votes](../results/maj/fresh_qa_smol_votes.json).
- The follow-up includes [Qwen](../results/maj/extra.json), [Qwen votes](../results/maj/extra_votes.json), [SmolLM2](../results/maj/extra_smol.json) and [SmolLM2 votes](../results/maj/extra_smol_votes.json).
- [Native Transformers comparisons](fresh_native.md) check greedy CPU generation. [Independent counting](fresh_review.md) and the [second audit](../results/maj/followup_audit.json) check original receipts and rederive risks from compact votes. These are independent implementations using the same generated slots. No separate lab or human panel has certified the findings.
- Follow the [reproduction guide](REPRODUCE.md) for CPU replay, optional regeneration and source terms.
