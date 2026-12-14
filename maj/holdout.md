# External replay on Scorio

The [local plan](holdout_protocol.md) predates these outcomes. It was written after earlier PRICE and GSM analyses. An adjacent project had cached Scorio Trace for other experiments. We retrieved the SuperGPQA files for this test. No scoring rule or stop threshold was fitted to either archive. The [size diagnostic](holdout_addendum.md) was added after the Trace results and before computing SuperGPQA results.

## Design

- [Scorio Trace](https://huggingface.co/datasets/harimo/scorio-trace/tree/176c59089b2367d569e1062ffe94a890bf3cbd17) contains 20 configurations on AIME 2024, AIME 2025, BrUMO 2025 and HMMT February 2025. Each contest has 30 problems and 80 attempts per configuration. The two disjoint seed blocks 1234–1265 and 1266–1297 give 160 conditions with 30 questions each. We used the released extracted answers and binary rule grades. For list answers the vote key is a sorted set of nonempty members.
- [Scorio Lite](https://huggingface.co/datasets/harimo/scorio-lite/tree/8a00506b9f016b7136b366f105f137d5947d5093) includes a SuperGPQA subset of 3,600 questions from 72 fields. One Qwen3.6-35B-A3B configuration and three reasoning effort levels of gpt-oss-20b share the prompts. We ordered UUIDs by SHA-256 and used the first 3,500 in seven groups of 500. Seeds 0–31 and 32–63 give 56 conditions. The remaining UUIDs are listed in the output. We use the published EvalScope extraction and grade. Grouping by the stage-local data_id would merge distinct questions.
- In each condition, we estimate the exact 32-vote mean of that condition. Each question has an independent uniformly random reveal order. Early votes use the first representative's grade. At 32 we average over tied leading classes and average grades within each. Missing answers never vote and all slots incur the recorded completion tokens. The released counts include hidden reasoning tokens for gpt-oss. The published rule treats all finish reasons alike. A second analysis masks non-stop completions while retaining their charges.
- We calculate conditional RMSE in percentage points and expected generation-token savings against full 32-vote scoring. Results weight conditions equally and take the square root after averaging squared errors. These are correlated conditions because configurations and seed blocks reuse questions. No runtime, confidence coverage, decoding independence or single-question accuracy claim follows.

## Checks

The [implementation](holdout.py) verifies file digests, question keys, model configuration, seed order, answer-class grade consistency and completion lengths against aggregate token log probabilities. Every tenth panel in each group receives two independent checks. The [alternative count](compare_audit.py) must match the exact target, early probabilities, calls, costs and completed score. For one random reveal order, the [pinned upstream routines](check_upstream.py) verify ASC90, ASC95 and F2R. The [streaming wrapper](open_baseline.py) uses the upstream vote counts and the ASC interface with our own margin criterion for the combined rule. The wrapper and standalone rule must agree on score, number of reads, tokens and early termination.

The Trace checks covered 480 panels across four competitions. Across all 192,000 source attempts, 31,479 hit the length cap and 4,866 of these had a valid vote. Masking all non-stop votes changed the average savings from 61.12% to 60.93% and the corrected RMSE from 1.823 to 1.824 pp. On the primary protocol the uncorrected RMSE was 1.701 pp. Correction helped 22 of 160 conditions and hurt 138. All four contests showed higher pooled RMSE after correction. The cost of removing bias can outweigh the benefit for short tests. [Trace results](../results/maj/holdout_trace.json)

The SuperGPQA checks covered 2,800 panels. The source has 1,152,000 attempts before the split. Of these, 3,419 reached the token limit and seven aborted. The 310 lower-case labels explain all 24 disagreements with a literal, case-sensitive answer check. Upper-casing the labels reproduces every rule grade. Recomputing vote classes as well as grades this way gives 0.66032 pp corrected RMSE versus 0.66028 with published classes. Masking all non-stop answers gives 0.66208. The EvalScope 1.8.1 option-label extractor ran on seed zero of all 14,400 configuration-question pairs. All 14,202 returned labels match. For 198 calls the extractor returned no label, including five records with a nonempty published answer. The separate option-content fallback needs the original choices and was not rerun. All configuration prompts and reference answers match within each UUID. The 3,600 UUIDs correspond to only 720 distinct local data IDs for Qwen and gpt-oss high, and 2,880 for low and medium.

## SuperGPQA results

Each row summarizes the same 56 conditions. Passing the diagnostic requires at least 25% token savings and at most 0.5 pp RMSE. The two scores with fixed stops share every observation. The ASC and F2R methods use grades only after selecting an answer.

| Policy | Token savings | RMSE (pp) | Passes |
|---|---:|---:|---:|
| Fixed combined, raw | 66.94% | 0.616 | 2 |
| Fixed combined, corrected | 66.94% | 0.660 | 0 |
| ASC90 | 63.22% | 0.482 | 43 |
| ASC95 | 53.40% | 0.250 | 56 |
| F2R | 90.89% | 1.828 | 0 |

Correction reduced RMSE in nine conditions and increased it in 47. In the exploratory size diagnostic, each configuration and seed block supplies its own fixed population of 3,500 panels. The target is the full vote score on each uniform subset. We integrate subset membership and reveal order analytically. This changes the average over subsets from the seven specific 500-question groups used above. Each row below aggregates MSE equally over the eight configuration-block pairs, then takes a square root.

| Subset size | Raw RMSE (pp) | Corrected RMSE (pp) | Lower corrected RMSE |
|---|---:|---:|---:|
| 30 | 2.420 | 2.696 | 0/8 |
| 500 | 0.610 | 0.660 | 0/8 |
| 1,000 | 0.444 | 0.467 | 1/8 |
| 2,000 | 0.332 | 0.330 | 3/8 |
| 3,500 | 0.269 | 0.250 | 4/8 |

The pooled crossover is approximately 1,905 prompts. Two pairs have nonpositive cross terms and two more have crossover beyond 3,500. The pooled transition cannot serve as a universal threshold. [SuperGPQA results and diagnostics](../results/maj/holdout_lite.json)

A separate [post hoc transfer diagnostic](holdout_cal.md) fits the PRICE calibrator on the 100 unused questions and reports fixed margin-4 and margin-5 rules.

## Reproduction

Use the repository's [environment](requirements.txt). The [manifest](holdout_sources.json) pins every source file and the two revisions. Together the parquet files require about 3.02 GB. The Lite run also retrieves the [EvalScope 1.8.1 wheel](https://pypi.org/project/evalscope/1.8.1/) with a fixed digest. Neither experiment requires inference or a GPU.

~~~bash
python3 -B -m maj.holdout_verify  # stored results only
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m maj.holdout --source trace
python3 -B -m maj.holdout --source lite
~~~

Add `--offline` for a complete local cache. The optional `--cache PATH` can point to an existing cache whose `phase5/blind/meta` and `phase6/upstream` subdirectories hold the pinned Trace and baseline bytes. Use `--out PATH` to preserve the checked-in results.

Scorio data are released under MIT with underlying problem statements subject to original terms. We distribute derived statistics, file hashes and identifiers only. See [Hariri et al.](https://arxiv.org/abs/2608.04001) and the linked dataset cards for attribution and source details.
