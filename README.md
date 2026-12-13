# How Often Will Two New Raters Reject the Majority Choice?

This is a research manuscript for ACL review. No submission has been made. Given the frequencies of 5–0, 4–1 and 3–2 votes, we estimate how often two new people will split or both oppose the original winner. The result is a population forecast over retained items. A close vote is never by itself an estimate of the label quality of one item.

- [Manuscript](paper/manuscript.pdf) and [LaTeX source](paper/main.tex). The [expanded evidence file](paper/all_evidence.pdf) retains additional one-person forecasts, training diagnostics and exploratory studies. The [reviewer guide](paper/reviewer_guide.md) indexes the submission materials.
- [Two-person results and reproduction guide](study/panel_results.md), [frozen protocol](study/panel_protocol.md), [sealed Wikimedia predictions](results/wiki_predictions.json) and [reserved-worker audit](results/wiki_audit.json)
- [Optimal coverage proof](paper/frontier.tex), [seven-voter counterexample](paper/exchangeable_two.tex), [119 policy evaluations](results/curve_replay.json) and [single-release simulations](results/finite_two.json)
- [Mixture and finite-batch comparisons](results/mixture_replay.json), [worker uncertainty](results/reddit_two_workers.json), [text-score groups](results/reddit_score_groups.json), [exchangeability checks](results/panel_diagnostic.json) and [capture of contested labels](results/operational_audit.json)
- [Run the forecast](theory/forecast.py) with Python 3 and NumPy. The following example uses 60 unanimous comparisons, 30 with a 4–1 split and 10 with a 3–2 split. The budget is in percentage points and assumes conditional iid voting.

~~~bash
python3 theory/forecast.py 60 30 10 --budget-pp 0.25
python3 theory/forecast.py 60 30 10 --budget-pp 2 --exchangeable
python3 theory/forecast.py 60 30 10 --joint-only
python3 study/check_panels.py
~~~

The maximum-coverage rule for exact identification of the entire distribution of two-voter disagreement retains 100%, 40% and 10% of the three margins. The observed TV error under this rule was 0.32 percentage points on Wikimedia and 1.97 on Reddit validation. The same policy reached 44.14 points when changing from crowd to expert judgments on SummEval. Keeping everything has a worst-case population radius of 0.586 points under iid mixing and 8.57 under finite exchangeability. Sampling and shifts in rater population are outside those guarantees.

A five-component mixture fitted on disjoint training IDs scored 0.04 and 4.84 points on the two exact-policy evaluations. On Reddit, differences from this baseline were sensitive to the worker partition. For joint objections alone, the rule (1, 0.6, 0) maximizes exact coverage under conditional iid voting and requires the pre-selection count of 3–2 panels. Neither policy is intended to find the greatest number of disputes. At 58.83% coverage the exact distribution rule included only 26.67% of joint objections in the Reddit replay.

The [joint rejection diagnostic](results/opposition.json) quantifies why the average rejection rate alone is inadequate. On full Reddit validation the single-voter rate was 23.41%. Squaring it gives 5.48%, versus 9.39% observed joint objections and 9.41% predicted from the original margins. The [matched-coverage comparison](results/threshold_two.json) shows the loss in single-voter endorsement from requiring exact two-person identification.

## Estimating a 32-vote LLM benchmark score

The [cross-model evaluation](maj/transfer_results.md) compares score estimators on 6,000 shared PRICE prompts. Keeping the stopping decisions fixed, correction reduced aggregate RMSE from 0.616 to 0.431 percentage points with 59.46% fewer completion tokens in random-order replay. The report covers [batch overshoot](maj/price_batch.md), [answer extraction](maj/parser_audit.md) and [repeated generations](maj/olmo_audit.md). Run `python3 -B -m maj.verify_transfer` to check the archived numbers.

The [open-source baseline audit](maj/open_baselines.md) covers direct ASC and F2R integration, native scoring, tie handling and independent order simulations. The [streaming evaluator](maj/open_baseline.py) uses the same callback for published rules and the proposed grade screen.

A separate [experimental report in Chinese](maj/README.md) tests whether evaluators can estimate a fixed plurality score after reading fewer generated responses. The [cost and error figure](results/maj/cost_error.pdf), [estimator proof](maj/proof.md), [grade-aware rule](maj/screen.md), [finite-sample interval for the original rule](maj/mean_interval.md) and [reproduction guide](maj/reproduction.md) cover this later project. Costs refer to recorded completions under random reveal orders. No live serving speed or model accuracy improvement was measured. The existing human preference manuscript is unchanged.

## Follow-up experiment on paid audits

The [generalization to any odd initial panel](theory/odd_flip.md) extends the theoretical budget result. The [experimental notes in Chinese](study/flip_results.md), [cost and error figure](results/flip_tradeoff.pdf) and [proof with executable checks](theory/flip_certificate.md) concern the probability that adding two votes reverses a 3–2 majority. This experiment postdates the manuscript. Under the stated population model, the minimum budget for worst-case RMSE of 2.5 percentage points is 54 added votes in two rounds, versus 65 with a fixed allocation. Simple forecasts using only the original five-vote releases scored better on all four finite replay groups. No new raters were recruited.

## Build the paper

~~~bash
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper/main.tex
latexmk -cd -pdf -interaction=nonstopmode -halt-on-error -outdir=build paper/all_evidence.tex
~~~

The long-paper manuscript and the extended study share the same main text. The latter adds historical experiments that are outside the core paper.

## Earlier single-person studies

- [Frozen study protocol](study/protocol.md), [source-only forecasts](results/sealed_forecasts.json), [external audit](results/audit.json), [worker partitions and audit budgets](results/robustness.json), and [theory certificates](results/theory.json), [crossed-worker sensitivity](results/external_workers.json) and [truthful randomized encoding](results/one_bit.json)
- [Earlier pilot report in Chinese](confirmation/validation.pdf), [original panel experiment](confirmation/panel_size_results.json), and [negative 7B primary gate](confirmation/model_gate_results.json)
- [Fresh single-card fixed-judge test on Reddit](results/reddit_judges.json) and [its frozen protocol](study/judge_protocol.md)
- [Optional HelpSteer2 follow-up](prospective/README.md) and [blinded packet hashes](results/prospective_manifest.json). This archived design would test a new group of people on the original answer pairs. Recruitment is outside the current study.

## Which decisions do the experiments support?

This paper studies how to release and evaluate existing preference labels. It introduces no new human preference corpus. The original target was the next person's endorsement of a majority label. A separate [single-card DPO pilot](downstream/README.md) evaluates how well trained policies rank supplied summaries. Human preferences for new generations and factual accuracy remain unmeasured.

The DPO pilot used 1,083 training pairs, 835 validation pairs and 2,910 additional comparisons. The main last-layer contrast of the 40% rule against a random subset of the same size was −0.75 percentage points in implicit reward agreement (paired 95% interval −1.78 to +0.27). On additional Reddit posts it was +0.43 points (−0.28 to +1.10). We found no reliable evidence of a training benefit. [Protocol](downstream/protocol.md) · [Dataset and benchmark review](downstream/research.md) · [Main results](results/dpo_main.json) · [Extra tests](results/dpo_extra.json) · [All-layer comparison](results/dpo_deep.json)

| Question | Comparison | Result and scope |
| --- | --- | --- |
| Can a publisher select more reliable labels at a fixed release size? | [14 archival cohorts](results/equal_coverage.json) with random retention and the best observed ordering of the three vote margins | On the two Reddit folds the 40% rule gains 3.39 and 3.44 percentage points over uniform retention. An ordinary margin threshold at the same boundary selects exactly the same records in distribution. [Proof and counterexample](paper/equal_coverage.tex) |
| Can a judge help decide which close votes to keep? | [Qwen and Skywork on two Reddit folds](results/guided_release.json), compared with both uniform close-split selection at matched coverage and the original rule | At equal coverage the Qwen gains are 0.38 and 0.88 points. Only the larger fold has an interval excluding zero. Against the original rule all four changes in support have intervals including zero. [Design](study/guided_protocol.md) and [derivation](paper/guided_release.tex) |
| Which estimator predicts an actual finite batch? | [Four batch sizes, two policies, 14 archival cohorts](results/finite_archive.json), plus nine fixed-list replays | On 100 retained Reddit records, the worst-case optimized linear predictor has 4.12 and 4.62 points RMSE. The separately fitted beta-binomial scores 3.68 and 3.86. [Design](study/finite_protocol.md), [proof](paper/finite_batch.tex) and [rational certificates](results/finite_certificate.json) |

These are retrospective analyses of overlapping archives. Prompt folds share workers. The signed-count linear program is an additional post hoc diagnostic. No new people were recruited. OpenAI Codex assisted with ideas, literature review, mathematics, coding, execution, checks and writing. Additional AI agents supplied computational cross-checks. Authors must verify the work and complete the relevant disclosures before submission.

## Results

For every odd panel size of at least three, keep every majority wider than one vote and a random fraction of one-vote majorities. That fraction is two fifths for five voters. This rule maximizes expected coverage among all prespecified margin-dependent rules with exact identification for every conditional-iid mixture. Its agreement identity also holds for exchangeable voters drawn without replacement. See the [general proof](paper/retention_proof.tex), [independent numerical certificates](results/retention_certificates.json), and [native five-vote model check](results/native_margins.json).

The [same-retained-set baseline audit](study/retained_baselines.md) controls the release rule when comparing agreement estimators. Beta-binomial predictions had lower realized-batch RMSE than the hidden-ballot estimator on both Reddit folds. The exact population guarantee concerns identifiability and expected coverage.

The [source-only projection](results/retention_forecasts.json) for the complementary Reddit fold was committed at `4d9463a` before the retained-set outcome calculation. On 867 pairs from 207 prompts, expected coverage was 85.68%, forecast endorsement 82.26%, and separate workers gave 82.24%. The raw signed error rounds to +0.03 percentage points, with a crossed prompt/target-worker sensitivity of −2.18 to +2.45. Uniform thinning at the same expected coverage yields 78.85%. The other Reddit fold gives a signed error of +1.17 points. Crowd-to-expert transfer on SummEval overstates accepted-set endorsement by 28.33 points. These are distinct targets from the full-release analysis below. See the [archival release protocol](study/retention_protocol.md) and [all cohorts](results/retention_audit.json).

For an exact histogram of the 5:0, 4:1, and 3:2 splits, the sharp worst-case population error for the specified same-population estimand is 3/512. The assumption is independent and identically distributed binary voters conditional on each item. Item preferences can vary arbitrarily. The finite-batch estimator has sampling error in addition to this identification radius.

The locked Reddit worker split produced a forecast of 78.95% and observed 78.01% agreement in 1,051 answer pairs from 243 held-out prompts. The signed error was +0.94 percentage points (95% paired prompt bootstrap −0.81 to +2.58). Ordinary leave-one-out was closer on this split. With prompts and target workers reweighted jointly, the sensitivity interval was −1.50 to +3.31 points, crossing the three-point equivalence margin. In SummEval, crowd ratings forecast 83.65% support while separately collected expert ratings yielded 57.86%. All five-voter cohorts, including sparse data and failures, are in the audit JSON.

On retained comparisons, even the fraction of the five voters agreeing with a fixed judge can overstate its agreement with an independent person. An exactly identifiable score uses the expected choice of the hidden voter conditional on retention and the observed panel. On the complementary Reddit fold Qwen scored 77.29% against majority, 74.40% against raw votes, and 73.92% by this correction. Reserved people gave 72.47%. The correction reduced absolute grade error by 3.37 points relative to majority (crossed 95% range +1.40 to +4.97) and by 0.48 points relative to raw counts (−0.57 to +1.20). See the [locked protocol](study/retained_judge_protocol.md), [source-only forecasts](results/retained_judge_forecasts.json) and [both judges on both folds](results/retained_judge_audit.json).

### Panels with fixed rater quotas

Equal proportions in the source panel and target population do not imply whole-panel exchangeability. The new [identification criterion and proof](paper/quota_proof.tex) give the unique three-plus-two rule that preserves every wide majority while identifying future agreement for any target mixture. The rule needs the ordinary retained margin histogram and one additional count when the target mixture is also three to two. An independent exact enumeration verifies the identities over 31 five-person and nine three-person augmented group totals. [Certificates](results/quota_certificates.json)

The quota audit has six cohort designs spanning DICES-350, DICES-990 and MultiPref. It uses 182 globally reserved workers, with zero source/target worker overlap. The source forecasts were committed at `762baab` under the protocol at `2de42b2` before measuring reserved outcomes. MultiPref errors were −1.40 and −0.74 points, with crossed intervals extending beyond the three-point equivalence band. The primary DICES-350 estimate was −3.29 points, and 200 worker partitions gave a mean error of +0.15 with a central range of −3.75 to +5.11 points. The quota decoder did not consistently improve on the pooled decoder. The mathematical guarantee and the observed sensitivity to the target pool are both part of the paper. [Protocol](study/quota_protocol.md) · [Data and worker manifest](results/quota_manifest.json) · [Source-only forecasts](results/quota_forecasts.json) · [Audit](results/quota_audit.json) · [Independent recomputation](results/quota_crosscheck.json) · [Worker partition sensitivity](results/quota_worker_splits.json)

### Transfer to a new conversational preference archive

On Community Alignment, four responses were shown for each prompt. We picked two texts per menu by hash before reading choices. Only people who chose one of those texts revealed their relative preference. Across 373 held-out English prompts, the five-voter rule kept 79.05% of eligible comparisons in expectation. It forecast 72.87% outside endorsement, and separate people gave 73.00%. Counting the original five votes gave 83.47%, ordinary leave-one-out gave 78.17% and a beta-binomial fitted on separate prompts gave 73.44%. The hidden-ballot signed error was −0.13 percentage points. Its 95% interval was [−2.73, +2.48] over prompts and [−3.20, +3.06] when both prompts and outside workers varied. The primary ±3-point equivalence test failed. All four secondary languages also had crossed intervals extending beyond the band. The [protocol](study/community_protocol.md) was fixed at `f68ea29`. The [forecasts](results/community_forecasts.json) were sealed at `8f4276d` before [grading](results/community_audit.json). The [raw-ballot cross-check](results/community_crosscheck.json) reconstructs the hidden voter directly.

English test menus had 4,213 reserved exposures, of which 2,431 supplied a direction between the focal answers. If those choices persist when other options are removed, support by **all** reserved respondents for the original source majorities can range from 45.07% to 83.10%. The data identify the conditional four-option result. Native forced comparisons with a new source panel would require a different experiment. [Dataset and attribution](https://huggingface.co/datasets/facebook/community-alignment-dataset) · [Expanded evidence, dialogue transfer](paper/all_evidence.pdf)

To reproduce this extension, the packet builder downloads about 0.97 GB of pinned Community Alignment shards and verifies their SHA-256 hashes. The optional PRISM check reads the [pinned public conversations file](https://huggingface.co/datasets/HannahRoseKirk/prism-alignment/resolve/18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6/conversations.jsonl) and checks exact repeats by distinct people. Among 42,146 distinct first-turn pairs, the largest count was three people, below the six needed here.

```bash
export OPENBLAS_NUM_THREADS=1
python study/community_packets.py --data data/community-transfer --out data/community-replay
python study/community_forecast.py --packets data/community-replay --out data/community-replay/forecasts.json
python study/community_audit.py --packets data/community-replay --seal data/community-replay/forecasts.json --out data/community-replay/audit.json
curl -fL --retry 3 -o data/community-transfer/prism-conversations.jsonl https://huggingface.co/datasets/HannahRoseKirk/prism-alignment/resolve/18ab5cfb37456f4ec8cbc00212ce54cf7b1239f6/conversations.jsonl
python study/community_check.py --data data/community-transfer --prism data/community-transfer/prism-conversations.jsonl --seal data/community-replay/forecasts.json --audit data/community-replay/audit.json --out data/community-replay/crosscheck.json
```

## Reproduce

Use Python 3.12. The CPU study was tested with NumPy 1.26.4, SciPy 1.11.3, PyArrow 24.0.0, requests and Matplotlib 3.10.9. The command verifies and caches source files from immutable URLs, constructs separate source and audit inputs, and compares regeneration against the committed result JSONs. SummEval uses a content-addressed SHA-256 check on the authors' download URL. The code never displays dialog texts during this analysis. The original single-person study, including the Reddit fixed-judge test, can be regenerated from the archives and frozen scores on CPU. The two-person study has its own reproduction guide above.

```bash
python study/run.py --data data/public --out data/reproduction
python paper/figures.py
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

The base run includes judge-guided selection and the finite-risk certificates. To check all 19 outputs of the integrated run, first create the Community Alignment packets as described above. From the repository root, run

```bash
python study/run.py --data data/public --packets data/community-replay --out data/selection-replay
python study/finite_certificate.py --check
```

This also recomputes equal-coverage selection and finite-batch prediction. The detailed four-option transfer and group-quota replications use their separate commands. The frozen judge scores suffice for CPU replay.

The independent enumeration checks and linear-program certificates can also be run alone with `python theory/check.py --out /tmp/consensus-theory.json`. The prior single-device model study can be replayed from frozen scores with `python confirmation/reproduce.py --out data/pilot-reproduction`. To regenerate the later judge-choice diagnostic, use `python confirmation/judge_choice.py --coval data/public/coval.jsonl --infinity data/public/infinity.parquet --scores confirmation --output data/judge-choice.json`. Weight and dataset revisions are recorded in [the pilot manifest](confirmation/manifest.json). Across both Reddit folds the inference scored 1,918 distinct eligible comparison pairs with Qwen and Skywork on one accelerator. Use --fold 0 for the 867-pair complementary fold and --fold 1 for the original 1,051 pairs. To regenerate these margins run study/reddit_judges.py with the pinned snapshots (see --help) and a new output path for each judge. Repeating either text inference requires one accelerator.

For the quota audit, add the [pinned MultiPref parquet](https://huggingface.co/datasets/allenai/multipref/resolve/12910233a0238a997ebe425656e9dfed7b0ff031/data/train-00000-of-00001.parquet) as `data/public/multipref.parquet`. The two DICES inputs come from the base study, and the quota program verifies all three hashes. These steps run on CPU.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python study/prepare_quota.py --data data/public --out data/quota-replay
python study/quota.py seal --source data/quota-replay/source.jsonl --out data/quota-replay/quota_forecasts.json
python study/quota.py audit --source data/quota-replay/source.jsonl --sealed data/quota-replay/quota_forecasts.json --reserved data/quota-replay/reserved.json --out data/quota-replay/quota_audit.json
python study/quota_crosscheck.py --data data/public --audit data/quota-replay/quota_audit.json --out data/quota-replay/quota_crosscheck.json
python study/quota_worker_splits.py --data data/public --out data/quota-replay/quota_worker_splits.json
python theory/check_quota.py
```

## Study record

The initial protocol and original pilot were committed at `3745d83`. The original forecast input contained both pooled summaries for the finite-pool tests and separate rows for disjoint-worker source pools. The standalone [restricted forecaster](study/restricted_forecast.py) rejects any pooled record. Its [outputs](results/restricted_forecast.json) reproduce every disjoint-cohort analytic prediction without the pooled rows or audit file. This is computational separation on archival data. The new corpus-level forecasts were committed at `0f1c3ed` before the reserved-worker outcome file was evaluated. Hypothesis generation had used CoVal and INFINITY. The confirmatory Reddit results use previously unexamined preference-pair votes. The local commit sequence provides a reproducible audit trail, not third-party timestamped preregistration. The 200 worker assignments and fixed-budget audit are secondary sensitivity analyses.

The human packet is generated into the local ignored `data/prospective/` directory. Each person receives only their assigned packet and the offline rating page. The private administrator file carries the hidden targets, strata and predictions. Packet generation and scoring verify both original SHA-256 seals. The counterbalanced allocation, enrollment, and skip/replacement process are in the [fieldwork protocol](prospective/README.md). Public versions of the data used by this project remain governed by their original terms. We keep raw responses, model weights, and participant-level files out of the repository. The ACL formatting files are from acl-org/acl-style-files, revision `d5adc823ff0f80f98c80405ca0ab66c68e684409`.
