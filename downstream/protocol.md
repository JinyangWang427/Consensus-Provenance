# Downstream stress test of preference selection

This is a pilot using previously explored public annotations. We fixed these choices after inspecting file eligibility, lengths and sample counts, before fitting any DPO adapter or inspecting downstream outcomes. No claim of blind preregistration or human evaluation of generated summaries follows.

## Question and data

Does a release designed for identifiable agreement yield a better learning signal for an actual policy? Use OpenAI Summarize from Feedback, Reddit summaries, recombining the two historical prompt folds and respecting official train vs validation. Only training pairs with at least five source votes and an existing independent pool enter training, retaining the prior benchmark's eligibility. No reserved label is used to choose examples or fit the model. The validation panel consists only of reserved workers from that same hash partition. Validation prompts, answers and pairs must be disjoint from training. Use all eligible validation prompts as the primary set, then report valid1 and valid2 separately. No hyperparameter tuning on them.

A further transfer check uses one comparison chosen by hash per eligible new valid2 Reddit prompt, excluding historical prompts, and one per eligible CNN/DailyMail article. These need at least one reserved ballot, no five-vote panel. Treat cross-domain transfer separately. No new generation reference labels are available.

## Arms and budget

For each seed (17, 43, 89), sample the same five source ballots per pair across arms without replacement. Use the same starting model, adapter initialization, optimizer, number of steps and pair count per step. Shuffle by shared random item priorities within each pass and cycle the smaller sets as necessary. Record candidate set size, distinct exposed pairs, repeats and response tokens. Token totals can differ. No relabeling by judges.

* full uses every five-vote majority.
* random draws a simple random subset with exactly the size of symmetric.
* symmetric keeps every wide win and each 3–2 win independently with probability 0.4.
* wide keeps wide wins only.
* qwen and sky keep wide wins and 80% of 3–2 outcomes matching the respective frozen judge, zero opposed and 40% for ties. Use the shared coin. Their candidate sets need not exactly match symmetric in size.
* soft uses all comparisons with the observed vote fraction as a soft DPO target. This equals the average binary loss across the five votes.

After a six-step engineering run on 64 training examples and before the full runs, we added two secondary controls. For each judge, keep every wide victory and the same number of close wins as that judge, choosing the smallest independent release coins within the close bin. This matches size and vote margins exactly. The primary comparison is unchanged.

Implementation correction during the first run and before scoring. The initial code reused the judge's release coin to order close wins in the matched controls. Conditional on the judge's retained count, that order can favor aligned items. We discard those two controls and recompute both using fresh SHA-256 priorities keyed by a separate domain, seed and item. Other arms are unaffected. The deeper adapter check is restricted to full, random and symmetric on the main validation prompts, with three seeds. It tests whether the primary result is specific to the last-layer update.

Use Qwen2.5-0.5B-Instruct, frozen reference, beta 0.1, 68 updates of 16 pairs (1,088 draws), AdamW, max gradient norm 1, five warmup updates and cosine decay to 10% of peak. First run a compact single-card screen using an actual rank-16 LoRA update on the final MLP down projection (alpha 32, peak 0.0003). Cache frozen activations for exact reuse. Loss uses all answer tokens through the end-of-turn token, summed without length normalization. Never optimize a classifier on top of text scores. If resources permit, check generalization to ordinary all-layer Q/V LoRA separately (rank 8, alpha 16, peak 0.00005). No selection between settings based on test scores. Short engineering smoke tests have separate output directories and cannot be counted as outcomes.

## Evaluation and decisions

Primary endpoint is agreement with a randomly chosen reserved voter in the given answer pair based on the sign of the DPO implicit reward difference, averaged over pairs within prompt, then prompts, then seeds. The paired primary contrast is symmetric minus random. Secondary contrasts include symmetric minus full, judge-guided minus symmetric, wide and soft controls. Separately evaluate direct policy log probability of the two completions, with the initial policy as a baseline. Ties score half. Report strict reserved-majority accuracy on non-tied outcomes, seed results and prompt-cluster percentile ranges from 3,000 paired resamples, holding the workers fixed. Repeated seeds do not multiply test sample size. Include negative results. An interval spanning zero leaves superiority unresolved. Require a positive primary interval and consistent direction across seeds and the new Reddit prompts before expanding a training-gain claim. This does not establish free-generation quality or general-purpose instruction following.
