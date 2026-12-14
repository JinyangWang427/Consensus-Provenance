# Transfer after choosing a four-vote margin on SuperGPQA

We froze two local plans before computing scores on these archives. The [contest plan](novel_archive_protocol.md) uses new tasks from the same provider and model configurations as the SuperGPQA study. The [DeepScaleR plan](novel_archive_deep_protocol.md) uses a different provider and a smaller model. Neither plan was externally registered. Both datasets concern mathematics. The experiments test a fixed evaluation procedure on stored responses. They do not measure the performance of a new model.

## Replication

From the repository root use the [study environment](REPRODUCE.md), including tokenizers 0.22.2. The first two commands fetch digest-checked files and write [contest](../results/maj/novel_archive.json) and [DeepScaleR](../results/maj/novel_archive_deep.json) summaries. The last command checks both saved summaries without network access or third-party packages.

~~~bash
python3 -B -m maj.novel_archive
RAYON_NUM_THREADS=8 TOKENIZERS_PARALLELISM=true python3 -B -m maj.novel_archive_deep
python3 -B -m maj.novel_archive_verify
~~~

Both replays accept `--offline` once cached. The DeepScaleR command stores re-encoded completion lengths locally. To regenerate them independently run `python3 -B -m maj.novel_archive_prepare`. A digest check and a second encoding of 24,960 slots check the fast tokenizer path. The verifier checks protocol hashes, moments, equal costs at matched stopping times, pass counts and the contest unions reconstructed from their parts.

## Primary results

The table gives expected completion tokens saved relative to 32 draws, RMSE in percentage points and the number of conditions meeting both 25% savings and 0.5 pp RMSE. We average costs as fractions and average squared errors across conditions before taking a square root. Each row compares with the corresponding full score for its own parser. The target averages the grades of the leading answer classes with equal weight on ties.

| Rule | DeepScaleR, 15 × 500 | DeepScaleR, 1 × 7,890 | Contests, 40 × 30–53 | Contests, 8 × 186 |
|---|---:|---:|---:|---:|
| Combined 16/32, raw | 44.63% / .713 / 0 | 44.65% / .512 / 0 | 66.58% / 1.414 / 3 | 65.80% / .671 / 0 |
| Combined 16/32, corrected | 44.63% / .545 / 2 | 44.65% / .137 / 1 | 66.58% / 1.540 / 3 | 65.80% / .683 / 0 |
| Margin four, raw | 27.85% / .264 / 15 | 27.83% / .072 / 1 | 56.03% / .835 / 13 | 55.12% / .371 / 8 |
| Margin four, corrected | 27.85% / .273 / 15 | 27.83% / .069 / 1 | 56.03% / .884 / 13 | 55.12% / .393 / 7 |
| ASC .90 | 28.74% / .300 / 15 | 28.71% / .094 / 1 | 58.57% / .956 / 9 | 57.67% / .427 / 6 |
| ASC .95 | 20.32% / .126 / 0 | 20.27% / .032 / 0 | 51.20% / .476 / 27 | 50.16% / .210 / 8 |
| F2R | 78.35% / 4.886 / 0 | 78.35% / 4.639 / 0 | 84.21% / 4.004 / 0 | 84.13% / 2.702 / 0 |

The [combined policy](screen.md) sees prefix grades for its zero screen. The margin rule requires a lead of at least four and a runner-up count below four through slot 31. Both corrections use only paths that naturally finish. There is no random audit. The ASC and F2R rows use the released stopping criteria with our common full-panel scoring convention. Checks on 204 contest paths and 1,061 DeepScaleR paths across versions include upstream stopping implementations, independent counting for the combined rule and a separate direct margin check.

**When correction helps.** On 7,890 questions the combined raw score has .497 pp absolute bias. Correcting it cuts RMSE from .512 to .137 pp at the same cost. It improves all 15 blocks of 500, though only two meet the joint threshold. For the margin rule, bias is small enough that correction increases RMSE on 12 of 15 blocks, 37 of 40 small contests and 7 of 8 contest unions. ASC .95 passes more small contests. These data support conditional unbiasedness as a separate objective and show the cost of pursuing it on small benchmarks. Conditions sharing questions or configurations cannot be treated as independent replicates. The union rows reuse the smaller sets.

## Provenance and checks

* The [Scorio Lite manifest](novel_archive_sources.json) pins all 20 meta-math files. The [source card](https://huggingface.co/datasets/harimo/scorio-lite/tree/8a00506b9f016b7136b366f105f137d5947d5093) lists MIT. Underlying contest terms can differ. All four configurations agree on 186 distinct normalized prompts and their references. Seeds 0–31 and 32–63 yield 47,616 slots. All reported lengths agree with the sum and average log probabilities within tolerance. Of 2,506 length stops, 324 still cast a boxed vote. Masking non-stop votes retains 7/8 union passes for corrected margin four. Switching to the supplied EvalScope key and grade changes 56 slot grades and also retains 7/8.
* The [DeepScaleR manifest](novel_archive_deep_sources.json) pins [mnoukhov's Qwen3-4B-Base completions](https://huggingface.co/datasets/mnoukhov/deepscaler-10k-qwen3-4b-base-32samples/tree/20d86f4cf7d17b6b49c122693b2400e997d5198f), the original [MATH utilities](https://github.com/hendrycks/math/tree/985bdc1696e88e8643f081a0ff4719da39f2ae2a/modeling) and the [Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539). The rollout card has no explicit license tag. Only derived statistics are included. This is a training split used for replay. Exact normalized prompt comparisons found 1,924 matches to PRICE MATH train, none to PRICE MATH500 and 1,939 to the earlier MATH inventory, 1,940 in their union. Removing those, 216 rows in repeated groups and one empty reference left 7,890 rows because exclusions overlap. Exact matching cannot detect all paraphrases. The final 390 questions enter only the union.
* DeepScaleR has aggregate pass counts and lacks a vote-level grader. Our upstream MATH extraction and normalization produce 22,882 missing votes among 252,480 completions. The normalization falls back to the raw string 488 times. The number of correct responses differs from the publisher on 1,028 questions, with 4,277 fewer total positives. Literal equality changes the full score from 42.04% to 38.60% and reduces corrected margin-four passes from 15/15 to 13/15. This is a parser-specific result. Re-encoding completion strings gives a proxy cost of 272,008,212 tokens for full evaluation. EOS and discarded text may be absent. All costs exclude prompts, parallelism and wall time.
