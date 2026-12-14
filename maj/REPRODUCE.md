# Reproducing the voting study

Start at the repository root in Bash. The study replays public response archives and our own short-answer pools on CPU. Replaying the released records requires no model weights, GPU, API key or human labeling. Section 7 covers optional generation from scratch. You can verify the saved summaries before downloading any data. The full runs fetch several GB of inputs and execute selected, digest-checked upstream Python functions.

**Fastest check, standard library only.** Run the same [archive verifier](verify_paper.py) used in continuous integration. It reconstructs the headline statistics from saved conditions. Verifying raw responses, simulated trajectories and bootstrap quantiles requires the replays below.

~~~bash
python3 -B -m maj.verify_paper
~~~

## 1. Environment and local checks

The reference environment used Linux, Python 3.12.3, NumPy 1.26.4, SciPy 1.11.3, PyArrow 24.0.0 and Matplotlib 3.10.9. The [study requirements](requirements.txt) include the [base packages](../requirements.txt). The GLIDE comparison uses its own SciPy directory in Section 5. Keep Python assertions enabled. The scripts use them for numerical and provenance checks.

~~~bash
python3.12 -m venv .venv-maj
source .venv-maj/bin/activate
python3 -m pip install -r maj/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python3 -B -m maj.verify
python3 -B -m maj.verify_transfer
python3 -B -m maj.holdout_verify
python3 -B -m maj.holdout_cal_verify
python3 -B -m unittest maj.test_stream_validation
python3 -B -m maj.check_small
~~~

The first four checks compare stored results, hash links and accounting identities. The final two exercise callback validation and exact small examples. They leave the source archives untouched. To reproduce the main comparison from response records, continue with Sections 2–3. Sections 4–6 cover the transfer diagnostics, statistical controls and earlier experiments.

**Output locations.** The default cache is `data/maj/`. New study commands normally write their named JSON files to [results/maj](../results/maj). Run them in a separate checkout to preserve a clean reference. Commands with `--out` can write elsewhere, but later analyses read specific files from `results/maj/`. The two shell replays in Section 6 instead accept separate output directories. Keep the input manifests and original policy locks in the checkout. Once downloads are complete, add `--offline` to commands that accept it. A checksum failure calls for retrieving the pinned version again. Substituting a newer revision can change the score being estimated.

## 2. PRICE and the upstream voting rules

~~~bash
python3 -B -m maj.price_transfer
python3 -B -m maj.price_checks
python3 -B -m maj.price_batch
python3 -B -m maj.price_risk
python3 -B -m maj.price_frontier
python3 -B -m maj.repeat_frontier
python3 -B -m maj.price_figure
python3 -B -m maj.size_effect
python3 -B -m maj.parser_price
~~~

The [PRICE protocol](price_protocol.md) uses the MATH-train pools from Qwen2.5-1.5B-Instruct and Llama-3.2-3B-Instruct. The [loader](price_transfer.py) also downloads question inventories for overlap exclusion. It sorts normalized question hashes after removing overlaps. For each model, slots 1–32 on the first 1,000 questions are available for calibration. Each model has the same twelve subsequent groups of 500 questions. Slots 1–32 and 33–64 supply separate evaluations. All 48 conditions therefore share just twelve groups. This source contains public training problems.

The prespecified comparison fitted a common menu of stopping rules with either voluntary audits alone or all completed paths for correction. The paper also reports a fixed rule requiring no fit. The fixed rule stops on a three-vote lead with fewer than three runner-up votes through slot 16, or returns zero at slot 16 if no paid answer was correct. Otherwise it finishes 32 votes. The raw and corrected scores use identical observations. The corrected score on completion can fall outside the unit interval.

| Output under `results/maj/` | What to inspect |
|---|---|
| [price_transfer.json](../results/maj/price_transfer.json) | Original and non-stop-masked groups, calibrated policies, paired comparisons and net costs |
| [price_checks.json](../results/maj/price_checks.json) | Independently reconstructed targets, bills and streamed paths |
| [price_batch.json](../results/maj/price_batch.json), [price_risk.json](../results/maj/price_risk.json) | Paid batch overshoot and simulated single-run error tails |
| [price_frontier.json](../results/maj/price_frontier.json), [repeat_frontier.json](../results/maj/repeat_frontier.json) | Exploratory mixtures allowed to use the test risk curve, including repeat thresholds 2–10 |
| [size_effect.json](../results/maj/size_effect.json) | Exact expected error on uniform subsets for 16, 24 and 32 votes, plus the paired fixed-group comparison |
| [parser_price.json](../results/maj/parser_price.json) | [Canonical versus literal keys](parser_price.md) with a recomputed full target for each |

The adapters import the pinned [Adaptive-Consistency criteria](https://github.com/Pranjal2041/AdaptiveConsistency/tree/899ab565ebc561c8c16a2217b98224031f1ff1c0) and [F2R routines](https://github.com/Bar-A-94/F2R/tree/74c9bfb8a5b9126e6c28f1879cd1cf8bade5d9cc) for checks. The analytic replay uses the verified stopping criteria with the common terminal scoring rule. ASC and F2R can choose an answer without prefix grades. The combined screen and statistical controls have immediate access to automatic grades. Section 6 also runs the original ASC evaluator on its native archive.

## 3. External tasks, size effects and the gain diagnostic

~~~bash
python3 -B -m maj.holdout --source trace
python3 -B -m maj.holdout --source lite
python3 -B -m maj.holdout_verify
python3 -B -m maj.gain
~~~

The [external protocol](holdout_protocol.md) fixes the rule before evaluating these archives. The [source manifest](holdout_sources.json) specifies all 224 metadata files, about 3.02 GB. Each archive has 80 ordered attempts. The first two disjoint groups of 32 supply the two panels. The final 16 do not enter the main comparison.

- [Trace results](../results/maj/holdout_trace.json) cover four 30-question mathematics competitions and 20 configurations, giving 160 conditions. The source seeds begin at 1234.
- [Lite results](../results/maj/holdout_lite.json) cover SuperGPQA on Qwen3.6-35B-A3B and three effort levels of gpt-oss-20b. Sort by SHA-256 of the question UUID because local IDs repeat across stages. Seven groups of 500 shared questions give 56 conditions. Seeds begin at zero. The loader also checks seed-zero extraction against the option-label branch of [EvalScope 1.8.1](https://pypi.org/project/evalscope/1.8.1/). Content matching was outside that check.
- The [size addendum](holdout_addendum.md) compares uniform subsets of the same 3,500 SuperGPQA questions. Their risk can differ from that of the seven specific groups. The [gain experiment](../results/maj/gain.json) uses the preceding two JSON files and PRICE size results. It samples 4,096 terminal outcomes per condition to check an estimate of raw minus corrected MSE from observed score changes. Units are squared percentage points. Choosing a scoring rule on the same observations can change its bias.

A useful cross-check is the direction of the fixed-stop result. The RMSE in percentage points goes from 0.616 to 0.431 on PRICE, 0.616 to 0.660 on SuperGPQA and 1.701 to 1.823 on the short contests. The [external report](holdout.md) includes alternative finish and parsing conventions.

## 4. Post hoc calibration and statistical baselines

~~~bash
python3 -B -m maj.holdout_cal --offline
python3 -B -m maj.holdout_cal_verify --offline --replay
python3 -B -m maj.price_srs
python3 -B -m maj.price_phase2
python3 -B -m maj.ppat --adaptive --check-only
python3 -B -m maj.ppat
python3 -B -m maj.ppat --adaptive
~~~

[SuperGPQA calibration](holdout_cal.md) uses only seeds 0–31 of the final 100 UUIDs excluded in Section 3. It refits the PRICE menu per configuration and compares two fixed vote margins, four and five, with their uncorrected versions. The same 56 test conditions had already been examined. The replay verifier reconstructs both margins' terminal moments using rational arithmetic.

[Simple random sampling](price_srs.py) completes whole questions sampled without replacement, matching each PRICE condition's expected bill in hindsight. The [two-stage control](price_phase2.py) fits a fixed-prefix predictor on 700 calibration prompts and selects depth and audit scale on 300. [PPAT](ppat.md) uses the [authors' estimator and acquisition functions](https://github.com/kiaashour/PPAT/blob/ca8f0f0202999221051163ca9c442d9e4faa6522/acquisitions/acquisition_functions.py) with a voting proxy fitted on 500 prompts and selected on the other 500. The first PPAT command verifies the upstream routines and toy identities. The next two generate [fixed-prefix](../results/maj/ppat.json) and [variable-prefix](../results/maj/ppat_adaptive.json) results. These are adaptations to a common finite-population target.

## 5. Cost-aware controls with isolated SciPy

[GLIDE](https://github.com/EmertonData/glide) supplies an independent implementation of the cost-optimal sampler. The code checks the wheel digest before loading it. The subshell keeps the rest of the study on its original solver version. Run Sections 2–4 first so the checks see the correct PRICE, SuperGPQA and PPAT artifacts.

~~~bash
mkdir -p data/maj/cost_opt
python3 -m pip download --only-binary=:all: --no-deps --dest data/maj/cost_opt glide-py==0.7.0
python3 -m pip install --only-binary=:all: --no-deps --target data/maj/cost_opt/scipy scipy==1.17.1
(
  export PYTHONPATH="$PWD/data/maj/cost_opt/scipy"
  python3 -B -m maj.cost_opt --offline
  python3 -B -m maj.cost_opt_checks --offline
  python3 -B -m maj.cost_opt_lite --offline
  python3 -B -m maj.cost_opt_lite_checks
)
~~~

The [PRICE control](cost_opt.md) uses a 700/300 fit and selection split. The [SuperGPQA extension](cost_opt_lite.md) uses 70/30 from the same 100 held-out calibration questions. PPAT approximates validation on 500-item groups by repeating these 30 IDs with new orders. All test groups contain 500 distinct questions. Budget and error operating points are chosen on calibration, so realized test costs and errors need not match. The local adaptive audit uses a learned continuation policy. PPAT uses sampling without replacement.

## 6. Earlier experiments and transfer audits

Run the data builders in order. They retain the original parser for historical scores. The second shell replay includes a separate currency-handling correction and uses a frozen GSM policy. The first shell replay also runs the upstream comparisons, small enumerations, independent simulation, interval checks and original figures.

~~~bash
python3 -B -m maj.data
python3 -B -m maj.asc_data
python3 -B -m maj.gsm_data
python3 -B -m maj.gsm_new
python3 -B -m maj.gsm_repeat
python3 -B -m maj.mt_data
bash maj/replay.sh data/base-replay data/maj
bash maj/replay_transfer.sh data/transfer-replay data/maj
~~~

The second script reruns PRICE as well as [the parser audit](parser_audit.py), [independent stopping counts](compare_audit.py), [OLMo source checks](olmo_audit.py) and GSM transfer. Both scripts run their own verifier. The base replay compares its 24 JSON artifacts against the archive. The transfer verifier checks internal relationships and digests. To isolate an upstream check after preparing the inputs, or to refit instead of using the archived GSM policy, use a new lock path.

~~~bash
python3 -B -m maj.check_upstream --out data/upstream-check.json
python3 -B -m maj.asc_native --out data/asc-native.json
python3 -B -m maj.gsm_transfer --freeze --lock data/gsm-refit.json
python3 -B -m maj.gsm_transfer --lock data/gsm-refit.json --out data/gsm-refit-results.json
~~~

GSM8K-Platinum uses 726 calibration and 483 evaluation questions. The later transfer uses positions 65–96 on calibration questions and 129–160 and 161–192 on test questions, numbered from one. It compares flexible and explicit numerical answers under separate targets. Text lengths are re-encoded with the pinned tokenizer. The [lm-evaluation-harness comparison](https://github.com/EleutherAI/lm-evaluation-harness/tree/b733598568fde3afa0e008892f8e7bb18cd472b6) checks extraction conventions. The [OLMo audit](olmo_audit.md) documents repeated outputs across batches. Those panels cannot establish an independent-sampling claim.

## 7. New source checks and new generations

The [additional archive experiments](novel_archive.md) use the pinned MATH and Scorio sources. The [ASC checks](asc_transfer.md) reuse previously inspected prompts and report call savings. The [literature audit](related_audit.md) details the theoretical overlap. The [forecast plan](followup_protocol.md) separates the two stages of the new [short-answer experiment](fresh_qa.md). These plans are local records.

~~~bash
python3 -B -m maj.novel_archive
RAYON_NUM_THREADS=8 TOKENIZERS_PARALLELISM=true python3 -B -m maj.novel_archive_deep
python3 -B -m maj.asc_data
python3 -B -m maj.asc_transfer --offline
python3 -B -m maj.asc_transfer_duplicates --offline
~~~

### Offline replay without a model

The six pilot groups and four follow-up groups have complete public slot records. The first four commands below use the standard library and independent combination counting. The remaining commands use the study environment. No network or GPU is needed. Per-slot records contain source row numbers, question-local class indices, binary grades, generated lengths and end flags. Strict scoring masks any slot without an end token. A negative class index denotes an invalid answer.

~~~bash
python3 -B -S -c 'from maj import fresh_review as f; f.verify()'
python3 -B -S -m maj.fresh_controls
python3 -B -S -m maj.fresh_adaptive
python3 -B -S -m maj.followup_audit --public
python3 -B -m maj.fresh_qa --replay
python3 -B -m maj.fresh_qa --smol --replay
python3 -B -m maj.forecast
python3 -B -m maj.followup --replay
python3 -B -m maj.followup --smol --replay
python3 -B -m maj.qa_resample
~~~

### Optional regeneration from model weights

Use a separate working copy for a new collection. Sampling can change with libraries, hardware and batching. The original pilot hashes are inputs to the forecast and to follow-up receipts. In a new copy move the archived forecast outside results before rebuilding it. Keep the original records for comparison. We used PyTorch 2.9.0, Transformers 4.57.1 and a single 96 GiB accelerator. Generation uses bfloat16 and SDPA. Smaller machines can run on CPU by switching the device option. CUDA collection checks exclusive availability using nvidia-smi. The native greedy test uses CPU float32. Reproduction of the headline conditional results uses the offline records above.

~~~bash
python3 -m pip install 'torch==2.9.0' 'transformers==4.57.1' 'tokenizers==0.22.2'
python3 -B -m downstream.download data/dpo/model
export SMOL_MODEL_DIR="$PWD/data/fresh/smol-model"
python3 - <<'PY'
import os
from huggingface_hub import snapshot_download
from maj.fresh_smol import REV, FILES
snapshot_download("HuggingFaceTB/SmolLM2-1.7B-Instruct", revision=REV,
                  local_dir=os.environ["SMOL_MODEL_DIR"], allow_patterns=list(FILES))
PY
python3 -B -m maj.fresh_qa_generate --device cuda:0
python3 -B -m maj.fresh_smol --offline --device cuda:0 --model-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.fresh_qa
python3 -B -m maj.fresh_qa --smol --model-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.fresh_review --raw
python3 -B -m maj.fresh_review --raw --smol --model-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.fresh_native --offline --model-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.fresh_controls --write
mv results/maj/forecast.json data/fresh/forecast-original.json
python3 -B -m maj.forecast
python3 -B -m maj.followup_generate --offline --device cuda:0
python3 -B -m maj.followup_generate --offline --device cuda:0 --smol --model-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.followup
python3 -B -m maj.followup --smol --model-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.followup_audit --smol-dir "$SMOL_MODEL_DIR"
python3 -B -m maj.fresh_adaptive --write
python3 -B -m maj.qa_resample --write
~~~

For the scoring and generation checks see the [native comparison](fresh_native.md), [independent counting implementation](fresh_review.md), [matched controls](fresh_controls.md) and [adaptive stratification](fresh_adaptive.md).


## 8. Paper and figures

The vector plots use the JSON archives and can be rebuilt without raw responses. Building the manuscript additionally needs a LaTeX installation with pdfLaTeX, BibTeX and latexmk.

~~~bash
bash maj/paper/build.sh
~~~

The [build script](paper/build.sh) runs [figures.py](paper/figures.py), compiles [main.tex](paper/main.tex) under `maj/paper/build/` and copies the result to `maj/paper/main.pdf`. For the plots alone run `python3 -B maj/paper/figures.py`.

## Interpreting the numbers

The target is the full plurality grade averaged over the specified questions. Tied leaders are averaged, as are grades within a class. Unparseable responses cost tokens, cast no vote and score zero. Each question independently reveals its fixed slots in uniform random order. The analysis conditions on those slots. A changed answer key, truncation policy or vote budget can change the target.

Savings are relative to the corresponding full bill. Gross savings average condition percentages. Net figures charge the separate calibration bill once per indicated deployment and can weight groups by token count. Native ASC archives measure calls. PRICE and Scorio use recorded generation lengths. Batching may pay for unused slots. None of these quantities measures serving latency. RMSE is the square root of mean conditional MSE across groups. The 0.5 pp RMSE and 25% savings thresholds are engineering diagnostics. A run can miss its full score by more than 0.5 pp even if its expected error meets the criterion.

## Sources and attribution

The downloaders pin revisions and SHA-256 digests. Retain upstream terms and attribution when obtaining or sharing data. This study publishes derived statistics and adapters. Underlying question and model terms still apply.

| Source | Revision and treatment |
|---|---|
| [PRICE by zach-wang](https://huggingface.co/datasets/zach-wang/PRICE-rollouts/tree/361fd8185d9f4391cc0f775477bee13ae635e5e4) | CC BY 4.0. Built with Llama. We reorder slots, mask invalid votes and recompute tied scores. |
| [ChrisMcCormick math rollouts](https://huggingface.co/datasets/ChrisMcCormick/math-rollouts/tree/52a6d84f695f0f6820ee4c6d26d0f0b1d00b79a6) | MIT. Supplies difficult MATH panels and the exclusion inventory. |
| [Scorio Trace](https://huggingface.co/datasets/harimo/scorio-trace/tree/176c59089b2367d569e1062ffe94a890bf3cbd17) and [Scorio Lite](https://huggingface.co/datasets/harimo/scorio-lite/tree/8a00506b9f016b7136b366f105f137d5947d5093) | MIT. [Hariri et al.](https://arxiv.org/abs/2608.04001) provide the reasoning archives. We select slot blocks and recompute benchmark scores. |
| [GSM8K-Platinum generations](https://huggingface.co/datasets/mnoukhov/gsm8k-platinum-qwen2.5-0.5b-base-1024samples/tree/3a2e3cf96cd48d6c2586854cfd920f242e390f8b) and [official references](https://huggingface.co/datasets/madrylab/gsm8k-platinum/tree/e762492455a1cf7967de89f05b6bef72fc713b66) | We verify the label inventory and re-encode responses with [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987). Consult the source cards before redistribution. |
| [OLMo rollout manifest](mt_sources.json) | Three reasoning-cues releases under CC BY 4.0. The code checks source metrics and groups equal extracted answers. |
| [ASC archive loader](asc_data.py), [upstream voting checks](check_upstream.py), [PPAT adapter](ppat.py) and [GLIDE adapter](cost_opt.py) | Original code and archives retain their own terms. The scripts fetch only the selected code or distributions and keep their local copies in the ignored cache. |
| [NQ-Open, OpenBookQA and SQuAD input pins](fresh_qa_sources.json) | [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) and [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) direct generations. The public records omit raw text and token IDs. |
| [DeepScaleR archive and MATH code](novel_archive_deep_sources.json) | Derived aggregates only. Full cost is re-encoded from completion text. |
