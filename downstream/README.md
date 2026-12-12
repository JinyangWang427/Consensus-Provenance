# Preference selection in DPO

[Results and interpretation, Chinese](findings.md) · [Research and comparison design, Chinese](research.md) · [Protocol and amendment](protocol.md) · [Main audit](../results/dpo_main.json) · [Additional prompts](../results/dpo_extra.json) · [All-layer audit](../results/dpo_deep.json)

The training question is whether the identifiability rule improves learning over a random subset with exactly as many training pairs. This pilot measures preference ranking on existing summaries. The labels of new generations have not been evaluated. All judgments come from the official OpenAI summary comparisons. See [source and links](../study/inputs.json).

## Reconstruct and score on CPU

From the repository root, use Python 3.12 and the main requirements. Reuse the existing base study output, or generate the two requisite files with the first command. Each data directory below is local and excluded from Git. Only the fixed predictions and aggregate summaries are in version control.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python study/run.py --data data/public --out data/reproduction
python downstream/prepare.py --public data/public --data data/reproduction --out data/dpo --seeds 17 43 89
python downstream/external.py --public data/public --data data/dpo --out data/dpo/extra --history data/reproduction/source.jsonl
python downstream/evaluate.py --self-test
python downstream/replay.py
python downstream/training_labels.py --votes data/reproduction/audit-counts.json --out data/dpo/label-audit.json
python downstream/figure.py
```

Replay reconstructs decisions from archived per-answer log probabilities and compares the results with the JSON reports, including paired percentile intervals and the split and seed breakdowns. It checks the original order of the hashed test items. No model download is needed. Scores include EOS. The length analyses are exploratory. The implicit reward compares log probability changes relative to the frozen model. The direct policy score compares raw log probabilities. A longer-answer rule is included for diagnosis.

## Train again on one accelerator

The tested environment used PyTorch 2.9.0, Transformers 4.57.1, tokenizers and safetensors, with SDPA and bfloat16 on a PPU-ZW810E. The public [Qwen2.5-0.5B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) is pinned and its SHA-256 is checked. Use empty output paths. The following trains all policies with corrected independent matched-control priorities. For our original run the two matched arms were recomputed in a separate invocation and substituted before scoring. The other seven arms were unchanged.

```bash
python downstream/download.py data/dpo/model
python -u downstream/train.py --extra --out data/dpo/final
python -u downstream/all_layers.py --out data/dpo/deep
```

To check saved adapters against the archived scores, use the two commands below after preparing the data and downloading the checkpoint. They were verified for the archived seed 17 adapters, on four validation pairs each. The maximum absolute answer log probability differences were 0.0000382 for the last-layer adapter and zero for Q/V adapters. A newly trained model can differ numerically. The local handoff bundle contains the 36 selected checkpoints and JSON training logs under data/dpo/final and data/dpo/deep. Use new paths when retraining.

```bash
python downstream/load_adapter.py data/dpo/final/symmetric_17.safetensors results/dpo_main_scores.npz
python downstream/load_adapter.py data/dpo/deep/symmetric_17.safetensors results/dpo_deep_scores.npz
```

The efficient screen saves each answer's frozen activations on device while training. It applies the low-rank branch from the last MLP's down-projection input after the residual add, before the final normalization. A full forward check is logged. The other configuration trains ordinary rank-8 Q and V adapters at all 24 layers. The two configurations differ in modules, rank and rate. The training scripts never read held votes. They save local per-run JSON training curves, adapters in safetensors format and predictions under main/ and optionally extra/. Randomness in kernels or changes to the stack can affect training.

## Audit the trained runs

Use a separate output directory for a new replay. The check script reimplements sampling, reads parameter tensors directly, checks training traces and reconstructs all point estimates. The worker analysis reconstructs the reserved votes from raw files. An extra test item usually has one vote, so within-item reweighting has little effect there.

```bash
mkdir -p data/dpo/reports
for name in main extra deep
do
    run=data/dpo/final
    side=main
    input=data/dpo
    if [ "$name" = deep ]; then run=data/dpo/deep; fi
    if [ "$name" = extra ]; then side=extra; input=data/dpo/extra; fi
    dest=data/dpo/reports/dpo_$name
    python downstream/evaluate.py --pred-dir "$run/$side" --held "$input/held.json" --splits "$input/test_splits.json" --out "$dest.json"
    python downstream/crosscheck.py --pred-dir "$run/$side" --held "$input/held.json" --evaluation "$dest.json" --out "${dest}_check.json"
done
python downstream/worker_sensitivity.py --public data/public --main data/dpo/reports/dpo_main.json --extra data/dpo/reports/dpo_extra.json --out data/dpo/reports/dpo_workers.json
python downstream/worker_sensitivity.py --public data/public --run data/dpo/deep --main data/dpo/reports/dpo_deep.json --main-only --out data/dpo/reports/dpo_deep_workers.json
python downstream/replay.py --freeze --results data/dpo/reports
```

No raw text, worker IDs or individual human judgments are included in the score arrays. Use the original datasets under their applicable terms. The DPO procedures, code, checks and writing used OpenAI Codex. The checks do not constitute external peer review.
