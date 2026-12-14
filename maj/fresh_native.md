# Checking the short-answer generator against Transformers

All six batches agree with native greedy decoding, including the first EOS. The [record](../results/maj/fresh_native.json) covers 24 model–prompt pairs and two copies of each output. All 324 generated token IDs matched. Forty sequences ended with EOS, two of them exactly at token 16. The other eight reached the cap without EOS. Eight decoding steps reduced the active batch after partial completion. Observed batch sizes matched the independently predicted sizes at every forward call.

| Model | NQ-Open output lengths | OpenBookQA | SQuAD |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 16†, 4, 16, 16† | 2, 2, 2, 2 | 3, 3, 8, 5 |
| SmolLM2-1.7B-Instruct | 16†, 5, 14, 5 | 2, 2, 2, 2 | 6, 16†, 4, 9 |

A dagger marks a missing EOS. We took the first four distinct prompt lengths from each [frozen split](fresh_qa_protocol.md) per tokenizer. The [check](fresh_native.py) constructs left padding independently and compares it with the collector. Native generate uses one beam, no sampling and a repetition penalty of 1.0 to match raw logits. Qwen ships with a penalty of 1.1. The collector repeats each prefill twice, takes zero uniforms and discards completed sequences. We compare each result to native output through the first EOS and validate the trailing native padding. Both tokenizers use a pad ID that also terminates generation.

Use the model revisions in the [Qwen](fresh_qa_protocol.md) and [SmolLM2](fresh_smol_protocol.md) plans. Place the Qwen files in data/dpo/model and set SMOL_DIR to the SmolLM2 snapshot. The run used PyTorch 2.9.0 and Transformers 4.57.1, CPU FP32 with four compute threads.

~~~bash
python3 -B -m maj.fresh_native --model-dir "$SMOL_DIR"
~~~

This checks greedy decoding, cache expansion and EOS handling on a small sample. It leaves the stochastic sampler's distribution, bfloat16 arithmetic and larger batch sizes untested. The repetitions are deterministic copies.
