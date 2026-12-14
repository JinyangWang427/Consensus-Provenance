# Does the definition of answer agreement explain the PRICE result?

We changed the answer key while keeping the question list, 32 slots, grades, checkpoint, stopping rule and billing policy fixed. The [PRICE release](https://huggingface.co/datasets/zach-wang/PRICE-rollouts/tree/361fd8185d9f4391cc0f775477bee13ae635e5e4) supplies both answer strings and a separate correctness field. In each condition we rebuild the full target from the same keys used for early stopping. Both scoring methods therefore estimate the same target within a row. The targets can differ across rows.

| Key used for agreement | Masked positive slots | Panels with conflicting grades | Tokens saved | RMSE without correction (pp) | RMSE with correction (pp) | Lower RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Canonical answer | 1,364 | 8 | 59.46% | 0.616 | 0.431 | 47/48 |
| Literal answer | 0 | 0 | 58.57% | 0.596 | 0.422 | 47/48 |

The two keys lead to different full question scores on 134 of 24,000 panels. With literal strings, Qwen's mean full score increases by 0.134 and 0.164 percentage points across the two slot blocks. Llama's decreases by 0.201 and 0.204 points. Both variants meet the evaluation criterion of at least 25% savings and RMSE at most 0.5 pp on all 48 conditions.

The 768,000 held-out slots include 37,193 missing canonical keys. Of these, 1,262 Qwen slots and 102 Llama slots carry positive source grades. Both variants charge missing responses, exclude them from voting, and assign them zero for screening. A missing response is null, empty, whitespace only, or the exact sentinel `<none>`. The literal variant compares the published `answer_raw` fields exactly for all other responses. The audit tests the choice of equivalence relation. It does not establish the mathematical correctness of the archived answers or the source grades.

The [audit](parser_price.py) reads Parquet fields directly. It computes tied winner scores from the strings, numbers classes in order of first occurrence and compares all panel moments and bills using [two independent counting procedures](compare_audit.md). For the canonical arm it checks all 48 saved condition scores, costs and both RMSEs. We average savings and MSE across the 48 conditions, then take the square root of mean MSE. This is a post hoc robustness check on 12 shared question groups.

[All condition results](../results/maj/parser_price.json) · [Experiment protocol](price_protocol.md)

Run from the repository root with the [PRICE input files](reproduction.md). The optional flags `--cache PATH` and `--offline` reuse a local mirror.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B -m maj.parser_price
~~~
