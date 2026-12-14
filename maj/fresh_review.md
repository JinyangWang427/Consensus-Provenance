# Independent checks of the short-answer replay

The audit starts with local generation receipts and separately with the compact records in the public archive. Both paths use a new calculation of stopped-panel probabilities and token costs. Neither imports the collection, parser, policy, price, or risk code. The check is independent at the implementation level. It uses the same underlying generated responses.

## From original receipts to public votes

The raw audit verified 225 batches covering 96,000 answers. It checked the model weight hashes, local end-of-sequence (EOS) configuration, data source sizes and hashes, and receipt references to the generation code and protocol. For each task it independently selected the 500 source rows, reconstructed their prompts, checked prompt hashes, reproduced stable length sorting and matched every original batch index. It checked vocabulary membership, lengths, first EOS position and full-cap truncations before individual decoding.

Free-text answer classes use an independently written normalization routine checked against the installed Transformers SQuAD implementation on each answer. The letter parser uses a full match after trimming. Raw grades, equality classes up to renaming, counts of generated tokens and EOS flags were matched to the published records in original slot order. Strict scoring also masks every response missing EOS.

As an extra slot-order check, the audit reconstructed the sampling uniforms for each task, source item, slot and time step. Under a common next-token distribution for identical prefixes, sorting the draws by their uniforms should give one contiguous interval per observed token. There were 62,065 repeated prefix groups within prompt and model, including 19,057 groups with at least two distinct sampled continuations. All satisfied this necessary condition. This test cannot recover the actual logits or detect every possible slot permutation. It does not involve a second inference run.

## From vote records to expected errors and costs

The calculation in [fresh_review_exact.py](fresh_review_exact.py) works with *distinguishable* slots. Every observed answer class in a given panel has a single grade. A subset enumeration grouped by sorted valid count vectors tracks five sums for each vector.

1. The number of subsets.
2. The total selected token cost.
3. The sum of grades of the leading class, used only for unique leaders.
4. The number of subsets containing no positive grades.
5. The total selected cost of those all-negative subsets.

For a class containing $n$ slots with total cost $C$, selecting $r$ slots multiplies the subset count by $\binom nr$. Each particular slot appears $\binom{n-1}{r-1}$ times, so the new selected cost sums over exactly that multiplicity times $C$ for each old subset. A selection of zero adds no cost.

For valid count vector $h$, let $S(h)$ count orders avoiding the trigger at every valid prefix. It is one for the empty vector and zero if the final counts trigger. Otherwise, removing the last valid vote yields $S(h)=\sum_i h_i S(h-e_i)$. If the final counts trigger, the last vote of any first crossing must belong to its unique leader $a$. Thus the number of first-crossing valid orders is $h_a S(h-e_a)$.

For $t$ selected valid slots and $m$ invalid slots in a panel of length $K$, the count with exactly $j$ invalids before the crossing includes the multiplier

$$
\binom{t+j-1}{j}(m)_j (K-t-j)!.
$$

Here $(m)_j$ is the falling factorial. Sum only over stop positions within the rule's horizon. For the all-negative screen at position 16, use $t+j=16$, the surviving orders of all-negative subsets, and $\binom{16}{j}$ instead. All invalids have grade zero. The expected unread share of invalid cost conditional on $j$ is $(m-j)/m$ when $m>0$. The subset costs above give the remaining valid cost directly. Division by $K!$ yields the exact stop probabilities and expected costs. Direct exhaustive enumeration checks this approach on four small panels.

The resulting rational early-positive, early-negative and completion probabilities determine the raw error and its second moment. The corrected completion value offsets the early error exactly. We recompute aggregate variance and squared bias, token savings and RMSE. All 108 model, task, scoring and method combinations matched the primary implementation within $10^{-9}$ in the reported units. For the strict four-vote rule, correction reduced RMSE only on SmolLM2 OpenBookQA. The technical checks also cover the adverse results.

## Run locally

The public calculation uses only Python's standard library and checks both models.

```sh
python3 -S -B -m maj.fresh_review
python3 -S -B -m maj.fresh_review --smol
```

The optional raw checks require the original local receipts under `data/fresh`, the pinned models, the three source parquet files, NumPy, PyArrow and the original Transformers environment. These commands write the audit summaries, including hashes of local receipts. No text or generated token IDs are exported by the audit.

```sh
python3 -B -m maj.fresh_review --raw
python3 -B -m maj.fresh_review --raw --smol --model-dir "$SMOL_MODEL_DIR"
```
