# Adaptive audits at the cost of early voting

This exploratory comparison extends the [fixed prefix controls](fresh_controls.md).
The initial 500-question groups allow a cost-matched oracle diagnostic.
Separate 1,500-question groups test policies fitted on the initial groups.
The audit comparison was added after the original [follow-up plan](followup_protocol.md).
The two analyses have different budgets and use different information.

## Full-panel oracle on 500 questions

For each model, task and adjusted rule we give the oracle that rule's
expected generated-token budget. It selects its prefix length and audit
probabilities with full knowledge of every panel in the evaluation group.
This gives an optimistic lower bound on conditional RMSE within the
specified class of audits. It cannot be deployed without those panels.
Qwen denotes Qwen2.5-0.5B-Instruct and Smol denotes SmolLM2-1.7B-Instruct.
The original 16/32 rule is `combined` and margin four is `veto4`.
The fixed and adaptive oracles choose prefix lengths separately.

| Model | Task | Rule | Saved (%) | Adjusted RMSE | Fixed oracle RMSE | Adaptive oracle RMSE | Adaptive m |
|---|---|---|---:|---:|---:|---:|---:|
| Qwen | NQ-Open | 16/32 | 51.04 | 0.1956 | 0.5230 | 0.2362 | 10 |
| Qwen | NQ-Open | Margin four | 7.10 | 0.1105 | 0.1321 | 0.0000 | 10 |
| Qwen | OpenBookQA | 16/32 | 88.08 | 0.1330 | 2.0168 | 0.7252 | 3 |
| Qwen | OpenBookQA | Margin four | 84.32 | 0.0398 | 1.3050 | 0.3230 | 4 |
| Qwen | SQuAD | 16/32 | 63.36 | 0.6025 | 2.0058 | 1.5394 | 6 |
| Qwen | SQuAD | Margin four | 51.79 | 0.3636 | 1.4897 | 0.9313 | 8 |
| Smol | NQ-Open | 16/32 | 51.12 | 0.2766 | 0.8588 | 0.6089 | 8 |
| Smol | NQ-Open | Margin four | 12.33 | 0.1455 | 0.2702 | 0.0000 | 23 |
| Smol | OpenBookQA | 16/32 | 38.17 | 1.1168 | 1.7845 | 1.7710 | 6 |
| Smol | OpenBookQA | Margin four | 27.59 | 0.6955 | 1.3906 | 1.2664 | 12 |
| Smol | SQuAD | 16/32 | 54.04 | 0.5887 | 1.7607 | 1.3790 | 8 |
| Smol | SQuAD | Margin four | 33.90 | 0.3278 | 1.0431 | 0.5051 | 13 |

All RMSE values are in percentage points. Averaging the six squared errors
before taking the square root gives 0.5901 versus 1.1804 for adjusted 16/32
and its adaptive oracle, and 0.3555 versus 0.6868 for margin four. The rules
have lower errors at 10 of 12 paired cost points. The two exceptions occur on
NQ-Open at the low savings of margin four. There the oracle can inspect all
strata with any positive squared residual, covering 182 of 226 strata for
Qwen and 584 of 1,975 for Smol. Its remaining budget audits a fraction of
the other strata, which have zero error on those panels. This explains the
two exact zeros. New questions can have errors in previously perfect strata.
The 12 pairs reuse six question groups and are dependent.

## What the oracle optimizes

We try every affordable common prefix length $m$ from 1 through 31.
Each of the $N$ questions has $K=32$ slots, permuted independently.
Let $Y_i$ denote the strict full score and $Z_i$ the strict prefix score,
both averaging grades over tied leaders and returning zero for an empty vote.
The stratum $h$ records $Z_i$, the two highest valid class counts, and the
total number of valid slots in the prefix. A tied second count equals the
first. Missing counts are zero. Malformed answers and outputs without
an end token consume their token cost and contribute no vote.

Given stratum $h$, independently inspect the remaining slots with
probability $r_h$. With inspection indicator $I_i$, the score
$Z_i+I_i(Y_i-Z_i)/r_h$ has conditional mean $Y_i$ for $r_h>0$.
Let $D_i$ be the total token cost of the unread slots. For each $m$, define

$$
A_h=\sum_i E[\mathbf{1}_{h_i=h}(Y_i-Z_i)^2],\quad
C_h=\sum_i E[\mathbf{1}_{h_i=h}D_i],\quad
W_h=\sum_i P(h_i=h).
$$

For full token bill $T$ and savings fraction $s$, the prefix costs
$mT/K$ in expectation. Each slot has prefix inclusion probability $m/K$
even when lengths differ. The variance of the benchmark mean and the
remaining inspection budget satisfy

$$
V=N^{-2}\sum_h (1/r_h-1)A_h,\qquad
\sum_h C_h r_h = T(1-s-m/K).
$$

Minimizing this convex objective under the budget gives
$r_h=\min(1,\lambda\sqrt{A_h/C_h})$ for positive-loss strata. We solve
for $\lambda$ after capping the largest rates. If $A_h=0$, the oracle
may return $Z_i$ directly with rate zero because every supported prefix
in that stratum has $Z_i=Y_i$. Any surplus after saturating all positive-loss
strata goes to these zero-loss strata at a common rate. Other predictors,
sequential updates and joint audit decisions across questions fall outside
this optimization.

## Transfer from 500 pilot questions to 1,500 held-out questions

We fit each policy using only its own model and task's initial 500 questions.
The target savings fraction is the corresponding adjusted rule's **pilot**
savings. For each $m$ we set $a_0=(\sum_h A_h+0.25)/(500+1)$ and replace
$A_h$ by $W_h(A_h+a_0)/(W_h+1)$, adding one pseudo-observation to the
conditional mean. The algorithm fits rates and selects $m$ by this smoothed
pilot risk. Previously unseen strata use the same fitted multiplier with
mean loss $a_0$ and mean remaining cost $\sum_h C_h/500$. Every rate is
positive. All choices are fixed before loading the extra panels. No held-out
budget, residual or score enters fitting. The implementation checks that
the question IDs are disjoint within each task.

The following savings and RMSE values use the 1,500-question benchmark as
the target. Gross savings apply to that group alone. The final columns also
charge the entire 500-question pilot to the first use of each method,
subtracting $100T_{\rm pilot}/T_{\rm test}$ percentage points. An audit
trained from scratch needs this pilot. A fixed adjusted rule can run directly.
We show the same charge for the adjusted rule when a pilot is collected for
the separate forecast experiment. Negative values mean that collection plus
evaluation costs more than reading all held-out panels.

| Model | Task | Rule | Audit m | Adjusted saved (%) | Adjusted RMSE | Audit saved (%) | Audit RMSE | Adjusted net (%) | Audit net (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen | NQ-Open | 16/32 | 6 | 51.37 | 0.0993 | 49.98 | 0.2134 | 16.88 | 15.49 |
| Qwen | NQ-Open | Margin four | 7 | 8.18 | 0.0443 | 6.81 | 0.0314 | -26.30 | -27.67 |
| Qwen | SQuAD | 16/32 | 5 | 63.84 | 0.3155 | 63.71 | 0.8510 | 31.60 | 31.47 |
| Qwen | SQuAD | Margin four | 6 | 50.54 | 0.1927 | 52.35 | 0.5428 | 18.29 | 20.11 |
| Smol | NQ-Open | 16/32 | 7 | 52.19 | 0.1383 | 51.08 | 0.3573 | 18.49 | 17.38 |
| Smol | NQ-Open | Margin four | 12 | 13.20 | 0.0525 | 11.82 | 0.0897 | -20.50 | -21.88 |
| Smol | SQuAD | 16/32 | 6 | 55.51 | 0.3333 | 54.15 | 0.7790 | 22.02 | 20.66 |
| Smol | SQuAD | Margin four | 8 | 35.59 | 0.1834 | 34.05 | 0.3726 | 2.09 | 0.55 |

The realized expected costs on held-out panels differ. Adjusted 16/32
uses fewer tokens and has lower RMSE in all four comparisons. After charging
the pilot, only Qwen SQuAD retains 25% savings for 16/32. For margin four,
the fitted audit has lower error on Qwen NQ-Open and saves more tokens on
Qwen SQuAD. These findings concern the stated predictors, tasks and models.

## Verification

The [counter](fresh_adaptive.py) aggregates valid subsets by size, the two
leading counts, the number of tied leaders and the number of correct leaders.
For a class of size $a$ with total cost $F$, selecting $j$ slots contributes
$\binom{a}{j}$ subsets and $F\binom{a-1}{j-1}$ selected tokens over them
when $j>0$. Invalid slots are convolved separately. Counts, squared errors
on the integer lattice with denominator $\mathrm{lcm}(1,\dots,32)^2$, and
unread fees are exact. Allocation and final metrics use floating point.
The checks enumerate small unequal-cost panels, bound unread costs for
every subset state, verify aggregate remaining fees, compare every prefix
loss against the [independent fixed calculation](fresh_controls.py) and
check matched budgets within numerical tolerance.

Run from the repository root with the Python standard library.

~~~bash
python3 -B -S -m maj.fresh_adaptive --oracle-only
python3 -B -S -m maj.fresh_adaptive
~~~

The first command verifies only the initial groups. The second recomputes
both analyses and compares them with [the released summary](../results/maj/fresh_adaptive.json).
Use `--write` to regenerate the summary.
