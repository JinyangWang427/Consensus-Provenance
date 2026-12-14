# Two unbiased controls at matched expected token cost

This supplementary analysis uses the six [short-answer evaluations](fresh_qa_protocol.md)
with [SmolLM2 as the second model](fresh_smol_protocol.md). Each group contains
500 questions with 32 frozen draws per question. Strict scoring charges every
draw and discards malformed answers and outputs without an end token from
the vote. A plurality tie receives the average grade of its tied answer classes.
An empty vote receives zero. The target is the mean of the 500 full scores.

Both controls spend the same expected number of generated tokens as the
corrected rule in each row. All three estimators are unbiased for that row's
target. Each error column reports conditional RMSE in percentage points.
The last two columns identify the best fixed prefix length and the probability
of reading its remaining slots. Qwen denotes Qwen2.5-0.5B-Instruct and Smol
denotes SmolLM2-1.7B-Instruct.

| Model | Task | Rule | Saved (%) | Corrected | Sample questions | Fixed prefix oracle | m | r |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Qwen | NQ-Open | combined | 51.04 | 0.1956 | 0.6915 | 0.5230 | 3 | 0.4368 |
| Qwen | NQ-Open | veto4 | 7.10 | 0.1105 | 0.1872 | 0.1321 | 4 | 0.9189 |
| Qwen | OpenBookQA | combined | 88.08 | 0.1330 | 5.4400 | 2.0168 | 2 | 0.0604 |
| Qwen | OpenBookQA | veto4 | 84.32 | 0.0398 | 4.6405 | 1.3050 | 3 | 0.0695 |
| Qwen | SQuAD | combined | 63.36 | 0.6025 | 2.8667 | 2.0058 | 4 | 0.2759 |
| Qwen | SQuAD | veto4 | 51.79 | 0.3636 | 2.2593 | 1.4897 | 6 | 0.3626 |
| Smol | NQ-Open | combined | 51.12 | 0.2766 | 1.1160 | 0.8588 | 4 | 0.4157 |
| Smol | NQ-Open | veto4 | 12.33 | 0.1455 | 0.4092 | 0.2702 | 12 | 0.8027 |
| Smol | OpenBookQA | combined | 38.17 | 1.1168 | 1.6744 | 1.7845 | 2 | 0.5928 |
| Smol | OpenBookQA | veto4 | 27.59 | 0.6955 | 1.3154 | 1.3906 | 2 | 0.7057 |
| Smol | SQuAD | combined | 54.04 | 0.5887 | 2.3765 | 1.7607 | 6 | 0.3349 |
| Smol | SQuAD | veto4 | 33.90 | 0.3278 | 1.5697 | 1.0431 | 8 | 0.5480 |

The corrected rules have lower RMSE than either control at all 12 cost
points. The smallest advantage over the fixed oracle occurs on Qwen NQ-Open
with veto4, where savings reach only 7.10%. On Smol OpenBookQA both rules
exceed 0.5 pp and sampling questions beats the fixed oracle. These pairs
reuse the same panels. They do not constitute 12 independent replications.

## Controls and exact integration

Let $s$ be the fraction of generated tokens saved, $N=500$, $K=32$, and
$Y_i$ the full score of question $i$. The [independent counter](fresh_review_exact.py)
integrates each stopping rule over the slot orders to obtain $s$ and the
corrected variance. Both controls receive this cost information after collection.
Realized costs vary with the sample. The comparison excludes latency,
prompt processing, grading expenses and the expense of collecting the archive.

**Sample questions.** Randomize the sample size $H$ between the integers
bracketing $N(1-s)$ so that $E[H]=N(1-s)$. Select $H$ questions uniformly
without replacement and read every slot of those questions. Each question
has inclusion probability $1-s$ even with unequal lengths. The variance of
the sample mean is $S_Y^2(E[1/H]-1/N)$, where $S_Y^2$ uses denominator $N-1$.

**Fixed prefix oracle.** For each question, read a uniform random prefix
of $m$ slots, score it as $Z_{im}$ and independently draw
$I_i$ with probability $r=1-s/(1-m/K)$. Read the remaining slots only if
$I_i=1$. The expected fraction of tokens charged is
$m/K+r(1-m/K)=1-s$ since each slot has prefix probability $m/K$.
The score $Z_{im}+I_i(Y_i-Z_{im})/r$ has conditional mean $Y_i$ given
the prefix. The variance of the benchmark mean is
$(1/r-1)\sum_i E[(Z_{im}-Y_i)^2]/N^2$. We minimize it over $1\le m<K$
with $r>0$ separately for each row, using the complete panels without
charging for this search. This is an optimistic lower bound for the class
with one common deterministic prefix length, prefix plurality prediction
and independent constant audit probability. Adaptive audits, other
predictors and mixtures of prefix lengths lie outside this comparison.

The [implementation](fresh_controls.py) computes all prefix losses by
counting subsets. Its state tracks the selected valid slots, largest vote
count, number of classes tied for first and number of correct classes in
that tie. Choosing $j$ slots of a class of size $a$ contributes
$\binom{a}{j}$ possibilities. Invalid slots are included by a final
binomial convolution. Divide by $\binom{K}{m}$ since order within a
prefix does not affect the score. Counts, costs and variance calculations
use integers and rational arithmetic. Only reporting and square roots
use floating point.

## Verify with the Python standard library

Run from the repository root.

~~~bash
python3 -B -S -m maj.fresh_controls
~~~

This enumerates small panels to check subset losses, heterogeneous fees,
Bernoulli corrections and sample-size randomization. It then reads both
public vote archives, recomputes all six groups and compares the results
with [the released summary](../results/maj/fresh_controls.json).
The summary records both input hashes, prefix losses indexed from $m=0$
through $32$, and all affordable candidates. Use `--write` to regenerate it.
