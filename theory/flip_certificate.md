# How to check the added-vote budgets

This is a verification note for [the integer checker](flip_certificate.py). The [allocation lemmas](audit_dominance.md) give the more general simulation arguments. We use no training archive or fitted preference model in the proof.

## Target and information

A record has five binary votes. Write $J$ for the minority count. Each record has two further votes, with $Y,Z$ indicating opposition to the majority of the original five. Permuting the seven positions preserves the population law. Dependence within a record is allowed. The histogram $q$ of $J$ is known, and we require $q_2>0$. Auditors can request independent fresh records conditional on any available $J$, and choose when to purchase each of the two additional responses. They can hold many unfinished records at once. Each response costs one unit. The input contains no text, worker history, learned scores or information about vote identities. Finding a fresh record of a given margin costs nothing. A hard budget bounds every possible trajectory.

We estimate $\beta=P(11\mid J=2)$. This is the fraction of close victories that would reverse if two more votes were added. Across all records the reversal rate is $q_2\beta$. It differs from the original paper's all-margin joint opposition rate $c=q_2(1/10+6\beta/5)$ under this model. Two people can oppose a five-to-zero winner without reversing it. The guarantee is for conditional reversal RMSE, defined as the square root of the expectation of squared error over repeated random audits. It gives no per-release absolute-error or confidence-interval guarantee.

## A one-parameter experiment

Fix the minority total among seven people. On records with $J=2$, the events 01, 10 and 11 all require a total minority count of three and each has six arrangements out of the 21 possible pairs of held-out positions. Hence for $p=3\beta$ the conditional law of 00, 01, 10, 11 is

$$
(1-p,p/3,p/3,p/3),\quad 0\le p\le1.
$$

This result also follows by swapping the possible positions of a tie-breaking vote. A first objection occurs with probability $2p/3$. Given this objection the second response is a fair coin regardless of $p$. It can change an individual label, but observing it gives no additional information about the rate. Following a first endorsement gives a second objection with probability $p/(3-2p)$.

For an upper bound we use a single strategy across all $q$. Start a fresh close record, stop that record on any objection and otherwise buy the second vote if budget remains. Count any unfinished final first vote. This strategy only uses the displayed conditional law.

For a lower bound it suffices to examine the following subfamily. Draw the seven-vote minority count from

$$
\pi(p)=((1-p)/10,\ p/2,\ 9(1-p)/10,\ p/2)
$$

and permute the votes uniformly. Every $p$ gives the identical $q=(1,3,3)/7$. Thus observing any number of original panels alone cannot distinguish $\beta=0$ and $1/3$. The no-audit minimax RMSE is $1/6$ by the midpoint rule. This explains why an empirical prior can look excellent yet give no comparable worst-case bound.

On this family, a 3–2 first response can reproduce the first observation at either other margin. For $J=1$ invert the response and keep a resulting one with probability $1/2$. For $J=0$ apply a second inversion followed by thinning at $3/5$. These transformations do not use $p$. Write $E$ for the event of at least one objection on the underlying close record. Given $E$, the first response has the law at the corresponding endpoint $p=E$. To provide a second response at another margin, recover $E$ if necessary by purchasing the remaining close vote. Draw the other margin's second response from its endpoint law conditional on the simulated first one. The pair law is affine in $p$, so the simulation matches it exactly and never costs more. Independent per-record randomness handles interleaved requests. The two endpoint checks in the program use the actual seven-vote strings. This proves that the lower bound allows sampling other margins. The restriction to the special family matters for this argument. We make no claim of dominance at every known $q$ individually.

## Integer lower bound

A prior on $p=k/32$, $k=0,\ldots,32$, assigns positive integer weights $w_k$. Let $a,d,f$ be the counts of records with an observed objection, completed 00 and pending initial 0. A queried second vote after an objection can always be simulated for free. Up to known factors, the likelihood times prior is

$$
L_k=w_k k^a(96-3k)^d(96-2k)^f.
$$

The omitted factors are $96^{-(a+d+f)}$ and a factor of two per immediate objection. For squared error, posterior variance is the smallest attainable conditional risk. With $W,T,V$ the zeroth, first and second raw sums in $k$ under these weights, the terminal unnormalized posterior loss in units of squared $k$ is $V-T^2/W$.

Let $D_b(a,d,f)$ denote remaining unnormalized risk with $b$ votes left out of $B$. Initialize its terminal values by rounding $10^{10}96^{B-a-d-f}(V-T^2/W)$ down to the nearest integer. The fresh and follow-up costs are respectively

$$
2D_{b-1}(a+1,d,f)+D_{b-1}(a,d,f+1),
$$

$$
D_{b-1}(a+1,d,f-1)+D_{b-1}(a,d+1,f-1).
$$

Take the smaller, disallowing the second action if $f=0$. Buying extra observations cannot worsen optimal loss since they may be ignored. Divide the root value by $10^{10}96^{B+2}\sum w_k$. The integer recursion gives a lower bound because rounding is downward and both recurrence branches are monotone. The Bayes risk of any prior lower bounds the minimax risk even for biased and randomized procedures.

## Fixed allocations and the two simpler controls

A fixed design determines which fresh items receive one or two votes before observing any new response. It can use $q$ and randomization. Choosing whom to revisit after reading their first votes is adaptive even when the total number of revisits is fixed.

On the lower-bound family, each complete pair can be simulated from one Bernoulli observation with parameter $p$, each single response from one with parameter $2p/3$. Conversely these observations are available from complete pairs and single votes on close records for every $q$. For every $n$ from zero to $\lfloor B/2\rfloor$, the checker computes the integrated posterior variance for two independent binomials of sizes $n$ and $B-2n$. It takes the minimum over allocations at the same prior. No mixture of allocations can improve this prior's minimum. For the 65-ballot upper bound we use 32 pairs and one single. The single-only calculation fixes $n=0$.

When every record must receive exactly two votes, the minimax MSE for $n$ complete records is $1/[36(\sqrt n+1)^2]$. For count $K$ of records with any objection, return $(K+\sqrt n/2)/(3(n+\sqrt n))$. Its risk is constant by expansion and it is the posterior mean for a symmetric Beta prior of shape $\sqrt n/2$ on $p$. This proves both sides and gives 33 pairs for RMSE 0.025.

## Uniform upper bounds

The priors in [flip_design.json](../results/flip_design.json) and [flip_curve_design.json](../results/flip_curve_design.json) are construction parameters. They were selected numerically against the model class, without archival outcomes. The checker verifies them as supplied and never assumes a solver found an optimum. The lower bounds remain valid for any chosen prior.

After the sequential rule finishes, let $y$ count immediate objections, $k$ count 01, $d$ count 00 and $f$ indicate a final unfinished 0. Thus $B=y+2k+2d+f$ and $a=y+k$. The likelihood of the terminal counts is

$$
{(y+k+d)!\over y!k!d!}2^y(p/3)^a(1-p)^d(1-2p/3)^f.
$$

Use the posterior mean of $p$, rounded to the nearest $10^{-10}$, divided by three. The checker enumerates the terminal counts, multiplies each probability by its squared estimation error and sums the resulting polynomials. It expands to degree $B+2$ in the Bernstein basis, verifying that all probability coefficients sum to the constant one before attaching losses. Every Bernstein basis polynomial is nonnegative and they sum to one. The largest coefficient therefore upper bounds the entire polynomial. Six rounds of dyadic subdivision tighten this bound. All operations until decimal display use integers or rational numbers.

At $B=53$ the adaptive lower bound exceeds $1/1600$ MSE. At $B=54$ the upper bound falls below it. Feasible sets are nested, so the minimum hard budget is exactly 54. The fixed mixture crosses the same threshold at 65 and singles at 78. At 64 ballots the adaptive witness is within 0.7 percent of optimal worst-case RMSE. The limits are for aggregate estimation under the stated model. Estimating a particular finite release, detecting individual mistakes, handling a new workforce or paying for original labels are different problems.

## Reproduction

Run these commands from the repository root. The first four need only the Python standard library. The last option adds comparison to the floating solver.

~~~bash
python3 -B theory/audit_dominance.py
python3 -B theory/flip_small_check.py
python3 -B theory/flip_certificate.py
python3 -B theory/flip_curve.py
OPENBLAS_NUM_THREADS=1 python3 -B theory/flip_small_check.py --float
~~~

[flip_small_check.py](flip_small_check.py) independently searches all original margins and six pending follow-up types with exact fractions for budgets two through seven. [flip_curve.py](flip_curve.py) checks additional tolerances. The 2-point result remains a 90–91 bracket. We chose the tolerance grid and the 2.5-point example after exploratory results and before drawing the separate 58-vote simulation.

## Two simultaneous rounds also attain the minimum at 2.5 points

Use $B=54$ and open $n=33$ close records in the first round. Let $y$ be the number of first objections. At $y<6$, use the entire second batch for fresh singles. Otherwise, follow up the first $m=\min(21,33-y)$ initial endorsements in opening order. Spend the remainder on fresh singles. All decisions in round two precede all answers from that round. The threshold is part of a numerically designed witness. The proof needs only the performance of this rule.

Put $m=0$ on the low-count branch and $t=B-n-m$ on either branch. Let $k$ count objections among the $m$ follow-ups and $j$ among the $t$ new singles. The terminal state is

$$
(a,d,f)=(y+k+j,m-k,n-y-m+t-j).
$$

Its probability, summing whenever states coincide, is given by the terms

$$
{n\choose y}{m\choose k}{t\choose j}2^{y+j}(p/3)^a(1-p)^d(1-2p/3)^f .
$$

A completed 01 has probability $p/3$, accounting for both votes. The residual factor for an unfinished 0 applies to both rounds. This is the same likelihood as above up to parameter-free multiplicities. Use [the 54-vote prior](../results/flip_batches_54.json) and the same rounding convention. [The batch checker](flip_batches.py) enumerates all counts, exercises the two-call deployment API, and obtains a worst RMSE upper bound of 2.497978 percentage points by integer arithmetic. [A separate calculation](flip_batches_crosscheck.py) expands ordinary powers and changes variables on 64 intervals, yielding the identical rational upper bound.

The 53-vote lower bound for unrestricted adaptive strategies continues to apply. A single simultaneous round is a fixed allocation, already impossible at 64. Consequently **the minimum budget is 54 votes, and at this budget the minimum number of rounds is two**. With at least 65 votes one round suffices. The result is specific to the population problem and target precision. The [55- and 58-vote alternatives](../results/flip_batches.json) remove the threshold by setting it to zero. Neither is claimed optimal at its budget. No measured wall-clock latency follows from a count of rounds.

~~~bash
python3 -B theory/flip_batches.py
python3 -B theory/flip_batches_crosscheck.py
~~~

To construct alternative priors under the model, run `OPENBLAS_NUM_THREADS=1 python3 -B study/flip_batches_design.py --budget 54 --threshold 6 --out /tmp/alternative.json`. Floating-point optimization can select slightly different priors. The released certificate uses the supplied integers, with no assumption of convergence or uniqueness.
