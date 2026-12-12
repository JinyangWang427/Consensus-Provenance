# Estimating a fixed plurality score after early exits

This note covers the observation scheme in [the protocol](protocol.md). The main result is a conditional variance comparison for an arbitrary early stopping rule. A second result gives an audit-free option with a sharp variance bound for a strict majority at any fixed even checkpoint, including four votes in the first six slots.

## Target and randomness

Fix a multiset of $K$ distinct slots for one prompt. Each slot contains its parsed answer class, binary grade and cost. A nonanswer consumes a slot but cannot win. Let $n_i$ be the size of valid class $i$, $\mu_i$ its mean grade and $W$ the classes of maximal positive size. The target is the deterministic full-panel score

$$
Y=\frac{1}{|W|}\sum_{i\in W}\mu_i,
$$

with $Y=0$ for an all-invalid panel. A tie is averaged over classes. Conflicting grades within a class remain attached to their slots.

Reveal the slots in uniformly random order. A prefix rule would offer an exit before $K$ on event $E$, with score $Z$ computed from that prefix. The rule must be executable without seeing the hidden slots. Integrate any independent randomization of the rule into all expectations. Define $D=Z-Y$ on $E$ and $D=0$ elsewhere. Write

$$
e=\Pr(E),\qquad b=\mathbb E D,\qquad R=\mathbb E D^2.
$$

These are statistics of the fixed full panel, averaging over its possible reveal orders. Only completed paths need to compute them. A single realized order generally cannot supply $b$ and $e$ exactly. The results below assume exact values, or exact equivalents of the correction. Substituting Monte Carlo estimates into a ratio can introduce bias.

Draw $A\sim\mathrm{Bernoulli}(r)$ independently of the order. An offered exit is completed if $A=1$. The coin may also be assigned to naturally completed items without cost. Let $u=1-r$, let $H$ indicate completion, and put $v=\Pr(H=1)=1-ue$. Then $1-H=(1-A)\mathbf 1_E$. Every compared audited estimator uses these same slots. For $v>0$ define

$$
T=
\begin{cases}
Z & H=0,\\
Y-u b/v & H=1.
\end{cases}
$$

In particular the correction is applied on **every** completed path, including those that never offered an exit.

## Conditional unbiasedness and the smallest variance with prescribed exit scores

On incomplete paths the unconditional contribution to the mean error is $u b$ and to the mean squared error is $u R$. On completion, the contribution to the mean error is $-u b$. Thus

$$
\mathbb E[T]=Y,\qquad
V_T=\operatorname{Var}(T)=uR+\frac{u^2 b^2}{v}.
$$

Consider any square-integrable estimator $X$ with these same observations, the same score $Z$ on incomplete paths, and mean $Y$ on this panel. Its mean given completion must be $Y-u b/v$. Splitting its squared error by completion gives the exact identity

$$
\operatorname{Var}(X)-V_T=v\operatorname{Var}(X\mid H=1)\ge0.
$$

Equality requires the same constant completed value almost surely. This is pointwise optimality for each fixed panel within the stated class. It permits a different class to improve performance by changing the scores on incomplete paths, using a different observation schedule, or accepting bias. It does not optimize a joint estimator across prompts.

For $r>0$, consider the usual inverse-probability residual $I$ and a control $S$ that symmetrizes on an independent fraction $r$ of all panels. Algebraically,

$$
I=Y+(1-A/r)D,\qquad S=Y+(1-A)D-Au b/r.
$$

The unaudited expression $Y+D$ is simply the observed prefix score on an early exit and $Y$ on a natural completion. Both controls are unbiased. Given $A=1$, the mean of $I$ across all reveal orders is $Y-u b/r$, the value used by $S$. Averaging again over the reason for completion gives $T$. Equivalently, keep the full observed prefix on incomplete paths and retain just the unordered full panel on completed ones. Conditional expectation of either control given this reduced information equals $T$.

| Estimate | Mean error | Mean squared error on this panel |
|---|---:|---:|
| Raw exits, no audits | $b$ | $R$ |
| Naive use of completed scores after auditing | $u b$ | $u R$ |
| Inverse-probability residual $I$ | $0$ | $u R/r$ |
| Independent symmetrization $S$ | $0$ | $uR+u^2 b^2/r$ |
| All completions $T$ | $0$ | $uR+u^2 b^2/v$ |

The two exact variance gains are

$$
V_I-V_S=\frac{u^2}{r}(R-b^2),\qquad
V_S-V_T=\frac{u^3 b^2(1-e)}{rv}.
$$

The first gain vanishes when $D$ is constant or $r=1$. The second requires both nonzero bias and some natural completions, with $0<r<1$. The raw and naive scores have different biases and no variance ordering here implies dominance over those estimators in aggregate MSE.

For $M$ prompts with independent reveal orders and audit coins, let $d_j$ and $s_j$ be the per-prompt mean error and second moment of error. The mean score has squared error in expectation

$$
\frac{\sum_j(s_j-d_j^2)+(\sum_j d_j)^2}{M^2}.
$$

This separates cancellation of systematic errors from audit noise. Multiply its square root by 100 for RMSE in percentage points. Shared coins or dependent orders require covariance terms. These guarantees condition on fixed slots and do not include variation across newly generated panels.

### Why an unbiased estimate may fall outside the grading scale

If $Y=1$, any unbiased score restricted to $[0,1]$ must equal one almost surely, and analogously for $Y=0$. If an identical observed early prefix can occur on two panels with those two targets, no uniformly unbiased bounded estimator can return on that prefix with positive probability. A correction greater than one or less than zero is therefore possible by design. Projecting a final benchmark estimate to $[0,1]$ weakly decreases squared error but can destroy exact unbiasedness.

## When can the audit probability vanish?

If $r=0$ and $e<1$, the natural completion value is $Y-b/(1-e)$. If $r=0$ and $e=1$, no completed observations exist. The prescribed exit score is unbiased exactly when $b=0$, and in that case no division is performed.

A counterexample is a first-repeat rule on five slots, three for a correct class A and two for an incorrect class B. The rule exits by slot three on every order. The chance that A wins the first three is $7/10$, although $Y=1$. No completion correction is possible.

The obstruction can persist even when the incomplete score is allowed to change. For binary panels of size five with only the two classes and their fixed grades, an algorithm stopping by slot three has an expected output polynomial of degree at most three in the count $x$ of A slots. To see this, pregenerate three responses. Each ordered triple with $j$ A votes has probability $(x)_{\underline j}(5-x)_{\underline{3-j}}/(5)_{\underline 3}$, using falling factorials. Conditional on the triple, internal randomization has a fixed expected output. The desired sequence $\mathbf 1\{x\ge3\}$ on $x=0,\ldots,5$ has nonzero fifth forward difference, so no such polynomial fits it. This argument assumes the algorithm observes the response stream without additional information about the hidden panel.

This failure also occurs for the two Adaptive-Consistency thresholds in the protocol. Take $K=32$ with 24 correct A slots and 8 incorrect B slots. At slot 31 the leader has at least 23 votes against at most 8. The Beta tail at that least favorable split is $2^{-32}\sum_{j=0}^8\binom{32}{j}<0.01$. Thus both rules always offer an exit before completion. Nevertheless, an initial run of four B votes triggers the 0.95 rule, and six trigger the 0.99 rule, each with positive probability. Consequently $Y=1$, $e=1$, $b<0$, and the minimum variance with these prescribed exit scores diverges like $b^2/r$ as the audit probability decreases to zero.

## A strict majority at a fixed even checkpoint

Choose $2k<K$ with $k\ge1$. Offer an exit when some valid class occurs at least $k+1$ times in the first $2k$ slots. The event can be declared as soon as the threshold is reached, since no other class can reach it within the checkpoint. For a first-representative grade this preserves the event and score on every order. Audited items still run to $K$. A checkpoint is measured in all slots, including nonanswers.

The hit events are disjoint. Conditional on a hit for $i$, the first representative is uniform among its $n_i$ members by permutation symmetry. With binomial coefficients zero for inadmissible arguments, compute

$$
p_i=\sum_{a=k+1}^{2k}\frac{\binom{n_i}{a}\binom{K-n_i}{2k-a}}{\binom K{2k}},
\qquad
e=\sum_i p_i,\qquad
b=\sum_i p_i(\mu_i-Y),
$$

$$
R=\sum_i p_i\{\mu_i(1-\mu_i)+(\mu_i-Y)^2\}.
$$

An all-invalid panel has $e=b=R=0$. For four votes in six slots substitute $k=3$. As an example take ten slots, five A graded one, four B with one positive grade, and one abstention. Then $Y=1$, $p_A=11/42$, $p_B=1/14$, $1-e=2/3$ and $b=-3/56$. With no voluntary audits the completed score is $121/112$. Its excess above one exactly compensates the expected error on paths ending at B.

### A sharp bound for every checkpoint

Put

$$
\tau=\binom{2k}{k}/4^k,\qquad s=(1-\tau)/2,\qquad \rho=s/\tau,\qquad q=1-e.
$$

For every fixed panel, including abstentions and conflicting grades,

$$
|b|\le \rho q,\qquad
V_T\le \frac{u s(1-u s)}{1-2u s}.
$$

At $r=0$ the first inequality guarantees $b=0$ whenever $e=1$. On observed complete panels $|T-Y|\le\rho$ for any $r$. The variance bound uses the uncorrected $Z$ when completion is impossible and $b=0$. Both bounds are sharp in the limit over panel size. In particular, four votes in six slots give $\rho=11/10$ and worst-case variance at most $231/320$ with $r=0$. These are per-prompt worst-case bounds, which can be much larger than an empirical average.

**First step, bounding the other classes.** Fix any final winner $w$. Write $a=p_w$ and $h=\sum_{i\ne w}p_i$. We show $h\le \rho q$ and $h\le s$. For one class $i\ne w$ let $x=n_i\le K/2$, $t=K-x$, and denote the hypergeometric count in the checkpoint by $X$. If $x\ge k$, then for $1\le j\le k$,

$$
\frac{\Pr(X=k+j)}{\Pr(X=k)}
=\frac{\binom{2k}{k+j}}{\binom{2k}{k}}
\prod_{l=0}^{j-1}\frac{x-k-l}{t-k+1+l}
\le \frac{\binom{2k}{k+j}}{\binom{2k}{k}}\frac{x}{t}.
$$

The product is zero once it includes a zero numerator. Otherwise each factor is at most $x/t\le1$. Summing gives $p_i\le\rho (x/t)\Pr(X=k)$, also valid when $x<k$.

A prefix with exactly $k$ votes for a class has no hit. At most two classes can have exactly $k$ votes. If two distinct classes other than $w$ do, let their panel counts be $x\ge y$. Then $2x+y\le K$ since the winner has at least $x$ votes. The sum $x/(K-x)+y/(K-y)$ is at most one. For $x\le K/3$ each term is at most $1/2$. Otherwise use $y\le K-2x$ and simplify, obtaining the inequality from $(3x-K)(K-2x)\ge0$. Thus the sum of the above odds, counted on each no-hit prefix, is at most one. Taking expectations proves $h\le\rho q$. The third step applies this inequality to the actual grade.

**Second step, a quadratic bound.** Let $P_K(x)=\Pr(X\ge k+1)$ for a class of size $x$. For $x\le K/2$,

$$
P_K(x)\le 4s(x/K)^2.
$$

For $k=1$ this follows from $P_K(x)=x(x-1)/(K(K-1))$. For $k\ge2$ changing one nonclass slot to the class gives

$$
P_K(x+1)-P_K(x)
=\frac{\binom xk\binom{K-x-1}{k-1}}{\binom K{2k}}
=\frac{k}{K-x}\Pr(X=k).
$$

Whenever $P_K(x)>0$ and $x\le K/2$, the first step gives a relative increase of at least $k/(\rho x)$. Here $k/\rho\ge2+1/(k+1)$. For $k=2$ this follows from $\rho=5/6$. For $k\ge3$ use $\tau\ge1/(2\sqrt{k})$, proved by induction from $\tau_{k+1}/\tau_k=(2k+1)/(2k+2)\ge\sqrt{k/(k+1)}$. Then $k/\rho\ge k/(\sqrt k-1/2)$, increasing for $k\ge3$ and already greater than $2+1/4$ at three. Because $x\ge k+1$ when the hit is possible, the relative increase is at least $2/x+1/x^2$. Hence $P_K(x)/x^2$ is nondecreasing for positive $x$ up to the middle, including the step from $\lfloor K/2\rfloor$ to $\lceil K/2\rceil$ when $K$ is odd.

For even $K=2z$, the central tie probability is

$$
\frac{\binom zk^2}{\binom{2z}{2k}}
=\tau\prod_{j=0}^{k-1}\frac{2z-2j}{2z-2j-1}
\ge\tau.
$$

By symmetry $P_K(z)\le s$. For odd $K=2z+1$, remove one uniformly random slot from a balanced panel of size $K+1$. Sampling the checkpoint after removal is equivalent to sampling before removal. Thus $[P_K(z)+P_K(z+1)]/2=P_{K+1}(z+1)\le s$. If $P_K(z)>0$, monotonicity gives $P_K(z+1)\ge P_K(z)(z+1)^2/z^2$. As $[z^2+(z+1)^2]/2\ge K^2/4$, the quadratic bound follows in both cases. Summing over all $i\ne w$ gives

$$
h\le4s\sum_{i\ne w}(n_i/K)^2
\le4s(n_w/K)(1-n_w/K)\le s.
$$

**Third step, handling ties and grade conflicts.** For a provisional target $\mu=\mu_w$, the mean error on exits, with zero contribution from nonhits, is $b_w=\sum_{i\ne w}p_i(\mu_i-\mu)$. Hence $|b_w|\le h\le\rho q$. Both $b$ and $Y$ are averages over winners of their corresponding provisional quantities, so the bias bound follows. The function $uR+u^2 b^2/v$ is convex in the target for fixed hit mechanism. When $v=0$, use $R$ alone. It suffices to bound the expression for each provisional target.

Let $z=\max(\mu,1-\mu)$. On a hit for $w$ the mean squared error is $\mu(1-\mu)=z(1-z)$. On every other hit the absolute error is at most $z$. Consequently for $u>0$,

$$
V_T/u\ \le\ a z(1-z)+\left(h+\frac{u h^2}{r+u h/\rho}\right)z^2
$$

for each provisional target, with the fraction defined as zero at $h=0$. This uses $q\ge h/\rho$. Put $\lambda=h/s\in[0,1]$. We have $a\le1-h-h/\rho=(1-\lambda)+\lambda s$. The coefficient of $z^2$ is at most $\lambda G$, where

$$
G=s+\frac{u s^2}{r+u\tau}=\frac{s(1-u s)}{1-2u s}.
$$

Indeed, dividing that coefficient by $h>0$ gives a nondecreasing function of $h$. Since $G\ge s\ge1/4$ and $0\le z\le1$, we obtain

$$
V_T/u\le (1-\lambda)z(1-z)+\lambda[s z(1-z)+G z^2]\le G.
$$

The $u=0$ case is exact evaluation. For sharpness take $K=2m+1$ with $m+1$ correct A slots and $m$ incorrect B slots. For fixed $k$ as $m$ increases the two hit probabilities tend to $s$ each, $q$ tends to $\tau$, $b$ tends to $-s$ and $R$ tends to $s$. This yields both bounds in the limit. By the preceding optimality result, no conditionally unbiased completion correction preserving the prescribed exit score can reduce this worst-case variance over all panel sizes.

## Extensions and limits

**Averaging within the observed class.** If the stopping and class choice depend only on the class sequence, the first representative can be replaced by the mean of all observed grades of that class. Conditional on the class sequence and the unordered observed grades, this mean is the conditional expectation of the first grade. It has the same $b$, the same completion correction, and weakly smaller $R$. If the hit is declared at the first $k+1$ occurrences, use those $k+1$ grades. This requires access to those grades and may incur grading costs outside the generation budget. The fixed-score optimality statement applies separately to each exit convention.

**Prefix-dependent audit probabilities.** Let $w$ be the probability of leaving a path incomplete given the proposed prefix, with $w=0$ when there is no offer. Write $M_w=\mathbb E[wD]$, $Q_w=1-\mathbb E w>0$ and $c_w=M_w/Q_w$. The optimal completed response for the same prescribed exits is $Y-c_w$, with variance

$$
V(w)=\mathbb E[wD^2]+M_w^2/Q_w.
$$

For another schedule $w'$ with positive completion probability, direct expansion yields

$$
V(w')-V(w)=\mathbb E[(w'-w)(D+c_w)^2]
+\frac{\{\mathbb E[(w'-w)(D+c_w)]\}^2}{Q_{w'}}.
$$

This proves convexity in the schedule and monotonicity as more histories exit, by applying the identity to ordered schedules. It identifies a marginal variance cost for a proposed exit. The residual includes the unknown final grade, so it cannot itself be used to look ahead on live incomplete paths. Choosing a schedule using other panels or independent data leaves the conditional calculation valid after conditioning on that design.

## A lead threshold with a veto from the second class

For an integer $d\ge2$, track the two largest valid class counts $a_1,a_2$ after each observed slot, using zero for a missing class. Before slot $K$, offer the first exit at which $a_1-a_2\ge d$ and $a_2<d$. Once the second class reaches $d$, the veto persists to completion. Nonanswers consume slots and never compete. The following results concern zero voluntary audits.

**A natural completion suffices whenever a correction is needed.** If two classes each have at least $d$ slots, there is a positive probability that the first $2d$ slots alternate between these classes. No lead exceeds one during this prefix. At its end the veto is permanent. Thus $q=1-e>0$. If there are fewer than two such classes, only one class could ever reach the threshold. When it exists, it is the unique full winner. Conditional on an exit, the first representative is a uniform slot of that class, so its expected grade is $Y$ even with inconsistent grades. This proves $q=0\Rightarrow b=0$. The correction described above therefore gives an unbiased score for every fixed panel. A claim about small variance needs an additional argument because positivity alone gives no useful bound on $1/q$.

### Exact worst-case calculation at a fixed panel size

For a particular histogram of valid class counts, let $p_i$ be the probability of exiting at class $i$ before slot $K$. Use $w=\sum_{i\notin W}p_i$ for the total probability of exiting on a class outside the final winners, and put $a=e-w$. If $w>0$, write $z=\sum_{i\notin W}p_i\mu_i/w$, with $z=0$ otherwise. All $g$ leading classes have the same size $M$ and the same hit probability under random permutations. With $t=Y$, the first-representative score satisfies

$$
b=w(z-t),\qquad R=a t(1-t)+w[z(1-t)^2+(1-z)t^2].
$$

The histogram's maximum absolute raw bias is $w$. The maximum absolute correction on observable completion paths is $w/q$ for $q>0$. Assign zero grades to the winners and one to all other valid classes to attain both. For $q=0$, take $w^2/q=0$ throughout the variance calculation.

For fixed $t$ the variance $R+b^2/q$ is convex in $z$. Thus an endpoint suffices. Complementing all grades preserves squared error and allows $t\le1/2$, in which case $z=1$ attains the larger endpoint whenever $w>0$. We must maximize

$$
A(1-t)^2+a t(1-t),\qquad A=w+w^2/q,
$$

on the grid $t=j/(Mg)$ up to $1/2$. For internally consistent grades use $t=j/g$. An all-invalid panel contributes zero. The maximum occurs at zero when $a\le 2A$. Otherwise use a nearest feasible grid point to $(a-2A)/(2(a-A))$ by concavity. The raw MSE maximum follows by replacing $A$ with $w$. This reduction includes all possible binary grade assignments, even conflicts within leading classes.

**A variant that reads the first $d$ grades of the hit class.** The early mean preserves $b$ and the same completion score. For four votes in six slots take $d=4$ here. Conditional on the class path these grades are an ordinary sample without replacement. When $M<d$ no early hit occurs. Otherwise define $\alpha=(M-d)/(d(M-1))$. A unique leading class has conditional mean squared error on its own hit equal to $\alpha t(1-t)$, so replace $a$ by $a\alpha$ in the grid calculation. For all nonleading classes the earlier endpoint argument remains sharp because a value in $[0,1]$ has second moment at most its first moment, attained by binary grades constant within each class.

If there are $g\ge2$ leaders, their contribution becomes

$$
a\left[t(1-t)-\frac{1-\alpha}{g}
                  \sum_{i\in W}\mu_i(1-\mu_i)\right].
$$

At fixed total grade, minimizing the sum of concave functions fills whole classes with ones and leaves at most one mixed class. This assignment is feasible on the integer grid. Between successive multiples of $1/g$, the remaining fractional class has mean $gt-\lfloor gt\rfloor$. For endpoint $z=1$ the resulting variance has second derivative

$$
2[A+a(g(1-\alpha)-1)]\ge0,
$$

since $\alpha\le1/d\le1/2$. Optimize over the entire unit interval at this endpoint, using complement symmetry to cover $z=0$. The piecewise convex maximum occurs at a multiple of $1/g$. Hence for tied leaders the worst grade assignment for this variant can always be internally consistent. Averaging all observed hit-class grades weakly reduces the variance further, conditional on the class path. This variance comparison omits any added cost for obtaining per-slot grades.

### Enumeration and numerical certificates

[The enumerator](worst.py) visits every integer partition of the number $n$ of valid slots for $0\le n\le K$. The remaining $K-n$ slots are abstentions. This covers 915, 43,820 and 215,308 histograms at $K=16,32,40$, respectively. For the veto rules it counts all $n!$ permutations of distinct valid slots, retaining only the previous layer of smaller panels. A possible last class of size $x$ contributes $x$ choices for its last slot. If this class is the one whose hit probability is being tracked, its preceding size is $x-1$. Otherwise the tracked size is unchanged. Sum the earlier hits over these disjoint choices. Any remaining permutation hits on its final valid letter exactly when the terminal histogram meets the criterion. A hit on that letter is a full winner and occurs too late with probability $n/K$, since the valid positions form an independent uniform subset. If $L$ valid permutations never hit and $F$ first hit at the last valid letter, the natural completion probability is $(K L+n F)/(K n!)$. For the four-in-six rule the enumerator instead uses the direct hypergeometric formula.

All comparisons use integers or rational numbers. [The archived maxima](../results/maj/worst.json) include exact fractions, counts and attaining panels. Each witness is checked against the [evaluation implementation](score.py), with a separate hypergeometric second-moment check for a mixed leader in the first-$d$ variant. Regenerate with **python3 -B maj/worst.py --out results/maj/worst.json**.

| Rule | $K$ | Max. absolute raw bias | Max. absolute correction | Max. variance | Max. variance, consistent grades | Max. variance, first $d$ mean |
|---|---:|---:|---:|---:|---:|---:|
| Veto 2 | 16 | 0.30256 | 1.05357 | 0.62134 | 0.62134 | 0.62134 |
| Veto 2 | 32 | 0.35133 | 1.27917 | 0.77831 | 0.77831 | 0.77831 |
| Veto 2 | 40 | 0.36360 | 1.32368 | 0.80999 | 0.80999 | 0.80999 |
| Veto 3 | 16 | 0.17203 | 0.32540 | 0.25000 | 0.22801 | 0.22801 |
| Veto 3 | 32 | 0.23708 | 0.50746 | 0.35739 | 0.35739 | 0.35739 |
| Veto 3 | 40 | 0.24837 | 0.54339 | 0.38334 | 0.38334 | 0.38334 |
| Veto 4 | 16 | 0.07071 | 0.09519 | 0.25000 | 0.07744 | 0.07744 |
| Veto 4 | 32 | 0.15745 | 0.25187 | 0.25000 | 0.19711 | 0.19711 |
| Veto 4 | 40 | 0.17268 | 0.28444 | 0.25000 | 0.22180 | 0.22180 |
| Veto 5 | 16 | 0.01632 | 0.01787 | 0.25000 | 0.02176 | 0.03667 |
| Veto 5 | 32 | 0.09704 | 0.12922 | 0.25000 | 0.10958 | 0.10958 |
| Veto 5 | 40 | 0.11506 | 0.15867 | 0.25000 | 0.13331 | 0.13331 |
| Four in six | 16 | 0.18182 | 0.49524 | 0.27186 | 0.27186 | 0.27186 |
| Four in six | 32 | 0.26672 | 0.78118 | 0.47507 | 0.47507 | 0.47507 |
| Four in six | 40 | 0.28274 | 0.84211 | 0.52084 | 0.52084 | 0.52084 |

The table uses the unit score scale, with each column maximized separately. For example at $K=32$, veto 4 attains its largest correction $146505/581672$ at 16 versus 15 valid slots and one abstention. Its maximum first-representative variance $1/4$ is also attained by a panel with six slots in a single class, half graded one, and 26 abstentions. The first-four mean reduces the worst variance to $7112104759/36081695832$. These sharp bounds are for fixed $K$ and the specified exit scores. They make no claim that a particular rule minimizes variance at a given cost across all possible stopping rules.
