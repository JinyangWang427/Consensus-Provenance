# Which five-vote margins should receive another vote?

This note concerns a **known population histogram** and fresh, independent items sampled conditionally on their vote margins. It derives two ways of simulating a more general audit by querying only the closest margins. The simulations preserve the joint distribution of the observations shown to the analyst and never increase the number of votes charged on a path. They apply to a hard cap on votes. An information bound below concerns a different quantity, the product of expected cost and variance.

## Observation model

A source panel has $n=2m+1\ge 3$ binary votes. Its published winner is fixed by these votes. Let $J$ be the minority count, $q_j=\Pr(J=j)$ and $Y,Z$ indicate objections to this winner by the next two people, in order. Assume exchangeability of all $n+1$ votes for a one-vote experiment and all $n+2$ for a two-vote experiment. Within an item there is no independence assumption. A conditional iid mixture is a special case.

The analyst may choose $j$ based on earlier answers, draw a fresh item from stratum $j$, and pay for its first vote. A second vote on that item, if allowed, costs one more. The analyst sees the margin and the requested outcomes. Randomization and drawing a fresh item from a specified stratum are free. All strata have positive mass. A degenerate histogram with no close items requires separate treatment. For example, if $n=5$ and $q_2=0$, the full-release joint objection rate is already zero under exchangeability.

Knowing $q$ defines the statistical experiment. The claims hold simultaneously over populations with that same $q$. They do not automatically transfer to a finite archive, an estimated histogram, sampling items without replacement, per-item text features, repeated workers across items, or a workforce shift. Replaying independent draws from an archive may satisfy the sampling design and still violate the exchangeability identities.

## Proposition 1. One extra vote on any odd panel

Write $\theta_j=\Pr(Y=1\mid J=j)$ and $\theta=\theta_m$. Suppose the normalized frequencies $q_j/\binom{n}{j}$ are nonincreasing in $j$. The experiment that receives a first vote on a closest-margin item Blackwell dominates every other first-vote experiment. In particular it can reproduce any adaptive strategy using one additional vote per item at the same cost, for every loss function.

**Proof.** Put $r_j=q_j\theta_j$. For $j<m$, the events $(J=j,Y=1)$ and $(J=j+1,Y=0)$ arise from the same total of $j+1$ minority votes among $n+1$. Their probabilities are proportional to $j+1$ and $n-j$ respectively, according to which voter was held out. Thus

$$
(n-j)r_j=(j+1)(q_{j+1}-r_{j+1}),\qquad
\theta_j=\lambda_j(1-\theta_{j+1}),\qquad
\lambda_j=\frac{(j+1)q_{j+1}}{(n-j)q_j}.
$$

The shape assumption gives $0\le\lambda_j\le 1$. Given an answer from margin $j+1$, complement it and multiply it by an independent Bernoulli draw of probability $\lambda_j$. The resulting answer has exactly the law at $j$. Repeating from $m$ down to the requested $j$ defines a channel depending only on the known histogram. Conditional on any simulated history the next item is fresh, so induction preserves the transcript and stopping rule.

Conditional iid mixtures always satisfy the shape assumption. For a Bernoulli parameter $p$, put $z=p(1-p)$ and $k=n-2j$. The difference of adjacent normalized frequencies is

$$
z^j(1-2p)\big[(1-p)^{k-1}-p^{k-1}\big]\ge 0.
$$

Averaging preserves the inequality. For general exchangeability the shape assumption is sufficient. More precisely, recursively write $\theta_j=f_j(\theta)$ with $f_m(t)=t$ and $f_j(t)=\lambda_j(1-f_{j+1}(t))$. If two distinct $\theta$ are possible, a single binary observation at $m$ can simulate every margin exactly if and only if all $f_j(0),f_j(1)$ belong to $[0,1]$. These are the unique two output probabilities of any channel, by affinity.

For $n=5$ the exact criterion is $2q_1\ge q_2$ and $5q_0\ge q_1$. Both inequalities are needed when the feasible parameter is nonconstant. At $q=(1,1,3)/5$ the feasible values $3/5$ and $2/3$ force $f_1(0)=3/2$. At $q=(3,20,20)/43$ the feasible values $1/14$ and $1/7$ force $f_0(1)=4/3$. These examples use exchangeable seven-vote populations.

## Identification from a single stratum

At full release, let $b=\Pr(Y\ne Z)$ and $c=\Pr(Y=Z=1)$. A random source pair splits as often as the additional pair. By symmetry $\Pr(Y=1)=b/2+c$. Consequently

$$
b=2\sum_j q_j\frac{j(n-j)}{n(n-1)},\qquad
c=\sum_j q_j f_j(\theta)-b/2.
$$

For $n=5$, set $u=q_2\theta$. The full distribution is $(1-b-c,b,c)$ with

$$
b=\frac{2q_1+3q_2}{5}, \qquad c=\frac{q_2}{10}+\frac{3u}{5}.
$$

More generally, put $M_{jh}=\Pr(J=j,Y+Z=h)$. Counting the arrangements of the two additional votes gives

$$
M=\begin{pmatrix}
q_0-2q_1/5+3q_2/10-7u/20 & 2(q_1-q_2)/5+u/2 & q_2/10-3u/20\\
q_1-q_2+5u/4 & q_2-3u/2 & u/4\\
q_2-3u/2 & u & u/2
\end{pmatrix}.
$$

To see this directly, let $\pi_i$ be the mass with $i$ minority votes among seven. Of the 21 possible additional pairs at $i=3$, three give $(J,H)=(1,2)$, twelve give $(2,1)$ and six give $(2,2)$, where $H=Y+Z$. Hence $u=4\pi_3/7$. The three entries for no objections are $M_{00}=\pi_0$, $M_{10}=5\pi_1/7$, $M_{20}=10\pi_2/21$. The remaining entries are $M_{01}=2\pi_1/7$, $M_{02}=\pi_2/21$ and $M_{11}=10\pi_2/21$. Substituting the row sums gives the displayed matrix. Conversely, any nonnegative matrix of this form yields a valid distribution of the four totals by these identities.

For a prespecified retention vector $s$ with positive coverage the forecast is $s^\top M/(s^\top q)$. These identification formulas require exchangeability but no shape inequalities. The inequalities below concern the ability to simulate other audits.

### Majority flips

Only a 3–2 source majority can be overturned by two additional votes. Define the conditional flip rate $\beta=\Pr(Y=Z=1\mid J=2)$. The last row of $M$ gives $\beta=\theta/2$. The whole-population flip rate is $q_2\beta$. All-margin joint objections include objections that leave the winner unchanged, and their rate is $c=q_2(1/10+6\beta/5)$.

There is a useful distinction between the assumptions for this flip identity and for optimal allocation. The identity $\beta=\theta/2$ needs only that, within the 3–2 stratum, the probabilities of ordered pairs 10 and 11 coincide. Estimating $\beta$ as one third of the probability of at least one objection also holds when 01, 10 and 11 have equal probability. Neither calculation needs the shape inequalities of Proposition 2. Comparing against strategies that sample from other margins uses the stronger model.

## Proposition 2. One or two votes, with adaptive follow-up

Suppose $n=5$ and

$$
q_1\ge q_2,\qquad 15q_0\ge 6q_1-q_2.
$$

An analyst who can sample only 3–2 items can simulate every adaptive strategy using at most two additional votes per item. On a 3–2 item, a second vote is needed only if the first person **supports** the winner. The simulated strategy spends no more than the original on any path.

**Proof.** The two shape inequalities are exactly the nonnegativity conditions for $M$ at $\theta=0$ and $\theta=2/3$. They imply the single-vote conditions. The ordered law on 3–2 items is

$$
\big(\Pr(Y=y,Z=z\mid J=2)\big)_{yz=00,01,10,11}
=\big(1-3\theta/2,\ \theta/2,\ \theta/2,\ \theta/2\big).
$$

Let $E$ indicate at least one objection on this item. Then $\Pr(E=1)=3\theta/2$, and conditional on $E=1$ the three nonzero outcomes are equally likely. Thus the 3–2 law is a mixture of its endpoint laws, indexed by $E$. Every other ordered law is affine in $\theta$, with the same mixture weights. Denote the ordered row law at $\theta=2e/3$ by $K_j^e$. Its four entries are $(M_{j0},M_{j1}/2,M_{j1}/2,M_{j2})/q_j$ evaluated at that endpoint.

1. On receipt of a request for margin $j$, draw a fresh 3–2 item and pay for $Y$. Use the channel from Proposition 1 to show a simulated first objection $Y'$ at margin $j$. Store $Y$ and $Y'$.
2. If the analyst asks for the second vote, determine $E$. When $Y=1$ it is already one. When $Y=0$ pay for $Z$ and set $E=Z$.
3. Draw the displayed $Z'$ from the conditional distribution $K_j^E(Z'\mid Y')$. A zero-probability conditioning event cannot occur. This last randomization is private and free.

Conditional on $E=e$, the actual first ballot has the 3–2 endpoint law. The channel therefore gives $Y'$ exactly the first marginal of $K_j^e$. One may imagine drawing $Z'$ in advance and keeping it hidden. The simulated ordered pair then has the correct joint law at both endpoints and hence throughout the interval. Delaying observation of $E$ and generation of $Z'$ preserves the law under outcome-dependent follow-up. The same argument applies item by item when requests are interleaved. Every displayed first vote costs one real vote, and a displayed second vote costs at most one. This proves the claim for any finite budget, including random stopping within that budget.

**Necessity for exact simulation.** Suppose the feasible values of $\theta$ at fixed $q$ contain a nontrivial interval, as they do in either convex population model whenever two values are possible. Any bounded-budget procedure using only 3–2 items has output probabilities polynomial in $\theta$. This follows by pregenerating a bounded number of independent ordered 3–2 pairs and averaging the procedure's randomization conditional on those pairs. Its probabilities remain nonnegative throughout $[0,2/3]$, where the ordered 3–2 law is valid. To match the affinely varying target probabilities on the feasible interval these polynomials must coincide everywhere. Consequently the two endpoint matrices must be nonnegative. If the feasible set is a singleton, the law can instead be simulated from $q$ alone.

Two examples separate the conditions.

* For a conditional iid mixture put $z=p(1-p)$ on $(1,2,3,4)/16$. The two weight vectors $(5,1,7,19)/32$ and $(3,7,1,21)/32$ have $q=(219,335,470)/1024$ and $\theta=709/1504,715/1504$ respectively. Indeed, $\theta=2\mathbb E[z^3]/\mathbb E[z^2]$. The first-vote theorem applies but $M_{10}(0)=q_1-q_2<0$. Universal two-vote dominance fails even within iid mixtures.
* Under finite exchangeability $q=(1,4,4)/9$ allows both $\theta=1/7$ and $2/7$. Here $q_1=q_2$ and the first-vote theorem applies. At $\theta=2/3$, the extrapolated probability of 00 at $J=0$ is $-1/3$.

## Information per expected vote

Fix an interior parameter $0<\theta<2/3$ with a local interval of possible values and the shape conditions of Proposition 2. There are two relevant 3–2 designs. In the first, observe only $Y$. In the second, observe $E$ by stopping as soon as anyone objects. In this second design the path conditional on $E$ carries no further information about $\theta$.

| Observation | Unbiased estimate of $\theta$ | Mean cost | Fisher information divided by mean cost |
| --- | --- | --- | --- |
| First vote | $Y$ | $1$ | $I_1=1/[\theta(1-\theta)]$ |
| At least one objection | $2E/3$ | $2-\theta$ | $I_2=3/[2\theta(1-3\theta/2)(2-\theta)]$ |

The second design is more informative per expected vote precisely when $\theta>(5-\sqrt{13})/6$, about 0.2324. This follows from $3\theta^2-5\theta+1<0$.

Here is a bound for arbitrary adaptive designs with a finite cap. In the simulation, a new first vote contributes $I_1$. A second vote after first support contributes the conditional information $I_0^{\rm follow}$ in a Bernoulli draw of probability $\theta/[2(1-\theta)]$. A second vote after first objection adds zero. If $N$ is the number of first votes and $D$ the number of paid follow-ups, $\mathbb E D\le (1-\theta)\mathbb E N$. The inequality follows by conditioning before each fresh first vote. Score increments have conditional mean zero, so information adds in expectation. The information of the simulated transcript is at most that of the actual queried outcomes, since its score is the conditional expectation of the latter score. Thus

$$
\frac{\mathcal I}{\mathbb E[\mathrm{cost}]}
\le \frac{I_1\mathbb E N+I_0^{\rm follow}\mathbb E D}{\mathbb E N+\mathbb E D}
\le \max(I_1,I_2).
$$

As a function of $\mathbb E D/\mathbb E N$ the middle ratio is linear-fractional on $[0,1-\theta]$. Its endpoint values are $I_1$ at zero follow-up and $I_2$ at follow-up after every first support. Costs on the left refer to the original strategy. The simulation can only decrease them. This argument permits interleaving requests and randomized follow-up.

For an unbiased estimate of $c$, differentiating its expectation and applying Cauchy–Schwarz to the score gives

$$
\mathbb E[\mathrm{cost}]\,\mathrm{Var}(\widehat c)
\ge \frac{(3q_2/5)^2}{\max(I_1,I_2)}.
$$

For a **fixed number of audited items**, the sample mean of the locally better design, rescaled as $\widehat c=q_2(1/10+3\widehat\theta/5)$, attains the bound. The second design has random cost. Under the full finite-exchangeability model with the pair shape conditions, all $\theta\in[0,2/3]$ are feasible. Always using the second design minimizes the worst-case product above among unbiased finite-cap procedures. Its product is

$$
\frac{6q_2^2}{25}\,\theta(1-3\theta/2)(2-\theta).
$$

This expression peaks at $(8-2\sqrt7)/9$, where the second design is locally optimal. That single parameter supplies a matching lower bound. This minimax statement concerns the supremum of the **product at each parameter**. It makes no assertion about minimax MSE at a fixed vote cap or about estimators allowed to introduce bias. In particular a useful zero-vote approximation may already have smaller MSE.

## A hard vote budget

The simple average of completed items can become biased when the number completed depends on their answers. With three votes available, start a new two-vote design only when at least two votes remain. A second item is sampled exactly when the first vote on the first item was an objection. The expected value of $(2/3)\overline E$ is $2\theta/3+\theta^2/2$, giving bias $-\theta(2-3\theta)/6$.

A recursive estimator avoids this bias. Fix all weights in advance. With one vote left use $T_1=Y$. With two votes left use $T_2=2E/3$, allowing one vote to go unused when the first vote is an objection. For remaining budget $k\ge 3$, do a fresh audit for $E$ and write its cost as $L=2-Y$. Use independent fresh items for the remaining budget and set

$$
T_k=a_k(2E/3)+(1-a_k)T_{k-L}.
$$

Conditional on the current path the remaining estimate has mean $\theta$ by induction. Thus $T_k$ is unbiased, its cost never exceeds $k$, and with $v=\theta(2/3-\theta)$ its variance satisfies

$$
V_1=\theta(1-\theta),\quad V_2=v,\qquad
V_k=a_k^2v+(1-a_k)^2\{\theta V_{k-1}+(1-\theta)V_{k-2}\}.
$$

For a **fixed design point** $t=2/5$, put $W_k=tV_{k-1}(t)+(1-t)V_{k-2}(t)$ and use $a_k=W_k/[W_k+t(2/3-t)]$. These weights minimize the variance at $t$ by induction within this recursive family with the specified base cases. They remain unbiased away from $t$. They need no outcomes from the test population. At $t=2/5$, $a_3=7/11$, $a_4=47/102$ and $V_8(t)\approx0.023219118$.

For the conditional flip rate the same recursion uses $T_k/2$, with base values $Y/2$ and $E/3$. Divide every model variance by four and use the identical weights. The design point for $\beta$ is $1/5$. The information lower bound for expected cost times flip-rate variance is $1/[4\max(I_1,I_2)]$. At $\theta=2/5$, the two expected-cost designs have variance products $3/50$ and $16/375$ respectively, so the latter saves $13/45$ of the expected votes at equal variance when the required item counts are integral.

The model identities are essential. Under a workforce shift the first-vote rate and two-thirds of the probability of at least one objection can differ. Then the displayed variance recursion misses the dependence between the current observation and the mean of the remaining estimate. For archival experiments use the actual 3–2 branch probabilities of $Y=1$, $(Y,Z)=(0,1)$ and $(Y,Z)=(0,0)$, propagating both moments conditionally on each branch before comparing with the full-archive $c$. Report the bias alongside any reduction in cost.

## Independent checks

Run **python3 -B theory/audit_dominance.py** from the project root. The standard-library script counts labelled votes and uses exact fractions throughout. It verifies the adjacent-count identity on every fixed total for odd sizes 3 through 13, the seven-vote matrix on all 128 strings, both endpoint criteria on a rational grid, all four follow-up rules at every margin, the information comparisons, four counterexamples, and the three-vote stopping bias. It also enumerates 2,550 paths across budgets one through eight to compare the recursive mean and variance with the actual terminal estimates. These checks require no project data and write no files.
