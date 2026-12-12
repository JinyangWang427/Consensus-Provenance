# Auditing a majority after any odd number of votes

Take $n=2m+1\ge1$ original votes and two possible additional votes. Among all populations satisfying the model below, the minimax problem for the **conditional probability of overturning the closest majority** is the same for every $n$. In particular, at an RMSE target of 2.5 percentage points the minimum hard budget is 54 added votes over two rounds, or 65 for a single round. These counts exploit free access to fresh close records. They do not count the $n$ original votes.

For the **unconditional** overturn probability, an independent result applies. If each audit must buy two votes, the exact minimax MSE with $L$ audits is $1/[4(n+2)^2(\sqrt L+1)^2]$. Uniformly selected records attain it. The statistic uses a parity of the final minority count and a correction from the known original histogram.

## Experiment and observables

Let $N=n+2$. The $N$ binary votes within a record have a joint law invariant under all permutations. No independence within a record is required. Let $J$ be the original minority count and $I$ the final minority count. Write $Y,Z$ for the two indicators of disagreement with the original majority. The available information consists of the known population histogram $q_j=\Pr(J=j)$, the margin of a sampled record, and the paid responses. The analyst may obtain fresh independent records conditional on any positive-mass margin, at no search cost. A first vote costs one. A second response on that record costs one more. An audit can interleave queries on separate records under a hard cap on cost. No text, identities or scores are observed.

Only $J=m$ allows the majority to flip. Write $\beta=\Pr(11\mid J=m)$ when $q_m>0$, and $U=\Pr(J=m,11)=q_m\beta$. The principal conditional result takes a supremum over *all* eligible histograms and populations, allowing the analyst to use the observed $q$. A particular fixed histogram can yield a smaller risk.

Put $\pi_i=\Pr(I=i)$, $h_i=\pi_i/\binom Ni$ for $0\le i\le m+1$ and $h_{m+2}=h_{m+1}$. Permutation symmetry gives the joint row of $J=j$ and the ordered responses $00,01,10,11$ as

$$
M_j=\binom nj (h_j,h_{j+1},h_{j+1},h_{j+2}).
$$

Indeed, orient the strings by the original winner. Each ordered response pattern fixes the final minority count to the smaller of $j+Y+Z$ and $N-j-Y-Z$. There are $\binom nj$ original placements for either orientation. Summing the two orientation masses gives $\pi_i$ even when the original binary labels have different overall frequencies. Conversely any nonnegative normalized $\pi$ is realized by placing its specified minority uniformly.

In particular $U=\binom nm h_{m+1}$. Conditional on $J=m$ the ordered row is

$$
K(p)=(1-p,p/3,p/3,p/3),\qquad p=3\beta \in [0,1].
$$

If the first vote disagrees, the second is a fair coin and adds no information about $p$. Otherwise, purchasing the second response determines whether any disagreement occurred.

## A common least-favorable subfamily

Set $D=N\binom nm$, and let $e_i=1$ when $m+1-i$ is even and $0$ otherwise. For $p\in[0,1]$ define

$$
\pi_i^*(p)=\frac{\binom Ni(N-2i)}D
\big[e_i p+(1-e_i)(1-p)\big].
$$

For $j<m$ put $d=n-2j\ge3$. The three weights $N-2(j+k)$ for $k=0,1,2$ equal $d+2,d,d-2$. Substitution in the four-cell formula gives a histogram independent of $p$,

$$
q_j^*=\frac{2\binom nj(n-2j)}D\quad(j<m),\qquad q_m^*=\frac{3}{N}.
$$

The closest row has a separate coefficient because the last entry reflects to $h_{m+1}$. To see normalization, telescope $(n-2j)\binom nj=n[\binom{n-1}j-\binom{n-1}{j-1}]$. Then $\sum_{j<m}(n-2j)\binom nj=m\binom nm$ and the row masses sum to one. Each unit of $\pi$ contributes one unit to the row sum, proving normalization of the original construction. At $n=5$ these expressions yield $(1,3,3)/7$ and the four masses $((1-p)/10,p/2,9(1-p)/10,p/2)$. Across this whole subfamily, $U=p/N$.

**Simulating any margin on this family.** For $j<m$, at endpoint $p=e_j$ the ordered conditional row is

$$
\left((d+2)/(2d),0,0,(d-2)/(2d)\right),
$$

and at the other endpoint it is $(0,1/2,1/2,0)$. Call the corresponding first-vote probabilities of objection $r_0,r_1$ indexed by $p=0,1$. They are $1/2$ and $1/2-1/d$ in some order.

1. Request a fresh closest record and observe $Y$. Show the analyst a response $Y'$ with probability of objection $r_0$ if $Y=0$ and $(3r_1-r_0)/2$ if $Y=1$. The latter is either $1/2+1/(2d)$ or $1/2-3/(2d)$, both valid.
2. If a follow-up is requested, obtain $E=\max(Y,Z)$ by buying $Z$ only when $Y=0$. Return $Z'=Y'$ if $E=e_j$ and $Z'=1-Y'$ otherwise. A request for the closest margin can simply use its own votes.

Under $K(p)$, $E$ is Bernoulli with probability $p$. Given $E=0$, $Y=0$ surely. Given $E=1$, $Y=1$ with probability $2/3$. Thus $Y'$ has the correct first marginal conditional on either endpoint, and the second step supplies exactly the associated endpoint pair. The full joint row follows by mixing. Potential outcomes may be drawn in advance and hidden until asked, so the simulation also works under selective follow-up.

Independent randomization per fresh record preserves the transcript of an interleaved strategy and uses at most its cost on each path. If the original strategy preassigns both votes, the simulator may preassign both and ignore unneeded answers. Batch schedules are preserved because all first requests can be issued in the original batch and all requested follow-ups in their own batch. One can also buy and ignore unneeded responses to keep predetermined batch sizes.

**Minimax equivalence.** For any loss depending only on the reported action and $p$, a strategy using only $K(p)$ works at all eligible $q$. Conversely, a strategy for the general problem can be run on $q^*$ using only $K(p)$ by the simulation. The two inequalities give identical minimax values for any hard budget, including fixed allocations and a limit on the number of rounds. This transfers the exact [budget certificate](flip_certificate.md) and [two-round check](flip_batches.py) to all odd $n$ without reoptimizing priors. With no paid responses the conditional worst-case RMSE is $1/6$ by the indistinguishable endpoints and their midpoint.

## What a particular histogram identifies

The coefficient of $U$ in each row of the full minority distribution is known explicitly. Let $C=\binom nm$. Set $b_{m+1}=0$, $b_m=q_m/C$, then solve downwards for

$$
b_j=\frac{q_j}{\binom nj}-2b_{j+1}-b_{j+2}\quad(j<m).
$$

Solving the same triangular system with $h_{m+1}=U/C$ gives

$$
\pi_i=A_i+B_iU,\qquad A_i=\binom Ni b_i,\qquad
B_i=(-1)^{m+1-i}(N-2i)\binom Ni/C.
$$

The formula follows by substitution, starting with coefficients $1/C$ and $-3/C$ for $h_{m+1}$ and $h_m$. For normalized nonnegative $q$, the exact feasible interval for $U$ is

$$
\ell=\max_{i:B_i>0}(-A_i/B_i),\qquad
u=\min_{i:B_i<0}(-A_i/B_i).
$$

If $\ell>u$ the supplied histogram is infeasible. Otherwise all points in $[\ell,u]$ give nonnegative masses with the required row sums. These are statements about population frequencies. Sampling noise in empirical proportions can produce an infeasible histogram.

The derivative vector satisfies $B=N(\pi^*(1)-\pi^*(0))$. For $\ell<u$, write $R_i=\min(\pi_i(\ell),\pi_i(u))$. Then

$$
\pi(U)=R+\alpha\,\pi^*\left(\frac{U-\ell}{u-\ell}\right),\qquad
\alpha=N(u-\ell).
$$

This holds coordinate by coordinate because the endpoint distributions have disjoint supports in the starred family. Hence $\alpha\le1$ and the interval width is at most $1/N$, attained only at $q^*$. The midpoint has worst-case RMSE $1/(2N)$ across histograms without any paid responses, which the two starred endpoints show is optimal.

When $q_m>0$ and the full range $0\le p\le1$ is feasible at that histogram, the displayed mixture uses the actual $p$. For each requested $j$, choose the starred component with known probability $\alpha q_j^*/q_j$ and otherwise simulate the fixed residue using private randomness. On the starred component use the closest-record simulation above. This proves dominance for that particular histogram. Conversely, if the achievable range of $p$ has positive length, any bounded strategy using only close records produces output probabilities polynomial in $p$ by summing over pregenerated close records. Matching every ordered row on the achievable interval therefore forces those affine rows to remain nonnegative on all of $[0,1]$. By the inversion, this requires both endpoints to be feasible. A singleton range needs no observations.

## Uniform random pairs suffice for the unconditional target

Suppose a complete pair must be bought on each audited record. Let $H=e_I$. For a closest margin this equals the event of at least one objection. On any other margin it equals $e_J$ when the two answers match and $1-e_J$ when they differ. This uses only the observed margin and paid votes.

Set $c(q)=\sum_{i:e_i=1} A_i$. Since the two starred endpoints put all mass on opposite parities, the derivative identity yields

$$
\Pr(H=1)=c(q)+N U.
$$

For $L\ge1$ independent items drawn according to the original histogram, let $K$ count those with $H=1$ and use

$$
\widehat U=\frac{1}{N}\left(\frac{K+\sqrt L/2}{L+\sqrt L}-c(q)\right).
$$

For any binomial probability $t$, the squared bias and variance of the fraction inside the parentheses sum to $[L(t-1/2)^2+Lt(1-t)]/(L+\sqrt L)^2$. Thus the MSE for $U$ is $1/[4N^2(\sqrt L+1)^2]$. Clipping to $[\ell,u]$ can only help. On $q^*$, $U=p/N$ and each complete ordered pair from any margin is a randomization of one Bernoulli observation with success probability $p$. Even adaptively selecting the next margin cannot improve on $L$ such observations. Under a symmetric Beta prior with both shape parameters $\sqrt L/2$, the displayed estimator on that subfamily is the posterior mean and has constant risk. The Bayes lower bound proves the claimed exact minimax value. At $L=0$ use the earlier midpoint rule.

For a positive-width interval all $q_j$ are positive. The same calculation conditional on margin $j$ has slope $N q_j^*/q_j$ in $U$, by differentiating the joint row. Sampling the margin minimizing $q_j/q_j^*$ and correcting by its own intercept and slope reduces the unprojected risk by the factor $\min_j(q_j/q_j^*)^2\le1$ at that $q$. This does not assert optimality at every fixed histogram.

## Checks and scope

Run **python3 -B theory/odd_flip.py**. The script independently enumerates all 43,688 labelled strings at odd original sizes from 1 to 13. It checks the endpoint channels at 18 odd sizes through 101 and verifies 134 population inversions, the interval decomposition, and the parity identities using exact fractions.

The target is a population rate. Reusing a realized finite release, observing features, changing the rater distribution, or replacing the exact histogram by an estimate changes the experiment. In particular, exchangeability of the $N$ positions, access to independent conditional draws, and the binary outcome space are essential to the stated guarantees. No theorem here implies empirical dominance over a well-calibrated predictor on a selected archive.
