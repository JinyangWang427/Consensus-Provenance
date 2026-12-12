# Screening a prefix with no correct responses

This diagnostic requires immediate binary grades for each generated slot. It targets the fixed-panel score in [the main proof](proof.md), including uniform averaging across tied winning classes and within each class. The rule, horizon, and cost convention are fixed in [the diagnostic protocol](screen_protocol.md).

Fix $7\le L<K$ and uniformly permute the $K$ slots of a prompt. Invalid slots consume budget, always have grade zero, and cannot win. Apply veto 3 through slot $L$ inclusive. At the first hit return the first observed grade of the hit class. If there was no hit and every grade through $L$ is zero, return zero. In all other cases complete the panel and apply the correction below. A veto hit takes precedence at slot $L$.

## Exact bias correction

Let $p_i$ be the probability of first hitting class $i$ by $L$, $N$ the event of no such hit, $H=\Pr(N)$, $s=\Pr(N,\text{all first }L\text{ grades zero})$ and $q=H-s$ the completion probability. Write $Y$ for the full score and $\mu_i$ for the fraction of correct slots in class $i$. Veto uses only class labels, so conditional on hitting $i$ the representative has mean $\mu_i$ even when members disagree. The subsequent grade screen never modifies a hit. Consequently

$$
a=\sum_i p_i\mu_i,\qquad b=a-(1-q)Y,\qquad
R=a(1-Y)^2+(1-q-a)Y^2 .
$$

Here $b$ and $R$ are the first two moments of error restricted to early exits, including their probability. For $q>0$, returning $c=Y-b/q$ on every completed path gives mean $Y$ and variance $R+b^2/q$. Among estimators unbiased on this panel that preserve the specified early outputs, any variation around $c$ on completed paths adds conditional variance multiplied by $q$. Only completed paths need to compute these quantities.

## When completion is impossible

Let $\mu_*=\max_i\mu_i$, or zero for an all-invalid panel. We first establish the quantitative bound

$$
q\ \ge\ H\,\mu_* L/K.
$$

Fix any valid class of size $m$ and let $B$ be its count in the first $L$ slots. Conditional on $N$ it appears at least once with probability at least $L/K$ whenever $H>0$. If $B=0$ is impossible this holds directly. Otherwise couple a prefix conditional on $B=0$ to one conditional on $B=1$. Remove the final slot of the former, then insert a uniform member of the chosen class at a uniform position. The result has the required conditional law. The new singleton cannot hit. At every subsequent draw of another class the other counts are unchanged relative to their original order, and the added competitor can only make a hit harder. Thus $\Pr(N\mid B=1)\ge\Pr(N\mid B=0)$. The hypergeometric ratio

$$
\Pr(B=1)/\Pr(B=0)=mL/(K-m-L+1)\ \ge\ L/(K-L)
$$

gives the claim after conditioning on $N$. Given the class sequence, the first observed member has mean grade $\mu_i$. Applying this to a class attaining $\mu_*$ proves the bound.

If $q=0$, either every grade is zero or $H=0$. In the first case all early values and $Y$ are zero. In the second case two different classes cannot each have three slots, since a prefix alternating three of each would prevent a hit and permanently engage the veto. A hit requires three slots of one class, so exactly one class can hit and it is the unique full winner. Its first representative has mean $Y$. Thus $b=0$ whenever $q=0$ and no division is needed. In this case the variance is $R$.

Unbiasedness concerns repeated random orders. A single observed prefix need not determine the full score. For instance, a panel with all slots in one class can exit at three identical positive grades whether all later grades are positive or all are zero. The two full scores are respectively one and $3/K$.

## Size of the correction at 32 slots

At $K=32$, let $w$ be the probability of an early class hit outside the final winning set. Truncating veto at $L$ decreases or preserves $w$ and increases or preserves the no-hit probability relative to veto through slot 31. Hence $w\le \rho H$ for $\rho=3197/6300$ by the [exact histogram bound](../results/maj/worst.json). The final winners have equal hit probabilities because their sizes match. Writing $z$ for the hit-weighted mean grade of all other classes, or zero if $w=0$, gives $b=w(z-Y)-sY$. Both $z$ and $Y$ lie in $[0,\mu_*]$. For $q>0$ this implies

$$
\frac{|b|}{q}\le(1+\rho)K/L-\mu_*,
\qquad
-\rho K/L\le c=\frac{(H+w)Y-wz}{q}\le(1+\rho)K/L .
$$

For $L=16$ the completed score lies between $-1.015$ and $3.015$. These are conservative bounds. The earlier confidence intervals use different early events and cannot be applied unchanged.

## Computing costs and screening probabilities

Suppose $K_0$ slots have grade zero. The screen probability $s$ is $\binom{K_0}{L}/\binom KL$ times the probability that a random length-$L$ prefix from just these zero-grade slots survives veto. If $K_0<L$, set $s=0$. Survival and zero grades need not be independent.

For each marked slot, additional nonpayment due to screening requires both that it falls after $L$ and that the remaining prefix screens out. This probability is $(K-L)/K$ times the screen probability recomputed after removing that slot from the population. Add it to the nonpayment probability from veto alone, as these events are disjoint. Multiplying each inclusion probability by its own token count handles grade-dependent lengths. The [implementation](screen.py) checks small permutations against the callback, including abstentions, mixed grades and unequal costs. Grading overhead and uncertainty across new generations are outside these calculations.
