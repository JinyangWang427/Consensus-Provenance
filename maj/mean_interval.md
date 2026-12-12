# An observable interval using three grades, with no voluntary audits

Fix $K=32$, veto 3, the tilt magnitude one, and a level $\alpha$ before observing any sampled order. The target is the average full-panel grade over a fixed collection of prompts. Each prompt's slots are independently permuted. Classes may contain both correct and incorrect grades. This exploratory extension changes the early score in [the main proof](proof.md). Its token cost is unchanged, assuming that obtaining grades for already generated slots is free.

On a hit use the fraction of positive grades in the first three observed slots of the winning class. Call this score $Z$. Since the rule uses only classes, those three are a uniform sample without replacement within that class, conditional on the class sequence. Thus the early bias contribution $b$ and completed score $c=Y-b/q$ are unchanged, where $q$ denotes the probability of no hit before slot 32. If $q=0$, $b=0$ by the veto argument and the completed score is never used. Write $X$ for the emitted score.

## A penalty computed from the three visible grades

For sign $\sigma=+1$, let $j$ count positive grades in the three slots. For $\sigma=-1$, count negative grades instead. Define

$$
(\phi_0,\phi_1,\phi_2,\phi_3)=(1,4/3,2\exp(1)/3,\exp(1)),\qquad
P_\sigma=j/3-\log\phi_j .
$$

The penalties are nonnegative and vanish if all three grades agree. For a hit class with $M$ slots and fraction $t$ of the specified sign, the following bound holds even with conflicting grades,

$$
\mathbb E[\phi_j\mid\text{hit class and class sequence}]\le\exp(t).
$$

To prove it, first use a binomial count with three independent draws. Its expectation of $\phi_j$ is the degree-three Bernstein polynomial with coefficients $\phi_j$. Its endpoint values and first derivatives agree with those of $\exp(t)$. The cubic Hermite interpolation remainder is $\exp(\xi)t^2(1-t)^2/24\ge0$ for some $\xi\in[0,1]$. This follows by subtracting a multiple of $u^2(1-u)^2$ from the interpolation error so it also vanishes at $u=t$ and applying Rolle's theorem four times.

For sampling without replacement the same expectation is

$$
1+3t\Delta\phi_0+
3\Delta^2\phi_0\frac{(Mt)_{\underline 2}}{(M)_{\underline 2}}+
\Delta^3\phi_0\frac{(Mt)_{\underline 3}}{(M)_{\underline 3}},
$$

where $\Delta$ is the forward difference and the factorials are falling. The last two coefficients have positive differences $(2\exp(1)-5)/3$ and $3-\exp(1)$. Their moment ratios are bounded by $t^2,t^3$. This proves the bound by comparison with the binomial calculation.

## Why the completion correction exists

For each sign put $A_\sigma=\mathbb E[\mathbf 1_E\exp(\sigma(Z-Y)-P_\sigma)]$, including the probability of an early hit. At completion this can be evaluated using the exact hit probability of each class from [the permutation recurrence](score.py) and the hypergeometric law of its first three grades.

Write $a$ for the total probability of hitting a final winning class and $w$ for the probability of hitting any other class. For the positive sign, the preceding lemma bounds a class's conditional moment by $\exp(\mu_i-Y)$, where $\mu_i$ is its full mean grade. The negative sign follows by complementing grades. For $-1\le x\le1$ use $\exp(x)\le1+(\exp(1)-1)\max(x,0)$. A unique final winner contributes zero positive deviation. When several classes tie they have equal hit probabilities. Their mean positive deviation is at most $Y(1-Y)\le1/4$, since $(\mu_i-Y)_+\le\mu_i(1-Y)$. Thus

$$
A_\sigma\le1-q+(\exp(1)-1)\left(w+\mathbf 1_{\{\text{tie}\}}a/4\right).
$$

The [histogram certificate](interval.py) checks with exact fractions that the term in parentheses never exceeds $(3197/6300)q$ across all 43,820 possible histograms including abstentions. As $(\exp(1)-1)3197/6300<1$, $A_\sigma<1$ whenever $q>0$. When $q=0$ we only need $A_\sigma\le1$.

On an observed completion replace the early penalty by

$$
P_\sigma=\max\left(0,\ \sigma(c-Y)+\log\frac{q}{1-A_\sigma}\right).
$$

The maximum is useful because including an early penalty can make the second argument negative. It ensures nonnegative radii. The resulting moment satisfies $\mathbb E\exp(\sigma(X-Y)-P_\sigma)\le1$. On multiplying over independent prompts, Markov's inequality and a union bound give coverage at least $1-\alpha$ for

$$
\left[
\overline X-\frac{\log(2/\alpha)+\sum_i P_{i,+}}{n},
\quad
\overline X+\frac{\log(2/\alpha)+\sum_i P_{i,-}}{n}
\right].
$$

Only visible grades enter an early penalty. All uses of full scores and class frequencies in the live procedure occur on completed paths. The guarantee is pointwise for a fixed procedure and benchmark. Choosing a favorable procedure on the same reveal orders, or generalizing to fresh generations, requires separate analysis.

## Reproduction

Run **python3 -B maj/mean_interval.py --data data/maj --out results/maj/mean_interval.json**. The [results](../results/maj/mean_interval.json) give expected widths integrated over the four possible early grade counts and completion, with logarithms evaluated numerically. A separate 5,000-draw diagnostic samples those same terminal events. The callback test uses one independently shuffled stream per prompt, and additional small examples enumerate valid orders with and without a final valid slot. No within-class agreement check is used to select a procedure.
