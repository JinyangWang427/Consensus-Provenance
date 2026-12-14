# Novelty audit for fixed-pool voting scores

**Scope, 14 December 2026.** We checked the claims in [the method](paper/method.tex) against sequential sampling, unbiased risk estimation, randomized querying, and LLM evaluation. Searches covered Murthy estimation, Rao–Blackwellization after stopping, randomized continuation, covariance penalties, paired risk differences, and early stopping for self-consistency and maj@k. This targeted search cannot establish priority.

**Defensible claim.** For a prespecified vote rule, count the alternative orders of a completed question to correct a fixed plurality score. The mathematical work lies in proving that the rule admits this correction without a separate audit, computing the correction in the presence of ties and abstentions, and identifying the observable cost of unbiasedness. The evidence includes a reversal between [PRICE](transfer_results.md) and [SuperGPQA](holdout.md).

## Where earlier work overlaps

| Prior result | Implication for this paper |
|---|---|
| [Murthy (1957)](https://www.jstor.org/stable/25048358) and [Salehi and Seber (2001)](https://doi.org/10.1111/1467-842X.00174) average over sampling orders, including sequential sampling, for design-unbiased estimation of totals or means. | Averaging away order information has classical precedent. Proposition 1 uses conditional variance decomposition with fixed early scores. Its optimality is per question and conditional on the observation schedule. |
| [Jung and Kim (2004)](https://doi.org/10.1002/sim.1653) condition an unbiased first-stage binomial estimate on stopping stage and response count. | This gives a close special case. If the full score $Y$ is the binary mean and $Z$ the first-stage mean, then $E[Z \mid \text{pool}]=Y$. The adjusted completion score $(Y-E[Z1_E])/q$ equals $E[Z\mid E^c,\text{pool}]$ for $q>0$. A prefix winner grade has no such general mean identity. |
| [Prescott and Baker (2020)](https://doi.org/10.1137/18M1229742) use probabilistic continuation and signed weights in multifidelity simulation. [PPAT](https://arxiv.org/abs/2607.08347) uses prediction-assisted active testing, including the alternative estimator in Appendix D.4, Eq. 23. | Inverse-probability correction and residualization are established. The [PPAT comparison](ppat.md) adapts both Eqs. 9 and 23. Our fixed rule can stop irrevocably on some prefixes because the relevant support condition is over alternative orders of a complete pool. |
| [Adaptive Consistency](https://aclanthology.org/2023.emnlp-main.761/) and [F2R](https://arxiv.org/abs/2612.08857) select a per-question answer. [Plurality-U](https://arxiv.org/abs/2610.25752) averages fixed-size subset votes given existing class counts. | A cheap answer can change the expected full-vote score. Computing a subset average from retained counts and scoring paths with unrevealed votes solve different observation problems. |
| [HARP](https://arxiv.org/abs/2610.07362) handles censored events under a hard budget. [Adaptive generation depth](https://arxiv.org/abs/2612.17256) studies paired sequential tests. A [CSFAI talk, p. 7](https://statfoundations-ai.github.io/program/CSFAI_2026_Talk_Abstract_Booklet.pdf#page=7) describes joint randomized agent-task selection and stopping. | Avoid claims of introducing unbiased early stopping to AI evaluation. Our guarantee is conditional on fixed pools and covers expected generation costs. The talk comparison is limited to its abstract. |

## The risk diagnostic is a covariance correction

[Mallows](https://doi.org/10.1080/00401706.1973.10489103), [Stein](https://doi.org/10.1214/aos/1176345632) and [Efron](https://doi.org/10.1198/016214504000000692) give the broader risk-estimation context. The closest identity is [Li and Ignatiadis (ICML 2025), Theorem B.1, Eq. 22](https://raw.githubusercontent.com/mlresearch/v267/main/assets/li25ak/li25ak.pdf#page=16). Let $X$ be the adjusted mean, $A$ the raw mean and $d_i=A_i-T_i$ the observed difference for question $i$. Subtracting the endpoints of their correlation-aware unbiased risk estimate gives

$$
(A-X)^2-2\{\operatorname{Var}(X)-\operatorname{Cov}(X,A)\}.
$$

Their theorem uses known second moments. [Appendix C.3](https://proceedings.mlr.press/v267/li25ak.html) considers estimating these moments in their setting. Here $(T_i-Y_i)d_i=-d_i^2$ on every path. Independent question-level randomness and $E[T_i]=Y_i$ imply $\operatorname{Var}(X)-\operatorname{Cov}(X,A)=\sum_i E[d_i^2]/n^2$. We can estimate this entire penalty using only paid observations in one run. This is the specific step to emphasize in Proposition 3.

## A worst-case query obstruction

The following argument uses the decision-tree technique in [Kaniewski, Lee and de Wolf, §3](https://arxiv.org/abs/1411.7280). Their model uses nonnegative outputs. The cancellation argument here also permits integrable signed estimates.

For $K\ge3$, let slot $i$ contain the common correct answer A when $x_i=1$, and its own distinct wrong answer $B_i$ otherwise. All answers are valid and fees constant. An estimator that always stops before $K$ reads cannot be unbiased on this family. Fix its random bits and reveal order. Every leaf leaves at least one bit unobserved. Flipping that bit pairs equal leaf outputs with opposite signs in $\sum_x(-1)^{|x|}T(x)$. Thus the alternating sum vanishes, also after averaging over randomization. Yet the true score for $h=|x|$ is zero at $h=0$, $1/K$ at $h=1$, and one for $h\ge2$. Its alternating sum is $K-2$. Some pool must admit a full read with positive probability. This is a worst-case depth result and imposes no positive universal lower bound on the expected fraction of completions.

## Boundaries to retain

- On three correct A and two incorrect B votes, F2R always exits early and returns A with probability 0.7. No terminal correction can preserve those early outputs and attain mean one.
- With two identical questions and one shared coin, let both raw scores be zero on early exit and one on completion, each with probability one half. Both targets are one and each adjusted completion returns two. The actual raw-minus-adjusted MSE is $-1/2$, while the proposed diagnostic vanishes identically. Independent orders alone do not suffice if random audit decisions are shared.
- The [sign experiment](../results/maj/gain.json) assesses a noisy diagnostic. Selecting a scoring rule on the same observations can introduce bias. The estimated sign underperforms the retrospective majority sign on all three sources.
