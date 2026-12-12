# Cost and variance when a random rule is used

We use the notation in [the proof](proof.md). For question $i$ and rule $j$, $e_{ij}$ is the chance to exit early, $b_{ij}$ and $R_{ij}$ are the first and second moments of $(Z-Y)1_E$ under random slot order. They include the zero residual on natural completions. $c_{ij}$ is the mean token cost if we follow that rule without an audit, and $T_i$ is the full cost. Costs use the observed tokens of the actual slots, so the calculation allows correlation between length and vote.

For an independent assignment to a rule with mass $w_j$ and its voluntary audit rate $r_j$, put $x_j=w_j(1-r_j)$. Equivalently choose the full policy with probability $a=1-\sum x_j$ and the raw rules with the remaining masses. Let $B_i=\sum b_{ij}x_j$ and $q_i=1-\sum e_{ij}x_j$. Conditional on each completed panel the pooled rule emits $Y_i-B_i/q_i$. All its inputs are computable after paying for the full panel. The early score remains unchanged.

## Which source of variance did the estimator remove?

For the same acquisition schedule, the three unbiased reference variances and our variance are

$$
\begin{aligned}
V_{I,i}&=\sum_j w_j(1-r_j)R_{ij}/r_j,\\
V_{S,i}&=\sum_j x_jR_{ij}+\sum_j w_j(1-r_j)^2 b_{ij}^2/r_j,\\
V_{A,i}&=\sum_j x_jR_{ij}+B_i^2/a,\\
V_{P,i}&=\sum_j x_jR_{ij}+B_i^2/q_i .
\end{aligned}
$$

$I$ is the ordinary inverse probability residual. $S$ conditions on the unordered panel when a voluntary audit occurs, retaining the rule label. $A$ additionally discards the label on those audits. $P$ uses all paid completions, including natural ones. For $A$, choose the full arm with probability $a$ and output $Y_i-B_i/a$ on that arm only. Otherwise give the raw rule's output. The [post hoc comparison](combined.py) evaluates $A$ by replacing the vector of exit probabilities with ones only inside the denominator. This transformation is for variance optimization. Calling the pooled scoring API with those weights still computes $P$.

The inequality $V_I\ge V_S$ follows from $b_{ij}^2\le R_{ij}$. The gap $V_S-V_A$ is the sum over $j$ of $w_j r_j((1-r_j)b_{ij}/r_j-B_i/a)^2$. The remaining gain is $B_i^2(1/a-1/q_i)\ge0$, because every voluntary audit completes and some other paths complete naturally. Equalities are possible. These comparisons require positive denominators. The deterministic case of the main proof separately allows $a=0$ when an early error can be corrected.

This is a variance comparison for fixed early scores. Altering those scores, accepting bias or observing side features changes the comparison. In particular an exact answer-selection rule and a benchmark-score estimator have different outputs.

## Selecting a mixture

The fitted policy minimizes

$$
1-s^\top x,\quad s_j=\frac{\sum_i(T_i-c_{ij})}{\sum_i T_i},
\qquad x\ge0,\quad \boldsymbol{1}^\top x\le0.999
$$

under a limit on the mean of $V_{P,i}$. The objective is a fraction of full completion cost. If the intended root MSE is $\epsilon$ for $N$ independent questions, the constraint is $\overline V\le N\epsilon^2$. If $m$ questions are fully scored for calibration and included in that same benchmark, the remaining $N-m$ must satisfy $\overline V\le N^2\epsilon^2/(N-m)$. The training constraint uses an empirical mean on the calibration subset. It does not guarantee that the unseen questions meet this target. Calibration choices are independent of their slot orders. Conditional on each split the score remains unbiased regardless of whether it meets the target.

The perspective $B^2/q$ is convex for $q>0$, with supporting hyperplanes $2zB-z^2q$ indexed by $z\in\mathbb R$. The maximizing $z$ is $B/q$. The solver in [mixture.py](mixture.py) uses this gradient in SciPy SLSQP. A numerical certificate follows from linearizing the variance at a feasible point. Every feasible $y$ must satisfy
$g^\top y\le L-\overline V(x)+g^\top x=h$, where $g$ is the gradient and $L$ is the limit. For any $\lambda\ge0$ the best attainable saving is bounded above by

$$
\lambda h+0.999\max(0,\max_j(s_j-\lambda g_j)).
$$

The code considers zero and the intersections of all pairs of lines. Subtracting the attained saving yields the reported numerical cost gap. The independent check enumerates vertices of the linear relaxation. The bounds use floating point and cover only the specified menu.

For $S$ with one rule, write $R$ and $H$ for the mean second moment and mean squared bias. Its variance constraint uses
$H/r+R-2H+(H-R)r$. For $I$, set $H=R$. At a fixed Lagrange multiplier, optimizing the rate for each rule is a one-dimensional convex problem. Taking the least penalized arm and varying the multiplier gives a mixture of at most two policies. The fitted rates lie in $[0.001,1]$. The separate exploratory frontier uses $[10^{-7},1]$ and verifies its supporting line with a finite linear program. No algorithm is given the unknown correctness distribution of a test question as an input.

## Reading the saved numbers

The calibration field in [frozen.json](../results/maj/frozen.json) uses the size of the calibration dataset, 726. Its training limit is $483(0.0045)^2$, corresponding to a 0.45-point prediction for the 483 new questions. In [transfer.json](../results/maj/transfer.json) the reported errors use the actual number of questions in each evaluation. A policy selected in hindsight on the test data only quantifies headroom. The frozen policies and randomized calibration splits are reported separately.
