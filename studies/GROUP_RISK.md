# Hellinger risk when every observation is read out

## What balanced grouping buys

The primary protocol takes a random permutation of all $n$ observations and partitions it into groups of $g$, where $g$ divides $n$. Each shot returns all $g$ output labels. Repeat this for $e$ independent permutations and independent measurements. The resulting total of $en$ input labels and $en$ output labels is the resource budget. The comparison protocol draws each input label independently from the empirical law with replacement, with the same budget. Every measurement is included in both schemes.

For a single balanced pass, any product law of independent Bernoulli bits is preserved exactly in distribution. The inputs have constant probability within each vector of column totals and the unitary preserves these totals. On averaging over the original observations and the random permutation, distinct groups are independent. The entire output sequence has the original product law. With no empirical bypass, the estimator therefore has exactly the empirical histogram's Hellinger risk on this family for any $n$ divisible by $g$. Repeated passes share the original data and cannot be counted as new observations.

## Local calculation

Fix group size $g$, number of grid cells $D$, and positive integer pass count $e$. Put $h=D-1$. Let $F$ have the $h$ nonconstant Walsh sign columns with $F^T F=D I$. At uniformity write $X_i$ and $Y_i$ for the input and output labels of one shot and use the column vectors

$$
L=g^{-1/2}\sum_{i=1}^g F(X_i)^T,\qquad
Z=g^{-1/2}\sum_{i=1}^g F(Y_i)^T .
$$

Here $F(x)$ denotes one row of $F$. A unitary followed by measurement preserves the uniform joint law, as do the dephased and random-permutation controls. Thus $\mathbb E LL^T=\mathbb E ZZ^T=I$. The cross-moment $R=\mathbb E Z L^T$ is the linear response of the expected pooled Walsh vector. This follows by differentiating the product of $g$ perturbed input probabilities. It is a contraction by Cauchy–Schwarz. Exact conservation of all column counts makes $R$ act as the identity on each single-bit direction. For the classical conditional expectation of the readout replace $Z$ with $\bar Z=\mathbb E[Z\mid X_1,\ldots,X_g]$. Its response is the same $R$, and $V=\mathbb E\bar Z\bar Z^T\preceq I$. For measured counts let $V=I$.

Consider local data-generating laws
$$
p_{n,z}=D^{-1}(\mathbf 1+Fz/\sqrt n),\qquad
\mathbb E z=0,\qquad \mathbb E zz^T=\tau^2 I_h,
$$
with a bounded random direction $z$. Set $A=(1-\lambda)I+\lambda R$ for active weight $\lambda$. The two risks obey

$$
\lim_{n\to\infty}8n\,\mathbb E H^2 =
\tau^2\|A-I\|_F^2+\|A\|_F^2+
\frac{\lambda^2}{e}
\begin{cases}
\operatorname{tr}V-\|R\|_F^2 & \text{balanced passes},\\
\operatorname{tr}V & \text{independent resampling}.
\end{cases}
$$

Here $n$ increases through multiples of $g$. The identity is for fixed settings in a local experiment. It is not a uniform asymptotic statement for arbitrary growth of $D$ or $g$.

### Why the noise terms differ

Conditional on the observations, the mean active statistic from one balanced pass averages the symmetrized kernel over distinct training indices. Its linear projection is $R$ acting on the empirical fluctuation. For example, expand the averaged kernel by selecting one distinguished observation and averaging over the other $g-1$. Adding over the $g$ possible positions gives exactly the derivative above. The higher-order centered remainder has variance $O(n^{-2})$ because two distinct tuple contributions then have zero covariance unless they share at least two observations. With replacement, repeated-index terms change the conditional mean by $O(1/n)$ at fixed $g$.

For one balanced pass *unconditionally*, the normalized output covariance tends to $V$ because the groups use disjoint original observations. The covariance of its conditional mean tends to $RR^T$ at the same scale. Total variance leaves $V-RR^T$ for conditional group and measurement randomness. The $e$ passes are independent given the data, so only this residual divides by $e$. In the resampling scheme all fresh groups are independent given the data and have conditional covariance tending to $V$. The empirical fluctuation remains in both protocols. Finally $8H^2(p,q)=D\|p-q\|^2+o(\|p-q\|^2)$ near uniformity, equal to the squared Walsh displacement to leading order. Fixed dimension, bounded group counts and concentration of the empirical law and pass averages allow taking expectations.

For measured groups the resampling penalty is $\lambda^2 h/e$, independent of the number of rows grouped in a circuit at fixed total label budget. Balanced passes save $\lambda^2\|R\|_F^2/e$. The additional gain from replacing measured counts with their conditional expectations is $\lambda^2(h-\operatorname{tr}V)/e$ with $V$ from the conditional law. The latter gain also follows at finite $n$ for expected squared Hellinger risk by Jensen's inequality. It need not hold for the mean of $H$ itself.

The first two terms of the risk can be written as
$$
\frac{h\tau^2}{1+\tau^2}+
(1+\tau^2)\left\|A-\frac{\tau^2}{1+\tau^2}I\right\|_F^2 .
$$
A classical mixture of the empirical law and the uniform law with empirical weight $\tau^2/(1+\tau^2)$ attains the first term alone when the signal scale is specified. For this circuit the $m$ conserved single-bit modes alone add at least $m/(1+\tau^2)$ to that leading constant. This is a limitation of the selected encoding and readout for isotropic local alternatives. Structured alternatives can rank the methods differently.

## Numerical check

On three binary coordinates we enumerated all nonzero charge sectors of the two- and four-row transition matrices. For four rows there were 343,000 sector entries, allowing direct calculation of $R$ and the conditional second moment. The following test uses $a=0.65$, $\phi=\pi/2$, $g=4$, one pass, $\lambda=0.7$, $\tau=1$ and 1,024 random directions of norm $\sqrt7$ at $n=4,096$. The simulated count estimator and the exact conditional estimator use the same groups in each comparison.

| Estimator | Predicted $8n\,\mathbb E H^2$ | Observed | Standard error | Mean H |
|---|---:|---:|---:|---:|
| Independent draws, measured counts | 8.8831 | 8.7599 | 0.1454 | 0.015795 |
| Independent draws, exact conditional mean | 7.8788 | 7.8687 | 0.1332 | 0.014948 |
| Balanced pass, measured counts | 6.6486 | 6.7414 | 0.1100 | 0.013854 |
| Balanced pass, exact conditional mean | 5.6444 | 5.6793 | 0.0950 | 0.012710 |
| Histogram | 7.0000 | 7.0566 | 0.1191 | 0.014162 |
| Half uniform, half histogram | 3.5000 | 3.5423 | 0.0505 | 0.010121 |

The observed advantage over the histogram for this balanced pass is modest. The half-uniform benchmark is a diagnostic for this specified family. It is not fitted on the main benchmark. The remaining group sizes, pass counts and active weights are recorded in grp_risk.json and can be reproduced with `python grp_risk.py`. The small diagnostic enumerates the conditional probabilities. GROUP_RANK.md derives the polynomial query method for large groups.
