# Local Hellinger risk and the price of sampling

The following calculation applies to the whole family of fixed pair circuits, including circuits that would be hard to simulate. It gives a local comparison under explicitly stated statistical assumptions. It leaves open what happens on structured alternatives far from uniformity and with a growing number of cells.

## 1. Linear response of the density

Fix a grid of $D=2^m$ cells. Let $F$ be the matrix of the $h=D-1$ nonconstant Walsh signs, with $F^T F=D I_h$. Write the uniform probability vector as $u$. A local alternative with score vector $z$ has cell law

$$
p_{n,z}=u+Fz/(D\sqrt n).
$$

Use a bounded isotropic family with $\mathbb E z=0$ and $\mathbb E zz^T=\tau^2 I_h$. The law is positive for sufficiently large $n$. Draw $n$ ordinary observations independently from it. The empirical Walsh vector $\sqrt n F^T\widehat p$ has conditional mean $z$, and its centered conditional covariance tends to $I_h$.

For a two-row experiment, define $T_{xx',y}$ as the conditional probability of the visible label $y$. The active map $Q_y(p)=\sum_{x,x'}p_xp_{x'}T_{xx',y}$ fixes $u$ because the unitary preserves the maximally mixed state. The same is true of the randomized permutation controls. With a fixed active weight $\lambda$, let $A(p)=(1-\lambda)p+\lambda Q(p)$. Define the derivative in the Walsh basis as

$$
B=D^{-1}F^T A'(u)F,\qquad
[Q'(u)]_{yx}=D^{-1}\sum_j(T_{xj,y}+T_{jx,y}).
$$

The first-order action on all small perturbations is linear even when the internal circuit has many interacting phase stages. The exact quadratic remainder of $A$ is of order $1/n$ in probability on these alternatives. A more complicated two-input interaction changes $B$ and the remainder but still gives a quadratic map of the input law.

## 2. Risk identity

Suppose $S$ independent draws use fresh empirical pairs with replacement, all outcomes are counted, and $n/S\to\rho<\infty$. The estimator is $(1-\lambda)\widehat p+\lambda C/S$, where $C$ given the data is multinomial with law $Q(\widehat p)$. Evaluation of exact probabilities corresponds to $\rho=0$.

Hellinger distance uses the convention $H^2=1-\sum_y\sqrt{p_y q_y}$. A Taylor expansion around $u$ gives $8H^2=D\|p-q\|_2^2+o(\|p-q\|_2^2)$ for $p,q\to u$. On the zero-sum subspace this quadratic term is $\|F^T(p-q)\|_2^2$. Fixed dimension, bounded local directions, and concentration of both multinomial counts justify taking expectations. For example, restrict to a fixed small positive neighborhood of $u$, bound the expected cubic remainder there using the third absolute moments, and use exponentially small tail probabilities and $0\le H^2\le1$ outside.

The respective contributions are distortion of the local signal, sampling noise from the training observations, and independent readout noise. The latter is conditionally centered even when the empirical pair probabilities fluctuate. Consequently

$$
\lim_{n\to\infty}8n\,\mathbb E H^2
=\tau^2\|B-I_h\|_F^2+\|B\|_F^2+\rho\lambda^2h
=\frac{h\tau^2}{1+\tau^2}
 +(1+\tau^2)\left\|B-\frac{\tau^2}{1+\tau^2}I_h\right\|_F^2
 +\rho\lambda^2h .
$$

For this family the classical rule $\widehat q=b\widehat p+(1-b)u$ with $b=\tau^2/(1+\tau^2)$ attains the first term alone. Every fixed circuit of the stated type has at least this averaged first-order squared Hellinger risk. A positive weight and positive limiting readout ratio make the inequality strict. This benchmark knows the chosen signal scale, as could the circuit designer. The result does not order individual densities, establish a bound on the mean of $H$ itself, or cover arbitrary adaptive estimators. Readout mitigation, other output contracts or correlated shots would need a different analysis.

## 3. Numerical experiment

For $D=64$ and $\tau=1$, generate 1,024 directions uniformly on the sphere of radius $\sqrt{63}$. Use each at $n=4096$ and $65{,}536$. Compute the exact conditional pair law, then sample the resulting multinomial law with $S=n$. This has precisely the count distribution of independent pair shots. The experiment keeps the compact 256-observation settings fixed at both larger sizes to study a single response operator. These are separate diagnostic draws, excluded from the main accuracy tables. We verify the derivative by independent central differences.

| Fixed rule | Predicted $8n\,\mathbb E H^2$, exact | Measured at 65,536 | Predicted with $S=n$ | Measured with $S=n$ |
|---|---:|---:|---:|---:|
| Half empirical, half uniform | 31.50 | 31.45 | 31.50 | 31.45 |
| Histogram | 63.00 | 62.82 | 63.00 | 62.82 |
| Coherent, six stages | 38.63 | 38.51 | 101.63 | 101.36 |
| Same settings, dephased between stages | 35.72 | 35.63 | 98.72 | 98.49 |
| Same settings, fully dephased | 44.85 | 44.84 | 107.85 | 106.44 |
| Separately calibrated full dephasing | 40.03 | 39.91 | 62.38 | 62.51 |
| Independent random bit swaps | 46.65 | 46.49 | 51.53 | 51.40 |
| Random chain transport | 45.55 | 45.42 | 48.88 | 48.71 |
| Strong coherent transport | 56.67 | 56.73 | 119.67 | 120.82 |

At $n=65{,}536$, actual mean $H$ for the coherent output was 0.008535 with exact probabilities and 0.013850 with one readout per observation. Independent randomized bit swaps scored 0.009378 and 0.009861 respectively. The classical half-uniform rule scored 0.007721. The fixed coherent rule improved on bit swaps with exact probabilities but lost that advantage after readout. Its active weight was one, versus about 0.278 for bit swaps. Those weights were selected on separate data and were held fixed for this diagnostic.

Run `python ip_risk.py` to repeat and compare to the saved numerical snapshot. The machine-readable results include standard errors and mean $H$.
