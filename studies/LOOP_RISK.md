# Statistical limits of whole-coordinate exchange

A closed loop preserves each coordinate histogram on every shot. It can still attenuate real dependence between coordinates. Three results quantify that restriction. The first covers all group sizes. The last two concern pairs. They use the finite grid of measured labels and make no computational hardness assumption.

## An orbit channel for every group size

Fix the matching and the unordered pair of values at each switch. Call this collection an orbit. Drop tied switches since their angles vanish and neither member of a tie earns a larger-value indicator. Index each remaining switch by an input orientation bit $c_j$ indicating that its first row receives the larger entry. A measured switch word $s$ gives output orientation $o=c\oplus s$. Conditional on the orbit, each angle depends only on the absolute value difference.

In orientation coordinates the diagonal phase is independent of $c$. Conjugating a local rotation by $X$ reverses its angle, just as conjugating by $Z$ does. Thus the circuit in orientation coordinates equals $Z^c U Z^c$ up to a global phase, where $U$ is fixed throughout the orbit. The intermediate $Z^c$ operators cancel because they commute with all diagonal gates. A fixed pattern of dephasing masks also obeys this identity. For the original zero-initialized switches the transition probability is

$$
 \Pr(o\mid c)=|\langle o|U|c\rangle|^2 .
$$

Each orbit has a doubly stochastic transition matrix, and the complete group channel $T$ is a direct sum of these matrices. Mixtures over masks retain this property. The proof requires that the settings and any distribution over masks be fixed across input orientations within the orbit.

Let $p$ be the generating law of one row, $\mu=\prod_k p_k$ the product of its coordinate marginals, $P=p^{\otimes g}$, $M=\mu^{\otimes g}$ and $Q=TP$. Write $q$ for the average of the $g$ output row marginals. All tuples on an orbit have equal weight under $M$, so $TM=M$. If the input itself is a coordinate product, the entire output tuple has the very same independent product law. For arbitrary input dependence the pooled marginals are preserved and

$$
 D(p\Vert\mu)-D(q\Vert\mu)
 =
 \frac{D(P\Vert M)-D(Q\Vert M)+D(Q\Vert q^{\otimes g})}{g}
 \ \ge 0 .
$$

Here $D$ is relative entropy. The identity follows by expanding $\log(q^{\otimes g}/M)$ and averaging over rows. The first difference on the right is nonnegative by data processing. Zeros can be handled by restriction to the product support. Thus the total correlation of the expected output law cannot increase. Equivalently the Shannon entropy of $q$ cannot be smaller than that of $p$. This statement concerns the population law and does not compare finite-sample estimation risks.

There is a local Hellinger version. Take a full-support coordinate product $\mu$ and a mean-zero function $f$ under $\mu$. Let $p_\epsilon=\mu(1+\epsilon f)$. Define $Jf(x_1,\ldots,x_g)=\sum_r f(x_r)/\sqrt g$ and $\mathcal T h=T(M h)/M$. Then $J$ is an isometry from mean-zero $L^2(\mu)$ into $L^2(M)$ by independence. The induced output score is

$$
 q_\epsilon=\mu(1+\epsilon Kf+O(\epsilon^2)),\qquad K=J^*\mathcal T J.
$$

Indeed the group input score is $\sqrt g Jf$, and averaging the output row marginals applies $J^*/\sqrt g$. Since $\mathcal T$ is conditional expectation of an input score given the output under the stationary law $M$, it contracts $L^2(M)$. Therefore $\|Kf\|_2\le \|f\|_2$. With $H^2(p,q)=1-\sum_i\sqrt{p_i q_i}$ the leading term of $H^2(q_\epsilon,\mu)$ is $\epsilon^2\|Kf\|_2^2/8$. The channel cannot amplify weak correlations in this aggregate norm, although it can move signal between modes.

**Finite-sample implication for product laws.** One complete pass through i.i.d. product observations, with independent random grouping and terminal measurements, gives exactly the usual empirical histogram distribution. Repeated passes over the same data need not be independent. Convexity of $H^2$ in the estimate implies that averaging these histograms, with any fixed convex blend of the original histogram, cannot increase their expected squared Hellinger loss relative to one pass. This argument gives no comparable ordering for the mean unsquared distance.

## Exact classical reduction for two binary coordinates

Take $g=2$, $d=2$, $b=1$. If either pair of values ties, a swap cannot change the pooled multiset. Otherwise both angles equal $t=a\exp(-u)$. The phase on orientations is $\operatorname{diag}(e^{i\phi},1,1,e^{i\phi})$. Changing just one orientation bit crosses the two coordinates between the observations. Changing both only relabels the rows.

Two states are invariant under the identical real rotations on the two switches,

$$
 |\Phi^+\rangle=(|00\rangle+|11\rangle)/\sqrt 2,
 \qquad |\Psi^-\rangle=(|01\rangle-|10\rangle)/\sqrt 2 .
$$

They are also eigenstates of the phase. Each basis input has half its squared norm in one of these states. In the orthogonal plane spanned by $\Phi^-$ and $\Psi^+$ the squared moduli of the two off-diagonal entries of a unitary agree. The parity-change probability $r$ is consequently the same for every input and belongs to $[0,1/2]$, at any number of rounds $L$. For one round, direct multiplication yields

$$
 r=\tfrac12\sin^2(\phi/2)\sin^2(4t).
$$

One classical Bernoulli draw of probability $r$ suffices. Exchange the first coordinate if it succeeds and retain both rows in all cases. For i.i.d. inputs this gives the pooled law $q=(1-r)p+r\mu$. A fully dephased circuit with common angle $t'$ has $r_{\rm deph}=(1-\cos^{4L}(2t'))/2$, covering that entire interval as $t'$ ranges from 0 to $\pi/4$. With a continuous angle choice the two implementations have **identical distributions of the pooled histogram**, including any number of predetermined passes, independent regrouping and blending with the original observations. Ordered row labels and latent switch outcomes need not agree.

## A finite-sample comparison for high-order interactions

Consider any $d\ge2$ binary coordinates and the pure parity family

$$
 p_\eta(x)=2^{-d}(1+\eta\chi(x)),\qquad
 \chi(x)=(-1)^{\sum_k x_k},\qquad |\eta|\le1.
$$

These laws have uniform proper marginals. Use $g=2$ with one pass over $n$ i.i.d. observations, $n$ even. Use every output once and no empirical blend. For any fixed coherent rule there is a classical crossover with **no greater expected squared Hellinger loss** for every $n$ and $\eta$ in this experiment.

First, the product $\chi(x)\chi(y)$ is invariant under all coordinate exchanges between the pair. The zeroth and second order terms in $p_\eta(x)p_\eta(y)$ are constant on each orbit, and summing out one row kills the second order term. The expected pooled row law is therefore affine in $\eta$. Its parity contrast is $\gamma\eta$ with a circuit-dependent constant $|\gamma|\le1$, independent of $\eta$.

For one label $i$, let $p_i$ be its input probability and $q_i$ its expected output fraction. A pair has two copies of $i$ after exchange precisely when both original observations equal $i$. The probability generating polynomial of the count $C_i$ from all groups is exactly

$$
 \mathbb E z^{C_i}
 =\left[1-2q_i+p_i^2+2(q_i-p_i^2)z+p_i^2z^2\right]^{n/2}.
$$

The single-pass risk equals $1-\sum_i\sqrt{p_i/n}\,\mathbb E\sqrt{C_i}$. The cells can be dependent. Only their individual count laws enter this expression.

Write $F(c,q)$ for the expectation of the square root of a count with this polynomial, replacing $p_i^2$ by $c$. Differentiating twice in $q$ gives

$$
 F_{qq}(c,q)=n(n-2)\mathbb E\big[\Delta^2\sqrt W\big]\le0,
$$

where $W$ sums $n/2-2$ of the group counts, and $\Delta f(k)=f(k+1)-f(k)$. For $n=2$ the function is affine. Since $p_i$ is constant within each parity class, replacing $q_i$ by the mean of its class can only improve expected affinity by Jensen's inequality. The resulting law is $2^{-d}(1+\gamma\eta\chi)$.

For $\gamma\ge0$, a classical rule realizes that law. With probability $\gamma$ leave the pair unchanged. Otherwise swap its first coordinate. The exchanged row combines two independent proper marginals and is uniform. For $\gamma<0$, use the always-swap rule. To see why this is sufficient, call the more likely parity class $+$ and put $p_\pm=(1\pm|\eta|)/2^d$. For a negative contrast factor, $q_+\le2^{-d}\le q_-$. Concavity makes $F_q$ nonincreasing in $q$, while

$$
 F_q=n\,\mathbb E[\Delta\sqrt V]\ge0,\qquad
 F_{qc}=n(n/2-1)\,\mathbb E[\Delta^3\sqrt W]\ge0 .
$$

Here $V$ sums $n/2-1$ counts. For $n=2$ the mixed derivative is zero. The third forward difference is nonnegative since the successive derivatives of the square root alternate in sign, using a limit at zero. At $q=2^{-d}$ the whole interval $p_-^2\le c\le p_+^2$ is feasible because $d\ge2$. Hence $\sqrt{p_+}F_q(p_+^2,q_+)\ge\sqrt{p_-}F_q(p_-^2,q_-)$. Moving the contrast factor toward zero increases affinity. This proves the comparison with a classical crossover probability $1-\max(\gamma,0)$.

In addition, full dephasing swaps each coordinate independently with effective probability $v=(1-\cos^{2L}(2t'))/2$. It produces the symmetrized contrast factor $(1-v)^d+v^d$. The unchanged and completely exchanged patterns retain the original law. Every other pattern combines independent proper marginals. Thus if $\gamma\in[2^{1-d},1]$, dephasing with a suitable angle attains this same risk bound. The crossover rule takes linear work in the row length once its scalar parameter is calibrated. Computing the matching scalar exactly from a growing circuit can itself be expensive. The proof establishes a statistical comparison and makes no claim about its calibration cost.

### Example and numerical checks

For $d=6$, $\eta=.8$, $t=.16$, $\phi=\pi/2$, $L=3$, the coherent contrast factor is .68375284. Matching that scalar requires a dephased angle $t'=.10410594$. The following values come from enumerating all binary unordered-pair orbits and convolving the count polynomials. There is no Monte Carlo uncertainty in these examples, up to floating-point roundoff.

| Estimator | Population $H(p,q)$ | Expected $H^2$, $n=16$ | $n=64$ | $n=256$ |
|---|---:|---:|---:|---:|
| Histogram | 0 | .441260 | .161387 | .043981 |
| Coherent | .125668 | .483284 | .193846 | .051799 |
| Full dephasing, same angle | .205621 | .520257 | .230101 | .075318 |
| Dephase between rounds | .154978 | .496574 | .205849 | .058421 |
| Scalar crossover or contrast-matched dephasing | .123063 | .483169 | .193331 | .050934 |

This example illustrates why comparisons at identical angles can overstate the benefit of interference. It does not compare all classical estimators or generalize the one-pass inequality to repeated use of the observations, blending, larger groups, arbitrary input densities or mean unsquared Hellinger distance.

Run **python loop_risk.py** from the experiment directory to recompute the checks, **python loop_risk.py --read** for the saved summary or **python loop_risk.py --save** to update the numerical records. The program uses NumPy and the independent switch simulator in loop_gate. It checks 444,288 conditional entries across 30 orbits with 2 to 8 rows, with maximum row or column sum error below $6\times10^{-15}$. The pair-orbit calculation agrees with a separate label-by-label calculation to $3\times10^{-16}$ on 18 channels. The two-coordinate crossover identity is checked at 120 settings. A four-observation exhaustive test reproduces the polynomial risk calculation within $10^{-16}$. The saved parity study contains 36 parameter settings.
