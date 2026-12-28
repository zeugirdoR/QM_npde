# Can pooling all three addresses rescue the Hellinger result?

**For the fixed test suite and raw pooled histogram, no.** The following estimate uses the expectation of ordinary Hellinger distance. It allows the outcomes within a shot to be arbitrarily correlated. It applies to independent preparations of a fixed circuit and does not assume that the three measurements are independent.

## One fitted law

Fix the dataset and fitted circuit. Write $X_i$ for the fraction of the three measured registers in cell $i$ in a single shot. Then $\sum_i X_i=1$, $X_i\in\{0,1/3,2/3,1\}$ and $\mathbb E X_i=q_i$. The pooled estimator $Y$ is the average of $L$ independent copies of $X$. For a continuous target density $f$ on a regular grid of $D$ cells, put

$$
a_i=\sqrt D\int_{C_i}\sqrt f,\qquad
H(Y)=\sqrt{1-\sum_i a_i\sqrt{Y_i}},\qquad h=H(q).
$$

Cauchy–Schwarz gives $\sum_i a_i^2\le1$. We assume $h>0$ as in all test cases. When $h=0$, nonnegativity is sufficient. Cells with $q_i=0$ also have $Y_i=0$ almost surely and can be omitted from sums with denominators.

Define the quantities

$$
A=\frac{2-h^2}{8h},\qquad
C(L)=\sum_i\frac{L a_i\sqrt{q_i}\,(1/3-q_i)_+}{8(2Lq_i+1-q_i)} .
$$

Then

$$
\boxed{\mathbb E H(Y)\ \ge\ h+\frac{C(L)-A}{L}.}
$$

Importantly, $C(L)$ is nondecreasing in $L$. The bound can be loose for an individual fit. We combine it with a separate support bound before drawing a conclusion on the benchmark.

## Proof

Write $H(Y)^2=h^2+Z+R$ where

$$
Z=-\frac12\sum_i\frac{a_i}{\sqrt{q_i}}(Y_i-q_i),\qquad
R=\frac12\sum_i\frac{a_i}{\sqrt{q_i}}(\sqrt{Y_i}-\sqrt{q_i})^2.
$$

This identity is exact. Here $\mathbb EZ=0$ and $R\ge0$. Since $X$ is a probability vector, $(\sum_i u_i X_i)^2\le\sum_i u_i^2 X_i$ for any real coefficients. Taking $u_i=a_i/\sqrt{q_i}$ and using independence across shots gives

$$
\mathbb E Z^2\le\frac{\sum_i a_i^2-(1-h^2)^2}{4L}
\le\frac{2h^2-h^4}{4L}.
$$

For $-h^2\le Z$ the square-root identity implies

$$\sqrt{h^2+Z}\ge h+\frac{Z}{2h}-\frac{Z^2}{2h^3}.$$

Because $h^2+Z\le H(Y)^2\le1$, the increase in the square root on adding $R$ is at least $R/2$. For $Z<-h^2$, instead use $H(Y)\ge H(Y)^2/2$. In this case $h+Z/(2h)-Z^2/(2h^3)\le(h^2+Z)/2$, as seen by factoring the difference or differentiating up to $Z=-h^2$. Both cases therefore give

$$
H(Y)\ge h+\frac Z{2h}-\frac{Z^2}{2h^3}+\frac R2,\qquad
\mathbb EH(Y)\ge h-\frac AL+\frac{\mathbb ER}{2}.
$$

For one cell, abbreviate $q_i=\mu$, $Y_i=Y_*$ and $v=\operatorname{Var}(X_i)$. The grid of possible fractions implies $X_i^2\ge X_i/3$, hence $v\ge\mu(1/3-\mu)_+$. Independence between shots gives $\mathbb E(Y_*-\mu)^2=v/L$ and $\mathbb E(Y_*-\mu)^3=\mathbb E(X_i-\mu)^3/L^2\le(1-\mu)v/L^2$.

When $v>0$, weight the probability law of $Y_*$ proportionally to $(Y_*-\mu)^2$. Its weighted mean is at most $\mu+(1-\mu)/L$. Using $(\sqrt{Y_*}+\sqrt\mu)^2\le2(Y_*+\mu)$ and Jensen's inequality for the reciprocal under these weights gives

$$
\mathbb E(\sqrt{Y_*}-\sqrt\mu)^2
\ge\frac{v}{2(2L\mu+1-\mu)}.
$$

This also holds for $v=0$. Substitute the variance lower bound into $\mathbb ER/2$ and sum to get $\mathbb ER/2\ge C(L)/L$. This proves the claim. It holds for ideal multinomial sampling of one randomly chosen arm too, since its fractions are then zero or one.

## All common budgets on the 576 test cases

For small $L$, the support of $Y$ has at most $3L$ cells. Sort the $a_i$ in decreasing order. Another Cauchy–Schwarz bound holds for every realized histogram,

$$H(Y)\ge\sqrt{1-\sqrt{\sum_{i\le\min(3L,D)} a_{(i)}^2}}.$$

The computations in **shot_bound.py** give the following fixed-suite certificates, subject to the same numerical integration and floating-point precision as the continuous loss scores.

* For $1\le L\le192$, the mean support bound is at least its value at 192, **0.46608647**. The earlier classical gradient achieved 0.17569708.
* At $L=192$, the suite means of $C(L)$ and $A$ are 5.37710888 and 4.04111697. At any common $L\ge192$, monotonicity therefore gives a mean expected H of at least the exact three-body mean, **0.17576487**.
* If each case instead receives $L_i=kD_i$ shots, with any common integer $k\ge1$, the mean of $(C_i(D_i)-A_i)/D_i$ is +0.00551258. The expected mean H is therefore at least $0.175764865+0.00551258/k$, up to rounding of the printed figures.

The analytic inequality was also checked by enumerating all pooled histograms in 6,400 binary cases with random within-shot count distributions. The minimum slack was 0.00578. This is a numerical cross-check of the proof.

The statement concerns an average over this suite conditional on the fitted circuits. It is neither a per-density guarantee nor a minimax conclusion. Other estimators based on the same measurements, smoothing, adaptive budgets, correlated preparations across shots and other output encodings need separate analysis.
