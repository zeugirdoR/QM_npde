# A phase that isolates agreement across three independent samples

**Main finding.** Removing every one-fold and two-fold component of a sign-invariant agreement score has a statistical cost. On a weak Walsh mode, its mean can only start at fourth order in the true moment. Ordinary split-pair agreement already responds at second order. The phase below realizes this tradeoff exactly. Its first exchange also moves evidence on uniform data.

## 1. Writing the phase

Fix one nonconstant Walsh character before inspecting the data. Write \(X_{rj}\in\{-1,+1\}\) for its value on row \(j\) of independent fold \(r=1,2,3\), with \(\mathbb E X_{rj}=\mu\). For fold sizes \(h_r\) define
\[
 S_r=\sum_j X_{rj},\qquad u_r=\frac{S_r}{\sqrt{S_r^2+h_r\tau^2}},\qquad
 \nu_r=2^{-h_r}\sum_{k=0}^{h_r}{h_r\choose k}
 \frac{(2k-h_r)^2}{(2k-h_r)^2+h_r\tau^2}.
\]
Here \(\nu_r=\mathbb E_0 u_r^2\) for a balanced mode. Centering uses only known fold sizes and a preset \(\tau>0\). Let \((a,b,c)=(u_1,u_2,u_3)\). The write supplies the pair agreement \(f=(ab+bc+ca)/3\) to the initial Z population. A plain product \(abc\) changes sign if the Walsh character is negated. Multiplying by its mean signed estimate gives a label-invariant quartic
\[
 F=abc(a+b+c)/3.
\]
The three folds all appear, yet \(\mathbb E_0[F\mid a,b]=\nu_3 ab/3\). The same effect occurs for the other pairs. The sum of these pair contributions and the remaining three-fold term are
\[
 P=\frac{\nu_3 ab+\nu_1 bc+\nu_2 ca}{3},\qquad
 t=F-P=\frac{ab(c^2-\nu_3)+bc(a^2-\nu_1)+ca(b^2-\nu_2)}{3}.
\]
Independence and null sign symmetry give \(\mathbb E_0[t\mid a,b]=0\) and its two permutations. Each summand contains a mean-zero factor from every fold. Thus \(t\) is the three-way term of the Hoeffding decomposition of \(F\) about this null, orthogonal to every sum of functions of at most two folds. For equal sizes, \(P=\nu f\). The subtraction remains valid for unequal sizes. The score can be negative even when all three estimates agree in sign and are small. It measures agreement beyond a null power baseline.

For each addressed mode \(i\), prepare \(R_z(\lambda t_i)R_y(\arccos f_i)|0\rangle\). The two real features are computed classically from the observations. This encodes \(z_i=f_i\) and \(w_i=\langle X_i\rangle+i\langle Y_i\rangle=\sqrt{1-f_i^2}\,e^{i\lambda t_i}\). All inputs are written once. Higher-order centering applies to the **real score** \(t_i\), not automatically to \(e^{i\lambda t_i}\), the transverse amplitude, later measurements or the density loss.

## 2. Why weak true signals are suppressed

Put \(m_r=\mathbb E_\mu u_r\) and \(b_r=\mathbb E_\mu u_r^2\). By independence,
\[
 \mathbb E_\mu f=\frac13\sum_{\rm cyc}m_1m_2,\qquad
 \mathbb E_\mu t=\frac13\sum_{\rm cyc}m_1m_2(b_3-\nu_3).
\]
For each fixed fold size, \(m_r\) is odd in \(\mu\) while \(b_r\) is even. Expanding the likelihood about fair signs yields
\[
 m_r=\mu\,\mathbb E_0[u_r S_r]+O(\mu^3),\qquad
 b_r-\nu_r=\tfrac12\mu^2\operatorname{Cov}_0(u_r^2,S_r^2)+O(\mu^4).
\]
Both displayed coefficients are positive for \(h_r\ge2\), since \(u_r S_r\) is nonnegative and \(u_r^2\) increases strictly with \(S_r^2\). Hence pair agreement starts at second order and the centered phase score at fourth order.

**A general restriction for this class of scores.** Take any statistic \(T\) of the three folds of signs, with zero conditional expectation given any two complete folds at the fair null, and invariant under simultaneous reversal of all signs. Then
\[
 \mathbb E_\mu T=\mathbb E_0\!\left[T\prod_{r,j}(1+\mu X_{rj})\right].
\]
Every monomial missing a fold vanishes by conditioning. Every surviving monomial must have degree at least three. Odd degrees vanish under simultaneous reversal. The first possible degree is therefore four. The same proof works on full rows under a single Walsh perturbation of the uniform law if the corresponding sign-reversing change of variables preserves the null and leaves the statistic invariant. This is a fixed-sample local expansion. Its coefficients can grow with sample size. It imposes no fourth-order restriction on an estimator that also uses pair scores or on arbitrary nonlinear readout.

For \(n=4096\), fold sizes 1,366, 1,365, 1,365 and \(\tau=1\), finite binomial sums give the following responses. The first column is \(\mu\sqrt{n/3}\).

| Standardized moment | Mean pair score | Mean three-way score |
|---:|---:|---:|
| .125 | .004971 | .0000121 |
| .250 | .019699 | .0001899 |
| .500 | .075935 | .002848 |
| 1.000 | .263738 | .035557 |
| 2.000 | .658677 | .244256 |

## 3. Null noise and a measurable first-edge test

Under the balanced null, let \(s_r^2=\operatorname{Var}_0(u_r^2)\). Sign symmetry makes cross terms vanish in the following formulas,
\[
 \operatorname{Var}_0 f=\tfrac19\sum_{\rm cyc}\nu_1\nu_2,\quad
 \operatorname{Var}_0 t=\tfrac19\sum_{\rm cyc}\nu_1\nu_2 s_3^2,\quad
 \operatorname{Var}_0 P=\tfrac19\sum_{\rm cyc}\nu_1\nu_2\nu_3^2.
\]
The null means vanish, \(\mathbb E_0[ft]=0\), and \(\operatorname{Var}_0 F=\operatorname{Var}_0 t+\operatorname{Var}_0 P\). Centering reduces null variance. It also removes the leading weak-signal response. At fixed \(\tau\), the standardized sums \(S_r/\sqrt{h_r}\) converge in law to nondegenerate standard normal variables under the null. Both score variances stay positive as the fold sizes grow.

For a first butterfly edge let \(U=\exp(-i[g(XX+YY)+d ZZ]/2)\). In the odd sector \((01,10)\) it equals \(e^{id/2}(\cos g I-i\sin g X)\), and the other two states acquire a common phase. It commutes with \(Z_i+Z_j\), hence the full distribution of total charge survives arbitrary repeated sweeps. Initially,
\[
 \Delta z_i=\sin^2g(f_j-f_i)+D_i,\qquad
 D_i=C\sqrt{A_i A_j}\sin[\lambda(t_i-t_j)],\quad
 A_i=1-f_i^2,\qquad C=\sin g\cos g,\qquad \Delta z_j=-\Delta z_i.
\]
The first term remains after complete Z dephasing. The directional term \(D_i\) is linear in small \(g\). If \(0\le g\le\pi/2\) and \(\lambda\ge0\) with \(\lambda|t_i-t_j|\le\pi\), then \((t_i-t_j)D_i\ge0\). This is alignment with the **written score**. It can hold on noise alone. After an edge has correlated inputs, the exact additional term is \(C\langle Y_iX_j-X_iY_j\rangle\) evaluated before that edge. Product substitution generally fails on repeated sweeps.

For the values \(\tau=.5,1,2.5\), \(n=256,4096,65536\) and \(\lambda\le2.25\) with nonnegative \(\lambda\), there is no phase wrap on an initial edge. When all \(\nu_r\le1/2\), the upper bound \(t\le1-\bar\nu\) follows termwise, and \(t\ge-1/3-\bar\nu\) follows from \(F\ge-1/3\) and \(P\le\bar\nu\). Here \(\bar\nu\) is the average of the three \(\nu_r\). For the lower bound on \(F\), the only nontrivial case up to sign and permutation is \((a,b,-c)\) with \(a,b,c\in[0,1]\), where \(abc(a+b-c)\le c(2-c)\le1\). Thus the range of \(t\) is at most \(4/3\). At \(\tau=.5\), all computed \(\nu_r\) are between .561 and .563 and \(|t|\le.563\).

Distinct fixed nonzero Walsh addresses on uniformly sampled cells give independent fair sign columns. This follows from their linear independence over the binary field. Two initial scores therefore have independent identical laws, although a larger set need not be jointly independent. Swapping the endpoints gives \(\mathbb E_0 D_i=0\). The identity \(\sin^2 x=(1-\cos 2x)/2\) gives
\[
 \boxed{\operatorname{RMS}_0 D_i=|C|\sqrt{\left[(\mathbb E_0 A)^2-
  |\mathbb E_0(Ae^{2i\lambda t})|^2\right]/2}} .
\]
This is the RMS difference in Z means between a coherent and a fully dephased **first edge** at the same settings. It precedes finite-shot readout. For a zero-bit evidence probability divide by two. Addresses selected by pilot magnitude or any data-dependent ranking generally change the law. The table is a fixed-address reference only.

At \(g=.12,\lambda=2.25,\tau=1\), holding the population write \(f\) fixed and replacing only the phase score gives the following values.

| Observations | RMS with centered t | RMS with raw F | RMS with pair f |
|---:|---:|---:|---:|
| 256 | .017846 | .025819 | .055625 |
| 4,096 | .017823 | .025765 | .055579 |
| 65,536 | .017821 | .025762 | .055576 |

At 4,096 rows the centered phase reduces first-edge null RMS by about 31% relative to the raw quartic at these fixed angles. Arbitrary phase rescaling changes that comparison. A smaller null current alone cannot imply a smaller Hellinger loss.

## 4. Reproduction

Run `python tri_phase.py` with NumPy and SciPy to repeat the checks and compare with `tri_phase.json`. Use `--read` to inspect stored results and `--save` to replace them intentionally. This analysis is independent of the estimator implementation.

The script enumerates small finite-binomial products for conditional centering, null variances and non-null means. Independent pair enumeration checks the current RMS. It diagonalizes 200 random exchange generators and checks current signs and charge conservation. The maximum discrepancies were below \(2\times10^{-15}\) in these direct tests.

For wide folds the joint sum over three binomials is compressed with a 36-node Gaussian rule for each weighted distribution of \(u_r\). This is exact in real arithmetic through degree 71 in each coordinate. The product \(A t^j\) has degree at most \(2+2j\) in each coordinate, so all Taylor terms of \(Ae^{2i\lambda t}\) through \(j=34\) are integrated exactly. The same bound holds for \(F\) and \(f\). At \(\lambda=2.25\), the exponential remainder is at most \(4.5^{35}/35!<7.1\times10^{-18}\) since all three scores lie in \([-1,1]\). The difference between the two expectations is at most twice that remainder before rounding. Independent 48-node checks and a direct product sum at \(n=256\) agreed with the normalized RMS factors to within \(6.5\times10^{-15}\).
