# Independent pair amplitudes in a Droplet density estimator

**The interference is first order. Its statistical benefit depends on the data.** In 541 of 576 ordinary fits the effect of connected correlations exceeded the upper limit of the previous decoder for the same residual energy. Yet the ordinary mean Hellinger loss was 0.17561818, compared with 0.17560422 for separately calibrated dephasing and 0.17553160 for a faster classical quadratic estimator. On 192 high-order tests, replacing the coherent readout by independent signs with the same means improved 189 fits and tied three.

The study used classical simulation. The input is a classical sample. A classical pilot supplies basis functions and pulse angles, a quantum circuit supplies signs, and a classical decoder converts the signs to a density. No intermediate measurement changes a pulse, every outcome is retained, and no amplitude tomography is needed. The split into bands, schedule and objective used for calibration are engineering choices. This is one testable Droplet design. It does not establish a general limit on quantum density estimation.

![Mean Hellinger differences and paired uncertainty](pair_amplitudes.png)

## 1. The construction

Partition the unit cube into $D=2^{bd}$ equal cells, with $b$ bits per coordinate. Let $v=\sqrt p$ for a normalized pilot law on these cells. Use indices $A$ comprising the empty set, each of $N$ singleton sites and every pair $i<j$. There are $K=1+N+\binom N2$ labels. Assign disjoint real Walsh bands to these labels and reconstruct each component $r_A$ separately. They satisfy

$$
v=\sum_A r_A,\qquad
\langle r_A,r_B\rangle=0\text{ for }A\ne B,\qquad
\sum_A\|r_A\|^2=1 .
$$

The pair $r_{ij}$ has its own coefficients, unconstrained by the product $r_i r_j$. Independence means distinct orthogonal degrees of freedom. The random sign $s_i s_j$ is necessarily determined by the two readout bits. Unused bands can be empty. The code uses site indices from zero, and $r_\varnothing$ denotes the fixed reference.

Prepare $\bigotimes_i(\cos\alpha_i|0\rangle+\sin\alpha_i|1\rangle)$. For each edge apply

$$
U_{ij}(a,c)=\exp\left[-\frac i2\left((a+c)Y_iX_j+(a-c)X_iY_j\right)\right].
$$

This is a real rotation by $a$ between 00 and 11 and by $c$ between 01 and 10, with $i$ listed first. Creation and annihilation change excitation number by two. Overlapping pulses generally fail to commute since $[Y_iX_j,Y_jX_k]=2iY_i Z_j X_k$. Visit pairs among sites 1 through $N-1$ in lexicographic order, then visit $(0,j)$ in increasing order.

Measure every site once in X. If $s_i=\pm1$ and $z_A=\prod_{i\in A}s_i$ with $z_\varnothing=1$, the estimator from $S$ shots is

$$
\widehat q_S(y)=\frac1S\sum_{t=1}^S\left[r_\varnothing(y)+\sum_i s_{ti} r_i(y)+\sum_{i<j}s_{ti}s_{tj}r_{ij}(y)\right]^2.
$$

Orthogonality makes every summand a unit-mass law, even for one shot. Multiply cell masses by $D$ for density heights. A shot returns features for density synthesis, rather than a point sampled directly from the fitted density. The ideal mean satisfies

$$
q(y)=R(y)^T G R(y),\qquad
G_{AB}=\mathbb E[z_Az_B]=\left\langle\prod_{i\in A\triangle B} X_i\right\rangle .
$$

The symmetric difference cancels repeated signs. The most complicated required moment is fourth order. All these moments share one measurement basis. Sampling errors across features are correlated.

## 2. Demonstrating first-order interference

Let $P$ be the joint law of the X measurements and $P_0$ the independent law with the same means $x_i$. Write $u_s=\sum_{A\ne\varnothing}z_A r_A$, $B=\sum_{A\ne\varnothing}\|r_A\|^2$ and scale the variable part by $t$. The normalized density is

$$
q_{P,t}=\frac{\mathbb E_P(r_\varnothing+t u_s)^2}{1-B+t^2B}.
$$

Singleton terms cancel in the difference with $P_0$. Define

$$
L=2r_\varnothing\sum_{i<j}(\langle X_iX_j\rangle-x_ix_j)r_{ij},\qquad
Q=\mathbb E_P u_s^2-\mathbb E_{P_0}u_s^2 .
$$

Then

$$
q_{P,t}-q_{P_0,t}=\frac{tL+t^2 Q}{1-B+t^2 B},\qquad
\left.\partial_t(q_{P,t}-q_{P_0,t})\right|_{t=0}=\frac{L}{1-B}.
$$

Each of the two nonnegative quadratic terms integrates to $B$, which proves $\|Q\|_1/2\le B$. The old construction had $L=0$. Here the linear signal can be as large as order $\sqrt B$. At $t=1$,

$$
\left|\mathrm{TV}(q_P,q_{P_0})-\|L\|_1/2\right|\le B.
$$

Independently adjustable pair creation angles also provide an elementary physical check. At vacuum with all pulses initially zero, differentiating $\langle X_i X_j\rangle$ with respect to $a_{kl}$ gives $2\delta_{(ij),(kl)}$ for ordered pairs $i<j,k<l$. Thus the connected first-order responses can be independently addressed there. Whenever the reference is everywhere nonzero, multiplication by it preserves the linear independence of nonzero pair bands. The calibrated network shares hyperparameters, so it does not optimize a free variable for each of those directions.

### A three-site experiment

From vacuum apply $U_{12}(A\pi/4,0)$ then $U_{01}(C\pi/4,C\pi/4)$, with $A,C=\pm1$. Every one-site mean is zero and $\langle X_0X_2\rangle=AC$. Choose $r_\varnothing=\sqrt{1-\epsilon^2}(1,1,1,1)/2$ and $r_{02}=\epsilon(1,-1,-1,1)/2$. Relative to sign averaging,

$$
\mathrm{TV}=\epsilon\sqrt{1-\epsilon^2},\qquad
H(q_+,q_-)=\sqrt2\epsilon\quad (0\le\epsilon\le 1/\sqrt2).
$$

Splitting the same squared amplitude equally across the two singleton bands gives TV $\epsilon^2/2$. At $\epsilon=0.1$ the respective changes are **0.099499 and 0.005000**. The supplied four programs reproduce the formulas at eight amplitudes. Changing $\epsilon$ changes the decoder basis. This is a sign-sensitive readout test, with an elementary classical simulation.

## 3. How the observations determine the circuit

The common pilot uses training and validation counts split 75/25, a selection of histogram smoothers, root spectral gains, refitting and a tangent correction from four leave-one-quarter-out pilot roots. The implementation is in model.pilot, study.tangent and turns.source. For orthonormal Walsh transform $W$ let $z=Wv$ and $z_{-h}$ be those four transformed roots. Compute

$$
E_k=z_k^2,\qquad V_k=\tfrac34\sum_{h=1}^4(z_{-h,k}-\bar z_k)^2.
$$

Select nonconstant modes with $10^{-26}<E_k\le V_k$ and $V_k>10^{-22}$. Sort by increasing $E_k/V_k$. Split into $K-1$ blocks as evenly as possible, in order of the mean site index of each label, breaking ties by singleton then lexicographic order. The reference holds all unselected modes. $E_A,V_A$ are sums within a block and $h_A=E_A/V_A$ is zero for an empty block.

Each site pools its singleton energy and half the energy of each incident pair, $e_i=E_i+\frac12\sum_{j\ne i}E_{ij}$. Define $v_i$ analogously from the variances. The input and pulses are

$$
2\alpha_i=\operatorname{atan2}(\sqrt{e_i},\sqrt{\tau v_i}),\quad
a_{ij}=\frac{A+\lambda(h_{ij}-1/2)}{N-1},\quad
c_{ij}=\frac C{N-1}.
$$

Empty sites start at zero. A separate vacuum setting forces every input angle to zero. The primary width is $N=d\min(b,2)$. For the wide test, $m=bd=12$ and $N=m(m+1)/2=78$. Neither rule requires extra observations.

A separate development set of 96 draws from the ordinary families calibrated the controls using simulated population Hellinger scores. There were 2,025 schedules per full search. The selected $(\tau,A,C,\lambda)$ were $(1,1.5,0.6,-0.75)$ for coherence, $(0,1.5,0.25,-2)$ for dephasing and $(1,1.5,0.25,0)$ for the product approximation. Calibration is offline. Neither test truth nor measured circuit results affect the fitted schedules. The populations are familiar from development, which limits claims about generalization.

**Dephasing** means uniformly randomizing the common sign of the two angles independently on every edge at each repetition. Matched dephasing keeps the coherent settings. Tuned dephasing optimizes this channel separately. This definition is specific to the experiment. For the ordered sweep the sign-averaged X law factorizes exactly. Each first endpoint contributes a factor $\cos(a+c)$ and each second endpoint $\cos(a-c)$ to the corresponding initial mean $\sin(2\alpha_i)$. See READ_GATES.md for the proof. For both fitted four-site controls the analytic law agreed with an explicit average over 64 compiled programs to within $1.7\times10^{-16}$. The product approximation replaces the state with the product of its updated one-site marginals after each gate.

**Classical comparisons** use the same observations and pilot. Dual shrinkage reduces uncertain Walsh and Fourier root components sequentially by 35% and 10%, then squares and normalizes. The quadratic estimator splits address bits into three blocks. For each two-block cut $M$, reshape $v$ as $X_M$ and let $D_M$ left-multiply by $X_M X_M^T$ in that reshape. Take the normalized positive part of $p+0.08^2\sum_M[(D_M v)^2-v(D_M^2v)]$. A third comparator assigns clipped affine gains to the same pair and singleton bands, using 847 development candidates. The previous network uses its previously calibrated parameters on the new observations.

## 4. Hellinger accuracy and runtime

We drew 48 independent datasets per ordinary family and sample size, for a total of 576. The six laws were a 2D curved ridge, a 4D periodic chain, a 4D beta mixture, a 6D sinusoidal interaction with uniform proper marginals, a 3D block density and a 4D bent conditional chain. The cells numbered 256 or 4,096. Stress tests used uniformly jittered 4-, 8- and 12-bit laws with high-order parity and inner-product structure, 32 datasets per law and size, totaling 192. Both suites used 4,096 and 65,536 observations with balanced weights. The 768 seeds and 24 additional wide seeds were distinct and excluded 7,320 earlier seeds.

For a continuous truth $f$ the score is

$$
H(f,q)=\left[1-\sum_y w_y\sqrt{q_y}\right]^{1/2},\qquad
w_y=\sqrt D\int_{\text{cell }y}\sqrt{f(x)}\,dx.
$$

This includes within-cell approximation error. Block and stress weights are exact. The six-way sinusoid uses converged Fourier integration. The other laws use eight scrambled Sobol integrations of $2^{19}$ points. The intervals below are nominal paired 95% intervals for differences in mean H, stratified by law and sample size with a Welch approximation. They are conditional on the selected families, integration tables and calibration. Multiple comparisons are exploratory.

| Estimator | Ordinary mean H | Stress mean H | Ordinary CPU ms | Stress CPU ms |
|---|---:|---:|---:|---:|
| Pair amplitudes, coherent | 0.17561818 | 0.03067761 | 13.238 | 7.929 |
| Same means, independent signs | 0.17562523 | 0.02938697 | — | — |
| Previous network | 0.17559856 | 0.03104720 | 10.331 | 7.503 |
| Matched dephased | 0.17572798 | **0.02856927** | 12.910 | 7.861 |
| Tuned dephased | 0.17560422 | 0.03102482 | 12.955 | 8.018 |
| Product approximation | 0.17560495 | 0.03090265 | 13.061 | 8.160 |
| Classical quadratic | **0.17553160** | 0.03340117 | 8.992 | 7.528 |
| Classical dual shrinkage | 0.17563661 | 0.03057365 | 9.959 | 7.713 |
| Classical affine gains with diagonal variance | 0.17563418 | 0.03129004 | 12.648 | 7.752 |

On ordinary cases the mean coherent-minus-matched difference was $-109.81\times10^{-6}$ with interval $[-133.57,-86.05]\times10^{-6}$. Against separately tuned dephasing it was $+13.96\times10^{-6}$ with interval $[1.18,26.74]\times10^{-6}$. Against classical quadratic it was $+86.58\times10^{-6}$ with interval $[48.84,124.31]\times10^{-6}$. Tuning separately at each sample size made the difference from tuned dephasing inconclusive. With the primary settings, at 65,536 observations the coherent law beat quadratic by 0.000101 but trailed dual shrinkage by 0.00000894.

The stress suite reverses the ordering of the two dephased comparisons. The development suite contains ordinary laws. Its preferred dephased settings need not transfer to high-order stress laws. The coherent model beat tuned dephasing by 0.000347 on average but trailed matched dephasing by 0.002108 and classical dual shrinkage by 0.000104.

### Is the linear term responsible?

The independent-sign comparison fixes the coherent one-site means exactly and removes all intersite dependence. It is a diagnostic that still requires those means. Average TV from this substitution was 0.002476 on ordinary data, versus mean residual mass $B=0.000643$. The change exceeded $B$ on 541 of 576 ordinary and 188 of 192 stress fits. Ordinary mean $\|L\|_1/2$ was 0.002475. Stronger readout is measurable.

For a finite, full-strength attribution, set $q=q_P$ and $q_0=q_{P_0}$. Rationalizing the square roots gives the exact difference

$$
H(f,q)-H(f,q_0)=-\sum_y\frac{w_y[L_y+Q_y]}
{(\sqrt{q_y}+\sqrt{q_{0y}})\,[H(f,q)+H(f,q_0)]}.
$$

The denominator is common to both contributions. It was nonzero on all evaluated cells. The two terms give an additive decomposition of the endpoint difference. Their weights depend on both fitted densities, so neither contribution alone is an independently fitted estimator.

| Coherent minus independent, in millionths of H | Ordinary mean [95% interval] | Stress mean [95% interval] |
|---|---:|---:|
| Linear contribution | −8.07 [−23.36, 7.22] | +1,296.16 [1,188.98, 1,403.34] |
| Quadratic contribution | +1.01 [−0.24, 2.26] | −5.53 [−9.08, −1.98] |
| Total | −7.06 [−22.12, 8.01] | +1,290.63 [1,183.43, 1,397.84] |

As a second check, hold the quadratic term fixed and compare the two normalized densities $r_\varnothing^2+\sqrt2 r_\varnothing\mathbb E_j u_s+(\mathbb E_P u_s^2+\mathbb E_{P_0}u_s^2)/2$ for $j=P,P_0$. Completing the square leaves half a variance and half the other second moment, both nonnegative. This isolates the linear term at $1/\sqrt2$ sensitivity. It helped on ordinary data by 0.0000342 and hurt on stress data by 0.0006601. Attenuating the signal changes the comparison, so this diagnostic does not establish a full-strength gain.

### Finite shots and what was timed

Each budget used 12 multinomial repetitions per dataset from each ideal joint law. The joint draw preserves the correlation of the estimates. We averaged the losses of the decoded laws. No shot was rejected.

| Shots | Ordinary coherent | Ordinary tuned dephased | Stress coherent | Stress tuned dephased |
|---:|---:|---:|---:|---:|
| 64 | 0.17562499 | 0.17561174 | 0.03075729 | 0.03106175 |
| 1,024 | 0.17561839 | 0.17560512 | 0.03068565 | 0.03103125 |
| 16,384 | 0.17561815 | 0.17560417 | 0.03067609 | 0.03102557 |
| 262,144 | 0.17561819 | 0.17560423 | 0.03067782 | 0.03102470 |

The CPU measurements start with in-memory training data and end after 1,024 density queries. For 24 ordinary and 12 stress datasets we used one warmup and seven randomized-order repeats per method on one BLAS thread, reporting the median of family-by-size medians. Development, simulated truth generation and scoring are excluded. The coherent timing includes a compiled classical state-vector simulation, while the dephased methods use exact analytic probabilities. Small timing differences can be sensitive to implementation.

The ordinary host pipeline alone took 13.351 ms for fitting, preparing pulse parameters, decoding 1,024 already available bit vectors and answering the queries. This omits quantum execution, routing, data transfer, resets and noise. It exceeds 8.992 ms for the classical quadratic estimator on this machine. These are implementation timings. There is no hardware wall-time measurement here.

## 5. Can a classical computer reproduce the output?

There are three distinct checks.

**Exact small circuits.** On the primary grid $N\le\log_2D$. The exact real state-vector cost is $O(N^2 2^N)$, polynomial in the size of the grid already materialized. The classical basis has $KD$ entries. The decoder can stream shots in $O(SKD)$ time, or form their Gram matrix and decode in $O(SK^2+DK^2)$. Neither approach needs a readout histogram of length $2^N$. Explicit grid construction continues to be exponential in dimension at fixed resolution per axis.

**Low-order approximation.** For $m_A=\mathbb E z_A$, use

$$
q_{\rm diag}=\left(r_\varnothing+\sum_{A\ne\varnothing}m_A r_A\right)^2+
\sum_{A\ne\varnothing}(1-m_A^2)r_A^2.
$$

This preserves every reference-interference term using only one- and two-site means. The full and diagonal residual variances are nonnegative with equal integrated mass by orthogonality. Thus $\mathrm{TV}(q,q_{\rm diag})\le\sum_A(1-m_A^2)\|r_A\|^2$. With exact moments the diagonal estimator had ordinary mean H 0.17561598, slightly better than the full version. The bond-8 classical approximation to those moments gave 0.17561600. Estimating the means is still a computational task.

**Full fourth-order tensor contraction.** These parity rotations are matchgates. [Jozsa and Miyake](https://arxiv.org/abs/0804.4050) analyze efficient simulation on a nearest-neighbor line. [Brod and Childs](https://arxiv.org/abs/1308.1463) establish universality for general matchgate circuits on much broader graphs. Those results leave this particular linked, single-sweep family undecided. We tested its actual readout with a matrix product state.

The simulator moves each visiting site along a chain, swaps tensor positions after the logical gate and truncates by singular values. For each ordered four-site string, split after the second insertion and contract left and right environments. This gives all required moments in $O(N^3\chi^3+N^4\chi^2)$ time and $O(N^2\chi^2+N^4)$ space at bond dimension $\chi$, plus density synthesis. The necessary bond dimension can grow. There is no claim of polynomial scaling at fixed error.

At bond 16, the mean Hellinger discrepancy from the exact primary fitted densities was $3.96\times10^{-8}$ on ordinary fits and $2.14\times10^{-7}$ on stress fits. On the 24 additional datasets we also ran exact 20-site circuits, larger than the 12 grid bits. Bond 48 gave a mean discrepancy of $1.36\times10^{-7}$ and maximum of $7.31\times10^{-7}$. These compare fitted densities with exact simulation, distinct from loss against population truth.

### The 78-site challenge

On the same 24 additional datasets we computed the full degree-four density at bonds 24 and 48. A separate bond-96 propagation tightened the bound on the bond-48 output using state overlap. There are 3,003 possible pair components, 3,082 basis rows including the reference, and 6,006 logical CNOTs per shot. Many bands can be empty.

| Family, eight fits each | H at bond 48 | Matched dephased | Tuned dephased | Classical quadratic | Classical dual | Largest bound for H at bond 48 |
|---|---:|---:|---:|---:|---:|---:|
| Six-variable sinusoid | 0.202909 | 0.202840 | 0.202978 | 0.203072 | 0.202883 | 0.000138 |
| Bent conditional chain | 0.438983 | 0.439736 | 0.438832 | 0.438781 | 0.438964 | 0.002629 |
| 12-bit high-order law | 0.063697 | 0.055590 | 0.066616 | 0.065429 | 0.060404 | 0.000285 |

The maximum H discrepancy between bonds 24 and 48 was $5.73\times10^{-6}$. Close agreement alone cannot certify the exact result. The bounds are too loose to resolve small differences on the bent chain. For every 12-bit stress fit the exact coherent circuit still loses to matched dephasing by at least 0.00149 after allowing for truncation. Bond-48 propagation plus moment extraction took roughly 6.5 to 8.8 seconds by family median, before synthesis, with concurrent workers. In synthetic tests with stronger unscaled pulses the simulation bounds could be inconclusive.

**Error accounting.** Within one monotone sweep, each truncated Schmidt vector is on the side already visited. Later gates in that sweep leave that side alone and later retained spaces are nested in the earlier retained spaces. The discarded branches are therefore orthogonal to the final retained branch, whose overlap with the untruncated sweep from the same input is $\prod_j\sqrt{1-p_j}$ for discarded squared weights $p_j$. Sum $\sqrt{1-\prod_j\sqrt{1-p_j}}$ over separate sweeps by the triangle inequality. This bounds the vector distance divided by $\sqrt2$ and hence the Hellinger error of sign measurements. We also compared the 48 and 96 states by direct overlap, adding the bound for the 96 state and taking the tighter of the two bounds.

To transfer the error from signs to densities, write a matrix whose columns are $\sqrt{P_s}(r_\varnothing+u_s)$. Its row norms give $\sqrt{q_P}$. For a second law, rotate the column coordinate to align its square-root probability vector with $\sqrt P$. A minimal plane rotation preserves row norms and cancels the common reference. Its distance to the identity in operator norm equals the Euclidean gap between the two square-root sign vectors. Changing the weights and rotating the residual each cost at most $\sqrt B$ times that gap in Frobenius norm since every $\|u_s\|=\sqrt B$. Comparing the unrotated matrices also gives the ordinary contraction factor 1. Consequently $H(q_P,q_{P'})\le\min(1,2\sqrt B)H(P,P')$. By the triangle inequality the same error bounds differences in population H. The bounds cover truncation, with floating-point roundoff outside the guarantee.

## 6. Interpretation and files

The independent amplitudes remove the old quadratic suppression. The remaining difficulty is learning which direction to move the density. In particular, the connected term systematically moved the high-order stress fits away from the true law. A useful future criterion is whether a rule for choosing the sign and size of that correction predicts held-out Hellinger improvement better than an equally informed classical shrinkage rule.

The circuit archive includes four witness programs and twelve fitted examples with unconditional decoding. A randomized example is a single realization of the dephasing control. AMP_GATES.md explains how to generate the full ensemble. All twelve fitted programs reproduced independent parity-block calculations within $2.1\times10^{-15}$ in maximum joint probability discrepancy. The research archive adds the calibration, training pipeline, exact and tensor simulations, discrete and continuous scoring tables, timings, and replay instructions.
