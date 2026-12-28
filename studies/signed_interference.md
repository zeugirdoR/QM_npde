# Signed Droplet interference from independent observations

**The sign carries useful statistical information. A classical update can use it directly.** On 768 new datasets the signed circuit beat the reversed and matched dephased circuits in mean Hellinger distance. On ordinary densities the primary pulse did no better than omitting interactions. A smaller pulse beat the no-interaction control on a fresh replication. The separately calibrated classical square-root update was more accurate on both suites and took less CPU time.

This is a hybrid estimator for classical data. All signs and magnitudes are calculated from observations before the circuit runs. No circuit measurement controls a later operation, no outcomes are discarded, and the protocol needs no state tomography. A classical processor also constructs the density from the measured signs. All quantum results are simulations. The study does not establish a speedup on quantum hardware.

![Paired Hellinger comparisons for signed interference](signed_interference.png)

## 1. What ignorance minimization determines

I used the supplied Spacetime_From_Ignorance.tex in antigravity/simplification/spacetime_ignorance/paper, especially equations I-delta, hellinger-hilbert, two-actions and droplet. The experiment uses the normalized self-dual objective

$$
I_{1/2}(p:q)=2\|\sqrt p-\sqrt q\|_2^2=4\left(1-\sum_y\sqrt{p_y q_y}\right)=4H^2(p,q).
$$

This is also an exact specialization of the escort action. With counting measure, unit reference, $\nu=\beta=1/2$, point discrepancies $D_y=I_{1/2}(\delta_y:p)=4(1-\sqrt{p_y})$, and a normalized law on $D$ cells,

$$
\mathcal A'(q)=\sum_y D_y\sqrt{q_y}+2\sum_y(\sqrt{q_y}-1)^2
              =2D-2+I_{1/2}(p:q).
$$

This use of normalized outputs and point discrepancies is a modeling choice. The divergence gives the ordering of specified directions. It leaves the circuit, basis, regularization, and amount of motion open. The unrestricted unnormalized minimization and the circuit-constrained problem are distinct.

### Observation split and pair amplitudes

Split independent, identically distributed observations in half, $A,B$. Fit the basis on $A$ and use $B$ for the sign. Swap roles, execute both frozen circuits independently and average their decoded **densities**. Both branches share data and their outcomes are paired at the dataset level. Each individual score uses observations independent of the fitted basis. This avoids reusing a fluctuation to propose and endorse its own direction. The other half is a training block for the score, so external validation still matters.

On a unit cube with $d$ coordinates, $b$ bits per coordinate and $D=2^{bd}$ equal cells, let $v=\sqrt{p_A}$ be the fitted pilot root. Use mutually orthogonal Walsh components

$$
v=r_\varnothing+\sum_i r_i+\sum_{i<j}r_{ij},\qquad \sum_U\|r_U\|^2=1.
$$

A pair has its own spectral band. Its component need not equal the product of the singleton components. The pilot selects a smoother on a 75/25 split within $A$, adjusts root spectral gains and uses leave-one-quarter-out estimates for a tangent correction. For each Walsh coefficient its estimated energy is the squared root coefficient and its variance estimate is $3/4$ times the sum of squared deviations over the four omitted-quarter roots. Assign nonconstant modes with energy at most variance to the singleton and pair bands, sorted by energy-to-variance ratio in near-equal counts. Order labels by their mean site index, breaking ties by singleton then lexicographic order. Other modes form the reference. The numerical thresholds and pilot are in pairamp.encode, turns.source and model.pilot. The primary width is $N=d\min(b,2)$.

For a bit vector convert bit $i$ to $s_i=\pm1$. The shot law on the grid is

$$
K_s(y)=\left[r_\varnothing(y)+\sum_i s_i r_i(y)+\sum_{i<j}s_i s_j r_{ij}(y)\right]^2.
$$

Every $K_s$ is nonnegative and sums to one by orthogonality. The density estimator averages these mass vectors and multiplies by $D$ for density heights. Samples from the circuit are random features for the density decoder. They are not direct observations from the target law.

## 2. The signed pulse

Prepare the vacuum. Apply the following gate to each edge once,

$$
U_{ij}(a_{ij})=\exp(-i a_{ij}Y_iX_j),\qquad i<j.
$$

First visit all pairs among sites 1 through $N-1$ in lexicographic order, then visit $(0,j)$ for increasing $j$. These gates mix 00 with 11 and 01 with 10. They generally do not commute since $[Y_iX_j,Y_jX_k]=2iY_i Z_jX_k$. Measure every qubit along $M_x=x Z+\sqrt{1-x^2}X$ using a final Y rotation. With zero angles all signs are independent with mean $x$.

Let $q(a)=\mathbb E_a K_s$ and write $q_0=q(0)$. A small pulse on edge $ij$ adds $a_{ij}|ij\rangle$ to the vacuum. For a sign product indexed by a subset $S$, its first derivative is zero unless $i,j\in S$. In the latter case the derivative equals $2(1-x^2)x^{|S|-2}$. In particular, one-site means have zero derivative, and the pair response is diagonal in the edge labels. The interference changes pair information at first order.

Let $q_{\rm ind}(x_1,\ldots,x_N)$ be the decoded law for independent signs with those means. Its multilinear extension substitutes $\prod_{k\in S}x_k$ for each moment. This gives an exact, classically computable tangent,

$$
d_{ij}=\left.\partial_{a_{ij}} q\right|_0=
2(1-x^2)\left.\partial_{x_i}\partial_{x_j}q_{\rm ind}\right|_{x_k=x}.
$$

At $x=0$ this becomes $4(r_\varnothing r_{ij}+r_i r_j+\sum_{k\ne i,j}r_{ik}r_{jk})$. The implementation includes the residual terms at arbitrary tilt. Each $d_e$ sums to zero.

With $\widehat p_B$ the independent empirical cell law, the negative derivative of ignorance is

$$
\boxed{g_e=2\sum_y d_e(y)\left[\sqrt{\widehat p_B(y)/q_0(y)}-1\right].}
$$

Terms on structurally empty cells are taken as zero. All active calibrated tilts satisfy $|x|<1$, so a zero null mass implies that all sign laws vanish on that cell. The $x=1$ boundary in development serves as an unmodified pilot control.

**Why the sign is determined.** At fixed pulse magnitude, a positive $g_e$ chooses positive $a_e$, and a negative $g_e$ chooses negative $a_e$. The local expansion is $I(a)-I(0)=-g^T a+O(\|a\|^2)$. If $J_e=\sum_y d_e(y)^2/q_0(y)$, then $J_e$ is the one-coordinate population curvature at $p=q_0$. Use a diagonal quadratic approximation penalized by $\lambda/m$, where $m=|B|$. Minimizing $-g^T u+\tfrac12\sum_e(J_e+\lambda/m)u_e^2$ with $|u_e|\le1/\sqrt{N-1}$, then damping by $\eta$, gives

$$
a_e=\eta\,\operatorname{clip}\left(\frac{g_e}{J_e+\lambda/m},
-\frac1{\sqrt{N-1}},\frac1{\sqrt{N-1}}\right).
$$

The exact empirical gradient and the chosen positive diagonal metric ensure $g^Ta\ge0$. The metric discards off-diagonal curvature. Finite pulses and population risk require separate checks.

Independence does not remove the bias of $\sqrt{\widehat p_B}$. Expectations of finite-sample statistics on a multinomial grid are polynomials in cell masses, whereas the population square root is generally nonpolynomial. We also tested an independent smoothed root and the local score $\sum_y d_e(y)(\widehat p_B(y)/q_0(y)-1)$. The latter has expectation equal to the population negative gradient plus $\sum_y d_e(y)(\sqrt{p_y/q_0(y)}-1)^2$ for cell masses. The error is bounded by $2\|d_e/q_0\|_\infty H^2(p,q_0)$ when the reference has positive support.

### A finite-step guarantee without measurement feedback

For the empirical target, write $A=g^Ta$ and $L=\sum_e|a_e|$. Scale every pulse by $t\ge0$. In the measurement basis the state vector obeys $\|\psi''(t)\|\le L^2$ by the product rule and unit generator norms. For each cell the root mass is the norm of $\mathrm{diag}(\sqrt{K_s(y)})\psi(t)$. The weighted sum of these norms, with weights $\sqrt{\widehat p_B(y)}$, is convex in the state and 1-Lipschitz by Cauchy–Schwarz and normalization of every shot. Its supporting plane at zero angle, evaluated along the state tangent, gives

$$
I(0)-I(ta)\ge t A-2t^2L^2 .
$$

Thus $t=\min(1,A/(4L^2))$ guarantees an empirical decrease for $A>0$, with zero motion when $L=0$. This is a sufficient step, often very conservative. All 1,536 primary branch inequalities passed numerically. The median nonzero guaranteed multiplier on ordinary data was 0.000123, giving a mean change of only $-3.90\times10^{-9}$ in population H after the two branches were averaged.

### Two-qubit check

Use just a constant reference and a pair amplitude of norm 0.1 on two cells with opposite signs. At $x=0$, independent counts $(2,0)$ and $(0,2)$ gave scores $+0.562850$ and $-0.562850$. Choosing $\pm\pi/8$ gave first-cell masses 0.570356 and 0.429644. Empirical ignorance fell from 1.171573 to 0.979123 for either observation pattern. This demonstrates the mechanism. These two counts cannot independently validate the result they selected.

## 3. What the experiments measured

The primary evaluation used 576 datasets from six ordinary families and 192 from three stress families. The ordinary laws were a 2D curved ridge, a 4D periodic chain, a 4D beta mixture, a 6D sinusoid with uniform proper marginals, a 3D block density, and a 4D bent conditional chain. Stress laws used uniform jitter within 4-, 8- and 12-bit cells with constructed parity and inner-product interactions. Each family had 48 ordinary or 32 stress draws per sample size, with 4,096 or 65,536 training rows, balanced across the two sizes. All comparators used the same rows. Two older classical methods used all the rows for a single pilot. The new root and tangent controls used exactly the signed circuit's splits.

The 96 separate calibration datasets came from the ordinary families. A 511-entry grid for each method included seven tilts, empirical, smoothed and local scores, four penalties, six scales and a zero-pulse option at each tilt. Calibration used simulated population loss on the development data. The coherent method selected the empirical score, $x=0.93$, $\lambda=8$, $\eta=0.5$. The dephased optimum used the smoothed score and $(0.99,0.01,0.25)$. The classical root update selected the empirical score and $(0.8,0.5,2)$. The development families were familiar. The 768 primary, 24 additional width-test and 360 replication datasets had distinct seeds and excluded 8,112 earlier seeds.

Population scoring used the continuous truth $f$ and the fitted cell masses $q$,

$$
H(f,q)=\left[1-\sum_y\sqrt{q_y}\,w_y\right]^{1/2},\qquad
w_y=\sqrt D\int_{C_y}\sqrt{f(u)}\,du .
$$

This includes within-cell error. Block and stress weights are exact, the sinusoid uses a converged Fourier calculation, and the other laws use eight scrambled Sobol integrations of $2^{19}$ points. These weights were unavailable to the sign estimator. Nominal paired 95% intervals use strata defined by family and sample size, equal stratum weights and a Welch approximation. They describe fresh observations from the selected populations. They are unadjusted for multiple comparisons.

### Controls and their meaning

- **No interactions** keeps the calibrated readout tilt and basis while setting all angles to zero. This is the essential control for the benefit of the interaction itself.
- **Matched dephasing** independently randomizes the sign of each pulse at every repetition, with unchanged magnitudes. Starting from vacuum, this gives exactly the same density matrix as fully dephasing in the computational basis after every pulse before the final tilt. The resulting classical process flips both bits of edge $e$ with probability $\sin^2 a_e$. Thus a product moment on subset $S$ is $x^{|S|}\prod_{e\in\delta(S)}\cos(2a_e)$ over edges crossing its cut. The separately tuned version uses its own calibrated parameters.
- **Classical root update** takes $d=\sum_e a_e d_e$ and replaces the pulse sweep by the normalized cellwise square of $\sqrt{q_0}+d/(2\sqrt{q_0})$. The first-order density derivative is identical because $\sum_y d(y)=0$. This is a direct estimator. We tested both matched settings and independent calibration.
- **Classical tangent state** uses the normalized vacuum plus $\sum_{i<j}a_{ij}|ij\rangle$, followed by the same tilt. It agrees with the coherent circuit to first order, including the sign of each edge. Its selected settings equal the coherent settings.
- **Full-data classical comparators** use the common pilot with a quadratic correction on three overlapping address cuts, or sequential shrinkage of uncertain Walsh and Fourier root components by 35% and 10%. The quadratic correction uses the same 0.08 scale as the preceding study. The simpler validation-selected smoother and the previous pair circuit are also included.

### Primary comparisons

| Method | Ordinary mean H | Stress mean H | Ordinary CPU ms | Stress CPU ms |
|---|---:|---:|---:|---:|
| Signed circuit | 0.18085177 | 0.03240854 | 33.08 | 8.60 |
| Signs reversed | 0.18086687 | 0.03261725 | — | — |
| All angles made positive | 0.18085610 | 0.03256459 | — | — |
| No interactions | 0.18085063 | 0.03264380 | 25.73 | 7.94 |
| Matched dephasing | 0.18085920 | 0.03250836 | 33.29 | 8.85 |
| Tuned dephasing | 0.18086276 | 0.03257961 | 33.31 | 8.63 |
| Classical tangent state | 0.18085195 | 0.03245074 | 33.18 | 8.77 |
| Classical root, matched settings | 0.18084376 | 0.03257106 | 31.70 | 8.48 |
| Classical root, tuned | 0.18076440 | 0.03130725 | 31.95 | 8.37 |
| Full-data classical quadratic | **0.17537369** | 0.03288250 | 9.21 | 5.54 |
| Full-data classical dual shrinkage | 0.17551190 | **0.03014235** | 9.95 | 5.60 |
| Fast classical smoother | 0.17666976 | 0.03718815 | 0.83 | 0.99 |
| Previous pair circuit | 0.17548949 | 0.03015993 | 13.32 | 5.82 |

In millionths of H, the signed circuit minus matched dephasing on ordinary data was −7.43 [−8.64, −6.22]. Against separately tuned dephasing it was −11.00 [−14.37, −7.62]. Against no interactions it was +1.14 [−0.90, +3.17]. Part of the apparent coherence advantage comes from dephasing making a fitted baseline worse. Recalibrating by training sample size made the ordinary comparison with tuned dephasing inconclusive at −1.07 [−10.50, +8.36].

On stress data the signed circuit gained 0.00023526 over omitting the interaction and 0.00009982 over matched dephasing. However, the tuned classical root estimator beat the circuit by 0.00110129 [0.00096914, 0.00123344]. On ordinary data that classical gain was 0.00008737 [0.00006321, 0.00011152]. Both use the identical observation splits.

### Sign mistakes and finite steps

Analytic directional derivatives of the empirical ignorance agreed with central differences to within $4.8\times10^{-11}$ over 1,536 branches. Among 1,152 ordinary branches, 910 were population descent directions, 209 were uphill and 33 were within $10^{-12}$ of flat. These counts are descriptive since the two branches share data. At the actual pulse length 776 improved the single-branch population loss and 342 worsened it, with the rest essentially tied. The mean empirical gain was negative at that length, despite a nonnegative estimated initial gain on every branch. A correct derivative cannot prevent overshooting.

### Fresh replication of a smaller pulse

An exploratory step sweep suggested halving every primary angle. We froze that change and drew 360 additional datasets, 20 per family and size. The eight-fold version fits on seven eighths of the observations, scores on the remaining eighth and averages eight fitted laws. In both versions matched dephasing receives the changed angle magnitudes. The separately tuned controls retain their original calibrations. The eight-fold results share the replication observations with the two-fold results.

| Method | Ordinary, two folds | Ordinary, eight folds | Stress, two folds | Stress, eight folds |
|---|---:|---:|---:|---:|
| Signed half pulse | 0.18079369 | 0.17583178 | 0.03239323 | 0.02976400 |
| No interactions | 0.18079572 | 0.17583198 | 0.03249849 | 0.02977095 |
| Matched dephasing | 0.18079719 | 0.17583207 | 0.03243805 | 0.02976837 |
| Tuned dephasing | 0.18080196 | 0.17586332 | 0.03238547 | 0.03002544 |
| Classical root, matched settings | 0.18079228 | 0.17583170 | 0.03245657 | 0.02976656 |
| Classical root, tuned | 0.18068340 | 0.17575370 | 0.03084952 | **0.02850242** |
| Full-data classical quadratic | **0.17563363** | **0.17563363** | 0.03311473 | 0.03311473 |
| Full-data classical dual shrinkage | 0.17577385 | 0.17577385 | **0.03048507** | 0.03048507 |

The smaller coherent pulse improved on the no-interaction baseline in ordinary two-fold fits by $2.03\times10^{-6}$ [1.01, 3.06] and in ordinary eight-fold fits by $0.196\times10^{-6}$ [0.110, 0.281], with interval endpoints also in millionths. Its two-fold stress advantage over separately tuned dephasing did not replicate. The eight-fold stress circuit beat the two older full-data controls. The tuned classical root update still had a lower average H in all four comparisons. The much larger shift from two to eight folds is evidence that the amount of pilot data matters more than the small pulse effect here.

### Finite shots and runtime

For the primary two-fold model, each total shot budget was divided equally between the two programs. We used 12 multinomial repetitions per dataset and averaged losses after decoding, retaining all joint correlations.

| Total shots | Ordinary signed | Ordinary tuned dephased | Stress signed | Stress tuned dephased |
|---:|---:|---:|---:|---:|
| 64 | 0.18085749 | 0.18086997 | 0.03248957 | 0.03265707 |
| 1,024 | 0.18085217 | 0.18086315 | 0.03241150 | 0.03258323 |
| 16,384 | 0.18085177 | 0.18086277 | 0.03240860 | 0.03258041 |
| 262,144 | 0.18085178 | 0.18086276 | 0.03240826 | 0.03257961 |

Primary CPU timings start with training data in memory and end after 1,024 queries. There were 24 ordinary and 12 stress datasets, one warmup and five timed repeats per method in random order, with one BLAS thread. The summary is the median of family-by-size medians. The coherent row includes a compiled state-vector simulation. Analytic dephasing uses the cut formula. Small runtime differences are implementation-sensitive.

Classical work for the ordinary signed estimator alone took 33.13 ms to fit, prepare parameters, decode 1,024 already available shot records and answer queries. Device execution, transfer, routing and noise are omitted. For the eight-fold replication, a separate timing run on 12 ordinary and six stress datasets used three timed repeats and omitted unused validation smoothers. Ordinary medians were 132.91 ms for the simulated circuit, 128.92 ms for the tuned root update and 8.95 ms for classical quadratic. Stress medians were 42.54, 42.08 and 5.30 ms respectively. These timings provide no evidence of an end-to-end device speedup.

## 4. Classical simulation

The leading signed signal has a classical formula. For the full circuit, let $G_{UV}=\mathbb E[s_{U\triangle V}]$, with $s_S=\prod_{i\in S}s_i$. The mass at each cell is $r(y)^TG r(y)$ for the vector of basis components $r(y)$. Only sign moments of order at most four are required. The polynomial classical tangent state calculates all of them in $O(N^4)$ time before density synthesis, as verified by 80 dense comparisons. The actual circuit can generate higher excitations, so this approximation is distinct from exact propagation.

The primary width satisfies $N\le\log_2 D$. A full $O(N^2 2^N)$ simulation is already polynomial in the size of the explicit grid. The basis itself has $O(N^2D)$ entries and synthesizing the density from its Gram matrix takes up to $O(N^4D)$. This estimator does not escape grid growth with dimension.

For a stronger test we used a moving matrix product state and contracted all four-point strings by splitting after the second insertion. At bond dimension $\chi$ this takes $O(N^3\chi^3+N^4\chi^2)$ time plus density synthesis. The required bond can grow. On primary cases at bond 16, the mean H gap between exact and simulated densities was $2.05\times10^{-10}$ for ordinary fits and $1.17\times10^{-7}$ on stress fits. On 24 additional 12-grid-bit datasets we also ran exact 20-site simulations. The bond-24 approximation had mean H error $1.43\times10^{-6}$ and maximum $3.22\times10^{-5}$.

We then used 78 sites on the same 24 additional datasets. A circuit at this width has 3,003 pair pulses and 6,006 logical CNOTs per shot. The mean fitted-density H gap between bonds 8 and 24 was $4.57\times10^{-5}$. No dense 78-site answer was assumed.

| 78 sites, eight fits per family | H at bond 24 | Tuned dephased | Classical root | Largest bound on truncation error |
|---|---:|---:|---:|---:|
| Six-variable sinusoid | 0.20297674 | 0.20298902 | 0.20295516 | 0.000049 |
| Bent conditional chain | 0.45502597 | 0.45508039 | 0.45500949 | 0.015657 |
| 12-bit high-order law | 0.05768456 | 0.05829196 | 0.05531426 | 0.016634 |

**How the bounds were obtained.** In a one-way tensor sweep the next retained left subspace is nested in the previous retained subspace tensored with the next site. Gates yet to be applied in the sweep leave the visited sites untouched. Thus the discarded branches are orthogonal to the final retained branch, whose overlap with the untruncated sweep from the same input is $\prod_j\sqrt{1-p_j}$, using the discarded squared weights $p_j$. The same argument applies in the reverse direction. Sum $\sqrt{1-\prod_j\sqrt{1-p_j}}$ over sweeps and cap at one to bound sign-law H by the state distance.

For a common decoder and sign laws $P,P'$, the H gap contracts further by at most $\min(1,2\sqrt B)$, where $B=\sum_{U\ne\varnothing}\|r_U\|^2$. To see this, form a matrix with columns $\sqrt{P_s}(r_\varnothing+u_s)$ where $u_s=\sum_{U\ne\varnothing}s_U r_U$ has norm $\sqrt B$. The row lengths are the decoded square-root masses. Rotate the columns of the second matrix with the minimal plane rotation aligning the two square-root sign vectors. This preserves row lengths and cancels the common reference. Changing the weights and rotating the residual each cost at most $\sqrt B\|\sqrt P-\sqrt{P'}\|$ in Frobenius norm. The unrotated comparison gives the factor one as well. The two-fold bound is the root mean square of the branch bounds by joint convexity of squared H. These are truncation bounds, excluding floating-point error.

Those wide bounds are too large to certify several small rankings. The experiments find no evidence of resistance at the tested scales and make no worst-case hardness claim.

## 5. Reproduction and limitations

The supplied programs use CNOT, Y rotation, CNOT for each edge and one merged rotation per site at readout. The compiler and decoder need only NumPy. The 24 fitted logical programs agreed with the independent simulator to within $1.5\times10^{-15}$ per joint probability. Four additional two-site programs demonstrate sign reversal. Randomized examples are single realizations, so the control needs fresh independent signs per shot. The full archive contains the scoring weights, fitted bases, schedules, timing records, gate checks and simulations.

The key distinction is between determining a good direction and implementing it advantageously. Once the signed score has been calculated from ordinary observations, a classical estimator can use that same information immediately. For this circuit the useful first-order change is shared with that estimator. The tests found no reliable joint gain in accuracy and speed from simulating the additional noncommuting evolution.
