# Noncommuting interference between learned Droplet subspaces

**The pulse order has a measurable effect, but it did not deliver a quantum advantage.** On 576 fresh multivariate datasets the coherent filter reduced mean Hellinger distance by 0.00010459 versus its starting estimator. Almost the entire gain survived dephasing. The remaining difference of 0.00000060 was statistically inconclusive. An exact classical calculation reproduced the coherent law within $7\times10^{-18}$ per cell and took less time than the circuit host path, even with an instant device response.

![Accuracy on the six families and paired controls for coherence](noncommuting_results.png)

All quantum results are ideal simulations. The classical inputs are ordinary independent observations. Fitting and compiling are done once before any gate runs. The circuit has no intermediate measurements, feedback from outcomes, tomography, or postselection. Every address is counted. The density estimates are piecewise constant on a finite multivariate grid.

## 1. Learn two overlapping subspaces

Let $D=B^d=2^m$ and $B=2^b$. A cell in the unit cube is a vector of $d$ bin indices packed into an $m$-bit address. The output density on cell $x$ is $Dq_x$. For the self-dual ignorance convention,

$$I_{1/2}(p,q)=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q).$$

Use the preceding classical gradient estimate $p$ as the starting distribution. Let $s=\sqrt p$. Four pilot roots $b_j$ are fitted with one quarter of the observations omitted in each fit. Write $\bar b=\sum_j b_j/4$ and $b_*=\bar b/\|\bar b\|$. This is the Hellinger barycenter of the pilot fits because it maximizes the summed affinities. It is a regularization target. The overlapping fits are not independent observations of the truth.

For either the Walsh basis $W$ or the unitary multidimensional complex Fourier transform $F$, write $c=Us$, $c_j=Ub_j$. Estimate the instability of each root coefficient by
$$V_k=\tfrac34\sum_{j=1}^4 |c_{jk}-(U\bar b)_k|^2.$$
This delete-group jackknife scatter is a proxy. It need not be an unbiased variance estimate for a nonlinear estimator. In particular the omitted fits are pilots and the full root has also had a gradient update.

In each basis solve the penalized root approximation
$$\min_z\quad \|Us-z\|^2+\kappa\sum_{k:z_k\ne0}V_k.$$
Keeping a coefficient costs $\kappa V_k$, while removing it costs $|c_k|^2$. The high-instability set is therefore $|c_k|^2\le\kappa V_k$. Always keep the constant and modes with $V_k\le10^{-22}$. Equalize the energies and scatters of conjugate Fourier pairs. Use the two removal masks to define
$$P=W^T\operatorname{diag}(M_W)W,\qquad Q=F^\dagger\operatorname{diag}(M_F)F.$$
These are **real orthogonal projectors** on the same address space. They select directions to couple to the marker. The actual circuit does not discard those coefficients. We chose these bases and this penalty for their complementary sensitivity to binary patterns and periodic structure. Ignorance does not uniquely determine those design choices.

Overlap by itself does not imply noncommutation. For example two nested projections commute. Here the median ranks of $P$ and $Q$ were 539 and 231. On 509 fitted inputs each ordered product had norm above $10^{-10}$, showing that the spaces interact. On 397 inputs $\|(PQ-QP)s\|>10^{-10}$, which certifies operator noncommutation for those fits. Equality on a particular input alone does not prove commutation.

## 2. A shared memory qubit

Prepare $s$ on the address register and $|0\rangle$ on one marker qubit. In units with $\hbar=1$, use the Hamiltonians
$$H_P=P\otimes Y,\qquad H_Q=Q\otimes(\cos\phi\,Y+\sin\phi\,Z).$$
Apply $U_P(a)=e^{-iaH_P}$ **first**, then $U_Q(b)=e^{-ibH_Q}$. Below, the subscript $P\to Q$ denotes chronological order. An elementary controlled pulse has the form
$$U_K(t)=I+K\otimes[(\cos t-1)I-i\sin t\,A_K].$$
Use the local Walsh or Fourier basis, a mask-controlled $R_y(2t)$, and inverse basis changes. Conjugating the second marker rotation by $R_x(\phi)$ tilts the marker axis. The two physical generators can fail to commute because of either the address or the marker. The test below separates the address commutator from the other effects.

The dephased circuit coherently copies the marker into an unused qubit between pulses, then ignores that record. This exactly removes the off-diagonal marker terms in the computational basis. Neither circuit reads out an intermediate result.

### Exact law and the noncommuting signal

Set $x=s$, $u=Ps$, $v=Qs$, $z=QPs$, $w=PQs$. Let $i=\sin^2(a/2)$, $j=\sin^2(b/2)$ and write squares and products of vectors componentwise. The midpoint-dephased law is
$$
d_{P\to Q}=(1-i)(1-j)x^2+i(1-j)(x-2u)^2
 +(1-i)j(x-2v)^2+ij(x-2u-2v+4z)^2.
$$
For example, after the first pulse the marker components are $x+(\cos a-1)u$ and $\sin a\,u$. After dephasing, each is propagated separately. Squaring and summing gives the expression above. At the second pulse the $Z$ term contributes only imaginary amplitudes on each real input component, so the dephased law is independent of the tilt.

If the marker remains coherent the two components cross, giving the exact signed contribution
$$
\boxed{q_{P\to Q}=d_{P\to Q}+2\cos\phi\sin a\sin b\,[u v-x z].}
$$
For reverse order, keep the angles attached to their projectors and replace $z$ by $w$ in both formulas. The interference term integrates to zero because $\langle u,v\rangle=\langle x,z\rangle$. Positivity follows from the unitary circuit for every physical tilt. Real input and conjugate-paired masks are important for these identities.

A coherent versus dephased contrast alone can be present even for commuting projections. Subtract the reverse-order contrast as well,
$$
\boxed{(q_{P\to Q}-d_{P\to Q})-(q_{Q\to P}-d_{Q\to P})
  =2\cos\phi\sin a\sin b\,s\odot[P,Q]s.}
$$
This four-circuit difference isolates the address commutator. Its maximum numerical discrepancy across all 576 fits was $1.12\times10^{-17}$ per cell. The contrast exceeded $10^{-10}$ in half its absolute sum on 397 datasets.

### Learning the tilt before execution

Write $q=d+\eta r$, with $r=2\sin a\sin b(uv-xz)$ and $\eta=\cos\phi$. For fixed masks and angles the training criterion is a concave affinity in $\eta$,
$$
A(\eta)=\sum_x b_{*x}\sqrt{d_x+\eta r_x+10^{-10}/D}.
$$
The tiny floor has constant total added mass. The sign of $2A'(\eta)$ is the sign of $\sum b_{*x} r_x/\sqrt{d_x+\eta r_x+10^{-10}/D}$. Bisection over $[-1,1]$ with 28 steps gives the maximizer $\eta_*$ to numerical precision. A development-calibrated multiplier shrinks this to $\eta=0.125\eta_*$. The selected settings were $\kappa=1$, $a=0.75$ and $b=0.50$ radians, Walsh first.

**This choice already computes the vectors needed to evaluate the final law classically.** The fitting procedure uses no quantum feedback, but it has no computational reason to run the circuit once these vectors are available. The fixed-angle alternative below removes the need for this tilt optimization and retains an exact fast classical simulation.

## 3. What the circuit escapes, and what remains easy

### An explicit separation from the earlier model

Any positive mixture of cell permutations can only decrease the sum of the largest $k$ cell masses for every $k$. On 426 of 576 fits, a sorted partial sum increased by more than $10^{-10}$. These outputs cannot be represented by the previous random-permutation mechanism acting on that same input. The largest violation was 0.00311.

A stronger test allows **every retuning of the two dephased pulse angles**, both orders, and random mixtures of those choices, for fixed $P,Q,s$, one visit to each projector and the specified marker axes and dephasing basis. The dephased formula places all those outputs inside the convex hull of just five probability vectors,
$$x^2,\ (x-2u)^2,\ (x-2v)^2,\ (x-2u-2v+4z)^2,\ (x-2u-2v+4w)^2.$$
For each coherent law, remove its least-squares projection onto the affine span of these vertices and scale the residual into a statistic $f\in[0,1]^D$. Directly check the separating gap $f^Tq-\max_i f^TV_i$. A positive gap lower-bounds total variation to every member of the hull. This last check remains valid if the least-squares fit is imperfect.

The gap exceeded $10^{-10}$ on **448 fits**, $10^{-8}$ on 416, and $10^{-6}$ on 235. The maximum was $3.86\times10^{-5}$. These are numerical witnesses with a specific comparator class. They establish a difference in output. Accuracy requires a separate comparison. A failure to find a gap is inconclusive. This result does not cover other dephasing bases, additional visits, or relearning the projectors.

### The exact classical route

The law above requires two Walsh and two Fourier projections to get all of $u,v,z,w$, with fewer needed for a single order. Each uses fast transforms. After fitting the pilots, the full two-pulse estimator requires $O(D\log D)$ work and $O(D)$ storage for fixed precision, including the scalar tilt search. This is polynomial in explicit grid size and exponential in the number of address bits. More generally the reused one-qubit marker can always be simulated as two length-$D$ complex vectors, at cost $O(LD\log D)$ for $L$ pulses. Noncommutation does not remove this compact representation.

The analytic classical output agreed with explicit marker evolution within $6.94\times10^{-18}$ per cell on all main tests. Thus no estimator advantage over an equally informed classical computer is possible for the **exact output law** of this particular construction. A device could have implementation-dependent timing differences. The measurements below found none in its favor.

### Four-pulse control

We also isolated the interaction using a group commutator, a standard construction for [commutator product formulas](https://arxiv.org/abs/1211.4945). With both marker axes $Y$, apply $P(a),Q(\sigma a),P(-a),Q(-\sigma a)$ in chronological order. Its total unitary is
$$I+\sigma a^2[P,Q]\otimes I+O(a^3).$$
The loop is the identity at every duration if $P$ and $Q$ commute. Choose $\sigma$ from the sign of $\langle b_*-s,[P,Q]s\rangle$ to point toward the empirical root target at leading order in signed amplitude. This is only a local direction and gives no finite-step population guarantee. At the selected $\kappa=0.25$, $a=0.75$, mean H was 0.17563837 versus 0.17563882 for the input, an inconclusive change. Dephasing the marker after each of the first three pulses gave **0.17560103**, better by 0.00003735 with interval [0.00001795, 0.00005675] for coherent minus dephased.

A second loop tilted the $Q$ axis by $\pi/4$ and used $\kappa=1$, $a=0.75$. It reached 0.17560617 versus 0.17557276 dephased. The difference was inconclusive. That loop also includes marker-axis noncommutation, so it does not isolate the address commutator.

## 4. Statistical test

### Benchmark and controls

We used 576 earlier datasets for development, then **576 disjoint fresh datasets** for the main comparison. Each of six families had 48 datasets at 4,096 observations and 48 at 65,536. The curved 2D ridge used 256 cells. The periodic 4D chain, 4D beta mixture, 6D joint mode with uniform proper marginals, 3D block density and bent 4D conditional beta chain each used 4,096. These are new samples from previously used families. No test density or test score is passed to the training routine.

The pilot uses a 75/25 split to choose from empirical, dyadic, Fourier and cosine fits, then selects a root smoothing rule and refits. Let $s_0$ be its full-data root. The earlier gradient uses periodic translations $s_h,b_h$ of $s_0,b_*$, weights $w_0=1$, $w_{\pm e_j}=-1/(2d)$ for single-coordinate unit shifts and inner products $c_h=s_h^Ts_0$, $d_h=b_h^Ts_0$. It normalizes and squares
$$s_0+0.375(s_0^Tb_*)\sum_h w_h(c_h^3b_h-d_hc_h^2s_h).$$
The previous interference control is the phase-protected Walsh averaging estimator from the preceding study. The direct classical shrinkage comparison normalizes and squares $(I-0.20Q)(I-0.30P)s$. It is allowed to use the same learned masks.

The first development sweep tested $\kappa\in\{1/16,1/4,1,4\}$, both orders, signed pulse pairs, independently retuned dephasing, classical shrinkage and loops. The second sweep at $\kappa=1$ refined both orders, single projections, classical weights and adaptive tilt. Selection minimized development mean H. The dephased optimum was independently the same forward angles as the selected coherent model. The selected fixed, common-axis coherent alternative was Fourier at 0.375 then Walsh at 0.625. It reached 0.17554354 versus 0.17554194 after dephasing at those angles. Search grids and all mean scores are included. The adaptive primary model was fixed before generating the main test rows.

For continuous truth $f$ on cells $B_i$, define $a_i=\sqrt D\int_{B_i}\sqrt f$. Ordinary Hellinger distance is $H(q)=\sqrt{1-\sum_i a_i\sqrt{q_i}}$. This includes the error from binning. Cell integrals used exact block weights, a checked Fourier series for the six-dimensional case, and eight scrambled Sobol rules of $2^{19}$ points for the others. The estimated quadrature standard error for the coherent versus dephased difference was $3.05\times10^{-10}$. Intervals are nominal paired 95% intervals with equal weights on the 12 strata, separate within-stratum variances and Welch–Satterthwaite degrees of freedom. They omit integration error, hardware effects and model-selection multiplicity. Subgroups and stress tests are exploratory.

| Method | Mean H |
|---|---:|
| Original pilot | 0.175866521 |
| Starting classical gradient | 0.175638817 |
| Previous commuting filter | 0.175630906 |
| Direct classical root shrinkage | 0.175546924 |
| Best single projection | 0.175543459 |
| Reverse order, same physical settings | 0.175535822 |
| Random order, equal mixing of output laws | 0.175534819 |
| Tuned midpoint dephasing | 0.175534824 |
| **Coherent, data-dependent tilt** | **0.175534224** |
| Exact classical calculation | **0.175534224** |

* The coherent estimator improved on the starting gradient by **0.00010459**, interval [0.00007455, 0.00013463], and the previous commuting filter by 0.00009668, interval [0.00006628, 0.00012708]. It improved on direct root shrinkage by 0.00001270, interval [0.00000376, 0.00002164].
* Against dephasing it won 221, tied 67 within $10^{-12}$ and lost 288. The difference in mean H, coherent minus dephased, was **−0.00000060**, interval **[−0.00000203, +0.00000083]**. There is no reliable accuracy win attributable to marker coherence.
* Reversing the fitted pulse order changed the law on 397 datasets, with mean H between the predictions of 0.000374. The forward minus reverse difference in estimation error was −0.00000160, interval [−0.00000320, +0.0000000054]. The effect of order on H after subtracting the dephased order effect was −0.00000053, interval [−0.00000131, +0.00000026]. The four-circuit witness is detectable while its statistical benefit is unresolved.
* The largest gain over the input was on the curved ridge. On the bent chain the filter did worse on **all 96 datasets**, increasing mean H by 0.00034123. The classical baseline was competitive even where the noncommutation test was strongest.

### Did it remove noise or introduce bias?

With $\bar s$ the mean of the 48 predicted roots in one stratum, the exact empirical identity is
$$\overline{H^2}=\tfrac12(1-\|\bar s\|^2)+\tfrac12\|\bar s-a\|^2+\tfrac12(1-\|a\|^2).$$
The terms are within-ensemble variation, squared mean-root discrepancy and within-cell error. The second is not an unbiased population bias estimate. Average each term equally across strata.

| Method | Root variation | Mean-root discrepancy | Mean squared H |
|---|---:|---:|---:|
| Starting gradient | 0.00164224 | 0.00788261 | 0.04920727 |
| Classical shrinkage | 0.00158145 | 0.00795034 | 0.04921421 |
| Dephased | 0.00155106 | 0.00800119 | 0.04923467 |
| Coherent | 0.00155090 | 0.00800064 | 0.04923396 |

The common within-cell term was 0.03968242. Root variation fell by **5.56%** versus the starting gradient. Mean-root discrepancy rose more. **Mean squared H worsened** by 0.00002670, interval [0.00001978, 0.00003361], even though mean ordinary H improved. The two summaries weight high-error cases differently. Ordinary H was the prespecified primary loss.

### Known high-order interactions

There were two independent additional checks. Both have uniform proper marginals. Each uses 48 independent draws per condition and sample size. The held-out truth is used only to evaluate the fitted law.

1. **768 six-variable continuous cases.** Use $f=1+0.85\cos(2\pi(x_6-\sum_{j=1}^5 x_j)-\phi)$ and eight phases between zero and $\pi/2$. For four bins per coordinate the true binned cosine amplitude is $0.85\,\mathrm{sinc}(1/4)^6=0.4526783$, with normalized sinc. Mean continuous H was 0.20287756 coherent, 0.20287805 dephased, 0.20292843 input and **0.20286834 for classical shrinkage**. Only 40 cases showed a nonzero input commutator above $10^{-10}$. The filter reduced off-mode energy, but squared error in the monitored correlation coefficients rose from 0.00063545 to 0.00065839.
2. **384 four-variable mixed cases.** For eight bins per coordinate use piecewise constant cell masses $[1+0.45\cos z+\beta\chi_u]/D$ with $z=2\pi(x_4-\sum_{j=1}^3 x_j)-0.65$ at bin centers. The Walsh mask uses the four three-bit fields $(1,3,5,6)$, and $\beta$ is 0, 0.04, 0.12 or 0.30. The sine, cosine and Walsh terms are orthogonal on this grid. There were 253 nonzero input commutators. Mean H was 0.02088200 coherent, **0.02087507 dephased**, 0.02143270 input and 0.02088324 classical shrinkage. At $\beta=0.12$ and 4,096 observations the starting fit already recovered only 0.01255 of the Walsh amplitude on average. The coherent filter reduced that to 0.01082. At 65,536 observations it recovered 0.11425. Noise removal does not guarantee retention of weak signals.

The correlation score sums squared errors in the cosine, sine and specified Walsh coefficients, with the last one a null control for the purely periodic family. The off-mode energy is $D\sum q_x^2-1-(C^2+S^2)/2-M^2$ where $C,S$ are twice the fitted cosine and sine moments and $M$ is the Walsh moment.

## 5. Runtime and readout

Measured times start with the observations, include learning, and finish after 1,024 density evaluations. We used one dataset per stratum, one warmup and seven timed runs in randomized order on one numerical thread. The table gives medians of the 12 within-dataset medians. Device paths get an instantly available, already accumulated histogram. Their times include gate generation where indicated, exclude quantum execution, routing, device transfer and queuing, and are optimistic host measurements. No physical processor was used.

| Path | Median ms |
|---|---:|
| Starting classical gradient | 8.65 |
| Classical root shrinkage | 9.76 |
| Previous filter, classical calculation | 9.93 |
| Dephased law, classical calculation | 10.03 |
| **Exact coherent law, classical calculation** | **10.33** |
| Coherent fitting with free compilation and instant histogram | 10.40 |
| Explicit complex amplitude propagation including fit | 11.17 |
| Dephased gate list and instant histogram | 13.09 |
| Coherent gate list and instant histogram | 14.09 |

The compiled coherent host was slower than the direct exact classical route in all 12 cases. These numbers describe this implementation. They are not hardware speed limits. The compact circuit uses $m+1$ qubits, plus one environment qubit for the two-pulse dephased control. It prepares the starting root with [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010), including the loading cost. In the timed examples the coherent circuit used 1,519 to 24,675 logical gates before measurement. At 16,384 shots per cell that is a median of $1.50\times10^{12}$ gate applications for one empirical density.

Six multinomial histogram replicates per budget and fitted dataset estimate the additional effect of shot noise. Each word contributes to exactly one cell.

| Shots per cell | Coherent H | Dephased H |
|---:|---:|---:|
| 16 | 0.20866771 | 0.20862106 |
| 256 | 0.17870923 | 0.17872045 |
| 1,024 | 0.17645346 | 0.17645316 |
| 4,096 | 0.17578968 | 0.17578595 |
| 16,384 | 0.17560173 | 0.17560240 |
| 65,536 | 0.17555258 | 0.17555242 |
| Exact probabilities | 0.17553422 | 0.17553482 |

All six paired intervals for coherent minus dephased H included zero. At 16,384 shots per cell the coherent histogram first beat the starting gradient among tested budgets, requiring 67,108,864 circuit preparations on the 4,096-cell grids. The classical formula can evaluate the ideal probabilities directly or simulate the same finite-shot law.

## 6. A small experimental test

Run the four **overlap_witness_*.qasm** programs in the circuit archive. They use the same learned projectors on a four-qubit address, with one marker and an extra environment bit in the two dephased programs. The illustrative 128-observation chain sample was selected for a visible interference signal and is excluded from the statistical comparisons. The witness uses $a=b=\pi/2$ and zero tilt to maximize sensitivity, separate from the trained estimator.

Score the event that address bits 1 and 3 differ, numbering from the least significant bit at zero. In integer form the event is $\{2,3,6,7,8,9,12,13\}$. Divide its count by the total of **all** shots in each run. Form
$$[P_{\rm forward}-P_{\rm forward,dephased}]-[P_{\rm reverse}-P_{\rm reverse,dephased}].$$
The four ideal event probabilities are 0.397331, 0.451071, 0.397331 and 0.397331. The predicted contrast is **−0.053740** with ideal independent standard error 0.00983 at 10,000 shots per program. The coherent programs use five qubits and 125 gates, the dephased ones six qubits and 126 gates. The fitted angles instead predict a much smaller contrast of +0.002195. A real experiment needs depth, gate and readout calibration because unequal hardware errors can imitate a contrast. The witness tests noncommutation. It does not measure speedup.

A separate state-vector implementation checked 184 serialized gate programs, including tilted and dephased cases. Maximum address probability discrepancy was $4.11\times10^{-15}$ or less. The ten fitted and diagnostic programs agreed with the amplitude model within $3.75\times10^{-16}$. Full benchmark laws used exact contraction. See **README.md** for replication, **audit.txt** for the independent checks and **example.json** for all example probabilities.

**Conclusion.** Noncommuting projectors escape the earlier permutation identity and can distinguish coherent from dephased dynamics even after angle retuning. Most of the statistical improvement here comes from the two subspace filters. The order-sensitive part had no demonstrated advantage over dephasing, and the classical evaluation of that part is exact and inexpensive.
