# Unequally driven Droplets with a phase-sensitive density readout

## Result

Interference affected the prediction. Removing coherence from the comparison qubit worsened average Hellinger distance on 256 paired data sets. Direct classical pooling of the same local and reference observations gave a more accurate estimator and ran faster in the CPU benchmark. At 34 logical qubits, a small classical tensor network reproduced the final fitted densities within $8.02\times10^{-6}$ in Hellinger distance.

All numerical results are simulations. The 10-qubit circuit fits densities. A 12-qubit extension verifies repeated driven relaxation. The 34-qubit version tests how costly it is to approximate the inference observable. An independent open-chain test appears in Appendix A. No physical quantum processor was used.

## 1. Derivation from ignorance minimization

Use $H^2(P,Q)=1-\langle\sqrt P,\sqrt Q\rangle$ and $I_{1/2}=4H^2$. In the notation of *Spacetime From Ignorance*, take the normalized escort action at $\nu=\beta=1/2$ and a unit reference density on two hypotheses. For pilot law $P$ define $D_y=I_{1/2}(e_y:P)=4(1-\sqrt{P_y})$. Then

$$
\mathcal A'(u)=\sum_yD_y\sqrt{u_y}+2\sum_y(\sqrt{u_y}-1)^2
=6-4\sqrt P\cdot\sqrt u,\qquad \sum_yu_y=1.
$$

Equality in Cauchy–Schwarz gives $u=P$. For two pilots, average their discrepancies. The optimal root vector is the normalized sum of their root vectors. For Bernoulli probabilities $P$ and $R$, write $a=\arcsin\sqrt P$ and $b=\arcsin\sqrt R$. The local root is $(\cos a,\sin a)$. At $n$ local visits, move the reference angle toward the local angle by setting $s=a+g_n(b-a)$, where $g_n=16/(n+16)$. The adjusted reference has less influence as the local sample grows. The minimum-ignorance midpoint of the local and adjusted reference laws has angle $(a+s)/2$, giving

$$
C(P,R,n)=\sin^2\!\left(a+\frac{g_n}{2}(b-a)\right).
$$

There are two possible decisions, local $P$ and pooled $C$. Interference determines how much each contributes. The loss gives the midpoint. The reference, gain, pilot size, interference rule and hardware are modeling choices. A mixture of the two decisions need not itself minimize the joint action over all possible models and weights.

### Observation batches

At an occupied binary node with $n$ visits and $c$ ones set $p=(c+w/2)/(n+w)$. With $B$ leaves at tree depth $\ell$ from zero, $w=B/2^{\ell+1}$. This assigns half a count per leaf. For conditional tables, $r$ is the fraction calculated at the same binary prefix by pooling across contexts with the same prior. For unconditional tables $r=1/2$. An unvisited split predicts $1/2$.

For each shot independently sample two batches with replacement. The local and pooled banks contain two copies of their observed bits and $w$ extra bits of each kind. A uniform reference uses fair bits. The pilot counts obey

$$
k\sim\mathrm{Bin}(16,p),\qquad l\sim\mathrm{Bin}(16,r),\qquad P=k/16,\quad R=l/16.
$$

The draws are independent conditional on the training rows, even though the banks may overlap. Reusing observations supplies no extra independent data from the population. The host routes rows, counts the ones in each small batch and sets angles. The gate implementation does not require a full conditional probability table.

## 2. Unequal drives and excitation-changing gates

Prepare two registers of $K$ qubits, with angles $a$ and $b$. For a general input $t$ initialize each site as $R_y(2t)|0\rangle$. At each layer $h=0,\ldots,D-1$ first apply the nearest-neighbor gates $e^{-iJ_{jh}Z_jZ_{j+1}}$ in even and odd rounds. Then on each site $j=0,\ldots,K-1$ apply $R_x(\xi_{jh})$, $R_y(2A_{jh}(t-\pi/4))$ and $R_z(\zeta_{jh})$, in that order. The fixed controls in radians are

$$
\begin{aligned}
J_{jh}&=0.62+0.17\cos(0.71j+0.37h),\\
A_{jh}&=0.72+0.25\sin(1.11j+0.53h),\\
\xi_{jh}&=0.49+0.18\cos(0.87j-0.4h)+0.23\sin(0.87h+0.6j),\\
\zeta_{jh}&=0.37\cos(j+2h).
\end{aligned}
$$

The drives vary by site and layer, and the $X,Y$ rotations change excitation number. For instance $[X_j,Z_jZ_{j+1}]=-2iY_jZ_{j+1}$. The earlier count theorem assumed uniform independent drives, number conservation and total-count readout. All three assumptions are relaxed here. The main design uses $K=4,D=3$.

## 3. Phase-sensitive readout without postselection

Prepare a comparison qubit in $|+\rangle$. Control one swap per corresponding pair of sites of the two registers. A Hadamard converts its $X$ quadrature into a control bit. This is the [swap comparison used in quantum fingerprinting](https://arxiv.org/abs/quant-ph/0102001). The two paths carry the final feature states in opposite orders. Their inner product is the [feature overlap](https://arxiv.org/abs/1804.11326)

$$
F_{kl}=|\langle\psi_k|\psi_l\rangle|^2,\qquad
\Pr(\text{control}=0)=\frac{1+F_{kl}}2.
$$

Adding a relative phase $\phi$ on the second path gives contrast $F_{kl}\cos\phi$. Dephasing the comparison qubit completely sets the contrast to zero.

Prepare the output qubit in $|+\rangle$. Rotate about $Z$ by $2a+g_n(b-a)$ on control zero or $2a$ on control one. A final Hadamard measures the output in the $X$ basis. Since a phase rotation of angle $\omega$ produces output one with probability $\sin^2(\omega/2)$, the observed probability is

$$
\boxed{q_{kl}=P+\frac{1+F_{kl}}{2}\,[C(P,R,n)-P].}
$$

Only the output is measured. Both branches contribute, including instances where the comparison would have failed a conventional acceptance test. For $(k,l,n)=(3,8,9)$, $F=0.529458$, $q=0.257040$ and the dephased probability is 0.232967.

**What limits the signal.** The shift from the dephased prediction is $F_{kl}(C-P)/2$. Identical pilots have maximal overlap but $C=P$. Nearly orthogonal features suppress the shift even for very different pilots. A deeper circuit can make the state harder to represent while reducing the part of the prediction that depends on interference. Comparing with dephasing alone also changes the average amount of pooling. We therefore test both direct pooling and product-state features.

### Driven dissipative extension

The main circuit produces a fresh output. A second implementation leaves that qubit in the phase basis just before its last Hadamard. Call its density matrix $\sigma_t$. A selector with probability $\lambda$ of one controls a swap between this output and a persistent memory. Discard the selector, reset the incoming packet and retain the memory. Partial trace gives

$$
\rho_{t+1}=(1-\lambda)\rho_t+\lambda\sigma_t,\qquad
Q_{t+1}=(1-\lambda)Q_t+\lambda q_{k_tl_t},\quad
Q_t=(1-\operatorname{Tr}X\rho_t)/2.
$$

For fresh packets with a common pilot law, the mean contracts toward $\bar q=\mathbb E q_{kl}$. Starting from $|0\rangle$, the error is at most $(1-\lambda)^T/2$ after $T$ cycles. At $\lambda=0.9$, four cycles give an error at most 0.00005. Twelve serialized 12-qubit checks, each with four packets and using four rates across the checks, agreed with direct quantum evolution within $3.34\times10^{-15}$. The memory retains phase and the readout still admits a scalar classical recursion. This extension is separate from the 10-qubit timing study.

## 4. Resistance to classical simulation

Write $B_k(p)=\binom{16}{k}p^k(1-p)^{16-k}$. The full mean prediction is

$$
\bar q(p,r,n)=\sum_{k,l=0}^{16}B_k(p)B_l(r) q_{kl}.
$$

There are just 17 possible feature states per register. The same table of 289 overlaps serves every split of every data set. One classical draw from $\mathrm{Bin}(S,\bar q)$ then reproduces the count used by training with $S$ independent shots. This remains true conditionally at each selection and refitting step. Repeating one fixed program estimates the response to a single pair of counts, so it would change the experiment.

The small input alphabet alone does not prove that computing a table entry is easy as depth grows. In this circuit each nearest-neighbor $ZZ$ gate has operator Schmidt rank at most two. Exactly one such gate crosses any given cut per layer. An exact matrix product state therefore has bond dimension at most $\min(2^D,2^{\lfloor K/2\rfloor})$. At fixed depth the cost is polynomial in width, and at $K=4$ bond four is exact. See [Vidal's simulation method](https://arxiv.org/abs/quant-ph/0301063). For $D=K$ the bound can grow exponentially. We tested the approximation in that regime.

### 34-qubit inference test

For $K=D=16$, two registers and two controls require 34 logical qubits. We calculated each 16-qubit feature state exactly and contracted the two paths. An independent matrix product state implementation kept at most eight Schmidt values per bond. Its largest raw overlap error was 0.0692. At 16 local visits the error in the averaged prediction was bounded by 0.00002545 across the entire square of pilot probabilities. Appendix A derives the bound from computed coefficients, subject to floating-point rounding.

We then reran all 256 fits using exact and approximate tables, including selection and refitting. These comparisons use the probability means so shot noise cannot hide disagreements.

| Statistic | Result |
|---|---:|
| Mean population $H$ with exact features | 0.15674282 |
| Mean population $H$ with bond eight | 0.15674295 |
| Different selected rule sets | 0 of 256 |
| Median $H$ between fitted densities | $6.44\times10^{-7}$ |
| Maximum $H$ between fitted densities | $8.02\times10^{-6}$ |

At 4,096 shots the 34-qubit circuit averaged 0.157589. Its exact prediction improved on the dephased mean by only 0.00000237 in population $H$. A bounded-rank approximation that works at these sizes need not remain accurate for every growing circuit. The useful observable was easy to approximate in the tested cases.

## 5. Multivariate density and benchmarks

For ordinary observations in $[0,1)^d$, set $Z_j=\lfloor B X_j\rfloor$, $B=2^b$. Each candidate conditional table is a binary tree over the next symbol. The context can be empty, one predecessor, or leading bits from recent predecessors. The symbol may instead be a modular difference from the previous symbol or from the prefix sum. Uniform prediction is always available. Fit each candidate on the first 75% of the rows, select by held-out log probability with a 0.001 uniform mixture for scoring only, and refit the chosen rules on all rows. The result is a queryable piecewise-constant density,

$$
\widehat f(x)=B^d\prod_{j=1}^d T_j\big((Z_j-s_j)\bmod B\mid C_j\big).
$$

Here $s_j,C_j$ are shifts and contexts from previous coordinates. Summing out the last coordinate successively proves normalization even for noisy fitted tables. Storage is at most $B+(d-1)B^2$ entries plus metadata. Queries take $O(d)$ at fixed $B$, while training considers $O(d^2)$ candidate factors. The estimator can process general rows on the cube. Its limited context dictionary cannot represent every high-order dependence. Hellinger loss is invariant to common invertible changes of coordinates. Fixed partitions need not transform equivariantly.

### Hellinger distance

We generated 32 independent training sets at each of 4,096 and 65,536 rows for four continuous laws. They were a two-dimensional sinusoidal ridge at $B=16$, a four-dimensional periodic chain and beta mixture at $B=8$, and a six-dimensional interaction with uniform proper marginals at $B=4$. Seeds differ from the preceding dissipative experiment. The dictionary includes modular rules useful for two of the laws. These are synthetic benchmarks.

For fitted cell masses $Q_z$ we evaluated

$$
H(f,\widehat f)=\sqrt{1-\sum_z\sqrt{Q_z}\int_{\mathrm{cell}\ z}\sqrt{B^d f(x)}\,dx}.
$$

This includes variation within each cell. Integration used eight independently scrambled Sobol designs of $2^{19}$ points per law or a Fourier integral checked at two truncations for the six-dimensional law. The maximum estimated numerical standard error in the primary suite was $3.38\times10^{-6}$. Reported losses are means of $H$ itself. Paired 95% intervals use differences within training sets and equal weighting of eight groups with Welch–Satterthwaite degrees of freedom. The intervals are descriptive for this design and do not include multiplicity or quadrature adjustments.

| Estimator | Mean $H$ | Median CPU ms |
|---|---:|---:|
| Classical grid smoother | 0.149648 | 0.816 |
| Direct classical angular pooling | 0.156475 | 1.581 |
| Direct classical probability pooling | 0.156491 | 1.514 |
| 10-qubit probability mean | 0.156574 | 3.558 |
| Matched conditional counts | 0.157174 | 0.973 |
| 10-qubit estimator, 4,096 shots | 0.157387 | 4.013 |
| Product features, 4,096 shots | 0.157416 | 4.006 |
| Dephased probe, 4,096 shots | 0.157584 | 3.965 |
| Classical Chow–Liu forest | 0.170196 | 0.425 |

Direct angular pooling applies the same $C$ formula to the full-bank fractions $p,r$. Probability pooling uses $p+g_n(r-p)/2$. Product features keep the phase comparison with $F=\cos^{2K}(a-b)$ and remove the interacting feature layers. Dephasing sets the comparison probability to $1/2$. Purely classical evaluation of the pooled decision for every pilot pair, averaging without a swap test, achieved mean $H=0.156448$. The forest validates its edge count and smoothing. The grid smoother selects among Fourier, cosine, empirical and coarser dyadic estimators and requires exponential storage in dimension.

* The 4,096-shot circuit improved mean $H$ by 0.000197 over its equal-shot dephased control. The paired interval for circuit minus dephased was $[-0.000340,-0.000054]$. It beat matched counts in accuracy on 53 of 256 data sets. The mean difference from counts was positive, $+0.000212$ with interval $[0.000040,0.000384]$.
* Against equal-shot product features the interval was $[-0.000130,0.000071]$. There is no clear evidence here that entangling the features improved accuracy. Against direct angular pooling the difference was $+0.000912$, interval $[0.000766,0.001058]$. Even the exact 10-qubit probability mean was worse than direct angular pooling by 0.000100 on average.
* At 16,384 and 65,536 shots the circuit averaged 0.156777 and 0.156622, respectively. More shots recover a small improvement over simple counts. The statistical gap to direct angular pooling remains.

### Runtime and resource costs

Times include binning the supplied in-memory observations, fitting, validation, refitting and 1,024 density queries. Population generation and scoring are excluded. An Intel Core i9-14900HX ran the tests with numerical libraries restricted to one thread. Primary timings use the median of three randomized interleaved runs per data set, then the median across sets. Direct pooling was timed in a follow-up with three repetitions. The two equal-shot ablations had one timing per case.

Circuit rows use exact classical emulation after one-time feature compilation. They are not QPU measurements or physical lower bounds. In a separate run, generating all 17 feature states, entropy diagnostics and the table took about 6.7 ms for the small model and 4.38 seconds for the larger one. The large bond-eight table took about 0.14 seconds. The tables can be reused across all samples. Explicit raw-index replay of every shot on eight representative data sets took a median 446 ms using the table without serializing gates. The 4,096-shot emulator had zero simultaneous accuracy and CPU-time wins against matched counts, the forest or the grid smoother.

The median fit used 525 occupied splits across selection and refitting, requiring **2,150,400 terminal shots** and **68,812,800 pilot bits** including draws from reference and prior banks. One 10-qubit program uses 46 controlled-X, four Toffoli, 32 $R_y$, 24 $R_x$, 44 $R_z$, four Hadamards and one measurement. At 34 qubits there are 994 controlled-X and 16 Toffoli per shot before routing. These are inventory counts for the emitted programs. Control transfer, compilation, initialization, noise, reset, readout and queue delays would have to be measured on an actual device.

### 32-dimensional check

With $B=4$, the full grid has $2^{64}$ cells. The compact models avoided enumerating them. At 4,096 rows and eight training sets for each law, the following results used 32,768 scoring draws from each of the truth and the fitted model. Integration of $(\sqrt f-\sqrt{\widehat f})^2/(f+\widehat f)$ under their equal mixture gives $H^2$. The largest estimated standard error in $H$ was below 0.00049.

| Law | Counts | Exact circuit mean | 4,096 shots | Forest |
|---|---:|---:|---:|---:|
| Noisy modular tree | 0.102535 | 0.102438 | 0.110906 | 0.103709 |
| Two distant parents | 0.343755 | 0.343510 | 0.344272 | 0.327356 |

Median sampled emulation times were 72.24 and 72.39 ms versus 12.37 and 12.53 ms for counts. The second law needs a specific pair of distant parents outside the dictionary. Even a uniform forecast has $H=0.327263$. Scaling the input dimension alone does not remove this approximation error.

## 6. Independent verification and scope

A separate gate interpreter evaluated the serialized programs for all 289 ordered pilot pairs using varying node sizes. Maximum error in the readout was $1.67\times10^{-15}$. Averaging the two opposite probe phases verified dephasing to the same tolerance. Direct scalar minimization agreed with the analytic midpoint in loss to $3.34\times10^{-16}$. The minimum comparison-qubit purity before readout was 0.500018 for these pure global states, confirming actual entanglement. A small end-to-end fit from 48 raw rows used 19 split estimates and 64 independently generated programs each. All 1,216 terminal results were consumed. The learned density integrated to one.

The circuit passes a phase-sensitivity test. It fails the stronger test of beating accessible classical ways to use the same observations. Appendix A gives the tensor-network analysis and a different open-chain experiment. Appendix B derives a separate minimax comparison in unsquared Hellinger distance for a single binary split. Its sample size counts original independent observations, not pilot resamples. The local minimax bound is not a multivariate risk bound.

# Appendix A. Does deeper interaction make the predicted probability hard to simulate?

## Direct test of the fitted circuit family

The necessary quantity is the change in the probability reported by the circuit. It can be much smaller than the error in a state-vector approximation. This test uses the actual feature gates from **phase.py** in the parent directory. For each width $K$ and depth $D$ we generated all 17 exact feature states with the state-vector code. The matrix
$G_{kl}=|\langle\psi_k|\psi_l\rangle|^2$ determines the swap test for every one of the 289 ordered pilot pairs. This avoids explicit simulation of a $2K+2$ qubit register. It uses the exact reduction for the prescribed observable.

Independently, **overlap.py** implements those feature gates as a matrix product state (MPS). In each layer all nearest-neighbor $ZZ$ terms commute. Apply them in alternating sweep directions, maintain a mixed canonical form, and keep the largest $\chi$ Schmidt values at each updated bond with renormalization. The single-qubit rotations follow the bond gates. Contract two resulting MPS to compute the complex overlap, then square the modulus. The reversed bit ordering of the two implementations has no effect on overlaps. No sampling is needed. For pilot alphabet size $L$, the time is $O(LKD\chi^3+L^2K\chi^3)$ with $O(LK\chi^2+L^2)$ storage. These costs apply to the approximation at the specified bond limit. We have no asymptotic bound on the rank necessary for a given tolerance.

In the main $K=4,D=3$ design, bond 4 is exact and the largest kernel discrepancy was $2.7\times10^{-15}$. Untruncated tests at $K=D=8,12$ also agreed within $10^{-14}$. The following overlap tests are independent of fitting. The main report also describes end-to-end fitting at width and depth 16. At $K=D=16$ the mean central entropy of the 17 states was 3.894 bits. The best rank-8 central truncation retained 0.767 of the squared norm on average. The local prediction was considerably less sensitive.

| Approximation at $K=D=16$ | Max kernel error | Max $q$ error over pairs | RMS $q$ error over pairs | Upper bound on averaged $q$ error |
|---|---:|---:|---:|---:|
| MPS bond 4 | 0.1950 | 0.001528 | 0.0002032 | 0.00007336 |
| MPS bond 8 | 0.0692 | 0.000546 | 0.0000844 | 0.00002545 |
| MPS bond 16 | 0.0191 | 0.000159 | 0.0000223 | 0.00001238 |
| MPS bond 32 | 0.00333 | 0.0000276 | 0.00000431 | 0.000002078 |
| Identity kernel | 0.4301 | 0.003379 | 0.000713 | 0.0002352 |

All probability columns use the visit count $n=16$. Maxima and RMS for fixed pilot pairs use all 289 pairs with equal weights. The last column bounds the error after averaging over the independent binomial pilot counts for **every** $p,r\in[0,1]$. The identity kernel sets all off-diagonal overlaps to zero. It gives exactly the same prediction as a constant credit of $1/2$ because the diagonal pairs require no update.

## Bounding the entire continuous input square

Let $t_k=\arcsin\sqrt{k/16}$, $g_n=16/(16+n)$, and let $\widetilde G$ be an approximation. The signed probability errors conditional on the two pilot counts are
$$
E_{kl}(n)=\frac{\widetilde G_{kl}-G_{kl}}2
\left[\sin^2\left(t_k+g_n\frac{t_l-t_k}{2}\right)-\frac{k}{16}\right].
$$
These give an unconditional error $B(p)^\top E(n)B(r)$, with $B(p)$ the vector of the 17 binomial probabilities. There can be cancellations after averaging. To preserve them on a continuous domain, **bernstein.py** divides each side of the unit square into 32 intervals.

For $p=a+(b-a)x$ in one such interval, generate 16 independent Bernoulli trials by first drawing a selector of probability $x$ in each trial. Given selector 1 use probability $b$, otherwise use $a$. Conditional on exactly $s$ selectors of type 1, the count law is the convolution of $\mathrm{Bin}(s,b)$ with $\mathrm{Bin}(16-s,a)$. Let $R_{[a,b]}$ have these 17 laws as rows. Then $B(p)^\top=B(x)^\top R_{[a,b]}$. Stacking the row blocks over all intervals into $R$, every error in the square is a convex combination of entries of $R E(n)R^\top$. The largest absolute entry therefore gives a valid upper bound. Direct evaluation at a $101\times101$ grid supplies a lower bound on the supremum.

At $K=D=16$ and bond 8 these lower and upper values for $n=16$ are 0.000025397 and 0.000025447. Moreover, $\sin^2$ increases throughout the angle interval, and $g_n$ decreases with $n$. Thus $|E(n)|\le |E(1)|$ entrywise for every $n\ge1$. The largest entry of $R|E(1)|R^\top$ bounds the averaged error uniformly in $p,r,n$, giving 0.0002225 or less for bond 8 and 0.00006890 or less for bond 16. These are analytic bounds applied to computed coefficients in ordinary double precision. No interval-arithmetic certification of floating-point roundoff is claimed.

As $K=D$ rose from 4 to 8, 12 and 16, the upper bound on the change in averaged probability from deleting the off-diagonal overlap terms at $n=16$ fell from 0.019722 to 0.002792, 0.000648 and 0.000236. This is a finite-size trend. The largest one-probability standard deviation at 4,096 shots is 0.0078125. Actual shot noise depends on the probability and goes to zero at the extremes. The local bounds do not directly bound the Hellinger error of a whole model with adaptive rule selection.

## Separate test with a persistent open chain

A second experiment investigates a different route to harder simulation. It is an observation-fed memory with repeated boundary resets. It is **not** used for the fitted accuracy or runtime results.

Initialize $K$ sites to $|+\rangle^{\otimes K}$ and run $K$ periods. Each period draws a fresh classical bit $b_t$ of probability $p$. On even periods (starting at zero), reset the leftmost site with probability 0.85. On odd periods reset the rightmost site with probability 0.55. A reset traces out the old site and inserts $(|0\rangle+e^{i(2b_t-1)\lambda}|1\rangle)/\sqrt2$, with $\lambda=0.93$ at the left and 1.38 at the right. A trajectory samples the old computational bit at its Born probability, then overwrites the selected site. Both outcomes are kept.

For each site $j$ apply $R_z(h)R_x(a)R_y(c+(2b_t-1)w)$, followed by all bond gates $\exp(-i\,sJ Z_j Z_{j+1})$. Each site and period receives different fixed controls. The draws for $h,a,c,w,J$ are independent uniforms on $[-1.9,1.9]$, $[0.75,1.62]$, $[-0.45,0.45]$, $[0.45,1.16]$ and $[0.46,0.86]$. The coupling scale $s$ is 0.25 or 1. This is a generic tilted, inhomogeneous kicked Ising circuit with longitudinal and transverse rotations, outside the simple particle-number and quadratic-exchange reductions. This statement does not establish computational hardness.

Read $M=(X+Y)/\sqrt2$ on a uniformly chosen central site (one of two), on the right end or on a uniformly chosen site of the whole chain. Each setting produces one binary outcome per shot. The diagnostic uses the exact expectation in each sampled trajectory to remove terminal measurement noise. We paired 128 independent random tapes at $p=0.2$ and $0.8$ by sharing uniform draws, separately at each size and coupling. The standard errors below describe trajectory Monte Carlo uncertainty. With 4,096 independent terminal measurements per law, the extra contrast uncertainty for near-zero mean observables is about $\sqrt{2/4096}=0.0221$.

| $K$ | $s$ | Mean central trajectory entropy in bits | Central contrast ± SE | Right-end contrast ± SE | Bond-8 RMS central error |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.25 | 0.588 | −0.0448 ± 0.0327 | −0.0127 ± 0.0332 | <0.0001 |
| 8 | 1 | 2.206 | −0.0067 ± 0.0101 | +0.0251 ± 0.0179 | 0.0022 |
| 12 | 0.25 | 0.722 | +0.1169 ± 0.0262 | +0.0917 ± 0.0490 | 0.0001 |
| 12 | 1 | 3.784 | −0.0040 ± 0.0036 | +0.0053 ± 0.0087 | 0.0338 |
| 16 | 0.25 | 0.835 | +0.0128 ± 0.0223 | −0.1788 ± 0.0555 | 0.0002 |
| 16 | 1 | 5.516 | −0.0006 ± 0.0015 | −0.0488 ± 0.0175 | 0.0451 |

The contrast is the mean for 0.8 minus the mean for 0.2. Entropies are those of conditional pure trajectories, not entanglement measures for the averaged mixed state. Shared uniforms can give different reset outcomes for approximate and exact simulations. RMS errors compare the resulting coupled paths. At 16 sites with strong interactions, the best rank-8 central truncation retained an average of 38.8% of the squared norm. The bond-32 central RMS error was 0.0101. Predicting zero had central RMS error 0.0123. Changing the common equatorial axis increased the observed central contrast to at most 0.00090 in magnitude, with an approximate simultaneous 95% radius of 0.00482 for this pair of coordinates. The bound follows from the norm of the estimated complex contrast in $X+iY$ and two Bonferroni-adjusted Student intervals. It is not adjusted across all circuit designs.

Across eight additional 16-site control realizations, each with 32 paired tapes, the RMS central signal of individual trajectories was 0.2135 at weak coupling and 0.0102 at strong coupling. The weak-coupling bond-8 RMS error was 0.000179. At strong coupling, the right-end signal could survive. A classical surrogate that replaces the state six periods from the end by the maximally mixed state, then evolves the rightmost six sites exactly, had right-end contrast correlation 0.994 with the trajectory estimates across the eight designs. Each layer's commuting $ZZ$ gates enlarge the backward support of a local readout by at most one site. This justifies the six-site calculation for that surrogate. Correlation alone is not an error bound. The saved diagnostics subtract estimated Monte Carlo variance from some squared contrasts. Such unbiased estimates can be negative at finite sample size.

## Reproduction

Run the following commands in the depth directory with the supplied parent phase.py in place. Standard NumPy and SciPy are sufficient. Both primary and secondary tests use a single numerical thread.

    python3 overlap.py > overlap.txt
    python3 bernstein.py > bernstein.txt
    python3 run.py > run.txt
    python3 summaries.py > summary.txt
    python3 checks.py > checks.txt
    python3 holdout.py > holdout.txt

The first two commands test the fitted feature family. The last four concern the separate persistent chain. The independent dense simulator and an untruncated MPS agreed within $2\times10^{-14}$ in local quadratures at widths 2 through 10. Explicit enumeration of all bit values, both reset outcomes and skipped resets agreed with the direct density-matrix calculation through four sites within $2\times10^{-16}$. Every trajectory contributes. No QPU timing is inferred from these checks.

# Appendix B. What one classical binary split can tell any circuit

The argument separates statistical information from computational cost. It concerns ordinary classical samples. Neither coherent queries to an unknown source nor copies of an unknown quantum state are assumed. These bounds need no assumption about conservation of excitation number.

## The minimax benchmark for Hellinger distance itself

Suppose a single fixed split has $n$ independent labels with Bernoulli probability $p$. Allow arbitrary data-dependent drives, ancillas, entanglement, feedback, order-sensitive operations and a final measurement, followed by any processing giving a probability estimate $q$. No independent information about $p$ is available. Reusing these same $n$ observations does not increase $n$.

Write $p=\sin^2\theta$, $q=\sin^2\phi$ with both angles in $[0,\pi/2]$. The loss is

$$
H(p,q)=\sqrt{1-\cos(\theta-\phi)}
      =\sqrt2\sin(|\theta-\phi|/2).
$$

Conditioned on the number $c$ of ones, the observed word is uniform over its weight class, independently of $p$. Consequently every such device and decision procedure induces a classical randomized kernel $R_c(d\phi)$, with exactly the same risk for every $p$. This sufficiency statement does not supply an efficient simulator for an arbitrary circuit.

A different argument supplies an efficiently specified **competing decision**. Take a grid of $L$ equally spaced angles $t_i$, including both endpoints, and restrict the possible truth to that grid. On each interval $[t_j,t_{j+1}]$ the loss for each grid truth is concave in the decision angle. Its second derivative on the open interval is $-H/4$. Replace an interior decision by its two neighboring endpoints with probabilities given by linear interpolation. This cannot increase expected $H$ for **any** grid truth. This step does not assume convexity of $H$ in $q$.

Thus the exact finite-grid minimax value is the following linear program, with $(n+1)L$ nonnegative probabilities $R_{cj}$ and one scalar $z$. Let $P_{ic}=\Pr_{p=\sin^2t_i}(C=c)$ and $D_{ij}=\sqrt2\sin(|t_i-t_j|/2)$.

$$
\min z,\qquad
\sum_jR_{cj}=1,\qquad
\sum_{c,j}P_{ic}R_{cj}D_{ij}\le z\quad(\text{all }i).
$$

For any prior $v_i$ on the grid a certified statistical lower bound is $\sum_c\min_j\sum_i v_iP_{ic}D_{ij}$, since the same endpoint reduction applies to Bayes risk. This expression requires no device simulation. An optimal prior can be read from the linear-program dual.

For the continuum, changing the true angle by $h$ changes the loss for a fixed decision by at most $|h|/\sqrt2$. The total variation between the two input sample laws is at most $\sqrt{1-\cos^{2n}h}\le\sqrt n |h|$, by Cauchy–Schwarz applied to the two square-root probability vectors. This bounds the additional change of expected loss because $0\le H\le1$. Every candidate policy therefore has a continuum worst-case risk bounded above by its maximum on any verification mesh of spacing $\Delta$ plus $(\sqrt n+1/\sqrt2)\Delta/2$. The grid minimax risk is a lower bound on continuum minimax risk. Taking $L=O(\sqrt n/\varepsilon)$ suffices for an additive $\varepsilon$ approximation in a polynomial-size linear program. This is an arithmetic complexity statement. For large sample sizes an explicit dense linear program can still be expensive.

**Check.** The script cap.py uses SciPy's solver, independently evaluates the feasible policy and the normalized dual prior, and checks the resulting policy on 8,193 angles. At $n=16$ and $L=129$, the numerical lower and upper bounds on minimax expected $H$ are 0.0727691 and 0.0733375, rounded outward. The primal and dual objectives on the finite grid differed by less than $8.0\times10^{-10}$. Half-count smoothing had worst-case loss at least 0.121719 on the verification mesh. These are floating-point calculations, without interval arithmetic. The bounds concern one split with 16 original observations. A batch of 16 resampled bits from a larger bank does not make this a 16-observation experiment. A data-dependent choice among many candidate contexts and the risk of their joint fitted density require separate analysis.

## A binary readout as a transfer curve

Suppose a circuit consumes at most $m$ independent classical bits of common bias $p$ per invocation. It may transform the bits differently at each site or ignore unused bits. All remaining operations are fixed given the bits, including any internal feedback and independent randomness. A final yes/no event then has probability

$$
q(p)=\sum_{s=0}^m {m\choose s}p^s(1-p)^{m-s} b_s,\qquad
b_s=\Pr(\text{yes}\mid S=s)\in[0,1],
$$

where $S$ counts ones. This is a polynomial with bounded [Bernstein coefficients](https://arxiv.org/abs/2104.11819). The formula follows simply by conditioning. If control angles also depend directly on the unknown $p$, or on separately supplied parameter-dependent data, the premise must be checked anew. For multiple independent biases with $m_i$ bits per bias the corresponding table can have $\prod_i(m_i+1)$ entries.

For $0<p,q<1$, differentiating the binomial weights gives $q'(p)=\operatorname{Cov}(S,Y)/[p(1-p)]$ for the binary readout $Y$. Hence

$$
\frac{q'(p)^2}{q(p)[1-q(p)]}\le \frac{m}{p(1-p)}.
$$

Equality for an informative binary readout would require $Y$ affine in $S$ almost surely, impossible for $m>1$ with all counts supported. A high local phase slope must be assessed together with the fluctuations of the observed bit. If $q(p_0)=q(p_1)$, no number of independent repetitions of the **same** binary test distinguishes the inputs. Any estimate based only on these repetitions has maximum expected Hellinger loss at least $H(p_0,p_1)/2$, by the triangle inequality. Access to the original classical bits, different settings, or multi-outcome measurements changes this identifiability claim.

### What can be compiled

For fixed $m$, weights and architecture, the $m+1$ values $b_s$ give an exact $O(m)$ classical evaluation at any $p$. They can be calibrated by uniformly permuting words with exactly $s$ ones. This is direct input preparation with no rejection of output events. Computing those values from circuit descriptions alone can still be hard as circuit width and depth grow.

For a quantitative calibration bound, take $N$ independent calibration shots per count and let $\widehat b_s$ be the sample fraction. The two binomial Chernoff tails give

$$
\Pr\{H(\widehat b_s,b_s)\ge u\}\le 2 e^{-2Nu^2}
$$

because $D_{\rm KL}(a\Vert b)\ge-2\log(1-H^2(a,b))\ge 2H^2(a,b)$ by Jensen's inequality. A union bound over counts followed by joint concavity of the Hellinger affinity gives $H(\widehat q(p),q(p))\le u$ simultaneously for every $p$, except with probability $2(m+1)e^{-2Nu^2}$. For $F$ fresh binary calls this implies total variation of the entire output transcript at most $\sqrt{2F}u$. Indeed the affinity of the two transcript laws is at least $(1-u^2)^F$ by successive conditioning, including calls chosen from a common history. Taking

$$
N\ge F\eta^{-2}\log[2(m+1)/\delta]
$$

suffices for transcript error $\eta$ with failure probability at most $\delta$. This bound can be large. It accounts for the required calibration work and assumes each call uses the same calibrated response and a fresh schedule. A repeated fixed schedule may require a different law.

### A shorter approximation for the mean alone

Let $g(x)=q((1-x)/2)=\sum_{k=0}^m a_k T_k(x)$, where $T_k(\cos t)=\cos(kt)$. Set $x=(z+z^{-1})/2$ on $|z|=e^v$. Since $|1-x|+|1+x|=2\cosh v$, the bounded Bernstein coefficients give $|g(x)|\le(\cosh v)^m\le e^{mv^2/2}$. The Laurent coefficient of $z^k$ is $a_k/2$ for $k>0$. Cauchy's bound with $v=k/m$ now gives $|a_k|\le2e^{-k^2/(2m)}$. Keeping the first

$$
d=\min\left(m,\left\lceil\sqrt{2m\log(2m/\epsilon)}\right\rceil\right)
$$

degrees gives uniform additive probability error at most $\epsilon$ by summing the omitted bounds. Finding the coefficients and sampling a long transcript can cost much more than evaluating this mean. The script checks the coefficient inequality for four synthetic response tables at each of five sizes. For $m=1024$ the sufficient degree at $\epsilon=10^{-4}$ is 186.

Run **python3 cap.py** in this directory to reproduce cap.txt with NumPy and SciPy. No quantum software or physical device is needed.
