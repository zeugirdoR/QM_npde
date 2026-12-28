# Coherently recombining histories in interacting Droplets

**The paths genuinely interfere at readout. The estimator remains exactly classically simulable, and the interference did not improve Hellinger distance over matched dephasing on the main tests.** An independent replication confirmed a small disadvantage on the higher-order laws. A full-data classical spectral estimator was both faster on the CPU and more accurate on both main suites.

All quantum results come from ideal simulation. Inputs are independent classical observations. Each circuit uses a fixed schedule, two separately loaded registers and one clean workspace qubit. It measures the first register once at the end and keeps every outcome. No amplitude tomography, postselection or measurement feedback is used. No hardware execution time was measured.

![One-bit cancellation and the Hellinger comparison](history_interference.png)

## 1. From the ignorance criterion to a circuit

For normalized cell masses use the self-dual ignorance in Spacetime_From_Ignorance.tex, equations I-delta and hellinger-hilbert,

$$
I(p:q)=2\|\sqrt p-\sqrt q\|^2=4\left(1-\langle\sqrt p,\sqrt q\rangle\right)=4H^2(p,q).
$$

The same ordering follows from the escort action with unit reference, counting measure, point discrepancies $4(1-\sqrt{p_i})$ and both escort parameters set to one half. On the simplex the action is $2D-2+I$. The variational principle fixes a direction test. The physical gates, correlation dictionary, regularization and calibration are modeling choices.

### Launch the signed response

Take two independent blocks of observations. A supplies the normalized pilot root $r$, and B supplies its empirical root $b$. There are $D=2^m$ cells. A alone specifies zero-sum variations $d_e$. On the reference support use

$$
J_e=\|d_e/r\|^2,\qquad u_e=\frac{d_e/r}{\sqrt{J_e}},\qquad
\omega_e=\frac{J_e}{J_e+.01/n_B},\qquad K=\sum_e\omega_eu_eu_e^T.
$$

Only nonnegligible tangents are used, with numerical orthogonalization against $r$. The negative ignorance derivative along $d_e$ is $2\sqrt{J_e}\,u_e^Tb$. The gate schedule uses no signed projection of the second sample. For each pair exchange use

$$
H_e=i\omega_e\big(|u_e,r\rangle\langle r,u_e|-|r,u_e\rangle\langle u_e,r|\big).
$$

Four sweeps in lexicographic edge order apply $\exp[-i(t/4)H_e]$. Starting from $|r,b\rangle$, the seed state is exactly $|r,v\rangle+|s,r\rangle$, where $s\perp r$, $h=r^Tb=r^Tv$ and $\|v\|^2+\|s\|^2=1$. This follows by rotating the two components $(u_e^Tv,u_e^Ts)$ per pulse. The simulator uses $v,s$, while the circuit only needs $r,b$ and the A-derived directions and angles.

Apply the weighted Haar transform $F$ to both populations. At scale $i$ mix only the leading addresses of adjacent blocks of size $2^i$, using cosine and sine equal to the corresponding pilot block norms divided by their combined norm. Use the identity on a pair of empty blocks. Then $Fr=e_0$. With $a=Fv$ and $w=Fs$, the state is $|0,a\rangle+|w,0\rangle$, $w_0=0$ and $a_0=h$.

### Emit, recombine and measure

For address $k$ of A, define $D_k|y\rangle=(-1)^{k\cdot y}|y\rangle$ on B, with the binary dot product. Let $V(\beta,\delta)$ apply, in increasing bit order $i=0,\ldots,m-1$, the local rotations

$$
\exp[-i(\beta+\delta n_{i-1})Y_i],\qquad n_i=(I-Z_i)/2,\qquad n_{-1}=0.
$$

The preceding bit is a coherent control. Adjacent generators need not commute. Let $V_1=V(\beta,\delta)$ and $V_2=V(\gamma,\eta)$. On each nonzero A address, the new interaction is

$$
\boxed{U_k=D_k V_2^\dagger D_k V_1 .}
$$

Leave the A zero sector unchanged. On the seed's nonzero A sector, B starts at zero. Consequently the first two operations $D_kV_1$ can be compiled as conditional rotations with signs $(-1)^{k_i}$ on each output bit. The inverse mixer applies the second sequence in reverse order with negative angles. Finally matched controlled-Z gates apply the last $D_k$. The A-dependent phases and the reference branch matter. An unconditioned final unitary acting only on B would disappear under the partial trace.

Set $\xi=V_1e_0$. The amplitude to reach the same final B label $j$ through distinct intermediate histories $y$ is

$$
\boxed{
Z_{kj}=(-1)^{k\cdot j}
\sum_{y=0}^{D-1}(-1)^{k\cdot y}\xi_y(V_2)_{yj}.
}
$$

The A reference row remains $a^T$. Undo $F$ on A only. Its unconditional cell masses are

$$
q_x=\sum_j\left(r_xa_j+\sum_{k>0}F_{kx}w_k Z_{kj}\right)^2.
$$

The sum over $y$ occurs **before squaring**. It contains signed cross terms from distinct intermediate histories even when $k$ and $j$ are fixed. All $j$ contribute to the measured density.

### What ignorance minimization guarantees

Use a family of protocols with exchange time $\tau$ and first-bit angles $\tau\beta/t$ and $\tau\gamma/t$, keeping the two dependence parameters fixed. At $\tau=0$ both rotation sequences leave the zero input unchanged. The excited branch starts at zero with derivative $FKb$, so

$$
\dot q(0)=2h\,r\odot Kb,\qquad
\dot I(b^2:q)\big|_0=-4h\,b^TKb\le0 .
$$

This proves local empirical descent along that ramp. Holding the two chains fixed instead replaces the signed response by a mode-dependent multiplier $Z a$, which can change sign. Neither finite-time improvement nor population superiority follows. Among 1,119 active directed ordinary fits, the selected protocol improved the empirical objective in 1,114 and the population objective in 869 relative to the initial reference. The other 33 directions had negligible response. These are diagnostics per fold. All uncertainty estimates below use the complete dataset as the experimental unit.

## 2. A falsifiable cancellation test

Use $r=(1,1)/\sqrt2$, $u=(-1,1)/\sqrt2$, $b=(0,1)$, a full exchange of angle $\pi/2$, and $\beta=\gamma=\pi/4$, $\delta=\eta=0$. In the transformed basis $a=(1,0)/\sqrt2$ and $w=(0,1)/\sqrt2$. For the nonzero A branch and B return to zero, the two conditional path amplitudes are $+1/2$ and $-1/2$.

| Quantity | Coherent | Intermediate B dephasing |
|---|---:|---:|
| Conditional B return probability within the excited branch | 0 | 1/2 |
| Unconditional probability that A reads 0 | **1/2** | **1/4** |
| Unconditional probability that A reads 1 | 1/2 | 3/4 |

The conditional calculation explains the mechanism. The experimental test uses the unconditional measurements. The compiled version uses two data qubits and one clean flag. The coherent example takes 15 CX and 23 real Y rotations in this implementation.

### Dephasing at the point of recombination

Between emission and inverse mixing, choose a uniform random $m$-bit string $z$ before each shot and apply $(-1)^{z\cdot y}$ to B on the **entire** joint state. The identity

$$
\mathbb E_z(-1)^{z\cdot(y\oplus y')}=\mathbf1_{y=y'}
$$

deletes exactly the cross terms between different intermediate histories. Every outcome is retained. This is equivalent to measuring that history and forgetting it. Dephasing B after recombination would leave the A marginal unchanged. The matched and independently calibrated controls are separate comparisons.

For the one-bit example, the two mask programs predict $P(A=0)=.5$ and $0$ respectively. Their equal mixture gives .25. The zero-mask circuit is the coherent test. Comparing each histogram with its own ideal prediction also checks systematic gate errors. This test establishes a phase-sensitive signal, and a classical wave calculation reproduces it.

## 3. Why exponentially many histories can still be summed efficiently

Let $\lambda=Za$ and $G=ZZ^T$, defining a convenient formal row for $k=0$ that is multiplied by $w_0=0$. Write $B_x$ for the quadratic contribution of the excited branch. Then

$$
q_x=\|a\|^2r_x^2+2r_x[F^T(w\odot\lambda)]_x+B_x,\qquad
B_x=\sum_{k,l}F_{kx}F_{lx}w_kw_l G_{kl}.
$$

One need never store $Z$ or $G$. Define $R(\theta)=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\ \sin\theta&\cos\theta\end{smallmatrix}\right)$. For current A bit $d$, output bit $j$, previous intermediate bit $p$ and current intermediate bit $y$, introduce the two-by-two matrix

$$
M(d,j)_{py}=R(\beta+\delta p)_{y0}\,R(\gamma+\eta p)_{yj}\,(-1)^{d(y\oplus j)}.
$$

The previous bit starts at zero. The exact histories contract to

$$
Z_{kj}=e_0^T\left[\prod_{i=0}^{m-1} M(k_i,j_i)\right]\mathbf 1,\qquad
T(d,f)=\sum_{j=0}^1 M(d,j)\otimes M(f,j).
$$

Thus $G_{kl}=e_{00}^T\prod_i T(k_i,l_i)\mathbf 1$. For $\lambda$, replace one input bit of $a$ by an output bit at a time, carrying the two possibilities for the preceding hidden bit. This costs $O(mD)$ time and $O(D)$ storage. For the quadratic part there are just four possibilities for the pair of preceding bits. The basis of this simplification is the short conditional memory of each local rotation.

**Linear-time quadratic readout.** The Haar detail at level $i$ has address with lower bits zero, bit $i$ equal to 1 and higher bits given by the current tree prefix. Precompute the row vectors $L_i=e_{00}^TT(0,0)^iT(1,0)$. Walk from the most significant bit toward the leaves. Start with accumulated second moment $E=0$, ancestor vector $B=0$ and common suffix vector $S=\mathbf1$. For child bit $x$ let $(c,d)$ be its row of the local inverse Haar rotation and let $u=d w_k$ for this node's detail $k$. Use the simultaneous updates

$$
\begin{aligned}
E'&=c^2E+u^2+2cu\,L_i B,\\
B'&=c\,T(x,0)B+u\,T(x,1)S,\\
S'&=T(x,x)S .
\end{aligned}
$$

For a descendant detail and any ancestor, the address pair below the descendant is $(0,0)$, at the descendant is $(1,0)$, between them is $(x,0)$, at the ancestor is $(x,1)$, and above it is $(x,x)$. These cases give the recurrence. The leaf value of $E$ is the desired quadratic contribution. Each tree node needs constant work. The dephased version restricts the paired intermediate bits to be equal, giving a two-state transfer and a common reference coefficient $c_{\rm pin}=\sum_y a_y\xi_y(V_2)_{yy}$.

**Total cost after the seed.** Exact coherent readout costs $O(D\log D)$ time and $O(D)$ working space. The matched dephased readout costs $O(D)$ time and storage. Computing the seed adds $O(PD)$ time for $P$ supplied dense exchange pulses, in addition to fitting the statistical model and constructing the axis table. The explicit grid still grows exponentially in the number of address bits. These costs are efficient relative to the actual table loaded and returned here. They do not settle other encodings or all quantum inference architectures.

Two classical approximations help locate the useful signal. The scalar control $\|a\|^2r^2+s^2+2c_{\rm pin}r\odot s$ keeps the whole signed response of the dephased estimator. A different control keeps the full coherent signed term. With $A=\|a\|$, $u=F^T(w\odot\lambda)/A$, and $\mu=\|s\|^2-\|u\|^2$, project each excited B vector onto $a/A$. The omitted orthogonal components have nonnegative cell masses summing to $\mu$. Replacing them by $\mu r^2$ gives $(Ar+u)^2+\mu r^2$, with TV error at most $\mu$. The implementation checked this bound on all primary fits. The exact classical simulation is itself a stronger comparator, matching every coherent probability.

## 4. Hellinger tests on unknown multivariate laws

The inputs are independent rows in the unit cube. To keep the comparison with the previous estimator direct, the same pilot, axes, reference tilt .93 and ridge .01 are used. In the primary fit each half of the observations supplies A once and B once. Average the two normalized mass vectors. A replication also uses eight blocks, fitting A on seven blocks and B on the remaining block, then averaging all eight masses. Each method sees the same total number of observations.

**Direction construction.** An A-only smoother uses internal 75/25 validation, square-root corrections and leave-quarter-out variance estimates. Decompose the root into orthogonal Walsh bands $r_\emptyset,r_i,r_{ij}$ with $N=d\min(2,b_{\rm cell})$ feature sites at $b_{\rm cell}$ bits per coordinate. Nonconstant coefficients with energy at most estimated variance are ordered by their ratio and partitioned among the singleton and pair bands. The remaining modes form the reference band. For independent auxiliary signs with means $x_i$, form

$$
q_{\rm ind}(x)=\mathbb E\left(r_\emptyset+\sum_i S_i r_i+\sum_{i<j} S_i S_j r_{ij}\right)^2.
$$

Evaluate this moment algebraically at equal means $x=.93$. Use it as $q_0$ and use $d_{ij}=2(1-x^2)\partial_i\partial_jq_{\rm ind}$ at the same means. Implementation details are in model.pilot, turns.source, pairamp.encode, signed.geometry and twopop.axis. B supplies empirical mass frequencies. The comparison is a hybrid pipeline using explicit tables.

**Calibration.** The emitter was fixed at $(\beta,\delta)=(.35,1.2)$ from the previous development study. We expanded the preliminary inverse-mixer grid before test evaluation. The final search used 96 ordinary development datasets, ten nonzero exchange times, eleven values of $\gamma$ and thirteen of $\eta$, plus a zero-exchange case. The unrestricted minimum among 1,431 cases used

$$
(t,\beta,\delta,\gamma,\eta)=(1.55,.35,1.20,-.075,1.70).
$$

Separate development optimization for intermediate dephasing and the scalar classical control selected $(1.55,.35,1.20,0,-2.8)$. No test truth enters a fit. The supplementary broad-path settings in Section 5 were introduced after seeing the main results and are exploratory.

**Evaluation.** There are 48 replicates per ordinary family and size and 32 per higher-order family and size in the main study. Sizes are 4,096 and 65,536 observations. The ordinary suite contains a 2D curved periodic ridge, 4D periodic chain, 4D beta mixture, 6D joint-only periodic law, 3D blocks and a 4D bent conditional chain. The higher-order group has binary interactions in 4, 8 and 12 dimensions with uniform draws within cells. Replication uses 24 and 16 independent realizations per stratum respectively. The 1,152 unique test seeds exclude 11,568 prior seeds. The families are previously studied synthetic examples, not independent samples of all possible density problems.

The density is constant at height $D q_i$ in cell $C_i$. For continuous truth $f$ we compute

$$
H=\sqrt{1-\sqrt D\sum_i\sqrt{q_i}\int_{C_i}\sqrt f}.
$$

This loss includes within-cell approximation error. The root integrals use analytic values, a convergence-checked spectral sum, or eight scrambled Sobol integrations of $2^{19}$ points. The estimated integration standard error for the ordinary matched difference was $1.06\times10^{-9}$. Dataset-level paired Welch intervals give equal weight to each family and sample size. The intervals are pointwise, conditional on this calibration and suite, without adjustment for multiple comparisons. The two directed fits on one dataset never count as two independent observations.

### Main study

| Estimator | Ordinary, 576 | Higher-order, 192 |
|---|---:|---:|
| Coherent recombination | 0.18064400 | 0.03240966 |
| Same gates, intermediate B histories dephased | 0.18064068 | 0.03239184 |
| Separately calibrated intermediate dephasing | 0.18064035 | 0.03239670 |
| A reference interference removed | 0.18072579 | 0.03287322 |
| Only the zero-label reference cross term retained | 0.18064420 | 0.03240953 |
| Inverse mixer disabled, last phase kept | 0.18064378 | 0.03239895 |
| Inverse dependence disabled, same first angle | 0.18064288 | 0.03239841 |
| Previous dynamic circuit, no return mixer or last phase | 0.18064060 | 0.03239337 |
| Exchange only, same seed time | 0.18075571 | 0.03300212 |
| Initial reference | 0.18085148 | 0.03332040 |
| Independently calibrated classical scalar control | 0.18064010 | 0.03239807 |
| Prior classical damping | 0.18064262 | 0.03231736 |
| Classical root tangent | 0.18069598 | 0.03255637 |
| Full-data pilot | 0.17562931 | 0.03415943 |
| Full-data quadratic correction | **0.17536567** | 0.03328600 |
| Full-data Walsh and Fourier shrinkage | 0.17552265 | **0.03033808** |
| Fast classical model selection | 0.17685896 | 0.03730934 |

The appropriate test for the new interaction is the **intermediate history control**. Reference dephasing removes the old signed signal as well and would give the opposite impression. Matched intermediate pinching changed the directed output by mean TV 0.000837 on ordinary data and 0.001068 on higher-order data. The changes are measurable. They need not point toward the true density.

The next table gives coherent minus comparator in **millionths of H**. A positive value means the comparator had lower error.

| Comparator | Ordinary difference and 95% interval | Higher-order difference and 95% interval |
|---|---:|---:|
| Matched intermediate dephasing | +3.32 [−1.12, +7.75] | +17.82 [+8.73, +26.91] |
| Separately tuned dephasing | +3.65 [−0.77, +8.08] | +12.96 [+3.14, +22.79] |
| A reference interference removed | −81.79 [−111.19, −52.39] | −463.56 [−630.33, −296.78] |
| Previous dynamic circuit | +3.40 [−0.94, +7.74] | +16.29 [+6.88, +25.71] |
| Full-data spectral shrinkage | +5,121 [+4,899, +5,343] | +2,072 [+1,494, +2,649] |

Against matched intermediate dephasing the coherent estimator won 238 ordinary datasets, tied on 3 and lost 335. On higher-order data it won 65 and lost 127. One explanation for why dephasing can help is that squared Hellinger loss is convex in the estimated law. The uniform mixture of phase masks has squared loss no larger than the mean squared loss of the masked fits. This fact alone gives no ordering versus the particular zero-mask circuit.

### Independent replication

| Method | Ordinary, two folds | Ordinary, eight folds | Higher-order, two folds | Higher-order, eight folds |
|---|---:|---:|---:|---:|
| Coherent | 0.18075482 | 0.17580151 | 0.03237081 | 0.03020247 |
| Matched intermediate dephasing | 0.18075679 | 0.17580328 | 0.03235928 | 0.03019912 |
| Separately tuned dephasing | 0.18075652 | 0.17580335 | 0.03236627 | 0.03021010 |
| Earlier classical damping | 0.18075520 | 0.17579846 | 0.03228883 | 0.03020950 |
| Full-data quadratic correction | 0.17559724 | 0.17559724 | 0.03361093 | 0.03361093 |
| Full-data spectral shrinkage | 0.17578217 | 0.17578217 | 0.03085584 | 0.03085584 |

For 288 ordinary replication datasets the two-fold matched difference was −1.97 millionths of H, 95% interval [−5.91, +1.98]. For 96 higher-order datasets the difference was +11.54 [+1.87, +21.20]. The latter confirms a small adverse effect. Eight-fold estimation improved absolute error substantially. The coherent method then beat full-data spectral shrinkage on the higher-order laws, but the matched dephased result had nearly the same mean and was slightly better. Neither eight-fold comparison with matched dephasing resolved a difference. The ordinary eight-fold comparison against separately calibrated dephasing barely favored coherence, with a pointwise upper endpoint of −0.006 millionths. It was one of many secondary comparisons.

## 5. Does spreading amplitude across more histories help?

For a specified nonzero A address returning to B label zero, the path-diagonal weights are proportional to $\xi_y^2(V_2)_{y0}^2$. Normalize these weights to $\pi_y$ and define the effective count as $1/\sum_y\pi_y^2$. This is a diagnostic for that output channel, distinct from the total number of paths or a complexity lower bound.

On a fixed 4,096-cell chain development example, the strongest excited address was 1,792. Its positive and negative return amplitudes summed to $0.6490374-0.0271955=0.6218419$. The coherent conditional return probability was 0.3866874, compared with 0.2125037 after intermediate pinching. Yet the entire excited branch had only 0.000116675 probability. The unconditional change in the first register was TV 0.0006621. All 4,096 return paths were nonzero, but one carried 98.04% of the diagonal weight.

To test whether one dominant history was masking a possible benefit, we kept the same exchange time and reran all 768 main datasets with two deliberately broad alternatives. The effective counts use $D=4,096$.

| Settings | Effective paths | Ordinary coherent | Ordinary pinched | Higher-order coherent | Higher-order pinched |
|---|---:|---:|---:|---:|---:|
| Selected angles | 1.04 | 0.18064400 | 0.18064068 | 0.03240966 | 0.03239184 |
| $\beta=\gamma=\pi/4,\ \delta=.17,\ \eta=-.23$ | 3,341.74 | 0.18072850 | 0.18072753 | 0.03287375 | 0.03287052 |
| $\beta=\gamma=\pi/4,\ \delta=\eta=0$ | 4,096 | 0.18072823 | 0.18072714 | 0.03287361 | 0.03287053 |

The broad history-dependent circuit lost accuracy against the selected circuit on both suites and had no resolved gain against its own dephasing. In the exactly balanced case the local identities send the excited B input at address $k$ to $|k\rangle$. Interference makes the final row a single label even though every intermediate path contributes. We verified the resulting direct probability formula for every primary fit.

## 6. Finite samples from the circuit

For each main dataset draw eight independent full histograms at each shot budget using the exact marginal, half the shots per directed circuit. Report the mean of the eight Hellinger losses. The matched dephased law corresponds to independent fresh masks per shot. No data-dependent shot selection or final smoothing was used.

| Total shots | Ordinary coherent | Ordinary pinched | Higher-order coherent | Higher-order pinched |
|---:|---:|---:|---:|---:|
| 1,024 | 0.563318 | 0.563335 | 0.307757 | 0.307926 |
| 16,384 | 0.256686 | 0.256698 | 0.097830 | 0.097819 |
| 262,144 | 0.188638 | 0.188642 | 0.039786 | 0.039769 |
| 1,048,576 | 0.183141 | 0.183143 | 0.034508 | 0.034484 |
| 16,777,216 | 0.180840 | 0.180837 | 0.032552 | 0.032533 |
| Exact probabilities | 0.180644 | 0.180641 | 0.032410 | 0.032392 |

No tested finite-shot setting resolved a coherent gain against matched pinching. At the largest budget the higher-order disadvantage was +18.84 millionths of H [+8.36, +29.33]. These results quantify direct density histogram readout. A different observable could have a different shot requirement.

## 7. Runtime and verification

CPU times include fitting the density and answering 1,024 queries. The subset used the first two datasets per family and sample size, one warm-up and five randomized repetitions, with single-threaded numerical libraries. Values are medians across stratum medians in milliseconds. Offline development, generation of observations and truth integration were excluded across methods.

| Method | Ordinary ms | Higher-order ms |
|---|---:|---:|
| Coherent circuit, exact classical calculation | 33.84 | 8.99 |
| Matched intermediate dephasing | 32.98 | 8.88 |
| Separately tuned dephasing | 32.66 | 8.89 |
| Classical scalar control | 33.27 | 8.80 |
| Previous dynamic circuit | 33.41 | 9.09 |
| Host work for the quantum protocol alone | 32.51 | 8.52 |
| Full-data Walsh and Fourier shrinkage | 10.17 | 5.91 |
| Full-data quadratic correction | 9.48 | 5.55 |
| Fast classical model selection | 0.84 | 1.02 |

These measurements show no meaningful runtime lead over dephasing. Most time is spent on the common pilot and exchange preparation. The host-only row constructs the pulse description, bins 1,024 already available outcomes and queries the result. It omits compilation to native instructions, loading and preparation on hardware, transmission, device execution and readout latency. Even this implementation's host portion took longer than the full-data classical spectral fit. This is an empirical comparison, not a hardware lower bound.

**Gate cost.** The new inverse mixer and final matched phases add $6m-2$ real Y rotations and $5m-2$ CX gates to the previous all-bit emitter. The implementation uses $2m+1$ qubits. Each randomized mask bit set to one adds two of each gate in the literal synthesis. The fitted three-dimensional program took 1,369 CX gates and 1,206 real Y rotations per zero-mask direction on seven qubits. The ordinary test median was 5,154,674 CX per shot before optimization and routing, mostly from the inherited seed. There is no postselection penalty. Repeated explicit loading and readout are still expensive.

**Numerical checks.** On 72 small random cases, coherent and explicitly history-pinched probabilities agreed with the exact contraction within $3.34\times10^{-16}$. The largest local ignorance-slope error was $2.46\times10^{-10}$ or less. Eight complete phase-mask ensembles and 80 random elementary-gate circuits passed. The largest gate-level marginal discrepancy was $2.49\times10^{-14}$. Independent sums over every final label on the 256- and 4,096-cell development examples matched within $3.47\times10^{-18}$. All fitted gate and control averages agreed within $3.50\times10^{-15}$. The source bundle includes the policies, per-dataset losses, timing replicates and reproduction instructions.

## 8. Interpretation

The physical mechanism is real within the ideal circuit model. The previous one-history-per-label restriction has been removed. The remaining obstacle is more specific. Across each bit boundary, a single preceding history bit suffices for an amplitude and two bits suffice for its squared magnitude. The classical processor can carry those possibilities forward together. Simply increasing the path count leaves that calculation intact.

A future design should be assessed by how much information must cross a cut in the history register and by the size and direction of the resulting measurable signal. Here the direct comparison against intermediate dephasing already fails to show a robust accuracy gain. More computational complexity by itself would not fix that statistical failure.
