# A Droplet interference filter for multivariate density estimation

**Result.** Two coherent rotations can erase the effect of selected sampling fluctuations while leaving protected correlations unchanged. On the final 576 independent datasets, the ideal output improved mean Hellinger distance by 0.00001056 over its input and 0.00000213 over identical pulses with midpoint dephasing. The improvement was concentrated in two families. Classical averaging and retuned dephasing produce exactly the same law as the coherent circuit. The classical implementation was faster than preparing the quantum gate list alone when common fitting costs were included.

![Accuracy and signal-preservation results](droplet_noise_results.png)

These are ideal circuit simulations and CPU timings. The data consist of ordinary independent classical observations. The gates are fitted before execution. The protocol uses no intermediate measurements, feedback, tomography, acceptance flags or postselection. Every measured address contributes to the estimate. There was no execution on quantum hardware.

## 1. The inference problem

Partition the unit cube into $B=2^b$ bins along each of $d$ axes. A cell has $m=db$ address bits, with $D=2^m$ cells. An estimate $q$ assigns density $Dq_x$ to cell $x$. A Droplet with unit root $s=\sqrt p$ encodes the estimated masses $p$. The self-dual ignorance convention is

$$I_{1/2}(p,q)=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q),\qquad H^2=1-\sum_x\sqrt{p_xq_x}.$$

The statistical premise is that some address distinctions are unsupported by reproducible evidence. For a candidate symmetry group $G$ of binary shifts, consider estimates that preserve the total mass in each orbit $x\oplus G$. In each orbit choose the conditional distribution with minimum self-dual ignorance relative to the uniform distribution on that orbit. Its unique nonzero-mass solution is uniform, yielding

$$\boxed{q_x=(T_G p)_x=\frac{1}{|G|}\sum_{h\in G}p_{x\oplus h}.}$$

This is also the only law invariant under $G$ that preserves those orbit masses. Treating the within-orbit distinctions as unknown is a modeling decision. The ignorance functional alone does not specify which correlations are genuine, the basis, or a physical Hamiltonian. Minimizing Hellinger distance to the input under invariance alone would give a different classical control, proportional to $(T_G\sqrt p)^2$.

A useful general reference for variance reduction by symmetry is [Chen, Dobriban and Lee, A Group-Theoretic Framework for Data Augmentation](https://arxiv.org/abs/1907.10905). The construction, controls and experiments below are derived specifically for this estimator.

## 2. Choosing the correlations to protect

The address bits are grouped by coordinate. Let $\chi_u(x)=(-1)^{u\cdot x}$ with the binary dot product and $\widehat\mu_u=n^{-1}\sum_i\chi_u(X_i)$, where $X_i$ now denotes a binned observation. For two distinct independent observations the expected product is $\mu_u^2$. Averaging over all distinct pairs gives

$$\widehat S_u=\frac{n\widehat\mu_u^2-1}{n-1},\qquad \mathbb E\widehat S_u=\mu_u^2.$$

This separates estimated signal power from the diagonal contribution of sampling noise. It can be computed without enumerating pairs. A simultaneous threshold on $\widehat S_u$ is equivalent to a threshold on $|\widehat\mu_u|$. The final rule protects a mask if

$$|\widehat\mu_u|>\tau_W\quad\text{or}\quad|\mu_u(p)|>0.625\tau_W,\qquad
\tau_W=\sqrt{2\log(2(D-1)/\delta)/n},\quad\delta=0.05.$$

Here $\mu_u(p)$ uses the fitted input law. The second condition only adds protection. The multiplier was chosen on earlier development data. For the first condition, Hoeffding and a union bound give simultaneous error at most $\tau_W$ with probability at least $1-\delta$. Thus every population mask with magnitude above $2\tau_W$ is protected on this event. This is sufficient and conservative. It gives no guarantee that weak correlations are absent.

### Why a second basis matters

A phase shift can split a large periodic correlation across many small Walsh coefficients. An initial Walsh-only version nearly erased a true sine coefficient of 0.2916, returning a mean 0.00125 at 4,096 observations in one six-dimensional experiment. This failure motivated a second guard. Write $F_k$ for the complex empirical moment of the unit-modulus character $\exp(2\pi i k\cdot x/B)$, with $x$ here a vector of integer bin indices. Protect each complex character satisfying

$$|F_k(\mathrm{empirical})|>\tau_F\quad\text{or}\quad|F_k(p)|>1/\sqrt n,\qquad
\tau_F=\sqrt{4\log(4(D-1)/\delta)/n}.$$

The first condition follows by bounding real and imaginary errors separately. The second uses a one-noise-scale safeguard on the smoothed input. The $1/\sqrt n$ scale bounds the root mean squared sampling error of a raw complex moment. Its use on the fitted law is heuristic. Confidence statements for the two raw families hold separately at 95%, and jointly at least 90% by a union bound. The protection rules do not assert independence between a fitted law and the observations used to select it.

For every protected Walsh mask $u$, require $u\cdot h=0$. For each protected Fourier character require $F_k(x\oplus h)=F_k(x)$ pointwise, where this equation denotes equality of the character values. In coordinate $j$, flipping bit $t$ adds either $2^t$ or $-2^t$ to the index. For the sign to be immaterial, $2^{t+1}k_j$ must vanish modulo $B$. With nonzero $k_j$ put $t_*=b-1-v_2(k_j)$, where $v_2$ counts the factors of two. Forbid flips below $t_*$. At $t_*$ each flip contributes $B/2$ modulo $B$, so the parity of such flips over all coordinates must be even. Higher bits are free. These linear binary constraints protect both quadratures at every phase. Binary row reduction gives a basis $h_1,\ldots,h_r$ of allowed shifts.

If no nonzero shift survives, the filter is the identity. This protects complex structures at the cost of leaving more sampling noise untouched.

## 3. Circuit and interference

Apply the normalized Walsh transform $W$ to the root. For generator $h$ define the projector $P_h=\sum_{k:h\cdot k=1}|k\rangle\langle k|$. Coupling the frequency address to a clean two-state memory by
$$H_h=P_h\otimes Y_h/2,\qquad U_h(\theta)=e^{-i\theta H_h}$$
implements a parity-controlled $R_y(\theta)$. Apply one pass over all generators, then a second identical pass using the same memory qubits. Finally apply $W$ to the address, measure and keep all outcomes. The memory can be ignored.

For parity zero the memory stays in $|0\rangle$. For parity one the two coherent pulses give $\cos\theta|0\rangle+\sin\theta|1\rangle$. In particular the amplitude of $|0\rangle$ is
$$\cos^2(\theta/2)-\sin^2(\theta/2).$$
At $\theta=\pi/2$ the two paths cancel. The marker states then distinguish even and odd parity exactly. That removes the corresponding interference terms in the address probability, without rejecting any output.

A density moment with mask $u$ is a sum over amplitude pairs $(k,k\oplus u)$. Each marker contributes the overlap 1 if $u\cdot h=0$ and $\cos\theta$ otherwise. Consequently

$$\boxed{\mu_u(q)=\mu_u(p)\prod_{j:u\cdot h_j=1}\cos\theta_j.}$$

At the working angle every protected coefficient is unchanged and every coefficient outside the annihilator of $G$ vanishes. This is exact for the supplied input. It does not recover correlations that the pilot already missed.

### Three-address version

The optional implementation copies the frequency labels coherently into the code $\sum_k (Ws)_k|k,k,k\rangle$. For each marker, the parity of the same mask across all three arms is $h\cdot k$ on this code. After three local Walsh transforms the full probability is $q_{A\oplus B\oplus C}/D^2$. Each measured pair is uniform, while the connected three-arm character moment equals $\mu_u(q)$ for $u\ne0$. The decoder uses every triple. The compact implementation omits these redundant registers and is the one timed.

## 4. What dephasing and classical simulation establish

**Same pulses, midpoint dephasing.** Copy each memory to a fresh environment bit between passes and trace that copy out. The address coherence between opposite parities is multiplied by $\cos^2(\theta/2)$ instead of $\cos\theta$. The memory histories no longer cancel. At $\pi/2$ a rejected mode surviving $j$ parity tests with odd outcome retains factor $2^{-j}$. Protected modes remain untouched in both circuits.

**Retuned control.** For any $0\le\theta\le\pi/2$ the dephased arm can use $\theta'=2\arccos\sqrt{\cos\theta}$. Then $\cos^2(\theta'/2)=\cos\theta$. At the chosen setting $\theta'=\pi$. This gives exactly the same density for every possible input. A single coherent pass with double angles also works. The retuned control has a larger pulse area, and makes clear why the fixed-angle comparison alone cannot demonstrate an advantage.

**Exact classical method.** In position space $W(-1)^{k\cdot h}W$ is the XOR permutation $X_h$. The reduced address channel per generator is the random unitary
$$\rho\longmapsto (1-w)\rho+wX_h\rho X_h,\qquad
w=\tfrac12(1-\cos\theta).$$
This follows by writing even and odd projectors as $(I\pm X_h)/2$ and multiplying only their cross terms by $\cos\theta$. The dephased weight at the same angle is $w/2$. At full suppression each classical step is simply
$$p'(x)=\tfrac12\left[p(x)+p(x\oplus h)\right].$$
Thus $r$ pair averages compute the entire coherent law in $O(rD)$ time and $O(D)$ memory after the shared fit. For sampling, draw a single address from $p$ and XOR an independently selected uniform combination of generators. There is no need to reconstruct a quantum state or enumerate all combinations. This equivalence holds at every grid size, including for sample-dependent masks fixed before execution.

**A stronger consequence for readout.** Averaging the dephased output over the learned orbits gives the same exact law as averaging the coherent output. Their per-orbit masses agree. Pooling measured addresses by orbit therefore gives identical *finite-shot distributions* for both, even at the original fixed angles. Pooling can be done entirely classically.

## 5. When the filter really suppresses noise

If the true grid distribution $p_*$ is invariant under $G$, every intermediate shift mixture fixes $p_*$. By concavity of square-root affinity and invariance under common permutations,
$$H(p_*,T_G p)\le H(p_*,q_{\rm deph})\le H(p_*,p).$$
The first inequality uses $T_G q_{\rm deph}=T_G p$. It holds pointwise for every fitted input and selected group satisfying the premise. The same proof for continuous Hellinger distance requires the cell integrals of the root density to have the symmetry. An approximately invariant target incurs an additional term bounded by $H(p_*,T_Gp_*)$ through the triangle inequality and contraction.

For a fixed valid group and an empirical histogram, the output estimates only $K=D/|G|$ orbit masses. Each retained character has its original sampling variance, each removed null character has zero variance. For ordinary squared Hellinger risk, summing $(\sqrt{Y_i}-\sqrt{p_i})^2\le(Y_i-p_i)^2/p_i$ over nonzero orbit probabilities gives $\mathbb E H^2\le(K-1)/(2n)$. This fixed-group bound is not applied to the adaptive pilot benchmark. If a real weak mode lies outside the chosen span, its removal introduces bias and can increase risk.

## 6. Final tests on ordinary observations

### Protocol

The input $p$ is the earlier classical gradient estimator. Select a pilot on a fixed 75/25 split among empirical, thresholded Fourier, cosine and dyadic fits, then apply the selected root-smoothing rule and refit. Let $s$ be the resulting root and $b_0$ the normalized mean of four additional roots, each omitting a different quarter. For periodic shifts by zero and by one cell along each axis, let $s_h,b_h$ be the shifted roots, $c_h=s_h^Ts$, $d_h=b_h^Ts$, $w_0=1$ and $w_{\pm e_j}=-1/(2d)$. The input is the normalized pointwise square of
$$s+0.375(s^Tb_0)\sum_h w_h(c_h^3 b_h-d_h c_h^2s_h).$$
All protected estimators and their classical equivalents use the same input, observations and fitting costs.

The primary comparison comprises six synthetic families, 48 independent draws each at $n=4,096$ and $65,536$. The two-dimensional curved ridge uses 256 cells. The 4D periodic chain, 4D beta mixture, 6D joint interaction, 3D block density and 4D bent conditional beta chain each use 4,096 cells. The families had been seen in development. All final observations are fresh.

For cell masses $q_i$ on equal cells $B_i$, ordinary continuous H is
$$H=\sqrt{1-\sum_i a_i\sqrt{q_i}},\qquad a_i=\sqrt D\int_{B_i}\sqrt f.$$
The test includes within-cell error. Block integrals are exact, the joint mode uses a Fourier integral checked at two truncations, and other laws use eight scrambled Sobol integrations of $2^{19}$ points. Estimated integration standard error of the paired improvement against the starting estimator was $5.0\times10^{-10}$. Intervals use paired differences with equal weights on the twelve family-size strata and Welch–Satterthwaite degrees of freedom. These nominal 95% intervals exclude model-search multiplicity and hardware noise. Subgroup and stress comparisons are exploratory.

| Full-law method | Mean H |
|---|---:|
| Empirical histogram | 0.282042729 |
| Initial pilot | 0.176001121 |
| Classical gradient input | 0.175785650 |
| Prior frozen projector model | 0.175783650 |
| Dephased at the same pulse angles | 0.175777214 |
| Classical root projection | 0.175775732 |
| **Final coherent filter** | **0.175775085** |
| Retuned dephased filter | 0.175775085 |
| Exact classical averaging | 0.175775085 |

The coherent filter reduced mean H versus the starting gradient by **0.00001056**, interval [0.00000563, 0.00001550]. Versus the otherwise identical dephased circuit it reduced H by **0.00000213**, interval [0.00000099, 0.00000327]. The gain against the input is about 0.006% of its mean error. The ideal law won 123 paired comparisons, tied within $10^{-12}$ on 453 and lost none against either of these two controls. It changed 52 of 96 chain fits and 71 of 96 joint-mode fits. No predictive changes appeared in the other four families. Only 181 datasets had any allowed nonzero generator. Some input estimates were already invariant.

The classical root projection came within 0.00000065 in mean H. It won 76 individual comparisons and lost 47 to the coherent filter. The two other controls tie identically by construction. Full paired scores are in **final_test.json**.

### Actual sampling variability

Within each family and sample size let $\bar s$ average the 48 predicted roots $s_j$. There is an exact finite-ensemble identity
$$
\overline{H^2}=\underbrace{(1-\|\bar s\|^2)/2}_{\text{sampling variation}}+
\underbrace{\|\bar s-a\|^2/2}_{\text{mean root discrepancy}}+
\underbrace{(1-\|a\|^2)/2}_{\text{within-cell term}}.
$$
This uses the empirical mean, so the second term is not an unbiased estimator of squared population bias. The primary endpoint is still mean ordinary H.

| Method | Sampling variation | Mean root discrepancy | Within-cell term |
|---|---:|---:|---:|
| Input gradient | 0.001691728 | 0.007975701 | 0.039682421 |
| Fixed dephasing | 0.001689161 | 0.007975705 | 0.039682421 |
| Coherent | 0.001688588 | 0.007975696 | 0.039682421 |

The filter reduced sampling variation by **0.186%** relative to the input. On the six-way test alone, the energy outside the constant, sine and cosine modes dropped **6.35% at 4,096 observations** and **3.46% at 65,536**. For fitted masses $q$, define $C=2\sum q_x\cos z_x$, $S=2\sum q_x\sin z_x$ at cell-center phase $z_x$. This diagnostic is $D\sum q_x^2-1-(C^2+S^2)/2$. It includes any off-mode bias as well as noise.

### Does the filter preserve genuine correlations?

We used
$$f_{\rho,\phi}(x)=1+\rho\cos\left(2\pi(x_6-\sum_{j=1}^5x_j)-\phi\right).$$
All proper marginals are uniform. On four bins per coordinate the exact binned coefficients are $\rho\,\mathrm{sinc}(1/4)^6(\cos\phi,\sin\phi)$ with normalized sinc. Comparing against the unbinned amplitude would falsely attribute discretization loss to the filter.

* **Strong interaction.** On 768 additional datasets with $\rho=0.85$, eight phases and two sample sizes, the largest change to either estimated quadrature was $3.00\times10^{-15}$ or less. Applying each learned group to the exact population law left that law unchanged within $1.55\times10^{-16}$ H. Mean continuous H was 0.202961639 coherent, 0.202962364 dephased and 0.202971491 for the starting gradient. This demonstrates preservation of the estimated correlation. Its sampling error remains.
* **Detection limits.** Another 384 datasets used phase 0.45 and six strengths, including zero, with 32 repeats per condition. Entries below count filters that would leave the exact population masses unchanged. The weak test scores against exact binned masses. It is separate from the continuous benchmark.

| Population amplitude before binning | 4,096 observations | 65,536 observations |
|---|---:|---:|
| 0.08 | 1/32 | 28/32 |
| 0.20 | 19/32 | 32/32 |
| 0.36 | 31/32 | 32/32 |
| 0.60 | 32/32 | 32/32 |
| 0.85 | 32/32 | 32/32 |

At amplitude 0.20 and 4,096 observations, mean grid H rose from 0.017220 to 0.017374. At 0.08 and 65,536 observations it rose from 0.004346 to 0.004463. The filter has no universal guarantee for undetected modes. All selected Fourier moments of the input were preserved within $2.95\times10^{-17}$ on the six-family benchmark, and protected Walsh moments within $2.23\times10^{-16}$.

### What changed during development

The earlier 576 observations selected the Walsh thresholds. A new Walsh-only test looked promising, with mean H 0.174938 versus 0.175694 for its input. The separate shifted-phase test revealed a failure. With $\phi=0.70$ and $n=4,096$ the sine coefficient was almost erased. Protecting raw Fourier moments corrected the strong-mode test, but at $\rho=0.36$, $\phi=0.45$ and 4,096 observations only 1/32 learned groups left the population masses invariant. Adding the fitted-spectrum safeguard raised that count to 31/32 on a fresh cohort. These changes traded some denoising for stronger protection. On the **same final 576 observations** the exploratory Walsh-only method scored 0.175084 and the raw Fourier guard 0.175724, both better than the final 0.175775 on those six families. On the final phase stress test the Walsh-only variant scored 0.206680 versus 0.202962 for the final filter. The final version is the one tested for both signal protection and runtime. All stages and disjoint seeds are included.

## 7. Runtime and finite shots

Each timing begins with the observation array, includes learning and ends after 1,024 density evaluations. We used the first dataset in each final stratum, one warmup, seven randomized trials, one numerical thread and the median of the twelve within-dataset medians. The device paths receive an instantaneous, already accumulated histogram. The times include host gate-list creation where stated. They exclude hardware execution, native transpilation, queueing and transfer. Differences of hundredths of a millisecond do not establish a hardware speed ranking.

| Measured CPU path | Median ms |
|---|---:|
| Original pilot | 1.88 |
| Starting classical gradient | 8.84 |
| **Exact classical filter** | **9.61** |
| Classical root projection | 9.62 |
| Quantum host with free compilation and instant histogram | 9.71 |
| Quantum host skipping empty groups and pooling orbits | 10.28 |
| Coherent gate list and instant histogram | 11.19 |
| Dephased gate list and instant histogram | 11.18 |
| Retuned dephased gate list and instant histogram | 11.14 |

The compiled coherent path was slower than exact classical averaging on all 12 timing cases. The compact coherent programs in those cases used 8–17 qubits and 525–8,233 elementary logical gates per shot. At 4,096 shots per cell a 4,096-cell grid needs 16,777,216 preparations. The median over the twelve cases was approximately $1.38\times10^{11}$ logical gate applications if all jobs are run. The dense data loader dominates. A practical procedure can bypass an empty filter entirely using its already computed input. The state preparation uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010).

**Readout.** Six independent multinomial histograms per fit and budget used the exact XOR-filtered law. The last column returns the known classical input directly if no generator survives. Otherwise it averages all counts within each orbit, retaining every shot. This hybrid option is also available to the dephased control with exactly the same distribution.

| Shots per cell | Raw measured H | Pool by orbit | Skip empty filters and pool |
|---:|---:|---:|---:|
| 16 | 0.20883388 | 0.20352063 | 0.17829725 |
| 256 | 0.17893901 | 0.17861176 | 0.17592864 |
| 1,024 | 0.17667489 | 0.17659311 | 0.17581339 |
| 4,096 | 0.17601506 | 0.17599465 | 0.17578455 |
| 16,384 | 0.17583793 | 0.17583283 | 0.17577750 |
| Exact law | 0.17577509 | 0.17577509 | 0.17577509 |

At the largest tested budget the hybrid beat the original input but still trailed the exact classical filter. The latter can also simulate any desired finite-shot readout, so there is no uniquely quantum statistical advantage.

## 8. Verification and practical experiment

The independent gate simulator checked 135 serialized programs, including dependent, duplicate and empty mask sets. Maximum address probability error was $1.23\times10^{-15}$ or less. Another 30 serialized comparisons tested the retuned formula, with maximum discrepancy $3.34\times10^{-16}$. Exhaustive small-grid tests checked 4,480 character constraints. All timing gate inventories were regenerated. The larger accuracy experiments used exact classical contraction, without gate-by-gate execution of the large devices.

**A compact physical test.** Use the four provided programs with the same 1,024-observation three-variable fit. Six address bits and two markers suffice for the coherent filter. The dephasing demonstration adds two environment bits. Keep every address and score the parity of bits 1 and 5, counting from zero at the least significant bit. The score is $+1$ for even parity and $-1$ for odd. The input expectation is 0.052404. The 132-gate coherent circuit predicts zero, the 134-gate same-angle dephased circuit 0.026202, and the retuned control zero. The single-pass circuit predicts zero with 120 gates. With 100,000 independent ideal shots per circuit the standard error of an independent two-circuit contrast is at most 0.00448. Hardware bias and coherent control errors would need their own calibration. This tests the mechanism. It cannot demonstrate speedup.

The optional three-address example also matched its full joint law and XOR decoder, with maximum decoded error below $5.14\times10^{-16}$. See **README.md** for replication and the estimator API.

**Conclusion.** Symmetry protection supplies a testable way to reduce sampling noise. Its strongest limitation is that the entire reduced channel is a classical random permutation. Increasing the number of markers or the size of the grid cannot remove that identity. A performance claim for a future circuit needs an inference observable outside this equivalence and a benefit that survives both weak-signal tests and equal-information classical controls.
