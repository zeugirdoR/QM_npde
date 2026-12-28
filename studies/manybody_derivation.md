# Adaptive density estimation through a many-body Droplet interaction

## Result

The interaction makes weak empirical modes distinguishable to an environment. That removes their interference with other modes while keeping every outcome. On 256 fresh training sets, mean Hellinger distance fell from 0.24151 for the unsmoothed data state to 0.15468. A compact classical competitor achieved 0.14918. The proposed model had zero joint wins in accuracy and CPU time against that competitor.

The more decisive result is analytic. The output density has an exact classical formula, and classical random signs reproduce the reduced quantum channel. Considerable entanglement can be present even when estimating the output is easy. The design below is a counterexample to using large entanglement alone as evidence of a sampling advantage.

## 1. Signal and reference Droplets

Use $m$ qubits for $M=2^m$ equal cells of a $d$-dimensional unit cube. From ordinary observations with counts $n_x$ and total $N$, prepare the real pilot and its mode expansion

$$
b_x=\sqrt{(n_x+0.01)/(N+0.01 M)},\qquad
|c\rangle=F|b\rangle,\quad p_k=|c_k|^2 .
$$

$F$ is a unitary Fourier, cosine, Walsh or Haar transform. Its first row is constant. The signal register $S$ and $L$ reference registers are each prepared in $|c\rangle$. These are fresh preparations from known classical data. They supply no new independent observations about the unknown density. An unknown quantum state cannot be copied this way.

The reference interaction learns how much support a mode has without receiving a list of gains. Let $P_k=|k\rangle\langle k|$, $N_k=\sum_{a=1}^L P_k^{(a)}$, and $D_k=\mathbf{1}[N_k<r]$. The reference count threshold in the main experiment is $r=4$. For the constant mode define $D_0=0$.

## 2. A noncommuting many-body Hamiltonian

Start a flag $f$ and an $m$-qubit record $E$ in zero. For a duration $\tau$ use a detection pulse, followed by a record pulse of the same duration, followed by the inverse detection pulse. Write $n_j=(I-Z_j)/2$ for a binary occupation projector.

$$
\boxed{H_D=\frac{\pi\hbar}{2\tau}
\left(\sum_k P_k^S\otimes D_k\right)\otimes(I-X_f)}
$$

$$
\boxed{H_W=\frac{\pi\hbar}{2\tau}n_f
\sum_{j=0}^{m-1}n_{S,j}(I-X_{E,j}).}
$$

Identity factors are implicit. Since $\exp[-i\pi(I-X)/2]=X$, the first pulse toggles the flag exactly when the addressed mode has fewer than $r$ matches. The second writes that mode's binary index when the flag is set. The last pulse clears the flag. The generators fail to commute because $[X_f,n_f]\ne0$ on the active sector. The count projector is a genuine many-register interaction. A digital realization needs reversible comparisons and threshold logic. A native, cost-free many-body primitive is not assumed.

For any computational record $J$ of the pilots, the net operation is

$$
|k,J,0_f,0_E\rangle\longmapsto|k,J,0_f,h_J(k)\rangle,
\quad h_J(k)=\begin{cases}
0&k=0\ \text{ or }N_k(J)\ge r,\\
k&\text{otherwise.}
\end{cases}
$$

The compressed expression for this net operation is a controlled tag. Noncommutation of the implementation pulses does not itself imply computational hardness. Finally apply $F^*$ to the signal and measure its cell label. The record and references are left unobserved. Every shot contributes one cell. There is no acceptance test, projection onto a preferred outcome, or renormalization of a successful branch.

## 3. How the collision statistics regularize

For fixed $J$, coherence between different labels survives exactly when both share record zero. The diagonals always survive. At fixed $L$ and $r=1$, for two distinct nonconstant labels $k,l$, the coherence multiplier is

$$
1-(1-p_k)^L-(1-p_l)^L+(1-p_k-p_l)^L .
$$

Using a product of two individual survival probabilities at fixed $L$ would be incorrect. To obtain a separable answer, choose a fresh $L$ from a Poisson law of mean $\Lambda$ for each shot, including zero. Averaging is exact because the numbers of each label are then independent Poisson variables of means $\Lambda p_k$. Equivalently one can purify the random choice of $L$ with an extra number register. An implementation with a finite maximum number of copies would have to account for the Poisson tail. The compact circuit below realizes the exact averaged channel without an unbounded register.

Define the survival factors

$$
s_0=1,\qquad
s_k=1-e^{-\Lambda p_k}\sum_{a=0}^{r-1}\frac{(\Lambda p_k)^a}{a!}.
$$

As $\Lambda p_k$ approaches zero, $s_k$ has leading term $(\Lambda p_k)^r/r!$. It tends to one when the mode is well supported. These data-dependent coefficients arise from collisions. Whether a mode represents signal or sampling noise is not known to the detector.

Put $z=s\odot c$ and $d_k=(1-s_k^2)p_k$. The exact reduced state and all-outcome law are

$$
\boxed{\rho_S=zz^*+\operatorname{diag}(d),\qquad
q_x=|(F^* z)_x|^2+\sum_k |(F^*)_{xk}|^2 d_k.}
$$

The sum of both terms is one. The diagonal correction includes all missing **coherence weight**. Its sum is generally different from the probability of a nonzero detector record, $\sum_k p_k(1-s_k)$. For flat Fourier and Walsh transforms the correction is a uniform background. For cosine and Haar transforms it is spatially structured. The model can be biased when weak true structure is removed or when this background moves too much mass into low-density cells.

### Does one detector bit suffice?

When only pass versus fail is retained and the identity of the failed mode is erased, modes that fail together can still interfere. With $U=F^*$ the matched control gives

$$
q^{\rm bit}=|U(sc)|^2+|U((1-s)c)|^2
+|U|^{\odot 2}\big[2s(1-s)p\big].
$$

Products of vectors are pointwise. This compares a single binary record to the full label. The control was evaluated both with its own validation and with precisely the same settings as the full detector. A separate control uses one common survival factor on every nonconstant mode. It tests whether the suppression needs to be adaptive.

## 4. Entanglement and the exact classical counterexample

The total state is pure in the fixed-copy circuit and in the compact coherent dilation. The quantity $1-\mathrm{Tr}\rho_S^2$ is a valid entanglement witness in those ideal pure-state settings. For the dilation of the averaged channel,

$$
\mathrm{Tr}\rho_S^2=\left(\sum_k|z_k|^2\right)^2+
2\sum_k |z_k|^2d_k+\sum_k d_k^2.
$$

For a physical mixture of random copy counts without purification, mixedness alone would also include classical randomness. No experimental entanglement certification on noisy hardware is claimed.

**Classical formula.** Compute the two terms in $q$ directly. The first needs one inverse transform. The second is constant for Fourier and Walsh. For the other bases one applies the squared, separable one-dimensional matrices, costing $O(dBM)$ with $B$ bins per coordinate in the supplied implementation. The transforms cost $O(M\log M)$ or less, with $O(M)$ state storage plus the small basis matrices. No $M$ by $M$ joint density matrix is needed. This is efficient relative to the requested table of $M$ probabilities. It still has exponential dependence on $m=\log_2 M$.

**Classical trajectories.** Draw independent signs $\xi_k=\pm1$ with $\Pr(\xi_k=1)=(1+s_k)/2$. For fixed interaction parameters and any input matrix $R$,

$$
\mathbb E[D_\xi R D_\xi^*]_{kl}
=\begin{cases}R_{kk}&k=l,\\s_k s_l R_{kl}&k\ne l,\end{cases}
\quad D_\xi=\operatorname{diag}(\xi).
$$

Thus even the entire reduced channel is a mixture of classical phase changes. Random signs on the failed labels conditional on the reference tuple also handle fixed $L$. This proves that entanglement is one implementation of the regularization and is not necessary for the statistical effect. For repeated interactions with fresh records, sample a new sign vector at every layer. One simulated state-vector trajectory and one final draw then give one exact sample of the marginal. No assertion is made for a reused, coherently manipulated environment.

**System versus environment cut.** A pure state's squared Schmidt coefficients at this cut are eigenvalues of $\rho_S$. Sort $d$ from largest to smallest. For any rank-$k$ projector, captured weight is at most $\|z\|^2+\sum_{i\le k} d_{(i)}$. If $j$ is the smallest number of diagonal entries needed to leave at most 0.01 in the tail, at least $\max(1,j)$ Schmidt components are required for 99% weight. The span of these coordinates and $z$ suffices, giving an upper bound of $\min(M,j+1)$. This is specific to the signal-versus-environment cut of a purification. It is not a lower bound on the cost of simulating the observable, all tensor orders, or all purifications of a different channel.

In the primary suite the largest lower bound was 3,169 for a 4,096-cell fit. In a separate stress case with a point input, a flat transform, $\Lambda=M$, and $M=65,536$, the entropy was 15.99870 bits and 64,880 Schmidt components were needed for 99% weight. Yet the signal has only two distinct probabilities, one at the original cell and one common value everywhere else. The output was within 0.000362 total variation of uniform. A difficult joint-state representation can encode a very simple observed distribution.

## 5. Circuit checks and a more demanding simulation test

Two literal collision programs prepare the signal and reference copies from the four counts $(70,5,2,1)$ and use Walsh modes. The 11-wire case has two references and threshold one. The 19-wire case has four references and threshold four. We simulated each elementary gate and formed the reduced density matrix by tracing over all other wires. Entanglement entropy was 1.58011 and 1.68816 bits respectively. Explicit enumeration of all reference records reproduced the reduced matrices with maximum absolute errors below $4\times10^{-16}$. These small circuits verify the mechanism. Their thresholds and memory sizes are not a performance result for the large benchmark.

For a compact equivalent circuit, precompute the $s_k$ from the training amplitudes and apply the isometry

$$
|k,0,0\rangle\longmapsto |k\rangle\left(s_k|0,0\rangle+
\sqrt{1-s_k^2}|1,k\rangle\right).
$$

This realizes the same reduced channel using $2m+1$ logical wires, a uniformly controlled $R_y(2\arccos s_k)$ and an address copy. The controller now computes the gains explicitly. We count that classical cost. The gate synthesis supports all four tested bases. An independent elementary-gate interpreter checked 32 compact circuits. Maximum output-probability or purity error was $1.63\times10^{-14}$. An adaptive 4 by 4 example executed all 18 programs and used 73,728 shots including validation. The final histogram matched the ideal fast emulator with the same seed. This is a reproducibility check, not a hardware noise measurement.

The rank bounds and dense contraction passed 80 checks with independent eigendecomposition and full matrices. We also inserted noncommuting transverse $X$ fields, $ZZ$ couplings and a mixed $XY$ term between fresh detector contacts in a three-qubit, six-layer stress test. This is a test of the simulation argument, separate from the fitted estimators. Exact enumeration of the sign channel agreed with reduced density-matrix evolution to within $2.01\times10^{-16}$. At the last layer 16,384 random trajectories approximated the density with total variation 0.00328. The analytical sign identity applies to any intervening system-only unitaries, provided the detector environment is fresh each time.

## 6. Statistical study

The main study used 32 fresh paired data sets for each of four laws and two sample sizes. Separate pilot runs were excluded. Baselines and the new model saw the same rows, grid, and output requirement. The first 75% of rows set counts and the last 25% selected candidate models by held-out log loss. The winning rule was refitted on all rows. The observation thresholds, pseudocount, and transform menu are engineering choices, with no claim of universal optimality.

For cutoff $a$ in $\{1.50,1.10,0.85,0.62\}$ set $\Lambda=4r(N+0.01 M)/(a^2\log M)$. This equates the expected count at the chosen square-root coefficient scale to $r$. We tested all four transforms at four exposures plus a detector-off option. Validation used a 0.001 uniform mixture for scoring only. With finite measurements a half-count stabilized each validation histogram. Every output shot entered the raw final table. The compact baseline chooses among thresholded Fourier probabilities, thresholded cosine square-root amplitudes, dyadic histograms and empirical counts. The broader baseline tests Fourier and cosine probability smoothing and Gaussian filters. The previous transient model uses its exact classical formula.

For true continuous density $f$ on the unit cube and estimated masses $q_x$, the reported distance is

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(z)}\,dz}.
$$

This includes within-cell approximation error. The primary grids are $16^2,8^4,8^4,4^6$. The integral uses eight scrambled Sobol rules of $2^{19}$ points each, a checked Fourier integration for the six-way law, or exact block probabilities on the extra block law. Maximum estimated integration standard error of $H$ in the main comparisons was $4.34\times10^{-6}$. No truth information enters fitting.

| Population | N | Full record | One-bit record | No coupling | Compact classical | Finite shots |
|---|---:|---:|---:|---:|---:|---:|
| 2D ridge | 4,096 | .06212 | .06360 | .10257 | .06384 | .06678 |
| 2D ridge | 65,536 | .04804 | .04803 | .05132 | .04763 | .05289 |
| 4D chain | 4,096 | .14971 | .16893 | .38777 | .13707 | .17435 |
| 4D chain | 65,536 | .12182 | .12273 | .15286 | .12136 | .15499 |
| 4D mixture | 4,096 | .25276 | .23233 | .34459 | .22256 | .26510 |
| 4D mixture | 65,536 | .19564 | .19484 | .20761 | .19430 | .21482 |
| Six-way interaction | 4,096 | .20455 | .22546 | .46490 | .20386 | .22330 |
| Six-way interaction | 65,536 | .20279 | .20283 | .22090 | .20283 | .22122 |

Full recording improved on raw counts and on uniform nonconstant-mode dephasing in every primary fit. Versus an independently tuned single-bit detector it won 177 of 256 pairs. Keeping its settings fixed while reducing its record to one bit increased mean $H$ from 0.15468 to 0.15708. The 4D mixture illustrates the cost of suppressing real structure. On the 64 additional stress cases, a 3D block law and a bent conditional Beta chain, the full detector had mean $H=0.24910$ and the compact competitor had $0.23226$.

## 7. Runtime and data access

| Method | Mean H | Median CPU ms |
|---|---:|---:|
| Uncoupled pilot | .24151 | .160 |
| Uniform dephasing | .19815 | — |
| Independently tuned binary record | .15736 | — |
| Full detector, exact reduced law | .15468 | 5.412 |
| Full detector, finite-shot emulator | .17168 | 10.395 |
| Prior transient formula | .14892 | 2.071 |
| Compact classical | .14918 | .770 |
| Broad classical spectral | .15073 | 4.868 |
| Gaussian smoothing | .16378 | 2.198 |
| Walsh estimator | .16862 | 5.061 |

The ideal detector's paired mean disadvantage relative to the compact classical estimator was +0.00550 with a nominal 95% interval [+0.00500, +0.00599]. It won 62 pairs on accuracy, none on runtime and none on both. The finite-shot emulator won 11 pairs on accuracy and none on both. Relative to the broad spectral estimator the ideal contraction won both measures in 50 pairs. Intervals are stratified paired t estimates with a Satterthwaite approximation across the eight fixed conditions. They cover sampling variation in these tests, without multiplicity adjustment or generalization to all populations.

Timing starts with ordinary rows and includes binning, selection, refitting and table output. The direct simulation uses the exact contraction rather than storing all references. Finite shots are drawn from the exact unconditional law. Three runs per input used randomized interleaving, the same statistical seed and one warm-up per setting. The table reports medians of per-input median elapsed times. Test-data generation, scoring against the truth, hardware execution and independent verification were excluded. These are CPU comparisons. The large memory states were not explicitly constructed. A quantum processor was unavailable.

**Literal implementation.** With 65,536 shots on each of 17 validation circuits and the final circuit, every fit uses 1,179,648 shots. Median expected reference preparations including validation were 73.68 billion per fit. Median expected reference count per shot for the selected output program was about 36,216. These are estimates for the explicit independent-copy construction. They are not lower bounds for other implementations and do not represent that many physical preparations actually performed.

**Compact implementation.** In a separate timing pass we generated fitted angle arrays on cached circuit layouts. The host received cached measurement records immediately. It took a median 7.99 ms, versus 0.83 ms for the compact baseline in that pass. The host was slower on all 256 pairs before any device time. Median estimated logical resources for the compact version were 25 wires, 9.51 billion CNOT executions and 13.37 million Toffoli executions, aggregated over all shots. Counts include data preparation, tagging and inverse basis changes. They are not circuit depths. Real hardware would also require compilation, routing, state resets, job overhead, readout and any error mitigation.

**Where accuracy is lost.** Using the finite validation record with ideal final probabilities yielded mean $H=0.15528$. Using exact validation and only sampling the last table gave $0.17104$. Using finite shots for both stages gave $0.17168$. The largest effect in this setting came from reading out the probability table.

## Scope

This is a negative result for a particular design and its fresh-environment extensions. It does not exclude every many-body computer or establish a theorem for every density class. A proposed extension should supply an observable that retains a useful interference effect after tracing the environment, a classical control allowed the same observations, and an implementation that charges for preparing the inputs and returning the requested output. Reusing a memory coherently with intervening rotations may invalidate the independent-sign proof, but would not by itself establish hardness.

For related foundations see [Ciccarello et al. on quantum collision models](https://arxiv.org/abs/2106.11974) and [Vidal on low-entanglement classical simulation](https://arxiv.org/abs/quant-ph/0301063). The latter gives a sufficient condition for an efficient simulation in its setting. High entanglement does not give the converse. The specific Hamiltonian, contraction, benchmark and stress cases are derived and verified in this package.
