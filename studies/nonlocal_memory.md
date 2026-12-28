# Nonlocal Droplet memory with a four-body leading response

**The phase cycle isolates four-way interference. It did not give a quantum advantage.** On 480 held-out multivariate datasets, classical agreement among four independent estimates of the same mode gave a lower mean Hellinger distance in about one-sixth the CPU time of the finite-shot circuit simulation. A separate 60-qubit connected experiment gave no measurable improvement over dephasing. In a memory connecting all 4,095 nonconstant modes, fixed link strengths suppressed the ideal signal.

![Connected-memory attenuation and comparison of held-out Hellinger distances and runtimes](nonlocal_memory.png)

## 1. From ignorance to a statistical target

Let $p$ be a cell-mass vector. For the square-root ignorance used here,
$$
I(p,q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q).
$$
An orthonormal Walsh transform $W$ preserves this squared norm. For a noisy unbiased scalar root coefficient $C$ with true value $u$ and variance $v$, the best linear gain before reconstruction minimizes $(1-g)^2u^2+g^2v$. It is $u^2/(u^2+v)$. This motivates measuring whether a mode is supported by independent observations.

Use four disjoint folds of independent rows. For mode $a$ and fold $r$, let
$$
m_{ar}=\frac1{n_r}\sum_{x\in r}\chi_a(x),\quad
\theta_{ar}=\arctan(\sqrt{n_r}m_{ar}/\tau),\quad
\chi_a(x)=(-1)^{a\cdot\operatorname{cell}(x)}.
$$
The dot product uses binary addresses modulo two. For two different modes $a,b$ the untransformed product $m_{a0}m_{a2}m_{b1}m_{b3}$ has expectation $\mu_a^2\mu_b^2$, where $\mu_a=\mathbb E\chi_a(X)$. This identity uses independence of folds and makes no independence assumption about coordinates. The bounded transformed product has a different expectation. A four-fold agreement statistic can select groups of jointly supported modes. It can also miss a genuine isolated mode when its partners are weak.

The observed moments are those of the density. They approximate twice the corresponding nonconstant root coefficients near a uniform law, by expanding the square root. The pooled pilot, saturation, mode grouping and phase graph are design choices. Ignorance does not fix a unique physical Hamiltonian or guarantee that these proxies minimize risk.

## 2. Connected memory and predetermined phase cycle

Take $m$ modes with four memory qubits each. The hub of mode $a$ is $(a,0)$, and its leaves are $(a,1),(a,2),(a,3)$. Write the four folds into separate sites by $R_y(\theta_{ar})|0\rangle$. The register remains coherent through the writes and all phase interactions. Each hub interacts with every leaf, including distant modes. Use $n=(I-Z)/2$, unit pulse duration and $\hbar=1$,
$$
H_\sigma=-\sum_{a,b}\sum_{r=1}^3 \sigma_r P_{abr}\, n_{a0}n_{br},
\qquad
P_{abr}=\begin{cases}
\phi & a=b,\\
\eta(-1)^{a+b+r+ab} & a\ne b .
\end{cases}
$$
The unitary $e^{-iH_\sigma}$ gives a controlled phase on each occupied pair. The irregular variant replaces the sign for the first and third cross edges by a seeded random sign for each ordered pair, with the opposite sign for the second. The graph is dense. Its phase gates commute with one another. The writes and phase interactions generally do not commute.

Use all eight settings $\sigma\in\{-1,+1\}^3$. At the end of each shot measure Y at all hubs and X at all leaves. Each outcome is a sign. The same word supplies overlapping products for every $a\ne b$,
$$
Q_{ab}=Y_{a0}X_{a2}X_{b1}X_{b3},\qquad
D_{ab}=-\tfrac18\sum_{\sigma}\sigma_1\sigma_2\sigma_3\,\mathbb E_\sigma Q_{ab}.
$$
Use the average of every shot in each setting. The negative weights act on final measurement records. They never specify an acceptance event. The controls require no mid-circuit measurement, outcome-dependent operations, classical feedback or tomography. Classical work includes computing sample moments, the pilot, compiling angles and reconstructing the density. There is no quantum oracle for accessing observations.

### Why the first term needs all four writes

Replace every input angle by $\epsilon\theta$. The Pauli product flips exactly the four selected basis bits. Each flipped bit contributes $\sin(\epsilon\theta_i)$ to the expectation after averaging its two possible labels. Every exterior occupied bit first enters with probability $O(\epsilon^2)$. For the leading coefficient the exterior can therefore be fixed to zero. Pair complementary assignments and fix the flipped hub to one. The three remaining flipped leaves are fair bits. Their phase factor gives
$$
\operatorname{Im}\prod_{r=1}^3\frac{1+e^{i\sigma_r d_r}}2,\qquad
(d_1,d_2,d_3)=(s_{ab}\eta,\phi,s_{ab}\eta),\quad s_{ab}=\pm1.
$$
Multiplication by $-\sigma_1\sigma_2\sigma_3$ and averaging retains only the product of the three sine factors. Thus at fixed register size
$$
\boxed{D_{ab}=\epsilon^4\,\frac{\sin\phi\,\sin^2\eta}{8}
\theta_{a0}\theta_{a2}\theta_{b1}\theta_{b3}+O(\epsilon^6).}
$$
There is no quadratic response. Setting any of the four selected writes to zero annihilates the full observable. Removing the cross-links kills the fourth-order coefficient. Higher orders can still contribute when the links are absent. The leading coefficient involves a connected three-edge star across four qubits. This is a statement about a selected joint observable. It does not establish irreducible four-partite entanglement or a minimum order for all other observables or for improvement in risk.

The gate witness at $\phi=.74,\eta=.41$ gave $D_{01}=.01283569$ at full writes and a predicted small-angle coefficient .03230233. Extrapolation over four pulse sizes confirmed all six coefficients to $2.19\times10^{-10}$. With cross-links removed their extrapolated magnitudes fell below $9.80\times10^{-11}$. A fixed-setting pure state had first-group purity .847058, verifying entanglement across this cut.

## 3. Density reconstruction and controls

Order nonconstant modes by dyadic scale, coordinate support size, then address. The primary experiment partitions the modes into consecutive triples. An additional experiment uses all modes together. Compute
$$
z_a=\frac1{m-1}\sum_{b\ne a}\widehat D_{ab},\qquad
g_a=\operatorname{clip}_{[0,1]}(\rho+\kappa z_a),\qquad g_0=1.
$$
Let $p_0$ be a pooled pilot chosen by a 75/25 internal validation split and refitted to all observations. Its candidates include Fourier and cosine thresholds, coarsenings and optional smoothing in the square-root representation. Let $c=W\sqrt{p_0}$. The output is
$$
v=W^\top(g\odot c),\qquad q_i=v_i^2/\|v\|^2.
$$
The positive DC coefficient guarantees normalization. The estimator stores queryable masses and returns density $M q_i$ on an equal-volume cell of a grid with $M$ cells. The intercept can retain much of the pilot. The zero-intercept ablation still uses the pooled carrier $c$.

The dephased controls use independent preset Z masks on either the hubs or every site. Both have exactly zero mean for each signed check. Full dephasing makes the complete terminal word uniform. Finite-shot fluctuations remain after clipping. We retained those fluctuations in the comparisons. The classical mean method evaluates the ideal circuit analytically and chooses its own settings. Its result need not equal the average of a nonlinear finite-shot decoder.

Let $u_a=\sin\theta_{a0}\sin\theta_{a2}$ and $v_a'=\sin\theta_{a1}\sin\theta_{a3}$. The main classical controls replace $z_a$ by the following quantities with the same gain and reconstruction family.

| Control | Score |
|---|---|
| Pair agreement | $(u_a+v_a')/2$ |
| Four-fold agreement on one mode | $u_av_a'$ |
| Cross-mode approximation | $\frac18\sin\phi\sin^2\eta\,u_a\sum_{b\ne a}v_b'/(m-1)$ |

The last expression matches the fourth-order expansion and retains bounded sine factors at large drives. Spectral shrinkage, the pilot alone and a histogram give separate references.

## 4. Main experiments and runtime

Use 4,096 cells with 12 total address bits. The five targets are a four-dimensional periodic chain, four-dimensional beta mixture, six-dimensional periodic interaction with uniform proper marginals, three-dimensional block density and four-dimensional curved conditional beta law. The sample sizes are 256, 4,096 and 65,536. There were 60 development datasets, then two independent sets of 240 test datasets. Each test set had 16 replicates per family and size. There were 48 additional 12-dimensional signed examples. The same rules were frozen before both main test sets.

For truth $f$, use $d_i=\sqrt M\int_{\text{cell }i}\sqrt f$. Report mean unsquared $H=\sqrt{1-\sum_i d_i\sqrt{q_i}}$. The block and signed cases use exact integration, the joint case uses a converged Fourier series, and the remaining cases use eight scrambled Sobol integrations. The grid estimator itself depends on the choice of coordinates. The Hellinger loss is invariant under a common invertible change of coordinates.

Select by mean development $4H^2$ independently for each method and sample size. Search $\tau\in\{.4,1,2.5\}$, $\phi=\eta\in\{\pi/6,\pi/3,\pi/2\}$, $\rho\in\{0,.5,.8,.95,1\}$ and $\kappa\in\{.125,.5,2,8,32\}$. Parameters without effect on a control are omitted. The classical approximation fixes its sine prefactor at $1/8$. The constant-gain reference allows zero slope. Comparisons are paired by dataset with equal family and sample-size weights. Intervals are pointwise 95% stratified t intervals with Satterthwaite degrees of freedom. They condition on the calibration set and quadrature and have no multiple-comparison adjustment.

| Method | Test 1 H | Test 2 H | Pooled H | CPU ms |
|---|---:|---:|---:|---:|
| Coherent, 64 shots | .244834 | .242958 | .243896 | 17.84 |
| Full dephasing | .244736 | .242836 | .243786 | 7.53 |
| Analytical ideal means | .244524 | .242504 | .243514 | 3.20 |
| Classical cross-mode approximation | .244506 | .242457 | .243481 | 2.98 |
| Classical four-fold agreement | .243416 | .241446 | .242431 | 2.92 |
| Pilot alone | .244825 | .242966 | .243895 | 1.76 |

Additional pooled results were .243813 for dephased hubs, .243782 for irregular signs, .242535 for classical pair agreement, .242604 for spectral shrinkage and .478967 for the histogram. The calibrated coherent method chose $\rho=1,\kappa=.125,\tau=2.5,\phi=\eta=\pi/6$ at every sample size. It kept almost the entire pilot. Positive scores were clipped at one. At the two larger sample sizes even the best constant rule had lower development loss than the best tested positive-slope coherent rule.

* Coherent minus fully dephased H was +.000110 [.000053, .000167]. With the coherent parameters imposed on the fully dephased control the difference was +.000033 [.000011, .000055]. The small advantage of the sampled dephased control can arise from shrinkage induced by the noisy decoder.
* Coherent minus classical four-fold agreement was +.001465 [.001224, .001706]. Coherent minus pilot was +.000001 [−.000018, .000020].
* Analytic ideal means minus the classical cross-mode approximation was +.000033 [−.000013, .000078]. The comparison gave no clear evidence that the higher-order response improved estimation.
* At $\rho=0$ the coherent and dephased estimates scored .388176 and .389760 with difference −.001583 [−.005201, .002035]. Relying on four-way agreement alone discarded too much real structure.
* On the additional 12-dimensional signed family, coherent memory scored .156299, full dephasing .156264, classical four-fold agreement .155129 and spectral shrinkage .147315.

Timings are CPU medians on 30 balanced held-out datasets with one warmup and three timed runs per method in randomized method order. They include preprocessing, estimation or ideal simulation, reconstruction and 1,024 density queries. They exclude offline calibration, compiling source, routing, device communication and scoring against truth. Each 12-qubit packet uses eight signs and eight shots per sign. For 1,365 packets this is 87,360 shots and 4,717,440 CX executions before routing. All times reflect these particular implementations. No quantum hardware was timed.

## 5. One genuinely connected memory

### Complete sampled words from 60 qubits

With 16 cells from four binary coordinates, every nonconstant mode fits in a single connected graph of 15 hubs and 45 leaves. We tested 48 new datasets at $n=256,4096$, 12 replicates per size and law. One law was $(1+.65\chi_{15})/16$. The other mixed a uniform background with a .28 point mass in the first cell, making every nonconstant mode informative. Both are interpreted as piecewise-constant densities. We transferred the original settings without retuning. The 60-qubit graph used 675 pair phases and 1,350 CX gates per shot. All 64 words contributed per fit.

| Method | Mean H | CPU ms |
|---|---:|---:|
| Coherent, full joint sampling | .047471 | 310.52 |
| Fully dephased | .047416 | 1.07 |
| Exact classical circuit means | .047421 | 1.18 |
| Classical pair agreement | .044715 | .49 |
| Classical four-fold agreement | .046261 | .47 |
| Pilot | .047458 | .29 |

The paired coherent-minus-dephased difference was +.000055 [−.000093, .000203]. In the dense-signal case coherence beat same-mode four-fold agreement by .001797 but was almost identical to dephasing. In the isolated-signal case the simpler pair rule did best. Times here use eight balanced datasets and a Python count sampler, so their magnitudes cannot be compared directly with native packet simulations as a scaling law.

### All 4,095 nonconstant modes

The 12-bit grid requires 16,380 qubits if every mode is connected at once. We computed all ideal signed mode means on the 480 main test datasets using the factorization below. We did not sample 16,380-bit words or construct an exponentially large state vector. There are 50,307,075 pair phases per shot in the literal circuit.

Each unflipped leaf contributes a factor of magnitude
$$
\left|1-p+p e^{iP}\right|=\sqrt{1-\sin^2\theta\,\sin^2(P/2)},\qquad p=\sin^2(\theta/2).
$$
For equal interaction magnitudes, at most three leaves are flipped per parity. Bounding the remaining factors by one gives
$$
|D_{ab}|\le \min\!\left(1,\exp\!\left[-\frac{\sin^2(\eta/2)}2
\left(\sum_{\text{leaves }i}\sin^2\theta_i-3\right)\right]\right).
$$
This bound is uniform in the cross-edge signs. It explains why merely making the phase pattern irregular need not rescue the signal. The fixed-size fourth-order expansion is not uniform in the number of participating modes.

The largest such bound on these datasets was $9.42\times10^{-21}$. The largest computed absolute partner-averaged score was $3.29\times10^{-31}$. Mean H was .243895, equal to the pilot at the reported precision. Reducing the cross phases by $\sqrt{3/m}$ raised the largest absolute score to .0964 and the median root mean square across modes to $4.81\times10^{-5}$. Mean H was .243901. Scaling both phase strengths gave .243899. Multiplying the gain by $m/3$ with scaled cross phases worsened H to .255722. These are sensitivity tests with transferred settings. They do not optimize all possible size-dependent controls. The fixed and cross-scaled analytical fits took 7.71 and 7.59 ms respectively.

The figure uses a separate 30-dataset size sweep. For each dataset a fixed random permutation selects nested sets of modes. RMS means the square root of the average squared mode score. Only the final size covers all modes. The median across this subset differs slightly from the 480-dataset median.

## 6. Why classical simulation succeeds

For any product of X and Y outcomes the corresponding operator flips a specific set of computational basis bits. The initial product-state amplitudes give one sine factor per flipped site. All other bits can be integrated independently after taking the difference of two quadratic phases. A four-site parity needs only 16 assignments per sign setting even on an irregular graph, with linear work in width for each assignment. [The observable proof](HYPER_SIM.md) includes the general bounded estimator, joint moments and reconstruction error bound.

For the structured graph the full output also has an exact polynomial sampler. Conditional on computational hub labels, each leaf phase depends only on the local hub and the counts of occupied even and odd hubs. Sample the leaf marginal, then coherently sum compatible hub amplitudes by count polynomials to sample the actual Y outcomes. For $m$ hubs and $k$ sites per group this costs $O(km^2+m^6)$ arithmetic and $O(km+m^4)$ space per word. [The full sampling proof](HYPER_RANK.md) explains numerical precision, measured scaling and why the same conclusion does not automatically apply to arbitrary growing phase matrices.

### Exact reduction for all partner-averaged scores

Here is the additional calculation used for the 16,380-qubit experiment. Set $d=(b,a,b)$, $D_r=P_{a,d_r,r}$ and $p_{jr}=\sin^2(\theta_{jr}/2)$. Define
$$
L_r=\operatorname{Im}\!\left[e^{i D_r/2}
\prod_{j\ne d_r}(1-p_{jr}+p_{jr}e^{iP_{ajr}})\right].
$$
Condition on all exterior hub bits $h_j$ and pair complementary assignments so that the flipped hub is one. A single fair flipped leaf averages two phase factors to
$e^{i\sigma_rD_r/2}\cos(D_r/2+\sum_{j\ne a}h_jP_{j,d_r,r})$.
Taking the signed average over each $\sigma_r$ produces $L_r$ times this cosine. Therefore
$$
D_{ab}=
\sin\theta_{a0}\sin\theta_{a2}\sin\theta_{b1}\sin\theta_{b3}
\left(\prod_{r=1}^3 L_r\right)
\mathbb E_h\prod_{r=1}^3\cos\left(D_r/2+\sum_{j\ne a}h_jP_{j,d_r,r}\right).
$$
Expand the cosine product as a sum over the four choices $t=(1,\pm1,\pm1)$. Each term is one quarter of the real part of
$$
e^{it\cdot D/2}\prod_{j\ne a}
\left(1-p_{j0}+p_{j0}\exp\!\left[i\sum_r t_r P_{j,d_r,r}\right]\right).
$$
For fixed parity classes of $a$ and $b$, every factor outside these two groups is independent of their exact indices. Form the bulk products once, remove the default terms for $a,b$, and restore the actual own-edge terms. Each summand separates into a constant number of products of a function of $a$ and a function of $b$. Sum the latter by parity class and subtract the self case. This gives all partner averages in linear arithmetic and storage for fixed four-site groups. The fitted angles are strictly within $(-\pi/2,\pi/2)$, so the default factors divided out are nonzero. The implementation agreed with 3,072 independent sign-and-pair evaluations across six sizes within $8.68\times10^{-18}$ in the final averages.

## Reproducibility and scope

The 54 diagnostic and 27 fitted small programs agreed with independent ideal gate replay to within $5.12\times10^{-16}$ in amplitude. The eight 60-wire programs were generated and gate-count checked. The sampler was separately compared with dense probabilities at small widths. Native comparisons covered 1,152 sign terms and 4,718,592 diagnostic shots. Recomputing the signed scores from the raw words agreed exactly. The two classical simulation arguments concern these specific memory and readout choices. They are not an impossibility theorem for quantum density estimation.
