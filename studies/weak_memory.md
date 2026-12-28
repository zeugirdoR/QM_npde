# Droplets with an approximately conserved collective observable

**A weak pair interaction improved Hellinger distance slightly against full dephasing. A simpler classical estimator was more accurate and ran about 2.9 times as fast as the coherent simulation.** The whole joint readout has an exact classical sampler at the tested depth. Much of the apparent benefit of breaking conservation could be recovered by changing a single decoder constant.

![Charge drift under three input conditions, dephasing, and a comparison of loss and CPU time](weak_memory.png)

## 1. What the circuit should remember

Let $N$ be the number of equal-volume cells and $m=N-1$ the number of nonconstant Walsh modes. In the main study, $N=4096$. For probability vectors $p,q$ use
$$
H^2(p,q)=1-\sum_j\sqrt{p_jq_j},\qquad
I(p,q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q).
$$
An orthonormal Walsh transform $W$ preserves the squared error between the root vectors. If a scalar estimate $C$ is unbiased for a root coefficient $u$ with variance $v$, the pre-normalization risk of $aC$ is $(1-a)^2u^2+a^2v$. This gives the optimal scalar gain $u^2/(u^2+v)$. It suggests shrinking modes that do not repeat across independent samples.

For each nonconstant Walsh character $\chi_i(x)=(-1)^{i\cdot\operatorname{cell}(x)}$ with binary dot product, split the observations into disjoint halves and form
$$
 \hat\mu_{ir}=\frac{1}{n_r}\sum_{x\in r}\chi_i(x),
 \qquad \theta_{ir}=\arctan(\sqrt{n_r}\hat\mu_{ir}/\tau),
 \qquad r\in\{A,B\}.
$$
Before the bounded transformation, independence gives $\mathbb E[\hat\mu_{iA}\hat\mu_{iB}]=\mu_i^2$ exactly. Near uniformity $p_j=(1+h_j)/N$ gives $(W\sqrt p)_i=\mu_i/2+O(\|h\|_\infty^2)$ for $i>0$. The equality need not extend to strong structure, and the transformed product is generally biased for $\mu_i^2$. This is a motivation from the loss. The circuit, graph, angle map and decoder are design choices, with no claim of uniqueness or global optimality.

Each Droplet is a pair of qubits. Rotate each zero input by $R_y(\pi/2-\theta_{ir})$, then apply CX from A to B. Keep A untouched thereafter. The reduced input state of B is
$$
 \rho_i=\tfrac12(I+x_iX+z_iZ),\quad
 x_i=\cos\theta_{iB},\qquad z_i=\sin\theta_{iA}\sin\theta_{iB}.
$$
This follows from CX conjugating $Z_B$ to $Z_AZ_B$ while leaving $X_B$ unchanged. The collective observable $M=m^{-1}\sum_i Z_{B_i}$ measures average agreement. Initially its expectation is available by direct classical multiplication. We ask whether allowing a bounded change in this average improves the distribution of gains across modes.

## 2. Deriving a weak violation of conservation

Order modes by dyadic scale, number of active coordinates, then binary index. Use an open path with bonds $(0,1),(2,3),\ldots$ followed by $(1,2),(3,4),\ldots$ on B wires. Adjacent edge generators generally fail to commute. For example $[X_iX_j,Y_jY_k]=2iX_iZ_jY_k$.

The exchange operator $(XX+YY)/2$ moves one excitation between neighboring modes. Adding $dZZ/2$ gives a relative phase while preserving $Z_i+Z_j$. To change charge while retaining parity, the smallest nonzero excitation change is a pair. In the even sector $(00,11)$, a real off-diagonal input coherence is proportional to logical X. Rotating about logical Y converts that coherence to a population difference at first order. The physical operator for that Y is $(XY+YX)/2$. This gives an integrated generator and gate
$$
 G_{ij}=\tfrac12[g(X_iX_j+Y_iY_j)+dZ_iZ_j+
                  \epsilon(X_iY_j+Y_iX_j)],\qquad U_{ij}=e^{-iG_{ij}} .
$$
The even and odd blocks of the gate, ordered as $(00,11)$ and $(01,10)$, are
$$
 U_{\rm even}=e^{-id/2}
  \begin{pmatrix}\cos\epsilon&-\sin\epsilon\\\sin\epsilon&\cos\epsilon\end{pmatrix},
 \qquad
 U_{\rm odd}=e^{id/2}(\cos g\,I-i\sin g\,X).
$$
Global bit parity stays exact. For $T=Z_i+Z_j$ and $B=X_iX_j-Y_iY_j$ the even-sector restrictions are $2Z$ and $2X$. Both vanish in the odd sector. Hence
$$
 U_{ij}^\dagger T U_{ij}=\cos(2\epsilon)T-\sin(2\epsilon)B,
 \qquad \|U_{ij}^\dagger T U_{ij}-T\|=4|\sin\epsilon|.
$$
Telescoping over $K$ gates in $L$ matchings gives
$$
 \boxed{\ \left|\Delta\langle M\rangle\right|
 \le \min(2,4K|\sin\epsilon|/m)\le 2L|\sin\epsilon|\ } .
$$
This protects a normalized expectation for any input state. It does not guarantee that a single shot remains in the initial charge sector. At $m=4095$, $K=4094$ and $|\epsilon|=.04$, the bound is **0.15992**. At increasing depth a small worst-case bound requires $L|\epsilon|$ to remain small.

At zero source strength all terms in the exact drift sum vanish individually. Differentiating then gives
$$
 \left.\partial_\epsilon\langle M\rangle_{\rm out}\right|_0
 =-\frac{2}{m}\sum_{a=1}^K \langle X_iX_j-Y_iY_j\rangle_{a^-,0},
$$
where $a^-$ is just before edge $a$. Even if every initial $z_i$ vanishes, the first matching contributes $-2\sum_{(i,j)}x_i x_j/m$. Dephasing in Z before each matching removes this linear effect. The [response derivation](WEAK_RESPONSE.md) gives a zero-angle formula, perturbation errors and a Hellinger bound for finite readout.

## 3. Turning all outcomes into a density

Run 32 shots in each of the two predetermined fold orientations, swapping A and B inputs. Measure all qubits in Z only once at the end. Combine every shot. Use the B signs to compute $\hat z_i$ and their mean $\bar z$. A is marginalized with both record values retained. There is no conditional gate, feedback loop, accepted subset or tomography. Data preparation and decoding are classical. Validation for the initial pilot occurs before any circuit execution.

Let $p_0$ be the pooled classical pilot and $c=W\sqrt{p_0}$. The pilot selects by an internal 75/25 split among Fourier, cosine, empirical and coarsened estimates with optional root smoothing, then refits on all observations. Define
$$
 a_0=1,\qquad a_i=\operatorname{clip}_{[0,1]}\!
   \left[\rho+\kappa(\hat z_i-\gamma\bar z)\right],\quad
 v=W^\top(a\odot c),\qquad q_j=\frac{v_j^2}{\sum_k v_k^2}.
$$
The positive constant coefficient guarantees normalization. The height on a cell in the unit cube is $Nq_j$. The decoder can subtract, ignore or add the collective average according as $\gamma=1,0,-1$. A uniform score shift $s$ changes the pre-clipping intercept by **exactly** $\kappa(1-\gamma)s$. This identity suggests a test for spurious benefits from the collective signal.

The controls use the same observations and output format. Full dephasing applies independently randomized Z masks on every B before both layers. Intermediate dephasing applies a mask only between layers. After full dephasing, unequal bits swap with probability $\sin^2g$ and equal bits flip together with probability $\sin^2\epsilon$. These transition probabilities integrate out all masks. The direct classical agreement rule computes $z_i=\sin\theta_{iA}\sin\theta_{iB}$ and applies the same decoder family with separately fitted parameters. The bare circuit samples the original CX preparation with no intermode interactions.

## 4. Testing accuracy and runtime

We used 60 development datasets, then two disjoint test sets of 240 datasets each. Each test set has 16 independent datasets per law and sample size. There are 256, 4,096 or 65,536 observations from a 4D periodic chain, 4D beta mixture, 6D interaction with uniform proper marginals, 3D block density or 4D curved conditional beta law. A separate 48 datasets test a 12D signed interaction. Every output uses 12 address bits. The grid still scales exponentially with dimension at fixed coordinate resolution.

For continuous truth $f$ we evaluate
$$
 H=\sqrt{1-\sum_j\sqrt{q_j}\,D_j},\qquad
 D_j=\sqrt N\int_{\text{cell }j}\sqrt{f(x)}\,dx .
$$
The integrals are exact for the block and signed laws. A converged Fourier expansion handles the 6D interaction and eight scrambled Sobol quadratures handle the remaining laws. H is invariant to common invertible changes of coordinates. Grid discretization and the estimator itself depend on the coordinates.

For each method and sample size we minimized mean development $4H^2$. Held-out truth only scores the fits. The primary grid used $\tau\in\{.5,1,2.5\}$, $g\in\{.2,.55\}$, $d=.74$, $\epsilon\in\{\pm.01,\pm.04\}$, $\rho\in\{0,.5,.8,1\}$, $\kappa\in\{.125,.5,2,8\}$, $\gamma\in\{-1,0,1\}$. Exact conservation was separately optimized with $\epsilon=0$. The sampled coherent rule selected $g=.2,\kappa=.5$ at every sample size. The remaining settings $(\tau,\epsilon,\rho,\gamma)$ were $(.5,-.04,.5,-1)$, $(1,.04,.8,1)$ and $(2.5,.04,.8,0)$ respectively. Exact conservation picked the same remaining parameters. The coherent rule thus used the average in two of three regimes.

### Hellinger distance and CPU time

Mean unsquared H and median milliseconds for one fit plus 1,024 density queries are shown below. Lower is better. The two analytical approximations just below the sampled methods use the settings of the 64-shot coherent rule.

| Estimator | Test 1 H | Test 2 H | Pooled H | CPU ms |
|---|---:|---:|---:|---:|
| Weak breaking, 64 shots | .246989 | .242218 | .244604 | 8.93 |
| Exact conservation, 64 shots | .247099 | .242263 | .244681 | 9.00 |
| Fully dephased, 64 shots | .247117 | .242353 | .244735 | 5.62 |
| Dephased only between layers | .247077 | .242288 | .244682 | 6.38 |
| Bare preparation, 64 shots | .246911 | .242001 | .244456 | 4.26 |
| Exact coherent means | .246922 | .242176 | .244549 | 3.83 |
| Linear response about zero | .246916 | .242175 | .244545 | 5.39 |
| **Direct classical agreement** | **.246768** | **.241905** | **.244337** | **3.12** |
| Classical spectral shrinkage | .246920 | .242784 | .244852 | 12.12 |
| Pilot alone | .247907 | .243928 | .245918 | 2.05 |
| Raw histogram | .479253 | .479023 | .479138 | .06 |

The CPU comparison covers 30 balanced datasets, one per law, size and test set. Methods were randomly ordered per dataset with one warmup and three timed repetitions. We report the median of dataset medians with single-threaded numerical libraries. Timings include data encoding, pilot, simulation where needed, decoding and queries, excluding synthetic drawing, offline calibration, compilation, truth scoring and device access. These are implementation timings on one CPU environment. No QPU ran. A hardware runtime advantage remains unmeasured.

### Paired differences

For each row below, subtract the comparator's H from the coherent 64-shot H on the same dataset. Negative favors weak breaking. Intervals are 95% paired, stratified over 15 law-by-size combinations using a Satterthwaite approximation. These are pointwise descriptive intervals conditional on the chosen calibration, numerical integration and test suite. They omit model-selection and quadrature uncertainty and are unadjusted for multiple comparisons.

| Comparator | Mean difference | 95% interval |
|---|---:|---:|
| Full dephasing | −.000131 | [−.000208, −.000054] |
| Intermediate dephasing | −.000078 | [−.000163, +.000006] |
| Exact conservation | −.000077 | [−.000115, −.000040] |
| Bare preparation | +.000148 | [+.000026, +.000269] |
| Direct classical agreement | +.000267 | [+.000153, +.000381] |
| Pilot alone | −.001314 | [−.001702, −.000926] |

The full-dephasing gain was concentrated at 256 observations. The mean difference there was −.000363, then −.000026 and −.000005 at the two larger sizes. Both larger-size intervals included zero. The exact-conservation comparison also varied across the two test sets, with an interval including zero in the second set. On the separate 12D stress test, H was .155145 for the coherent rule, .155305 for full dephasing, .154986 for direct agreement and .147043 for spectral shrinkage.

## 5. Does charge drift carry information about the density?

**Uniform null.** In a balanced subset of 120 held-out datasets we fixed $\tau=1$, $g=.55$, $d=.74$, $\epsilon=.04$ for this diagnostic. The mean change of $M$ was −.04520 on structured data and −.04880 on equally sized independent uniform samples. Setting every write angle exactly to zero gave −.07828. Full dephasing on structured data gave −.000478. A nonzero coherent response is easy to see without any underlying density structure. The uniform samples include ordinary moment noise. The zero-angle case is a different algebraic control.

**Mode-specific response.** With the actual fitted rule let $\delta_i=z_i(\epsilon)-z_i(0)$ use exact output means at both settings. The mean over datasets of $(\bar\delta)^2/(m^{-1}\sum_i\delta_i^2)$ was **91.75%**. The average root mean square of $\delta_i-\bar\delta$ was .01003. The average root mean square difference between sampled and exact site scores was .11425. By contrast, the root mean square measurement error of the collective average across datasets was only .00170. The average is well resolved. The mode-specific component is much smaller than typical local shot noise. Weighting, clipping and correlated estimation make this a diagnostic rather than a lower bound on H.

**A direct offset test.** We estimated a single mean charge shift per sample size on 20 additional uniform datasets each. Adding those constants (+.02606, −.04310, −.06088) to every output score of the sampled exactly conserved circuit gave H = .244571. This uses no new charge-changing gates. Relative to the primary grid it recovered the whole mean improvement. At the middle sample size $\gamma=1$ cancels the constant exactly.

**Finer calibration.** As a follow-up we kept each method's non-intercept parameters fixed and refit its intercept on the original 60 development datasets over 0 to 1 in .01 steps. The same 480 held-out datasets then gave the following results. This is an exploratory sensitivity analysis.

| Method | Refined H | Refined coherent H minus comparator H, 95% interval |
|---|---:|---:|
| Weak breaking | .244560 | — |
| Exact conservation | .244566 | [−.000034, +.000021] |
| Full dephasing | .244640 | [−.000153, −.000008] |
| Intermediate dephasing | .244604 | [−.000118, +.000029] |
| Bare preparation | .244376 | [+.000074, +.000292] |
| Direct agreement | .244282 | [+.000161, +.000395] |

Thus the apparent sensitivity to breaking conservation largely disappeared with finer intercept calibration. A small difference against full dephasing remained. Full dephasing also suppresses interference that preserves charge. By itself this contrast does not identify a benefit from pair creation.

**Readout budget.** For the balanced subset we generated nested prefixes of a fresh 512-shot run, with exactly half the shots from each orientation. The final column uses exact means with each model's finite-shot settings, before applying the nonlinear decoder. It is not the expected H of a finite-shot estimator.

| Method | 8 shots | 64 shots | 512 shots | Exact means |
|---|---:|---:|---:|---:|
| Weak breaking | .245594 | .244834 | .244814 | .244793 |
| Exact conservation | .245836 | .244928 | .244894 | .244856 |
| Full dephasing | .245709 | .244996 | .244851 | .244831 |
| Bare preparation | .245406 | .244618 | .244543 | .244515 |

The first-order approximation also gives a useful comparison. The mean per-dataset RMS error of $z(0)+\epsilon z'(0)$ relative to $z(\epsilon)$ was .00199. On the full benchmark its mean H differed from the corresponding exact-mean decoder by only .000004. The first-order implementation is slower than the exact two-layer reduction here.

## 6. Can the circuit resist classical simulation?

**For the architecture tested, the answer is no.** After the first matching the reduced charge state is a product over disjoint pairs and one singleton. Each second-layer pair receives independent inputs from distinct blocks. Propagating one- and two-qubit density matrices therefore gives all final means exactly in $O(m)$ arithmetic. That calculation alone would not establish efficient sampling of correlated words.

For full words, a stronger construction works. The A qubits stop interacting immediately after preparation. Sample their final values first, with $\Pr(A_i=1)=(1-\sin\theta_{iA})/2$. Conditional on this word the B input is a product of pure vectors, each with its entries interchanged if $A_i=1$. Sweep along the path and retire each output once no subsequent gate can touch it. At depth two, keep one unfinished site and append at most the next pair. Draw the completed sites, then carry the remaining conditional state onward. This uses at most **three live B sites**, or eight complex amplitudes, aside from input, output and cached data. All outcomes are retained. Reordering disjoint measurements in a classical probability calculation requires no adaptive quantum gates.

At depth $L$ the path has a streaming algorithm with at most $L+1$ live charge sites. Its time per shot is $O(m(L+1)2^{\min(m,L+1)})$, polynomial through logarithmic depth. Even arbitrary rewiring of just two matchings gives paths and cycles with bounded matrix product state rank. A classical implementation can reproduce the **entire fitted-density distribution**, including all finite-shot fluctuations and any Hellinger risk, for the proposed two-layer estimator. This is a constructive result for this circuit family. It does not rule out other Droplet architectures or device-dependent constant factors.

For a separate deep stress test, conditional pure states on 18 sites at 24 layers needed median Schmidt rank 99 on the path and 375 for irregular matchings to retain 99.9% weight across a selected balanced cut. The irregular value with exact conservation was 386. The latter layout's weak-source response was 98.62% common offset by the median squared fraction. These small synthetic probes neither measure density accuracy at that depth nor establish classical hardness. See [sampling details, cut selection and limitations](WEAK_RANK.md).

## 7. What was verified

- A primitive OpenQASM interpreter checked 54 small circuits. The largest amplitude discrepancy against independent logical propagation was $1.01\times10^{-15}$. Exhaustive averaging over 512 full and 64 intermediate dephasing schedules agreed with stochastic transition laws within $3.75\times10^{-16}$.
- A separate dense-state study checked 40 response cases. The generic streaming algorithm reproduced 2,340 conditional word probabilities through 11 charge sites within $6.11\times10^{-16}$. The native two-layer sampler was checked empirically with 1.6 million small-circuit shots. Its maximum absolute bin discrepancy was .00284 or less. Exact per-mode means agreed with primitive calculations within $7.22\times10^{-16}$.
- The [six-qubit example](weak_memory_demo.zip) has two executable OpenQASM 2 programs, 15 CX gates each, observation counts and a standalone decoder. It checks the full procedure on a four-cell density.
- The [six full-width programs](weak_memory_circuits.zip) give two orientations for each of three sample sizes. Each uses 8,190 qubits, 28,659 CX gates before routing and 8,190 terminal bits. They were regenerated and structurally checked. Simulation used the exact streaming reduction. There was no dense replay at this width, hardware execution, device-noise model or measured quantum runtime.
- The full package includes the [reproduction instructions](weak_memory.zip), policies, row-level losses, timing records, small circuits and source. All primary fits and follow-up contrasts reproduced from the stored seeds.

**Decision.** The most informative control is exact conservation with a freely calibrated intercept. It removes nearly all evidence that the weak violation itself helped. For a future experiment the critical target is a resolvable change in the *relative* weights of density modes that improves held-out H beyond this control and direct agreement. More entanglement or a larger charge displacement alone would leave the statistical question open.
