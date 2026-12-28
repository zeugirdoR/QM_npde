# Scale-dependent recombination of interacting Droplets

**Finding.** The self-dual ignorance functional gives a useful scale-selection rule once we specify what counts as a scale and how the observations arrive. A two-register phase gate implements the desired response to first order, without discarding outcomes. The best tested version combines a classical starting estimate with a choice of applying the interaction or leaving the estimate unchanged. Across 288 datasets its mean Hellinger distance with exact output probabilities fell from 0.176827 to 0.176051. A classical filter given the same starting estimate and scale choices achieved **0.175740**. The same ranking held on 288 additional datasets.

The scaled interaction admits an exact classical calculation for the main pulse sequence. The host that prepares and reads the quantum circuits also took longer than the matched classical filter even with zero device latency. No physical quantum processor was used.

![Accuracy and finite readout costs on the paired study](scale_results.png)

## 1. What follows from ignorance minimization

The starting equations are the manuscript *Spacetime From Ignorance*, equations labelled I-delta, hellinger-hilbert, two-actions and droplet, and the coupled-system notes in *TOI-droplet*, section 1. With the manuscript's corrected escort coefficient, unit reference, counting measure and self-dual exponent $\nu=1/2$, the action for nonnegative masses $\eta$ and discrepancies $D_j$ is

$$
\mathcal A'(\eta)=2\beta\sum_j D_j\sqrt{\eta_j}
             +2\sum_j(\sqrt{\eta_j}-1)^2.
$$

Completing the square gives $\sqrt{\eta_j^*}=[1-\beta D_j/2]_+$. For normalized distributions the self-dual divergence is

$$
I_{1/2}(p:q)=2\|\sqrt p-\sqrt q\|_2^2
=4H^2(p,q),\qquad H^2(p,q)=1-\sum_x\sqrt{p_x q_x}.
$$

These equations determine a loss and the shape of an attenuation rule. They leave the spectral decomposition, noise model, complex phase, interaction and measurement unspecified. In particular, unconstrained minimization of the distance to a single empirical histogram returns that histogram. The following construction supplies the statistical model and circuit explicitly. The gains are computed from ordinary observations on a classical host.

### A local derivation of the discrepancy for each scale

Use $N>1$ independent observations in $[0,1)^d$ and $B=2^b$ bins per coordinate. Let $G=(\mathbb Z_B)^d$, $D=B^d=2^m$, and let $p_x$ denote true cell mass. Define the unnormalized moments $z_k(p)=\sum_x p_x e^{2\pi i k\cdot x/B}$. Use signed frequency radius $\rho(k)=\max_i\min(k_i,B-k_i)$. Band zero is DC. The other bands are differences of nested boxes with radii $1,2,4,\ldots,B/2$, starting from the singleton DC box. Count each grid address once, including Nyquist addresses.

Near uniformity, write $p_x=(1+\epsilon_x)/D$ and $q_x=(1+\zeta_x)/D$ with the two perturbations bounded by $\varepsilon<1$. Taylor expansion and Parseval give

$$
I_{1/2}(p:q)
=\frac{1}{2D}\sum_x(\epsilon_x-\zeta_x)^2+O(\varepsilon^3)
=\frac12\sum_{k\ne0}|z_k(p)-z_k(q)|^2+O(\varepsilon^3).
$$

For a band $j$, let $m_j$ count its modes, $S_j=\sum_{k\in j}|z_k(p)|^2$, and $\hat z_k=N^{-1}\sum_n e^{2\pi i k\cdot X_n/B}$ for binned observations $X_n$. The summed variance is **exactly** $V_j=(m_j-S_j)/N$ because each summand has modulus one. No independence between frequencies is needed.

For a fixed effective gain $h_j$ multiplying the empirical moments, the quadratic approximation to expected ignorance in this band is

$$
R_j(h)=\tfrac12\{(1-h)^2 S_j+h^2V_j\},\qquad
h_j^*=\frac{S_j}{S_j+V_j}.
$$

This is a signal-to-total-power rule. Put $E_j=\sum_{k\in j}|\hat z_k|^2$. From $\mathbb E E_j=S_j+V_j$ we obtain unbiased estimates $\widehat V_j=(m_j-E_j)/(N-1)$ and $\widehat S_j=E_j-\widehat V_j$. The estimated risk for a fixed gain can be written as

$$
\widehat R_j(h)
=\frac{E_j}{4}\left[4\frac{\widehat V_j}{E_j}h+2(h-1)^2\right]
-\frac{\widehat V_j}{2}.
$$

**This is the direct connection to the Droplet.** The expression in brackets is the single-band escort action at $\beta=2$, $\eta_j=h^2$, $D_j=\widehat V_j/E_j$. The band weight is positive and the additive term is independent of $h$. The noise fraction therefore follows from the local risk calculation for this model. The minimizer is

$$
\widehat h_j=[1-\widehat V_j/E_j]_+.
$$

Set it to zero if $E_j=0$. Zero empirical power makes the optimum at zero in the original risk polynomial. The unbiasedness statement applies to the power estimates and the objective at fixed $h$. Reusing the observations to choose $h$ introduces selection effects.

The simple pilot has $s_x^2=(n_x+1/2)/(N+D/2)$, so every nonzero density moment of the empirical histogram is already multiplied by $a=N/(N+D/2)$. The allowed circuit gain is $g_j\in[0,1]$. Minimizing over $h_j=a g_j$ yields

$$
\boxed{\displaystyle g_0=1,\qquad g_j=\min(1,\widehat h_j/a),\qquad
\theta_j=\arccos g_j.}
$$

The optimality statement concerns the local quadratic model with gains held fixed. It gives no global optimum for the nonlinear circuit on a multimodal density. For a more elaborate pilot the factor $a$ is generally inappropriate. In that test we used the plug-in rule only as one candidate in validation.

### Direct minimization of the empirical action

For a held-out distribution $r$ over cells, take the point-model discrepancy $D_x=I_{1/2}(\delta_x:r)=4(1-\sqrt{r_x})$. With $\beta=1/2$, the action restricted to normalized candidate laws $q$ becomes

$$
\mathcal A'(q)=\sum_x D_x\sqrt{q_x}+2\sum_x(\sqrt{q_x}-1)^2
=(2D-2)+4H^2(q,r).
$$

This is a separate application of the action on cells. Its finite-library minimization is exact given the candidate tables. The validation histogram is a noisy proxy for population truth. In particular $\mathbb E\sqrt{r_x}\ne\sqrt{p_x}$ in general.

The first 75% of rows form the training sample. We score all nonincreasing profiles with $g_j\in\{1,1/2,0\}$ for $j\ge1$ plus the training plug-in policy. This gives $K=(b+1)(b+2)/2+1$ profiles. We select the smallest validation score on the remaining rows and refit using all observations. A selected plug-in rule recomputes its powers. In the stronger comparison all methods may also keep the starting estimate. An all-ones gain still applies the interaction, which generally differs from keeping the pilot.

## 2. A circuit that realizes the scale response

Let $F$ be the positive-sign unitary Fourier transform on $G$. Prepare two copies of the known real amplitude vector $s=\sqrt{p_{\rm pilot}}$ from the counts and transform them. The initial coefficient matrix is $vv^T$, $v=Fs$. The transpose is intentional for a pure product state. Use the previous selective inverse of the scattering sequence.

For an involutive address permutation $P_j$, let $\Pi_{\ne}$ project onto unequal addresses and apply a pulse generated by
$H_j=\Pi_{\ne}(I-P_j\otimes P_j)/2$.
The two staggered matchings are $A(i)=i+(-1)^i$ and $B_{\rm match}(i)=i-(-1)^i$ modulo $D$. The AB sequence uses angles $\pi/2$ and $-\pi/4$ respectively. The longer sequence first adds a simultaneous flip of each address bit $1,\ldots,m-2$ in turn, each at angle $\pi/2$, with indices starting at zero.

Set $\Omega_0=\{0\}$ and $\Omega_j=\Omega_{j-1}\cup P_j\Omega_{j-1}$. After the forward pulses, invert them in reverse order when either address lies in the corresponding $\Omega_j$. Every path starting on either zero-frequency axis is exactly restored. Equivalently, retain a forward pulse only on unequal pairs with both addresses outside $\Omega_j$. To verify the compilation, each $\Omega_j$ is invariant under its own permutation. The inverse on that set cancels its forward pulse there and commutes past later retained pulses since the sets are nested. Finish with $R_v=I-2vv^\dagger$ on both arms. Denote the resulting symmetric matrix by $M$.

**Scale recombination.** Apply one coherent diagonal operation to the restored paths before changing basis. With $j(k)$ the band containing $k$, define

$$
P_j^{\rm axis}=\sum_{k\in j}(|k,0\rangle\langle k,0|+|0,k\rangle\langle0,k|),\qquad
U_g=\exp\left(i\sum_{j\ge1}\theta_j P_j^{\rm axis}\right).
$$

Thus $M'_{k0}=e^{i\theta_{j(k)}}M_{k0}$ and likewise for $M'_{0k}$ for $k\ne0$. All other entries stay fixed. The circuit tests whether exactly one address is zero, computes a temporary address, applies the phase and erases the workspace. The zero-frequency amplitude supplies the reference for interference. Attenuation refers to the in-phase signal. The orthogonal component is retained in the joint quantum state.

Return to position space and rotate the second arm with $d_s=(s+e_0)/\|s+e_0\|$, $J_s=I-2d_sd_s^T$. Then $J_s s=-e_0$ and

$$
T=F^\dagger M'(F^\dagger)^T J_s^T,\qquad
q_x=\sum_{b\in G}|T_{x-b,b}|^2.
$$

Measure both addresses and add their coordinates modulo $B$. Every measured pair has exactly one output cell. The sum of the probabilities is $\|T\|_F^2=1$. For $L$ shots return the empirical cell probabilities, with density $D\hat q_x$ in cell $x$. **There is no postselection.** A classical validation decision between complete models uses all their shots.

### First-order response

Let $u_x=1/\sqrt D$, $s=u+t h+O(t^2)$ for real $h\perp u$, and $w=Fh$. Initially $v=e_0+t w+O(t^2)$. The protected scattering only modifies terms with two nonzero addresses, of order $t^2$. The terminal reflections preserve $vv^T$ since $R_vv=-v$. Consequently

$$
M'=e_0e_0^T+t[(Zw)e_0^T+e_0(Zw)^T]+O(t^2),\qquad
Z_{kk}=e^{i\theta_{j(k)}}.
$$

The zero column of $T$ is $-F^\dagger M'\bar v=-u-tF^\dagger ZFh+O(t^2)$. All other columns start at order $t$ in amplitude. Because opposite frequencies receive the same phase, taking the real part replaces $Z$ by $\operatorname{diag}(g_{j(k)})$. The resulting law is

$$
\boxed{\displaystyle q=u^2+2t\,u\odot F^\dagger\operatorname{diag}(g_{j(k)})Fh+O(t^2).}
$$

Here powers and products of vectors are componentwise. This derivative holds at fixed programmed gains. A training rule can change or switch gains when the input changes. Unit gain passes a weak pilot feature, zero gain suppresses its linear contribution, and finite signals can leak into other bands. The gate does not exactly erase a finite-frequency component at arbitrary contrast.

## 3. Why a classical simulator survives

The new diagonal operation can entangle the registers. Its change to the amplitude matrix nevertheless has a simple exact form. Let $\delta_0=0$ and $\delta_k=(e^{i\theta_{j(k)}}-1)M_{k0}$ for $k\ne0$. Symmetry gives

$$
\boxed{M'-M=\delta e_0^T+e_0\delta^T,\qquad \operatorname{rank}(M'-M)\le2.}
$$

The full entangled state can have much higher rank than the change. It holds for any number of gains. After the inverse transforms and final rotation the change is $R(J_s u)^T+u(J_s R)^T$, where $R=F^\dagger\delta$. The following additional structure of the previous interaction makes this useful.

### Full density by convolution for the staggered sequence

Let $M_j$ be the unrestricted forward prefix after $j$ pulses, with the equal-address exclusion retained, and let $D_j^{\rm out}$ be the diagonal indicator of the complement of $\Omega_j$. Immediately before the reflections the protected result is

$$
M_0+\sum_{j=1}^{\ell}D_j^{\rm out}(M_j-M_{j-1})D_j^{\rm out}.
$$

At step $j$, both addresses and their partners outside $\Omega_j$ have the same incoming amplitude in the unrestricted and protected sequences. The discarded earlier increments were supported on pairs touching smaller sets. This proves the prefix identity.

Each unrestricted staggered path shifts an address as $i\mapsto i+(-1)^i r$ modulo $D$ for at most $2j+1$ shifts at depth $j$. Consequently the prefixes are sums of shifted outer products plus a diagonal correction for equal addresses. The masks preserve each outer product. The reflections change the diagonal by a matrix of rank at most two. Transforming the diagonal to position space gives a function of $a+b$, and the final Householder adds one outer product. Thus even after applying the new phase we have

$$
T_{ab}=t(a+b)+\sum_{i=1}^{r} A_i(a)B_i(b).
$$

Writing circular convolution on $G$ as $*$ gives all output cells exactly,

$$
q=D|t|^2+2\operatorname{Re}\!\left(\bar t\sum_i A_i*B_i\right)
+\sum_{i,j}(A_i\bar A_j)*(B_i\bar B_j).
$$

A fixed AB circuit therefore costs **$O(D\log D)$ arithmetic and $O(D)$ working space** after forming counts. For $r$ baseline factors and $K$ phase choices, reuse the baseline and compute only cross terms and the squared update. This takes $O((r^2+Kr)D\log D)$ work. Sequential scoring requires $O(rD)$ working storage. The supplied batched validation also stores $K$ probability tables. The data pass costs $O(Nd)$ and an explicit table still costs at least $D$ entries. As $D=B^d$, this result leaves the curse of dimensionality intact. It supplies the entire decoded law, so the simulator can reproduce ideal sampling noise as well.

### Larger depth and sparse inputs

For the longer sequence, represent corresponding address bits together as a matrix product state. See [Vidal's analysis of classical simulation with limited entanglement](https://arxiv.org/abs/quant-ph/0301063) for general context. The structural argument here is specific to this circuit. A half-count pilot with $k$ occupied cells is a uniform background plus $k$ point corrections in square-root coordinates. Each transformed correction is a product of single-bit phases. Within the wide prefix, simultaneous bit flips act on a single paired site, and the last staggered shift requires only a finite carry per arm. The reachable masks are binary subcubes with at most a few boundary corrections. The protected prefix sum has only linearly many such terms. Equality is a product of bit tests. The reflections are contractions and outer products with the known pilot.

Grouping the bits of an axis makes its Fourier transform local on a site of size $B^2$. Each box mask is a product of $d$ indicators. A shell is the difference of two such masks. Hence applying the phase to the contracted zero column uses at most $b+1$ product masks, followed by the two outer products already derived. This gives a polynomial arithmetic route in $k,m,B$ for sampling this sparse-input schedule. It can have large constants. The argument for the longer sequence does not extend automatically to dense learned pilots or arbitrary permutations.

Even the plug-in powers need no full Fourier table for sparse counts. For cell frequencies $p_x^{\rm emp}$ the cumulative energy through radius $R$ is

$$
\sum_{x,y}p_x^{\rm emp}p_y^{\rm emp}\prod_{i=1}^d K_R(x_i-y_i),
\qquad K_R(t)=\sum_{\min(k,B-k)\le R}e^{2\pi i kt/B}.
$$

For $R<B/2$ use the Dirichlet kernel and at $R=B/2$ use $B\,\mathbf 1_{t=0\bmod B}$, so Nyquist is counted once. Successive differences give all powers in $O(k^2 d\log B)$ arithmetic. This helps sampling. The experiments that return a full density table still allocate $D$ cells.

## 4. Numerical verification

All gate tests used local ideal simulation, including the work bits. The large accuracy runs used the equivalent mathematical probabilities. Finite runs sampled those probabilities with independent multinomial draws, which is equivalent to binning every ideal shot. The runtime tests replayed raw joint addresses.

| Check | Result |
|---|---:|
| Unbiased signal and variance, enumerating all 56 count vectors for a four-cell example | Maximum bias $6.25\times10^{-17}$ |
| Sparse shell powers versus full transform, 60 tests | Maximum difference $3.87\times10^{-12}$ |
| Derivatives in all 63 real tangent directions on an $8\times8$ grid, both schedules | Maximum cell error $4.24\times10^{-11}$ |
| Three programmed gains for both schedules | Recovered 0.93, 0.50, 0.07 |
| 120 serialized OpenQASM programs, including literal and compiled inverses | Maximum folded probability error $4.95\times10^{-15}$ or less |
| 150 comparisons of exact convolution with direct joint evolution | Maximum cell error $2.67\times10^{-15}$ or less |
| 96 tensor comparisons with direct amplitudes | Maximum amplitude error $1.83\times10^{-14}$ or less |
| 20 independent checks of the large-grid routine for the longer sequence | Maximum amplitude error $6.78\times10^{-16}$ or less |

The tensor sampler also produced ten unconditional samples of two 80-bit addresses on a sparse 40-coordinate input with four bins per coordinate. The largest final bond dimension was 133 and the squared norm was 1.00000000000005. This stress test used two occupied positions, weights proportional to $\sqrt{3}$ and $\sqrt{5}$, no uniform background and fixed angles of 0.4 and 1.1 radians. The DC contribution is tiny there. The test establishes feasibility for this structured input only. The tensor code drops singular values below $2\times10^{-13}$ for roundoff, with no fixed bond limit.

### A small experiment with a directly observable signal

The archive includes three 15-wire circuits with identical two-frequency inputs on a $4\times4$ grid. For each shot let $x=(x_1,x_2)$ be the coordinatewise modular sum of both measured addresses. Average $\cos(2\pi x_1/4)$ and $(-1)^{x_2}$ over **all** shots. The initial amplitude is the normalized sum of the uniform vector and $0.12$ times an equal superposition of the two normalized harmonics.

| OpenQASM file | Gains for low and high bands | Mean low harmonic | Mean high harmonic |
|---|---|---:|---:|
| scale_open.qasm | 1.0, 1.0 | 0.118456 | 0.167519 |
| scale_low.qasm | 0.9, 0.1 | 0.106663 | 0.022100 |
| scale_high.qasm | 0.1, 0.9 | 0.015317 | 0.150997 |

These are predictions for the entire nonlinear circuit. The two nontrivial settings use the same logical gate counts. They provide a direct control for reversing the scale preference. A device could test these two contrasts before attempting a full density comparison. Success would verify scale response and would leave computational advantage an independent question.

## 5. Hellinger distance on continuous multivariate targets

The main 288 datasets balance six families, two sample sizes and 24 independent seeds per combination. A second study repeats the principal comparison on 288 disjoint seeds. A separate matched set of 72 uses the previous echo inputs. Each fit receives only ordinary classical rows. The sample sizes are 4,096 and 65,536. The families are a curved bivariate density, a periodic four-dimensional chain, a four-dimensional beta mixture, a six-variable cosine interaction with all proper marginals uniform, a three-dimensional block density and a nonlinear four-dimensional conditional beta density. The curved case uses 256 cells, the others 4,096.

For a fitted mass table $q$, the continuous Hellinger distance is computed separately for each fit as

$$
H(f,\hat f)=\sqrt{1-\sum_x\sqrt{q_x}\,\sqrt D\int_{C_x}\sqrt{f(y)}\,dy}.
$$

Integration uses exact block weights, a convergence-checked series for the six-variable cosine, or eight scrambled Sobol integrations of $2^{19}$ points each. Training and validation never use the population density. One diagnostic oracle in the archive is explicitly separated from the learner. Hellinger distance is invariant under a shared invertible coordinate change. Grid resolution, periodicity and frequency bands still depend on the coordinates.

The intervals are approximate two-sided 95% intervals for paired mean differences, using equal weight on each family and sample size, within-stratum sample variances and Welch–Satterthwaite degrees of freedom. Each finite result averages six runs per dataset before computing the interval. The intervals condition on the benchmark families, integration rule and model library. They omit hardware noise and multiple-comparison corrections. These are finite synthetic comparisons, with no minimax or general-population claim.

### Starting from half-count smoothing

| Method on the 288 main inputs | Mean H |
|---|---:|
| Empirical histogram | 0.281951 |
| Half-count starting estimate | 0.246335 |
| Unscaled reflected AB | 0.257026 |
| AB with estimated noise-fraction gains | 0.237498 |
| AB with held-out scale choice | 0.237509 |
| AB with held-out choice and $16D$ shots per job | 0.259409 |
| Phase only, plug-in gains and scattering off | 0.227830 |
| Direct classical square-root filter, plug-in gains | 0.223176 |
| Direct classical density filter, clipped and normalized | 0.211077 |
| Classical validation selector | **0.176827** |

The plug-in phase improved H by 0.019528 over the unscaled interaction, paired interval [0.019388, 0.019669]. The same phase with scattering removed did better than the interacting version by 0.009668. On the 72 matched cases, the longer sequence improved from 0.273815 to 0.252295 with the plug-in phase. Its finite means were 0.272828 at $16D$ and 0.255158 at $128D$. The matched classical selector achieved 0.177167.

### Giving every method the stronger starting estimate

The classical selector compares thresholded Fourier counts, thresholded cosine coefficients of square-root counts, empirical and uniform histograms and aligned coarser dyadic histograms. It uses validation log loss with a small common floor for scoring. The chosen model is refit on all rows. For the additional scale choice we use the same training and validation split for all methods. We allow each to keep that pilot exactly. This extra selection reuses the validation sample, so the reported loss comes from the continuous population evaluation.

The matched classical root filter takes the same pilot and the same gains, computes $w=F^\dagger\operatorname{diag}(g)F\sqrt{p_{\rm pilot}}$ and returns $w_x^2/\sum_y w_y^2$. It uses the same held-out Hellinger criterion as the interaction. This is a particularly informative control because it has the same linear response and different nonlinear terms.

| Strong-pilot method | Mean H | Difference from scaled AB, 95% interval |
|---|---:|---:|
| Pilot alone | 0.176827 | +0.000776 [0.000530, 0.001022] |
| Choice of pilot or unscaled AB | 0.176531 | +0.000480 [0.000268, 0.000692] |
| Scale phases with scattering off | 0.176083 | +0.000032 [−0.000048, 0.000112] |
| Scaled AB with exact probabilities | 0.176051 | Reference |
| Classical density filtering | 0.176467 | +0.000416 [0.000270, 0.000563] |
| **Classical square-root filtering** | **0.175740** | **−0.000311 [−0.000423, −0.000200]** |

The scaled learner retained the pilot on 177 of 288 datasets, used unscaled AB on 53, and chose nontrivial gains on 58. Only two choices used the analytic plug-in policy. Compared with the pilot, there were 86 improvements, 177 ties and 25 losses. The interaction's additional value over phase-only filtering was unresolved. The incremental gain of choosing scales over a simple on/off decision was measurable.

**Replication.** With 288 new independent observation sets the pilot scored 0.177293, the ideal scaled hybrid 0.176451 and the matched root filter 0.176228. The scaled-minus-classical difference was +0.000223 [0.000003, 0.000442]. The interval barely excludes zero. The eight integration replicates gave a standard error of about $1.6\times10^{-8}$ for that difference. This checks numerical sensitivity to the integration points. It does not account for other populations.

The average conceals structural differences. In the beta mixture the classical root filter led by 0.001758 and 0.001268 in the two studies. In the six-variable interaction the ideal scaled hybrid led by 0.0000319 and 0.0000227, respectively. The latter is a small, repeatable statistical effect for one family. A classical computer can reproduce the interacting law exactly by the convolution method in Section 3.

## 6. Measurement overhead and runtime

Two readout rules were tested. In the first, every candidate including the known pilot is sampled, then the selected fit is sampled again. In the second, the host scores and returns the already known pilot exactly whenever applicable. All interacting candidates still require their complete measurement samples. Neither variant conditions on success of any shot.

| Shots per cell per circuit | Every model sampled, H | Known pilot retained, H | Mean total shots with known pilot |
|---|---:|---:|---:|
| 16 | 0.209096 | 0.177537 | 624,265 |
| 128 | 0.181852 | 0.177011 | 5,054,805 |
| 1,024 | 0.176966 | 0.176223 | 40,627,465 |
| 8,192 | 0.176188 | 0.176090 | 326,929,977 |
| Exact probabilities | 0.176051 | 0.176051 | Computed on CPU |

The known-pilot variant beat the initial selector on average at the two highest budgets. At 8,192 shots per cell its Hellinger gap to the matched root filter remained +0.000350 [0.000239, 0.000461]. The low-budget hybrid rarely took the interacting branch, only 46 of 1,728 fits at 16 shots per cell. Scoring a noiseless pilot against sampled candidates favors keeping the pilot. Each candidate was still evaluated.

For fixed output law $q$, concavity of the square root gives $\mathbb E H^2(f,\hat f_L)\ge H^2(f,f_q)$ for the raw shot histogram. When the target is $q$ itself, a fixed positive support of size $D_+$ and a Taylor expansion at large $L$ give $\mathbb E H^2(q,\hat q_L)=(D_+-1)/(8L)+O(L^{-2})$. This approximation can fail for very small expected counts. It is a statement about squared distance for a particular readout. The tables report mean unsquared distance obtained from actual simulated samples.

### Timing from observations to 1,024 density queries

Medians cover the first main-study dataset in each of the 12 family and sample-size combinations. The benchmark starts with rows in memory and includes binning, fitting, model choice, refitting, building the probability table and 1,024 query lookups. Input generation and population integration are excluded. Each implementation has a warm-up and three timed trials per case, five for the separately timed matched filter. Reported values are medians of within-case medians. CPU numerical libraries were set to one thread on an Intel Core i9-14900HX host. The test used Python 3.12.3.

| Strong-pilot implementation | Median elapsed time |
|---|---:|
| Initial classical selector | 0.883 ms |
| Matched classical square-root filter | **2.003 ms** |
| Exact scaled hybrid by classical convolution | 24.574 ms |
| Scaled hybrid host with instantaneous quantum replies, $16D$ shots per job | 876.216 ms |

The device-facing path includes synthesis of OpenQASM, data-loading angles, decoding every raw pair, validation and final estimation. Measurement words were sampled beforehand from the true ideal joint distribution for each job and replayed with zero latency. The timing excludes generating those words, network traffic, hardware compilation, physical gate execution, reset and actual measurement. It measures this implementation's host overhead. Caching templates, specialized hardware and different compilers can change it. It provides no universal hardware time bound.

The strong hybrid used a median of 720,896 shots and 53.73 billion logical gate applications across these 12 timing cases, counting each listed gate once per shot before physical decomposition. The separate simple plug-in implementation used a median 65,536 shots and 4.98 billion gate applications. Its host took 74.46 ms against 8.52 ms for the same law computed on CPU and 0.43 ms for a direct classical density filter. Generating the scale gate from band comparisons could be cheaper than the supplied angle table. Generic dense pilot loading remains a cost of this implementation, which uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). A sampler-only task or a coherent quantum data source would require a different comparison.

## 7. Conclusion

There is a meaningful statistical result. Estimating the fraction of a band's power explained by sampling noise gives the self-dual Droplet cutoff, and a phase relative to DC implements its weak-signal response without rejecting shots. The same design confines the extra interference to two axes of the pair matrix. A classical processor can evaluate the resulting correction efficiently, and giving it the same scale choices directly on square-root densities produced the best mean Hellinger distance in both studies.

For the six-variable exception, the next useful test is to vary the interaction strength, frequency and dimension while keeping the classical filter and the exact classical implementation of the interaction in the comparison. That separates any benefit of the nonlinear estimator from the cost of realizing it on a quantum processor. The present evidence does not establish a quantum advantage for general multivariate density estimation.
