# Persistent entangled memory for multivariate density estimation

## Conclusion

The new circuit preserves a quantum state throughout each conditional observation stream. The order of the observations changes the prediction, and entanglement develops before the last update. The useful collective circuit has an exact classical simulation with $K+1$ state coordinates for $K$ qubits. Removing that symmetry in a bounded-strength chain still allowed accurate tensor-network simulation. With stronger pulses the global state became expensive to approximate in a conventional matrix product state, while the reported probability converged toward an uninformative value.

On a fresh 128-data-set follow-up the best calibrated sampled circuit averaged $H=0.15785$ versus $0.15717$ from direct conditional counts and $0.14875$ from a full-grid classical estimator. It beat a compact tree estimator in accuracy. It had zero wins on both accuracy and CPU time against any of these three comparators. No physical device ran these benchmarks. Section 5 gives a statistical obstruction for a specific class of persistent memories and states exactly where the argument stops.

## 1. Observation updates

Use $B=2^b$ bins per coordinate and $Z_j=\lfloor B X_j\rfloor$ for rows in $[0,1)^d$. The conditional model is inherited from the queryable Droplet experiment,

$$
\widehat f(x)=B^d\prod_{j=1}^d T_j\big((Z_j-s_j)\bmod B\mid C_j\big).
$$

The context $C_j$ and shift $s_j$ depend only on earlier coordinates. The candidates are a uniform law, a marginal histogram, a histogram conditional on any one predecessor, a histogram conditional on the leading bits of up to $b$ recent predecessors, and histograms of the modular difference from the previous symbol or the sum of preceding symbols. Each factor is a normalized binary tree of conditional probabilities. The shift permutes outcomes. Summing over the last symbol eliminates that factor, and repeating proves normalization, even for finite-shot tables. Querying a point requires one selected probability per coordinate. The stored table has at most $B+(d-1)B^2$ entries and metadata. The richer search evaluates $O(d^2)$ candidate factors.

Observations address one binary split per tree level. Each occupied split receives an ordered subsequence $z_1,\ldots,z_n$ of ordinary bits. A fresh bank of $K=d+2$ memory qubits starts in $|+\rangle^{\otimes K}$ for each preparation. A bank retains all its qubits across all $n$ updates. Separate conditional splits use separate preparations. A single shared quantum state across all splits is unnecessary for this estimator.

At tree depth $k$ from zero, set $w=B/2^{k+1}$ and $L=n+w$. The prior mass $w$ corresponds to half a count per descendant leaf. The host determines the stream length and routes bits in observation order. It does not precompute the frequency of ones for the quantum updates. Let $J_y=\frac12\sum_i Y_i$ and $A=\sum_{i<j} Z_iZ_j$, where $Y_i,Z_i$ now denote Pauli operators. A bit $z$ triggers

$$
\boxed{
U_z=\exp\!\left[-\frac{i\kappa A}{(K-1)L}\right]
\exp\!\left[\frac{i(2z-1)aJ_y}{L}\right],\qquad
|\psi_n\rangle=U_{z_n}\cdots U_{z_1}|+\rangle^{\otimes K}.
}
$$

The rotation Hamiltonian is $-\hbar(2z-1)a J_y/(L\tau_y)$ applied for $\tau_y$. The subsequent pair Hamiltonian is $\hbar\kappa A/[(K-1)L\tau_z]$ applied for $\tau_z$. The primary run sets $a=\kappa=1$. Both couplings are supplied engineering choices. The original research convention $I_{1/2}=4H^2$ motivates the statistical comparison. It alone does not determine these pulses, the context dictionary or the calibration.

The commutator $[J_y,A]=i\sum_{i<j}(X_iZ_j+Z_iX_j)$ is nonzero. The actual bit unitaries generally fail to commute. With $K=2,w=1$, the streams 000111 and 111000 yield 0.394032 and 0.605968 despite the same count. Removing the twist makes the answer identical for these two streams. This is an observable difference, independent of any unmeasured global phase.

**Readout.** Measure each memory qubit in the computational basis after the last update. Define $h$ as the number of measured ones and $N_h$ as the number of shots with that weight. The sign convention rotates a one toward positive $Z$, so the estimate uses the fraction of measured zeros,

$$
q=\frac{1+\langle\bar Z\rangle}{2},
\quad \bar Z=\frac1K\sum_i Z_i,\qquad
\widehat q=\sum_{h=0}^K(1-h/K)N_h/S.
$$

Each occupied split uses $S=4096$ shots in the sampled runs. Each shot replays the complete addressed stream. All $K$ bits contribute together. They are correlated and are never treated as $K$ independent shots. Every count vector sums to $S$. Empty splits retain probability $1/2$. No memory reset, measurement, reflection or postselection occurs between input bits. The host stores the two complementary split probabilities, selects models and returns density values. Neither fitting on a device nor querying a learned density requires reconstructing a joint amplitude vector.

## 2. Classical simulation and verification

The initial state and both generators are invariant under all permutations of the memory qubits. The symmetric sector has basis

$$
|D_h\rangle=\binom Kh^{-1/2}\sum_{|x|=h}|x\rangle,\qquad h=0,\ldots,K.
$$

The pair Hamiltonian is diagonal there with eigenvalues $[(K-2h)^2-K]/2$. The only nonzero lower off-diagonal elements of $J_y$ are $i\sqrt{(K-h)(h+1)}/2$, with the Hermitian conjugates above the diagonal. Initialize amplitudes $c_h=\sqrt{\binom Kh/2^K}$. Apply one of two precomputed $(K+1)$-dimensional matrices per bit. The final probabilities $|c_h|^2$ give the complete measured weight law, so one classical multinomial draw reproduces all shot statistics needed by training. Individual strings, if required, are uniform at fixed weight.

This costs $O(K^3+nK^2)$ arithmetic per stream and $O(K^2)$ working storage for the spin operations, in addition to routing and storing the data. At fixed accuracy the state evolution is efficient even with noncommuting gates. This is a direct special case of [classical simulation using permutation symmetry](https://arxiv.org/abs/2211.16998). For the no-interaction control, $\kappa=0$ and $q=[1+\sin(a\sum_t(2z_t-1)/L)]/2$, computable from counts.

**Verification.** The elementary OpenQASM interpreter and a separate normalized Dicke simulation agreed on 192 programs through seven qubits to within $2.1\times10^{-14}$ in weight probabilities. The compiled fast simulator and an independent matrix diagonalization agreed within $1.2\times10^{-13}$ on 321 occupied streams through 34 qubits. Small differences are floating-point error.

In a complete demo, 48 three-dimensional observations produced 17 five-qubit programs. The simulator retained all 69,632 shots. Across all programs, at their first, middle and last update, the one-qubit entropy ranged from 0.00153 to 0.70897 bits. For the pure global state a positive value certifies entanglement across that qubit versus the rest. The last-update values alone ranged from 0.48991 to 0.70897. These checks do not assert a particular multipartite entanglement class. The fitted example assigns density 2.48440 to the first cell and integrates to one over the eight cells.

## 3. Learning, calibration and accuracy

Four continuous laws use the same resolution as the preceding study. The ridge uses $16^2$ cells, the periodic chain and beta mixture use $8^4$, and a six-way interaction with uniform proper marginals uses $4^6$. Each law was sampled at $N=4096$ and $65536$. The original run used 32 independent data sets in each of the eight strata. For each method, the first three quarters of a data set trained candidates and the remaining rows selected the conditional rules by log likelihood. A 0.001 uniform scoring floor is used for the local candidates. The selected factors are refitted on all observations. The density's value drops to zero when an unsmoothed measured branch has zero frequency. No observation or shot is dropped.

The direct-count method uses the same contexts and selection with conditional masses $(n_{cy}+1/2)/(n_c+B/2)$. The tree method fits a maximum mutual-information tree, selects how many edges to retain and validates smoothing. The full-grid method selects among empirical and dyadic histograms and Fourier or cosine thresholding. It has exponential output size in $bd$. Continuous Hellinger loss uses $H^2(f,g)=1-\int\sqrt{fg}$. For cell masses $q_c$ the affinity is $\sum_c\sqrt{q_c}\int_{C_c}\sqrt{B^d f(x)}\,dx$. The external evaluator uses eight scrambled Sobol rules of $2^{19}$ points or a checked Fourier integral for the six-way interaction. The largest estimated integration standard error of the primary H values was below $3.41\times10^{-6}$. Only the explicit grid comparator and the small-grid evaluator need the joint table.

### First comparison, 256 data sets

| Method | Mean H | Median CPU ms for fit + 1,024 queries |
|---|---:|---:|
| Full-grid smoother | .14944 | .855 |
| Matched local counts | .15718 | .977 |
| Same rotations without entangling pulse | .16052 | 1.372 |
| Compact tree | .17017 | .466 |
| Ideal collective circuit | .17828 | 10.386 |
| Sampled collective circuit | .17839 | 10.715 |

The ideal circuit improved on its interaction-free control in 1 of 256 pairs. Its mean excess H was 0.01776 with nominal paired 95% interval [0.01764, 0.01787]. Removing shot noise changes the mean by only 0.00011. The dominant problem here is distortion of the probability response.

### Calibrating the response

Consider an effective constant signed drive $u\in[0,1]$ and a total twist duration $t=n/(n+w)$. For each width use a data-independent response curve

$$
R_K(u,t)=\langle +^{\otimes K}|V^\dagger\bar Z V|+^{\otimes K}\rangle,
\quad V=\exp[-i(t A/(K-1)-uJ_y)].
$$

This replaces the ordered product by a constant drive for calibration only. No claim of exact equality is needed. The expected count displacement is represented by $u$ in magnitude. The corrected estimate is

$$
q_{\rm cal}=\tfrac12\left[1+\operatorname{sign}(m)
\min\{t,R_K^{-1}(|m|,t)\}\right],\quad m=2\widehat q-1.
$$

The inverse uses 65 drive and 33 duration samples, 513 inverse lookup levels and bilinear interpolation. It saturates at the endpoints. All tabulated drive grids were increasing, with minimum discrete slope above 0.33. This finite check suffices to construct the interpolation. The correction uses no true densities or counts of ones. It does use a one-time *classical simulation* of the known response. Building each small-width map took about 30–38 ms separately from fitting and the table can be reused. An exploratory 32-case subset averaged 0.15722 after sampled correction versus 0.17784 before. The next test used new independent rows.

### Fresh comparison, 128 data sets

| Method | Mean H | Median CPU ms for fit + 1,024 queries |
|---|---:|---:|
| Full-grid smoother | .148746 | .861 |
| Matched local counts | .157166 | 1.024 |
| Calibrated ideal circuit | .157524 | 11.232 |
| Calibrated sampled circuit | .157853 | 11.357 |
| Compact tree | .169988 | .456 |

| Comparator | Mean sampled H minus comparator | Nominal 95% interval | Lower H | Faster | Both |
|---|---:|---:|---:|---:|---:|
| Matched local counts | +.000687 | [.000517, .000856] | 19/128 | 0 | 0 |
| Full-grid smoother | +.009107 | [.008322, .009892] | 29/128 | 0 | 0 |
| Compact tree | −.012135 | [−.012433, −.011836] | 97/128 | 0 | 0 |

Each stratum contains 16 independently generated data sets. The comparison uses equally weighted strata, within-stratum paired variances and a Satterthwaite approximation. The intervals describe the specified families and resolutions. No claim of general minimax performance follows.

| Population | Rows | Local counts | Full grid | Tree | Calibrated circuit, shots |
|---|---:|---:|---:|---:|---:|
| Ridge | 4,096 | .09622 | .06245 | .09502 | .09898 |
| Ridge | 65,536 | .05114 | .04757 | .05137 | .05182 |
| Chain | 4,096 | .12356 | .13520 | .13986 | .12451 |
| Chain | 65,536 | .12089 | .12117 | .12214 | .12119 |
| Mixture | 4,096 | .23477 | .22251 | .24275 | .23506 |
| Mixture | 65,536 | .22312 | .19440 | .23117 | .22340 |
| Six-way | 4,096 | .20473 | .20382 | .23933 | .20483 |
| Six-way | 65,536 | .20289 | .20285 | .23908 | .20304 |

**Runtime boundary.** Reported times are CPU wall times using one numerical thread, interleaved methods, warm-up and the median of three repetitions per input. Some separate diagnostics ran on other cores. They include data routing, selection, refitting, measurement emulation and a fixed query batch. They exclude the reusable calibration build, synthetic data generation, truth integration, device communication and hardware execution. The simulator draws the exact ideal weight histogram in aggregate. The QASM implementation would execute $K(K-1)$ CNOTs per observation per shot for this pair decomposition. The calibrated follow-up had a median 2,150,400 shots and 51,606,716,416 logical CNOT executions per fit, including selection. These figures are implementation workloads, with no assumption about parallelism, native couplers, optimization or gate noise. Wall-clock performance on a physical QPU remains unmeasured.

### 32-dimensional stress test

Sixteen additional data sets used $N=4096$, $B=4$, $K=34$. Eight came from a tree with independent modular noise $(.68,.16,.10,.06)$ at each child. In the other eight the last symbol equals the sum of two distant earlier symbols plus that noise, while all previous symbols are independent uniform. Points are uniform within cells. Scoring never constructs the $2^{64}$-cell table. Instead it uses $H^2(f,g)=E_{(f+g)/2}[(\sqrt f-\sqrt g)^2/(f+g)]$ and 32,768 independent draws per distribution. Estimated standard errors of H were below 0.00076. The full-grid comparator was omitted at this width.

| Population | Local counts | Tree | Raw circuit, shots | Calibrated circuit, shots |
|---|---:|---:|---:|---:|
| Tree | .10550 | .10613 | .34389 | .10598 |
| Two distant parents | .34347 | .32723 | .34269 | .34336 |

On the tree, the median time for the calibrated simulator was 2.51 s, versus 12.9 ms for counts and 4.5 ms for the tree estimator. These secondary timings are single runs. Calibration helps substantially. The second case needs a dependency missing from this context dictionary. The estimator remains structurally restricted.

## 4. Does noncommutativity help with independent observations?

For a fixed binary split and $c$ ones out of $n$, all compatible words are equally likely under IID sampling. In the Dicke basis, let $\rho_{t,c}$ average the pure state density operator conditional on $c$ ones in the first $t$ positions. Use the same final length in the gates for every step. The last bit is one with conditional probability $c/t$, giving

$$
\rho_{t,c}=\frac{t-c}{t}U_0\rho_{t-1,c}U_0^\dagger+
\frac ct U_1\rho_{t-1,c-1}U_1^\dagger.
$$

This is a polynomial classical calculation. Averaging the forecast over order at fixed count cannot increase its expected squared Hellinger loss, by convexity of $1-\sqrt{pq}-\sqrt{(1-p)(1-q)}$ in $q$. Exact enumeration of 21 small examples confirmed strict improvement. Half-count smoothing still won 12 of those cases. The recurrence and results are in order.md and order.txt.

A related inequality applies to the *complete fitted densities*. For an average of normalized models $\bar f=R^{-1}\sum_r f_r$, concavity of the square root implies $H^2(f,\bar f)\le R^{-1}\sum_r H^2(f,f_r)$. This holds even when rules are reselected. On 32 cases I tested the original order plus seven shuffles within the training and validation groups, preserving their memberships. Squared loss decreased relative to the average squared loss in all 32. The mean decrease was only 0.000015. Mean H went from 0.17788 across orders to 0.17782 for their mixture. The comparison is to the average over orders, with no guarantee of beating any one ordering. The conclusion presumes exchangeable samples when interpreting order as nuisance variation. A time series could carry genuine ordering information.

## 5. Stronger interactions and the limits of fixed memory

### Unequal nearest-neighbor couplings with bounded total action

I replaced the collective pair term with an open chain of nonuniform $Z_iZ_{i+1}$ interactions varying from 0.4 to 1.15, still divided by $n+1$. The state no longer stays in the symmetric subspace. Seven widths from 4 to 128, four length-64 input streams and four matrix product state (MPS) caps gave 112 tests. Bond dimension 8 gave maximum observed H below $5.68\times10^{-9}$ compared with dense output laws through 14 sites. Through 128 sites the sum of square roots of discarded Schmidt weights bounded total variation from truncation by $8.57\times10^{-7}$ or less, excluding roundoff. These values compare simulators. They do not measure accuracy against the unknown density.

A bounded-strength argument for local observables also applies. In the rotating frame each bond has norm at most $J=1.15$ and total time $T=n/(n+1)$. An interval expansion at both boundaries bounds the error of a radius-$r$ approximation to one local $Z$ by $2(4JT)^{r+1}/(r+1)!$. Radius 21 thus gives error below $6.78\times10^{-7}$ uniformly in width. See broken/METHODS.md for the proof and numerical limitations.

### Strong asymmetric pulses

To remove the small-pulse assumption, the second chain uses fixed nonuniform $Y$ rotations of opposite signs for the two observations, fixed local $Z$ fields and fixed nearest-neighbor $ZZ$ pulses. Its angles are in strong/STRONG.md. This is a one-conditional stress test. The two chain variants were not substituted into the complete multivariate benchmark.

For 48 independent 64-bit streams, half with $p=0.2$ and half with $p=0.8$, the median central Schmidt rank needed to keep 99% squared weight grew from 7 at six sites to 198 at sixteen. At sixteen sites a bond-8 MPS reached median global squared overlap $8.75\times10^{-6}$. Yet a constant prediction of 0.5 was within 0.000356 on average of the exact readout. Its loss of signal made the output easy to imitate. The learned forecast's mean H to the true Bernoulli law was 0.22659 versus 0.0363 for empirical frequency. These ranks apply to the specified cut and global fidelity. They give no general classical lower bound.

For this particular asymmetric chain the one-copy ensemble tends to the maximally mixed state for every interior Bernoulli bias at fixed width. The proof in strong/STRONG.md verifies strict contraction after two averaged steps on traceless operators.

### A more general obstruction, including collective readout of repeated copies

**Assumptions.** A fixed finite memory starts independently of the unknown bias. Each IID bit controls one of the same two unitaries $U_0,U_1$ at every time, independent of sample size. A fixed finite number $r$ of preparations replay the same observation word in the same order. Estimation uses only their final states, the known sample size and independent randomness. A joint measurement on the $r$ registers is allowed. Intermediate readout, a retained classical record of data, a growing number of preparations or memory qubits, and length-dependent or adaptive gates fall outside the claim.

For $0<p<1$ the ensemble of these copies after $n$ observations is $\Phi_{p,r}^n(\rho)$, where $V_z=U_z^{\otimes r}$ and

$$
\Phi_{p,r}(X)=(1-p)V_0XV_0^\dagger+pV_1XV_1^\dagger.
$$

The same word drives every register. Averaging copies separately would be incorrect. The following argument is a statistical application of the attractor-space structure of [Novotný, Alber and Jex, Asymptotic Evolution of Random Unitary Operations](https://arxiv.org/abs/0908.4534).

Each conjugation is an isometry of the Hilbert–Schmidt inner product. Writing $A_z(X)=V_z X V_z^\dagger$ gives

$$
\|X\|_2^2-\|\Phi_{p,r}(X)\|_2^2=p(1-p)\|A_0(X)-A_1(X)\|_2^2.
$$

Every eigenoperator of $\Phi_{p,r}$ with eigenvalue of modulus one must be a common eigenoperator of both conjugations with the same eigenvalue. The converse also holds. This peripheral subspace and the action on it are independent of $p$. Because both conjugations are unitary, the orthogonal complement is invariant too. On the complement every eigenvalue has modulus strictly less than one, so powers decay even if there are nontrivial Jordan blocks. Thus for any two interior biases $p,q$,

$$
\delta_n=\tfrac12\|\Phi_{p,r}^n(\rho)-\Phi_{q,r}^n(\rho)\|_1\longrightarrow0 .
$$

Any readout followed by classical processing has total variation at most $\delta_n$ between the resulting estimator laws. Their common mass is at least $1-\delta_n$. On that common mass, the triangle inequality for Hellinger distance gives the two-point bound

$$
\boxed{\frac{E_p H(P,\widehat P)+E_q H(Q,\widehat P)}2
\ \ge\ \frac{1-\delta_n}{2} H(P,Q).}
$$

For $p=0.2$ and $q=0.8$, $H(P,Q)=\sqrt{0.2}$. The limiting lower bound on average H is **0.22361**. The two laws can also be realized as continuous densities constant on each half of a unit interval. Additional independent uniform coordinates preserve this distance. In copies.py the two-site strong example gave trace distances below $1.13\times10^{-11}$ at length 256 for one, two and three copies.

This result explains a failure mode of fixed-pulse coherent memory. There is no mixing rate here uniform in memory width, pulse parameters or number of copies. The useful collective estimator in sections 1–3 depends on $n$ and has classical routing and model selection. It lies outside this theorem. Its separate obstacle is the exact small classical simulation.

## Decision

The experiment demonstrates persistent entanglement, noncommuting input updates, compact prediction and complete readout. It supplies no evidence of simultaneous quantum advantage in Hellinger accuracy and runtime. A future design needs an informative observable even where simulating the full state is expensive. Length-dependent pulses, growing memory and irreversible updates remain open possibilities. Each would require new simulation controls and an end-to-end device comparison.


# Appendix 1 — Order averaging


Fix a single binary split, a stream of length $n$, and deterministic parameters $K,a,\kappa,w$ with $K\ge2$. Treat the $n$ binary labels as iid Bernoulli observations given the local sample size. The same conditional-order calculation works under exchangeability. For correlated time series or adaptive routing that depends on prior outcomes, the uniform-order premise needs to be checked separately.

## Exact order average

In the symmetric basis $|j\rangle$ of $j$ ones, write $G_{j+1,j}=\sqrt{(K-j)(j+1)}/2$, $G_{j,j+1}=-G_{j+1,j}$ and all other entries zero. The pair energy is $D_{jj}=((K-2j)^2-K)/2$. One update is

$$
U_z=e^{-i\kappa D/[(K-1)(n+w)]}\,e^{(1-2z)aG/(n+w)}.
$$

Use the same final $n$ throughout. Let $v_j=\sqrt{\binom Kj/2^K}$ and $\rho_{0,0}=vv^\dagger$. Conditional on $c$ ones among the first $t$ labels, the last label is one with probability $c/t$. Conditional on that last label, all compatible prefixes are again equally likely. Consequently

$$
\rho_{t,c}=\frac{t-c}{t}U_0\rho_{t-1,c}U_0^\dagger
+\frac{c}{t}U_1\rho_{t-1,c-1}U_1^\dagger .
$$

Drop terms with zero weight. The conditional mean response is $\bar q_c=\sum_{j=0}^K(1-j/K)(\rho_{n,c})_{jj}$. This is the expectation of a measurement probability, which is linear in the density matrix. Averaging state vectors would produce different interference terms.

A direct classical implementation computes every count response in $O(n^2(K+1)^3)$ arithmetic and $O(n(K+1)^2)$ working storage, retaining only the current and previous layers. The resulting lookup table has $n+1$ entries and depends only on the model and sample size. This polynomial construction can be costly for large $n$. One ordered response takes $O(n(K+1)^2)$ arithmetic with precomputed dense updates.

## Squared Hellinger risk

For a true Bernoulli probability $p$, let $L_p(q)=1-\sqrt{pq}-\sqrt{(1-p)(1-q)}$. For $0<q<1$,

$$
L_p''(q)=\tfrac14\left(\frac{\sqrt p}{q^{3/2}}+
\frac{\sqrt{1-p}}{(1-q)^{3/2}}\right)>0.
$$

Jensen's inequality, extended to the endpoints by continuity, gives $L_p(\bar q_c)\le E[L_p(q)\mid c]$. The inequality is strict for counts whose responses actually vary with order. Taking the binomial average proves a risk reduction whenever such counts have positive probability. This is Rao–Blackwellization for the fixed split. It also applies when replacing an unbiased finite-shot split frequency with its conditional expectation over both order and shots. It does not directly compare whole multivariate models selected with noisy validation or products of dependent fitted factors. The argument is specific to squared Hellinger loss. It gives no universal ranking against a different smoother.

## Numerical check

Run `python3 order.py`. The script enumerates every sequence for three $(K,n)$ pairs through $(8,16)$ and checks the conditional recurrence and the commuting control $\kappa=0$. It scores the ordered probabilities, the average response at each count, and the half-count smoother $(c+1/2)/(n+1)$ with $a=\kappa=w=1$. Every reported risk is weighted by the exact Bernoulli probability of each word. No Monte Carlo or postselection enters. See `order.txt` for the full table.

For $K=2$, the words 000111 and 111000 give 0.394032 and 0.605968 respectively, despite having the same count. All 20 words with three ones average to 0.5. The order average reduced risk in all 21 cases. Its stronger shrinkage helped against half-count smoothing in the nine central scenarios ($p=0.3,0.5,0.7$). Half-count smoothing won in the other twelve, at $p=0.02,0.1,0.9,0.98$.


# Appendix 2 — Bounded asymmetric interactions


## Experiment

Initialize $K$ qubits in $|+\rangle^{\otimes K}$. For each input bit $z$ of an ordered length-$n$ stream use $L=n+1$ and apply, in right-to-left order,

$$
U_z=
\exp\!\left[-\frac{i}{L}\sum_{j=0}^{K-2}J_j Z_j Z_{j+1}\right]\,
\bigotimes_{j=0}^{K-1}R_y\!\left(-\frac{2z-1}{L}\right),\quad
J_j=0.4+0.75\,\frac{(17j+5)\bmod31}{30}.
$$

$R_y(\theta)=\exp(-i\theta Y/2)$. There are open boundaries. The nonuniform coefficients remove full permutation symmetry. The circuit has no intermediate measurement, reset, filtering, or branch selection. It makes no use of a collective-spin basis. This diagnostic tests simulation and order dependence only. Its signal is the mean $\bar Z=K^{-1}\sum_j\langle Z_j\rangle$.

At $K=n=64$ the all-ones stream resulted in a range of 0.46144 among individual site expectations, confirming asymmetry of the measured state. The two streams $0101\ldots01$ and $0^{32}1^{32}$ gave $\bar Z=-0.00820074$ and $-0.32343307$, even though both have 32 ones. The substantial sequence dependence is relevant if the data are meant to be exchangeable.

## Numerical checks

The primary sweep covers $n=64$, four streams (all ones, alternating, grouped and a reproducible Bernoulli 0.73 draw), seven sizes and four caps $\chi=2,4,8,16$. The matrix product state (MPS) starts in canonical form. Every $ZZ$ gate is followed by an SVD at its bond, a truncation if needed and normalization. The center follows the sweep. Alternating directions exploit the fact that all $ZZ$ gates in a pulse commute. Local rotations preserve canonical form. An independent dense implementation performs the whole diagonal pulse with one phase vector and computes all probabilities at $K\le14$. Larger cases use convergence and the truncation bound below.

| K | Largest actual TV at cap 8 | Largest truncation bound at cap 8 | Largest absolute mean-Z discrepancy at cap 8 | Largest final entropy at cap 16, bits |
|---:|---:|---:|---:|---:|
| 4 | 1.26e−14 | 0 | 1.19e−14 | .93603 |
| 8 | 1.55e−9 | 7.17e−9 | 1.80e−14 | .99356 |
| 12 | 2.94e−9 | 2.93e−8 | 2.86e−14 | .99784 |
| 14 | 3.11e−9 | 3.53e−8 | 3.49e−14 | .99784 |
| 32 | — | 1.80e−7 | 3.77e−15 | .99990 |
| 64 | — | 4.07e−7 | 3.55e−15 | .99990 |
| 128 | — | 8.57e−7 | 3.11e−15 | .99990 |

The reference for the discrepancy is dense through 14 sites and cap 16 above that. TV and Hellinger here compare the output laws of different simulators, not an inferred density with ground truth. At cap 8 the largest dense comparison gave $H=5.68\times10^{-9}$ and the largest absolute individual probability error was $4.34\times10^{-11}$ or less. The cap-16 whole-state truncation bound was below $1.13\times10^{-11}$ over the primary tests. At $K=128$ cap 2 allowed a much larger mean error of 0.000303, while cap 4 reduced it to $1.35\times10^{-9}$ or less. Entropies are across physical spatial cuts of the final pure state. The entropy check in the machine-readable log compares the middle cut with dense SVD for small $K$ and every cut with cap 16 otherwise.

If a single truncation removes a fraction $\epsilon_g$ of the squared Schmidt norm of the current state, the pure-state trace distance to the normalized retained vector is $\sqrt{\epsilon_g}$. The triangle inequality and unitary invariance then give the whole-output bound

$$
\mathrm{TV}(p_{\rm exact},p_{\chi})\le
D_{\rm tr}(\psi_{\rm exact},\psi_{\chi})\le
\min\{1,\sum_g\sqrt{\epsilon_g}\}.
$$

The corresponding mean-Z error is at most twice the right side. This is an exact-arithmetic inequality evaluated on numerically computed tails. It excludes floating-point roundoff and is not an interval-arithmetic certificate. Tiny residuals can appear even when nothing is discarded. The maximum observed pre-truncation norm drift was $4.33\times10^{-15}$. These results show the performance of capped simulation on the tested instances, without asserting a dimension-independent cap for every full output law.

## Why a fixed local precision is attainable independently of K

All one-qubit pulses can be absorbed into a product rotating frame, with a final one-site observable of norm one. The remaining interaction is a time-dependent nearest-neighbor Hamiltonian with each bond norm at most $J=1.15$ and total evolution time $T=n/(n+1)<1$. The total operator norm of the full chain is not bounded independently of $K$. What matters for one site is the bounded integrated strength of the incident edges.

Let $\tau_H(t,s)$ denote backward Heisenberg propagation from $t$ to $s$. For an observable $A$ supported on an interval $I$, let $H_I$ contain only edges internal to $I$. Differentiate $\tau_H(s,0)\tau_{H_I}(t,s)A$ in $s$ and integrate. The difference between full propagation and internal evolution is

$$
\int_0^t \tau_H(s,0)\ i\left[H_{\partial I}(s),\tau_{H_I}(t,s)A\right]\,ds .
$$

Only the two edges crossing the boundary of $I$ can contribute. Expand the commutator as a sum over these edges and repeat the identity on each enlarged interval. Internal evolution preserves the norm. Each expansion has at most two choices and a commutator norm factor at most $2J$. Each path grows the interval by one site. Ordered time integration gives a factor $T^k/k!$ after $k$ expansions. The norm of the entire remainder is at most $(4JT)^k/k!$.

Starting at $Z_i$, the expansion of the chain restricted to the radius-$r$ window agrees with that of the full chain through $r$ boundary expansions. Bounding both remainders at $k=r+1$ gives

$$
|\langle Z_i\rangle_{\rm full}-\langle Z_i\rangle_{\rm window}|
\le \min\!\left(2,\frac{2(4JT)^{r+1}}{(r+1)!}\right).
$$

This bounds the error of averaging individual window estimates too. Radius 21 suffices for a uniform bound below $6.78\times10^{-7}$ at any $n,K$. The bound is conservative. Direct evolution of every restricted window costs $O(Kn(2r+1)2^{2r+1})$ with reusable $O(2^{2r+1})$ storage for fixed precision. This local argument does not by itself bound joint-output TV, nor does it require claiming that a 43-qubit dense computation is practical. The numerical MPS experiment is a much cheaper empirical check.

## Reproduction

Use a single Python process with NumPy. Run broken.py and capture stdout in broken.txt. It also writes broken.json. Run broken.py --summary to regenerate summary.txt, and extra.py for the additional $K=64$, $n=8,32,64,128,256$ checks in extra.txt. All streams, seeds and numerical tolerances are specified in the scripts. The two larger-cap simulations on the length sweep agreed on mean Z to within $3.3\times10^{-15}$ over these ten supplementary instances. Timings are CPU simulation times only.


# Appendix 3 — Fixed-strength asymmetric interactions


This is an alternative, fixed-strength circuit for one binary conditional. It breaks permutation symmetry and removes the shrinking pulse size. Both changes matter. Its failure does not establish a theorem about every symmetry-breaking or time-dependent design.

## Geometry and statistical experiment

Start from $|+\rangle^{\otimes K}$. Each independent bit $b$ with probability $p$ of one supplies one fixed pulse

$$
U_b=D\bigotimes_{j=0}^{K-1}R_y(-(2b-1)\theta_j),\qquad
D=\exp\left[-i\left(\sum_{j=0}^{K-1}h_j Z_j+
\sum_{j=0}^{K-2}J_j Z_j Z_{j+1}\right)\right].
$$

Site zero lies at the left end. In radians choose

$$
\theta_j=1+\frac{(7j+2)\bmod 5}{10}+\frac{2^{-j}}{50},\quad
h_j=\frac{11+((13j+7)\bmod31)}{37},\quad
J_j=\frac{31+((11j+3)\bmod17)}{56}.
$$

All rotations use $R_y(t)=\exp(-itY/2)$. The readout $q=(1+K^{-1}\sum_j\langle Z_j\rangle)/2$ is the mean fraction of zero outcomes. With these signs the first observation of a one increases the forecast of a one. No conditional acceptance, reset or intermediate measurement occurs. The benchmark computes this expectation exactly, so there is no shot penalty.

## Why the mean signal vanishes at any fixed finite width

The channel on the ensemble is $C(X)=(1-p)U_0 XU_0^\dagger+pU_1 XU_1^\dagger$. Independence across observations is essential. Fix $0<p<1$. The squared Hilbert–Schmidt norm lost in one step is

$$
\|X\|_2^2-\|C(X)\|_2^2=p(1-p)\|U_0 XU_0^\dagger-U_1 XU_1^\dagger\|_2^2.
$$

Equality of input and output norms requires commutation with $U_0^\dagger U_1=\bigotimes_j\exp(i\theta_jY_j)$. This unitary has simple spectrum. A degeneracy would require $\sum_j d_j\theta_j$ to be a multiple of $\pi$, with $d_j\in\{-1,0,1\}$ not all zero. The sum is rational. A zero value would require both its multiple-of-0.1 part and its binary tail to vanish separately, as the tail has magnitude below 0.04. The first nonzero binary digit dominates the finite remaining tail. This is impossible.

Hence $X$ must be diagonal in the product $Y$ basis and $C(X)=DXD^\dagger$. Norm equality over two steps would require $DXD^\dagger$ also diagonal in that basis. Write $X=\sum_S c_S Y_S$ in products of $Y$ on subsets $S$. In the computational basis, only $Y_S$ connects a bit pattern $v$ with the pattern obtained by flipping exactly $S$. Conjugation by $D$ multiplies that entry by a phase depending on their energy difference. For nonempty $S$, compare the all-zero word and its flip, in both directions. The difference in energies is

$$
\Delta=2\sum_{j\in S}h_j+2\sum_{j:\,|\{j,j+1\}\cap S|=1}J_j>0,
$$

a rational number. The two phases $e^{i\Delta}$ and $e^{-i\Delta}$ differ. Thus the coefficient of $Y_S$ could not remain constant in the computational basis unless $c_S=0$. Only scalars can preserve the norm twice.

By compactness of the traceless unit sphere, $r_K=\|C^2|_{\mathrm{tr}=0}\|_{2\to2}<1$. Consequently $C^n(\rho)\to I/2^K$ and

$$
|\mathbb E q-1/2|\le \sqrt{\frac{2^K-1}{4K}}\;r_K^{\lfloor n/2\rfloor}.
$$

The norm here is the induced Hilbert–Schmidt norm. It equals the second singular value of the full two-step channel, since the identity and the traceless subspace are orthogonal invariant sectors. The proof uses exact real angles and gives no uniform rate as $K$ grows. On one independently prepared copy the ensemble tends to the same maximally mixed state for all interior biases. Individual conditional pure states can remain highly entangled. Nonlinear measurements on repeated copies of the same stream would require a separate analysis.

The measured fraction of zeros on any positive number of shots also has mean $\mathbb E q$. By convexity in the forecast,

$$
\liminf_n\mathbb E H^2(\mathrm{Ber}(p),\mathrm{Ber}(q))\ge
1-\frac{\sqrt{p}+\sqrt{1-p}}{\sqrt2}.
$$

Also $\liminf_n\mathbb E H\ge |p-1/2|/\sqrt 2$ by the total variation bound. At $p=0.2$ or $0.8$ the two lower bounds are 0.05132 and 0.21213, respectively. The same calculation applies to a density that is uniform within either of two halves. This readout cannot consistently estimate even that family.

## Checks and finite examples

Run `python3 strong.py` with NumPy. The program sets one numerical thread, writes strong.json and prints the summary archived as strong.txt. For $K=2,3,4$ the explicit mixed superoperator was cross-checked by enumerating all 16 length-four streams. At $K=4$, $r_K$ was 0.978995 for either tested bias. The exact mean forecasts for $p=0.2,0.8$ were 0.21621 and 0.78379 after one input. After 64 inputs they were 0.49999448 and 0.49999581.

For larger systems we shared 48 independent length-64 streams across widths, 24 per bias, using seed 701924. We computed pure trajectories by direct evolution and independently simulated the same inputs with a matrix product state (MPS). This MPS truncates after each two-site interaction, alternating sweep direction by layer. Its prediction is obtained by direct tensor contraction. Only the verification code expands it to measure global squared overlap $F$. An untruncated six-site comparison checked state agreement to $10^{-10}$. For the exact trajectory, $r_{99}$ counts the fewest central Schmidt values carrying at least 99% squared weight. It is a necessary bond dimension for global squared overlap 0.99 across this particular cut.

| Width | Median central entropy, bits | Median $r_{99}$ | Mean H to truth | Median $F$, bond 8 | Mean absolute error of bond 8 vs exact forecast | Mean absolute error of 0.5 vs exact forecast |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 2.255 | 7 | 0.2240 | 1 | 0.0000 | 0.0191 |
| 8 | 3.286 | 13 | 0.2259 | 0.05272 | 0.0146 | 0.0077 |
| 10 | 4.276 | 25 | 0.2266 | 0.000513 | 0.0152 | 0.0041 |
| 12 | 5.276 | 50 | 0.2264 | 0.000157 | 0.0149 | 0.0019 |
| 14 | 6.279 | 99 | 0.2264 | 0.0000498 | 0.0107 | 0.0008 |
| 16 | 7.279 | 198 | 0.2266 | 0.00000875 | 0.0092 | 0.0004 |

The empirical fraction of ones achieved mean $H=0.0363$ on these observations. Its exact finite-sample expectation is 0.03571. A constant predictor can closely reproduce the learned observable here precisely because the model has lost its signal. The finite Schmidt ranks describe these trajectories in physical order. They provide no lower bound on the cost of predicting the observable, no asymptotic hardness result, and no device timing.
