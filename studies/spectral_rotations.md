# Spectral rotations of interacting Droplets

**The rotations preserve the desired spectral magnitudes. The two-copy walk improved over two separately tuned dephased controls on ordinary data, but a short classical formula did at least as well. There was no demonstrated advantage in both runtime and Hellinger distance.**

I tested two meanings of spectral preservation. The first circuit preserves every Schmidt magnitude of the output amplitude matrix. The second preserves the probability carried by each spectral sector of a joint state. The distinction matters when an auxiliary register is discarded. The phase of a coefficient can change in both cases. Fixing all complex coefficients in one complete basis would freeze the state.

![Signal, Hellinger results and an interference witness](spectral_rotations.png)

## 1. Exact preservation of Schmidt magnitudes

Fit a cell law $p$ to classical observations on the unit cube. Split $d$ variables into A and B, putting the first $\lfloor d/2\rfloor$ in A. Write

$$
 X_{ab}=\sqrt{p_{ab}},\quad X=U\operatorname{diag}(\sqrt{\lambda_i})V^\top,
 \quad \rho=XX^\top,\quad D_\tau=\exp(-i\tau\rho).
$$

The root geometry follows from $2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$. Choosing the spectrum of this particular split and using it to design pulses are engineering choices. The original ignorance functional does not uniquely specify them.

Prepare two independent registers $AB,CD$ with amplitudes $X$. Let $S$ exchange A and C. Switch between the Hermitian Hamiltonians
$$
 H_1=S,\qquad H_2=D_{\tau,A} S D_{\tau,A}^\dagger .
$$
Their commutator is generally nonzero since $H_2H_1=D_{\tau,A}D_{\tau,C}^\dagger$ and the reverse product is its inverse. Each Hamiltonian squares to the identity. Apply $H_1$ and then $H_2$, each with area $\pi/2$. Up to a global phase the result factorizes. The first register has amplitudes

$$
 X_\tau=D_\tau X
 =U\operatorname{diag}(\sqrt{\lambda_i}e^{-i\tau\lambda_i})V^\top,
 \qquad \boxed{q_{\tau,ab}=|(X_\tau)_{ab}|^2}.
$$

All Schmidt magnitudes and both block marginals are fixed. This applies to the complex amplitudes before measurement. Taking their entrywise absolute values need not preserve singular values. The estimator cannot correct errors in either fitted block marginal.

The two-register product can be replaced by preparing just one copy and applying $D_\tau$. I implemented and checked both circuits. Their angle synthesis uses a classical eigendecomposition of the fitted matrix. No tomography is needed. This design achieves exact preservation at the price of a classical solution for the spectral basis.

## 2. A two-copy walk with no spectral decomposition in the device program

Use the same partial exchange $S$, and the reflection
$$
 Z=2 I_{AB}\otimes |X\rangle\langle X|_{CD}-I .
$$
Execute $n$ pulses $e^{-iaS}$ separated by $n-1$ pulses $e^{-ibZ}$. The reflection uses inverse preparation, a phase on the all-zero state and re-preparation of CD. This is a global reflection on the second address register. The gate counts include it. A final CD-only rotation has no effect on the AB law. The invariant subspaces are an instance of the rotation principle in [Low and Chuang's qubitization construction](https://arxiv.org/abs/1610.06546).

Define the isometry $Wz=z\otimes|X\rangle_{CD}$, suppressing the spectator B register. Then $W^\dagger SW=\rho$. In the basis
$$
 e_i=W U_i,\qquad f_i=(S e_i-\lambda_i e_i)/\kappa_i,\qquad
 \kappa_i=\sqrt{1-\lambda_i^2},
$$
the operators are
$$
 S_i=\begin{pmatrix}\lambda_i&\kappa_i\\\kappa_i&-\lambda_i\end{pmatrix},
 \qquad Z_i=\begin{pmatrix}1&0\\0&-1\end{pmatrix}.
$$
For $\lambda_i=1$ use the one-dimensional restriction. Otherwise the commutator is nonzero. Starting with coefficients $(x_i,\kappa_i h_i)=(1,0)$, every pulse preserves
$$
 \boxed{|x_i|^2+(1-\lambda_i^2)|h_i|^2=1}.
$$
Thus the joint sector keeps exactly its original weight $\lambda_i$. Some weight can leave the initial CD subspace. On ordinary fits this averaged 0.0421% and was included in the estimator.

For $K=U^\top X$ define $F(z)=U\operatorname{diag}(z)K$. The full marginal, including the orthogonal CD component, is
$$
 q_{ab}=|F(x)_{ab}|^2-|F(\lambda h)_{ab}|^2+
 \rho_{aa}\sum_i K_{ib}^2 |h_i|^2 .
$$
This follows by writing the state as $W F(x-\lambda h)+SW F(h)$ and tracing CD. The negative term comes from an orthogonal projection in the derivation. The device measures ordinary positive probabilities and keeps every shot. The B marginal stays fixed.

**Why exact return is restrictive.** With a finite list of angles independent of the eigenvalues, $x(\lambda)$ and $h(\lambda)$ are polynomials, by the two-by-two recurrence. If the environment returns exactly for all $\lambda$ in an interval, then $|x(\lambda)|=1$ there. A nonconstant polynomial cannot have constant modulus on a real interval, by its leading squared coefficient. This specific walk can approximate a clean phase transformation or use its full marginal. A nonconstant exact phase for every unknown spectrum cannot be obtained by that finite, fixed sequence with exact return.

### Signal at increasing depth

For a full step $e^{-ibZ_i}e^{-iaS_i}$, let $\cos\omega_i=\cos a\cos b-\lambda_i\sin a\sin b$. The determinant is one. Taking its $n$-th power gives the exact orthogonal weight
$$
 |\kappa_i h_i|^2=(1-\lambda_i^2)\sin^2 a\,
 \frac{\sin^2(n\omega_i)}{\sin^2\omega_i},
$$
with the continuous limit at zero denominator. This is oscillatory and can return to zero. On a four-variable sign example the formula agreed with direct propagation through 256 steps within $1.1\times10^{-16}$. At fixed $a=0.075/\sqrt3,\ b=7\pi/16$ the total variation from the starting law ranged from 0.00034 to 0.79979. Repeating the strict phase by 0.12 per step produced a similar recurrence.

For an even step count, take $a=\tau/n,\ b=\pi/2$. A pair of steps, up to global phase, is $e^{-ia ZSZ}e^{-iaS}$. Since $S_i+Z_i S_i Z_i=2\lambda_i Z_i$, the product tends to the strict phase transformation on the initial sector. On the same example at $\tau=0.12$, total variation error relative to the strict law fell from $7.92\times10^{-7}$ at two steps to $1.94\times10^{-10}$ at 128. Recording returns also approaches that law, with errors 0.00216 and 0.0000339. A durable change from the initial distribution need not imply durable separation from dephasing.

The following dimension test uses the known population law, with no sampling errors in the input. Here $d=2k,\ R=2^{k/2}$, and the two distinct positive eigenvalues are 0.8 and $0.2/R$. The strict total variation equals $0.4[1-\cos(\tau(0.8-0.2/R))]$. This stays positive at fixed $\tau=0.12$ as dimension grows. For the walk use its calibrated schedule.

| Variables | Strict phase TV from input | Walk TV from input |
|---:|---:|---:|
| 4 | 0.001410 | 0.002074 |
| 8 | 0.001619 | 0.003266 |
| 12 | 0.001729 | 0.004715 |
| 16 | 0.001785 | 0.006238 |
| 20 | 0.001813 | 0.007773 |

These changes are signal sizes. When the starting law is already the true density, moving away from it introduces bias.

## 3. Why the entire estimator is accessible classically

Represent the state exactly as $WA+SWB$ with two matrices the size of $X$, initially $A=X,\ B=0$. Write $c=\cos t,\ s=-i\sin t$ for the current pulse angle. The updates follow from $S^2=I$ and $ZSW=2W\rho-SW$.

| Pulse | Updated pair |
|---|---|
| $S$ | $(cA+sB,\ sA+cB)$ |
| $Z$ | $((c+s)A+2s\rho B,\ (c-s)B)$ |

The output is $|A|^2+2\operatorname{Re}(\overline A\odot \rho B)+\operatorname{diag}(\rho)\,\operatorname{diag}(B^\dagger B)^\top$, using entrywise magnitude squares. For an $r\times s$ root with $r\leq s$ and $D=rs$, this takes $O(nDr)$ arithmetic and $O(D+r^2)$ memory after fitting. It avoids forming the two-copy state of size $D^2$. The strict phase costs $O(Dr+r^3)$. The explicit grid still grows exponentially with dimension.

### A cheaper classical approximation

Let $M=p_Ap_B^\top$ and
$$
 J=(\rho X)^{\odot 2}-X\odot(\rho^2 X),\qquad
 B_n=\left|\sum_{j=0}^{n-1}e^{2ijb}\right|^2 .
$$
The strict phase has $q_\tau=p+\tau^2J+O(\tau^4)$. The walk obeys, at fixed $n,b$,
$$
 \boxed{q=p+a^2\{B_n(M-p)+(n^2-B_n)J\}+O(a^3).}
$$
To obtain this result, expand in the partial-swap angle. In the initial sector, after removing its overall phase, the first-order coefficient is $-in\lambda$. The real second-order coefficient is $-[n^2\lambda^2+B_n(1-\lambda^2)]/2$. The first-order transfer has squared coefficient $B_n(1-\lambda^2)$, since each swap time contributes a phase $e^{2ijb}$. Substituting in the marginal yields the displayed expression. Negative approximate cells are clipped and the result normalized.

This estimator needs just two additional matrix products after forming $\rho$, independent of depth. On ordinary fits its average total variation from the walk was $2.44\times10^{-5}$. The corresponding phase approximation averaged $7.01\times10^{-7}$ from the strict circuit. These are directly testable classical competitors.

## 4. Dephasing and calibration

All fitting and calibration occur before measurement. There is no intermediate outcome feedback or postselection.

- **Return records** distinguish whether CD is in its initial state at each intervening $Z$. This keeps the partial swaps and erases cross terms between the two CD sectors. The phase $b$ becomes irrelevant. The exact computation propagates same-sector second moments, including correlations across different $i$.
- **Randomized pulses** implement $\cos^2t\,\xi+\sin^2t\,R\xi R$ on input density matrix $\xi$ for each involution $R$. This averages the two opposite pulse angles. The distribution of reflection words reduces to a classical random walk on integer multiples of $\arccos\lambda_i$. Each $S$ reflection sends the integer $j$ to $1-j$, and $Z$ sends it to $-j$.
- **Full sign records** store the eigenvalue of every pulsed involution. They give the same random walk with reflection probability one half at every step. This removes all angle dependence and can severely distort the pilot.
- **Strict exchange records** dephase the two exchange eigenspaces. Full recording yields $p/4+M/2+q_\tau/4$. Independent exchange choices of probability $w$ give $(1-w)^2p+2w(1-w)M+w^2q_\tau$. Near $w=1$ this retains nearly all of the strict phase effect and is a weak dephasing control.

The starting density uses validation-selected histogram and spectral pilots, gains on the root, and a fixed gradient correction using four omitted-quarter fits. We kept the established preprocessing and used 96 historical calibration datasets. The walk uses $n=1+\lfloor d/2\rfloor,\ a=0.075/\sqrt n,\ b=7\pi/16$. The return-record control selected $a=0.05/\sqrt n$, the randomized control $a=0.055/\sqrt n,\ b=\pi/2$. The strict phase selected $\tau=0.12$. The second-order walk fit selected the same $a$ and the opposite $b$, which gives the identical $B_n$. The phase approximation selected $\tau=0.12$. All searches included zero rotation. The phase-plus-marginals comparator is $0.999q_{0.1}+0.001M$.

## 5. Held-out density estimation

There were 576 fresh ordinary fits across a curved ridge, periodic chain, beta mixture, six-way sinusoid, block density and bent conditional chain. Each family had 48 draws at each of 4,096 and 65,536 observations. Dimensions ranged from two to six. The ridge used 256 cells and the other laws used 4,096. All draws were disjoint from calibration and both earlier cycle tests. The familiar families limit generalization beyond this suite.

The separate stress suite used 192 new draws, 32 per size at 4, 8 and 12 variables. In each binary half take the parity of its first half of bits and call the remaining bits $a',b'$. Let $C_{ab}$ be minus one raised to the sum of the two parities and $a'\cdot b'$. The masses are $(1\pm0.8 C_{ab})/2^d$, with signs balanced. Uniform within-cell jitter makes these continuous piecewise-constant densities. Both parities must survive marginalization to recover the sign. No stress family was used for tuning.

For continuous truth $f$ and histogram masses $q$ we scored the normalized distance
$$
 H=\sqrt{1-\sqrt D\sum_j\sqrt{q_j}\int_{\text{cell }j}\sqrt{f(x)}\,dx}.
$$
This includes within-cell error. Blocks and sign laws use exact cell integrals. The sinusoid uses a converged Fourier calculation. The remaining laws use eight scrambled Sobol replicates of $2^{19}$ points. The paired quadrature standard error for walk minus second order was $1.5\times10^{-10}$ on the ordinary suite.

| Estimator | Ordinary mean H | Stress mean H |
|---|---:|---:|
| Starting law | 0.17568843 | 0.03469583 |
| **Two-copy walk** | **0.17545577** | **0.03298762** |
| **Strict phase** | **0.17545899** | **0.03395241** |
| Return recorded, same angles | 0.17554091 | 0.03263603 |
| Return recorded, retuned | 0.17546161 | 0.03350621 |
| Randomized pulses, same angles | 0.17550402 | 0.03370042 |
| Randomized pulses, retuned | 0.17546688 | 0.03407917 |
| Fully recorded walk | 0.29519836 | 0.26943696 |
| Fully recorded strict phase, retuned | 0.25701488 | 0.17899512 |
| Phase plus marginals | 0.17545703 | 0.03397775 |
| Classical second-order walk | **0.17545511** | 0.03298088 |
| Classical second-order phase | 0.17545897 | 0.03395207 |
| Classical two-basis shrinkage | 0.17559225 | **0.03110649** |
| Earlier classical cubic | 0.17555059 | 0.03215930 |
| Earlier growing cycle | 0.17547586 | 0.03400188 |

The first two comparisons below are the independently tuned dephased controls. Negative values favor the walk. These are nominal paired 95% Welch intervals computed within equally weighted family and sample-size strata. They do not include tuning uncertainty or adjust for multiple comparisons.

| Walk minus comparator, millionths of H | Ordinary | Stress |
|---|---:|---:|
| Return records | −5.84 [−9.95, −1.74] | −518.59 [−544.27, −492.91] |
| Randomized pulses | −11.11 [−16.70, −5.53] | −1,091.55 [−1,135.62, −1,047.49] |
| Return records, same angles | −85.14 [−100.78, −69.51] | +351.59 [309.66, 393.52] |
| Classical second-order walk | +0.66 [0.19, 1.13] | +6.74 [6.34, 7.13] |
| Classical two-basis shrinkage | −136.48 [−178.89, −94.07] | +1,881.13 [1,623.08, 2,139.17] |

The ordinary walk won 295 of 576 comparisons with retuned return records and 280 of 576 with its classical approximation. The differences are small. Merely reversing $b$ improved ordinary mean H by 1.09 millionths and stress H by 9.61 millionths. That was a diagnostic after freezing settings. We retained the original selection.

The strict phase minus tuned return-record walk was −2.62 millionths [−7.11, 1.87] on ordinary data. The strict phase lost to its own quadratic approximation by 0.0146 millionths. Squaring H before averaging also changes the ranking. On the ordinary suite mean squared H was 0.04924349 for the walk, 0.04923838 for strict phase and 0.04923837 for the classical phase approximation.

## 6. Runtime and readout

CPU timings started with raw observations and ended with 1,024 density queries. One workload per stratum, one warm-up and seven randomized timed repetitions were used with one numerical-library thread. Entries are the medians of 12 or six workload medians. Data generation, truth scoring and development searches are excluded.

| Computation | Ordinary ms | Stress ms |
|---|---:|---:|
| Validation selector | 0.83 | 1.37 |
| Starting law | 8.74 | 9.68 |
| Classical second-order walk | 8.92 | 9.62 |
| Classical second-order phase | 8.86 | 9.62 |
| Exact walk on CPU | 9.18 | 9.63 |
| Exact phase on CPU | 9.16 | 9.71 |
| Exact return-record control on CPU | 12.26 | 9.82 |
| Exact randomized control on CPU | 9.51 | 9.70 |
| Classical two-basis shrinkage | 10.05 | 9.92 |
| Cached walk host | 9.07 | 9.73 |
| Build walk gates on host | 14.40 | 9.93 |
| Build strict two-copy gates on host | 20.30 | 10.41 |

The cached host computes loading angles once for a reused template. Host times include normalization of an already available histogram. They charge zero for device execution, transfers and readout. A separate run of the simplified single-copy phase program took 19.57 ms on the ordinary suite, including basis synthesis, versus 9.28 ms for its paired classical evaluation. Small timing differences near the shared pilot cost are sensitive to variation. The different exact simulations also use different classical algorithms. None of these timings measures a quantum processor.

With $m=\log_2D$ bits per copy and $k$ A bits, the compiled walk uses $3m-1$ logical qubits and $2n(D-2)+14kn+12(m-1)(n-1)$ CNOT-equivalents per shot, counting six per Toffoli. The largest stress program uses 35 qubits and 58,696 CNOT-equivalents. The strict phase uses 24 qubits and 16,412 CNOTs there, reducible to 12 qubits and 8,188 CNOTs. These are logical counts before routing and noise.

We simulated six independent multinomial histograms per fit and budget, retaining all addresses and averaging their H values.

| Shots per cell | Ordinary walk | Ordinary phase | Ordinary retuned return | Stress walk |
|---:|---:|---:|---:|---:|
| 256 | 0.17868151 | 0.17868844 | 0.17868139 | 0.04282476 |
| 4,096 | 0.17569578 | 0.17569815 | 0.17570096 | 0.03396497 |
| 65,536 | 0.17547138 | 0.17547486 | 0.17547648 | 0.03305775 |

At the largest budget the ordinary walk still exceeded the noiseless classical second-order estimator by 16.27 millionths [15.43, 17.12]. A 4,096-cell grid then uses 268,435,456 shots. That is a cost for the chosen reusable histogram readout. One preselected event is cheaper.

## 7. A physical test of interference

Prepare four masses $(0.45,0.05,0.05,0.45)$ on each register and issue partial swap, return phase, partial swap with $a=\pi/4,\ b=\pm\pi/4$. Count addresses 00 or 11 as a fraction of all outcomes. The positive-minus-negative contrast is predicted to be 40 percentage points.

| Ideal readout | Positive phase | Negative phase |
|---|---:|---:|
| Coherent, five qubits | 0.796 | 0.396 |
| Return record, six qubits | 0.596 | 0.596 |
| Randomized pulses, seven qubits | 0.632 | 0.632 |
| Every sign recorded, eight qubits | 0.632 | 0.632 |

Each coherent program uses 48 CNOT-equivalents. This experiment isolates the phase sign with stronger pulses than used for inference. The event is predeclared and no other address is discarded. Its ideal contrast tests the mechanism. It does not establish a statistical or speed advantage.

Independent simulation of 96 walk and 72 phase circuit settings gave a largest per-cell discrepancy of $5.2\times10^{-15}$ or less. Across all 768 fits the largest sector norm deviation was $1.67\times10^{-15}$, the strict singular-value deviation was $2.78\times10^{-15}$, and the two-matrix walk and independent spectral calculation agreed within $2.23\times10^{-16}$ per cell. All of the evidence is analytical or simulated.

**Conclusion.** Rotations resolve the loss of spectral magnitude from repeated powers on the constructed family. The remaining barrier is the exact two-matrix description, together with the accuracy of its low-order classical approximation. Preserving interference is useful for this estimator but does not establish faster general inference.
