# Overlapping off-diagonal scattering between Droplet memories

**The previous matrix invariant breaks. A classical simulation survives.** The construction below gives measurable pulse-order dependence and a disjoint matrix block of rank $2^{m-1}$ for $m$ address bits per memory. A different ordering of the bits gives a small tensor network on the same input. In multivariate density estimation, classical model selection won all 72 direct comparisons against the multiscale circuit. No hardware speedup was measured.

![A rank certificate, a compact classical representation, and the matched density estimates](overlap_results.png)

## 1. From two stored correlations to an off-diagonal interaction

Let $z\in\mathbb C^D$ be empirical correlation coefficients, $D=2^m$, $S=\sum_i|z_i|^2$, and $v=z/\sqrt S$. A zero spectrum gives the uniform fit. Prepare $|v\rangle_A|v\rangle_B$ by running the known loader twice. In the mode representation each distinguishable bank contains one excitation, with $|i,j\rangle=a_i^\dagger b_j^\dagger|0\rangle$. In the circuit, two binary registers encode the labels. Their pure-state amplitude matrix starts at $M_0=vv^T$. The transpose here is intentional.

A channel should leave equal addresses alone, move both excitations when the addresses differ, preserve each bank's excitation number and be reversible. Choose a fixed-point-free involution $P$ of the addresses. Each off-diagonal pair $|i,j\rangle,|Pi,Pj\rangle$ spans a two-state scattering block. Give its antisymmetric combination a phase while leaving its symmetric combination unchanged. With $Q_P=P\otimes P$ and $\Pi_{\ne}=I-\sum_i|i,i\rangle\langle i,i|$, the resulting generator is

$$
H_P=\tfrac12\Pi_{\ne}(I-Q_P)
=\tfrac12\sum_{i\ne j}
\left(n_i^A n_j^B-a_{Pi}^\dagger b_{Pj}^\dagger b_j a_i\right).
$$

The quartic expression holds in the stated one-excitation sector. The involution supplies both directions of the hop. Since it preserves equality, $H_P$ is a Hermitian projector. For dimensionless pulse area $\theta$,

$$
U_P(\theta)=e^{-i\theta H_P},\quad
M'_{ij}=
\begin{cases}
M_{ii} & i=j,\\
\alpha_\theta M_{ij}+\beta_\theta M_{Pi,Pj} & i\ne j,
\end{cases}\qquad
\alpha_\theta=(1+e^{-i\theta})/2,\quad
\beta_\theta=(1-e^{-i\theta})/2.
$$

Use the two staggered matchings $A(i)=i+(-1)^i$ and $B(i)=i-(-1)^i$ modulo $D$. The first swaps $(0,1),(2,3),\ldots$ and the second swaps $(1,2),(3,4),\ldots,(D-1,0)$. Both act on **every off-diagonal pair**, with different destinations. For $D\ge8$,

$$
[H_A,H_B]=\tfrac14\Pi_{\ne}(Q_AQ_B-Q_BQ_A)\ne0.
$$

For example, the two permutation orders shift the pair $(0,2)$ by opposite increments of two. The **two-pulse** schedule AB applies $A$ at $\pi/2$, then $B$ at $-\pi/4$. BA reverses the order. The **multiscale** schedule first uses $X_1,\ldots,X_{m-2}$ at $\pi/2$, where $X_j$ flips bit $j$ on each address, then AB with $A=X_0$. The weaker variants divide both AB angles by 3 or all multiscale angles by $\sqrt m$. Repeated AB uses four pairs. In every case apply one terminal reflection per memory,

$$
R_v=I-2vv^\dagger,\qquad M=R_v M_{\rm pre}R_v^T.
$$

The pulse angles, binary neighborhood and final readout are engineering choices. Ignorance minimization alone has not been shown to select them. The gates conserve the number in each bank. A spatially local material Hamiltonian and conservation of physical momentum would require additional modeling.

## 2. A rank certificate and a pulse-order experiment

In the previous construction $M=xv^T+vx^T+\operatorname{diag}(h)$. On disjoint row and column sets the diagonal vanishes, so every such block had rank at most two.

**Two pulses already violate this bound.** Set $D=16$ and $v=(|0\rangle+|6\rangle)/\sqrt2$. After AB and both reflections, the block on rows $(0,1,15,2)$ and columns $(6,7,5,8)$ is diagonal, with magnitudes $(0.326641,0.326641,0.135299,0.135299)$. Its determinant has modulus $1/512$. These values follow from the four paths with coefficients $\alpha_A\alpha_B,\beta_A\alpha_B,\alpha_A\beta_B,\beta_A\beta_B$, each multiplied by $1/2$.

The two included 12-wire address experiments measure the left register only. Use the fraction of **all** shots on which the little-endian address is 2 or 8. AB predicts $\sin^2(\pi/8)/4=0.03661165$, BA predicts zero. For addresses 4 or 14 the roles reverse. The total variation distance between the complete left distributions is 0.03661165. This tests order sensitivity. Certifying the matrix rank experimentally would require further measurements of joint amplitudes.

**The required rank can grow exponentially.** Write $K=D/2$ and choose $v=(|0\rangle+|K\rangle)/\sqrt2$. Before the last $B$ pulse the $m-1$ distinct lower-bit flips have spread the entry $(0,K)$ over all $(i,i+K)$ for $0\le i<K$. Each has magnitude $1/(2\sqrt K)$, since each lower-bit pattern has a unique path. The transposed entries evolve in parallel. No other off-diagonal entries appear. Since $B(i+K)=B(i)+K$ modulo $D$, the final pulse preserves this support. By the reverse triangle inequality each matched entry has magnitude at least

$$
\frac{\cos(\pi/8)-\sin(\pi/8)}{2\sqrt K}>0.
$$

The final reflection swaps $0,K$ with minus signs and fixes other labels. The disjoint lower-to-upper block remains diagonal and nonsingular. Thus **any decomposition into a diagonal plus a rank-$r$ matrix requires $r\ge K$**. Dense checks gave ranks 4 through 512 for $m=3,\ldots,10$. Both example inputs can be synthesized from signed observations because the inverse Walsh transform of these equal positive two-mode vectors is proportional to a nonnegative bucket array.

## 3. Why a classical simulator still works

### An orbit of shifts for repeated staggered pulses

First evolve unrestricted pulses $\alpha I+\beta Q$ even on the diagonal, obtaining $\widetilde M$. Restore the original diagonal once at the end by adding $\operatorname{diag}(v\odot v-\operatorname{diag}\widetilde M)$. This is exact because a simultaneous permutation never moves an unequal pair into the equal sector. There are no intermediate reflections in the tested schedules.

Every word in $A,B$ acts as $i\mapsto i+(-1)^i r$ modulo $D$. An additional permutation replaces $r$ by $r+\sigma(-1)^r$, with $\sigma=1$ or $-1$. After $L$ pulses at most $2L+1$ different shifts occur. Combine their path amplitudes by addition, giving $\widetilde M=\sum_r c_r w_r w_r^T$ with $w_r$ a shifted copy of $v$. Reflecting the diagonal correction adds only two vector directions, $v$ and $h\odot\bar v$.

Consequently $M=U C U^T+\operatorname{diag}(h)$ with $O(L)$ columns. Compute row norms using the Gram matrix $U^T\bar U$, and compute $M\bar v$ by two matrix-vector products. Both readouts cost $O(DL^2+L^3)$ arithmetic and $O(DL+L^2)$ storage. In 72 random tests with up to 25 pulses the largest discrepancy from dense evaluation was $7.53\times10^{-16}$.

### A different tensor ordering for the multiscale circuit

Put $(A_0,B_0),(A_1,B_1),\ldots$ into successive four-dimensional sites, least significant first. Each unrestricted simultaneous bit flip now acts within one site. The last staggered permutation $B$ flips bit zero and adds $+1$ or $-1$ to each higher substring. A signed carry takes three values per memory, so the operator $\alpha I+\beta Q_B$ multiplies the bond dimension by at most $1+3^2=10$. The equality test is a product of local equality masks, so the one-time diagonal correction costs only a constant factor.

If the input $v$ has matrix product bond dimension $r$, the product state starts at $r^2$. The pre-reflection state has bond $O(r^2)$. Writing $u=M_{\rm pre}\bar v$, symmetry gives

$$
M=M_{\rm pre}-2(vu^T+uv^T)+4(v^\dagger u)vv^T.
$$

Contraction with $v$ costs a factor $r$ in bond, and putting $v$ back costs another. The final bond is $O(r^4)$, plus $O(ar)$ for a reference on $a$ candidate addresses. For $k$ occupied observation buckets the Walsh spectrum is a sum of at most $k$ product vectors. A centered grid spectrum needs at most $k+1$ because each individual Fourier character factors across address bits and centering removes one constant mode. Thus $r\le k+1\le N+1$ for ordinary rows. Canonical tensor contractions allow sequential sampling of the joint outputs, including the reference bit. This gives polynomial arithmetic per shot in $m,k,a$ for these schedules. The general technique is described by [Vidal](https://arxiv.org/abs/quant-ph/0301063).

For the synthetic rank example the maximum **final** paired-site bond was 3 at 10, 24, 48 and 80 bits per register. A separate three-bucket Walsh input gave bond 40 at 80 bits. These runs generated sample outcomes and checked normalization. They did not fit an 80-dimensional dataset. The code used floating point, discarded singular values below $2\times10^{-13}$ and imposed no fixed bond cap. Across 120 dense state and readout comparisons, maximum amplitude error was $2.65\times10^{-15}$ or less. For the statistical tests on full grids, a dense C++ evaluator supplied an independent check.

This simulation result is specific to the schedules and data representation above. A polynomial bound in occupied buckets can be expensive. Additional layers that spread carries across many different bit orderings, or repeated intermediate reflections, require a new analysis.

## 4. A queryable estimator using every shot

For $N$ observations in $[0,1)^d$, quantize each coordinate into $B$ equal bins. The full grid uses $D=B^d$ and the positive-sign Fourier transform of the empirical cell probabilities minus $1/D$. Its zero-frequency coefficient is zero. A second, narrower 10-dimensional test uses four bins per coordinate and $D=2^{d-1}$ signed characters. For bin vector $x$, collect $A_u=\sum_{x:\,x_{2:d}\bmod 2=u}\mathrm i^{\sum_j x_j}$, then $z_b=N^{-1}\sum_u(-1)^{b\cdot u}A_u$. Both summaries require one pass over ordinary rows. The circuit repeats preparation from the summary on every shot.

Measure the first memory for discovery. Define

$$
q_i=\sum_j|M_{ij}|^2,\qquad g=M\bar v,\qquad y=\sqrt S\,g.
$$

The uncoupled case gives $y=z$. Use $\tau=\sqrt{\log D/N}$ on the grid or $\sqrt{2\log D/N}$ on signed characters. Put $L_*=\min(D,\lfloor S/\tau^2\rfloor)$. If it is zero return uniform. Otherwise take $T=\lceil8S\tau^{-2}\log(L_*/0.01)\rceil$ discovery shots. Retain candidate labels with counts at least $\lceil T\tau^2/(2S)\rceil$. On the grid exclude DC and use one representative per conjugate pair. Since $|g_i|^2\le q_i$, each coefficient above threshold has expected count at least $T\tau^2/S$. A binomial lower-tail bound and a union bound give at most 1% probability of missing any such eligible label. This guarantee concerns $y$, which can differ substantially from the empirical $z$.

For nonempty candidate set $C$, $a=|C|$, interfere the data arm with $r_\theta\otimes v$, where $r_{\theta,i}=e^{i\theta}1_{i\in C}/\sqrt a$. A final Hadamard on the control gives the unconditional law

$$
p_\theta(t,i)=\tfrac14\big[q_i+|r_{\theta,i}|^2+
2(-1)^t\operatorname{Re}(g_i\bar r_{\theta,i})\big].
$$

With $R=\lceil2NS\rceil$ shots per quadrature and $D_{\theta,i}=n_{0,i}-n_{1,i}$, estimate $\tilde y_i=\sqrt{aS}(D_{0,i}+\mathrm iD_{\pi/2,i})/R$. All shots count toward $R$, including outcomes outside $C$. The second memory is ignored unconditionally. An empty screen returns the uniform model. There is **no success flag or postselection**.

Conditional on the discovery set and before thresholding, the estimate is unbiased for $y_C$. The exact variance summed over candidates is

$$
\mathbb E\|\tilde y_C-y_C\|^2
=\frac{aS(1+\sum_{i\in C}q_i)-\|y_C\|^2}{R}.
$$

This identity helps explain why an address distribution can change markedly while the useful signed response weakens. For the rank example only the columns $0,K$ contribute to $g$. All the newly populated matches with both labels outside that pair disappear from this contraction. In fact $g=(1/2+M_{0K})v$ on that example, even with exponentially large matrix rank.

Keep $|\tilde y_i|\ge\tau$ and restore conjugate symmetry on the grid, making self-conjugate modes real. If $w$ is this spectrum and $h(x)=\sum_{k\ne0}w_k e^{-2\pi\mathrm i k\cdot x/B}$, the fitted density is

$$
\hat f(x)=\frac{(1+h(x)/2)^2}{1+\|w\|^2/4}.
$$

The denominator follows from the zero mean of $h$ and Parseval's identity. The signed test instead uses $1+2\operatorname{Re}\sum_b w_b\bar\chi_b(x)/\max(1,2\sum_b|w_b|)$, with $\chi_b(x)=\mathrm i^{x_1+\sum_{j=2}^d(1-2b_{j-1})x_j}$. Both return normalized, nonnegative, cellwise constant densities. The stored coefficients support point queries without quantum state tomography.

## 5. Hellinger accuracy

I used $H(f,\hat f)=\sqrt{1-\int\sqrt{f\hat f}}$, computed separately for each fit. The grid tests cover a curved bivariate model, a four-dimensional periodic chain, a four-dimensional beta mixture, a six-way interaction with uniform proper marginals, a three-dimensional random block density and a four-dimensional nonlinear conditional beta model. Grids have 256 or 4,096 cells. Each family has 4,096 and 65,536 sample sizes. For each fit the target is the underlying continuous density. Integration uses exact block masses, a convergence-checked Fourier expansion or eight scrambled Sobol grids of $2^{19}$ points. Truth enters only for evaluation.

The classical selector uses a 75/25 training and validation split, chooses by held-out log loss from uniform, empirical and coarser histograms, thresholded Fourier, and a cosine transform of square-root counts, then refits on all observations. The direct Fourier comparison uses precisely the circuit's uncoupled threshold and squared-series decoder. Each stochastic score averages six complete fits to the same data. All measurements are ideal, with finite sampling noise.

### Matched comparison of both interaction designs

The following 72 inputs are the first six seeds in each of the twelve family and sample-size groups of a larger 240-input study. The reported intervals below concern paired differences of dataset means. They are descriptive Student intervals across this benchmark mix and exclude numerical integration uncertainty.

| Estimator | Mean H | H with exact coefficients | H with eight times the phase shots |
|---|---:|---:|---:|
| Classical validation and refit | **0.177167** | — | — |
| Direct classical Fourier | 0.226007 | 0.226007 | — |
| Uncoupled circuit | 0.230266 | 0.226007 | 0.226381 |
| Two pulses AB | 0.286042 | 0.284791 | 0.284963 |
| Multiscale | 0.433943 | 0.434490 | 0.434447 |
| Weaker multiscale | 0.514447 | 0.514655 | 0.514651 |

Exact coefficients mean direct evaluation of the corresponding $y$ followed by thresholding, with no measurement noise or discovery errors. The multiscale circuit lost to both the classical selector and uncoupled circuit on all 72 inputs. Its mean excess H over the selector was **0.256776** with an approximate 95% interval of **[0.226431, 0.287120]**. On average it changed the address distribution by 0.6882 in total variation, yet retained only 0.01224 of the normalized squared response $\|M\bar v\|^2$. The weaker variant retained 0.47784 and performed even worse. Retained norm alone cannot diagnose the phase and direction errors.

### Broader tests and an attenuation correction

* **240 grid datasets.** AB scored 0.286368, BA 0.286478, one-third angles 0.235784, four AB pairs 0.448850, uncoupled 0.230389 and classical selection 0.176802. AB lost to selection on 240 of 240. Its excess over uncoupled was 0.055978 with interval [0.052862, 0.059095].
* **168 signed 10-dimensional datasets.** Seven populations with 24 seeds each used 16,384 rows, including zero to sixteen signals and phase-locked or independent neighboring pairs. The direct Walsh estimator scored 0.021246, uncoupled 0.022963, weak AB 0.025414, AB 0.041211 and multiscale 0.059913. Signed test H is exact on the grouped cells. This restricted family has fewer modes than a full ten-dimensional grid.
* **144 new grid datasets.** A simple correction divides the complex estimate by the known no-hop amplitude $c_0=\alpha_A\alpha_B$, with $|c_0|^2=0.426777$. This corrects one path only. Other paths and the untouched diagonal also contribute. The corrected screen and budgets use $S/|c_0|^2$. Median discovery shots rose from 286,710 to 683,665. Raw AB scored 0.286414, phase-only correction 0.267388, full correction 0.242806, corrected weak AB 0.231465, uncoupled 0.230404 and selection 0.176998. At the **same larger shot budget** the uncoupled circuit scored 0.227793, beating corrected AB by 0.015013 on average, interval [0.012973, 0.017053].

These tests used 552 distinct observation seeds. The 72-input comparison reuses a subset and contributes no extra independent data. The benchmark supports a conclusion about these choices, with no claim of minimax optimality or a universal ordering of estimators.

## 6. Circuit verification and elapsed time

The circuit computes an unequal-address enable flag. A Hadamard, a coin-controlled simultaneous permutation and a second Hadamard mark the negative eigenvalue of $Q_P$. A conditional phase applies $e^{-i\theta}$ to that sector. Undo the marking and, at the end, erase the enable flag. In the phase experiment only the signal arm receives these operations and the reflections. The $B$ matching is an increment, a controlled low-bit flip and a decrement. The generic state loader uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). Each terminal reflection undoes a loading circuit, phases zero and reloads.

A separate gate interpreter replayed 24 serialized OpenQASM 2 programs using 9 to 14 wires, checking the whole output state up to global phase, workspace cleanup and measurement laws. The largest absolute probability discrepancy was $2.09\times10^{-15}$ or less. Additional small end-to-end signed and grid fits ran via the gate interpreter. The full accuracy study sampled analytically evaluated circuit laws. No quantum processor was used.

### Host-side timing with instantaneous device replies

For the first input of each of the 12 grid groups, start with raw rows and end with a fitted model and 1,024 density queries. Each entry is a median across cases of five warm timings per case, randomized within each run. The host loads the records, writes in-memory OpenQASM, receives precomputed ideal count histograms, chooses candidates, generates the phase programs, decodes every shot and answers the queries. The cost of producing the replay histograms is excluded. Device execution, routing, communication and queue time are all set to zero. The two classical controls use compiled numerical routines. The Python circuit generator spends substantial time generating gate strings. These timings characterize the supplied implementation and cannot establish a hardware lower bound.

| Schedule | Classical selector | Direct Fourier | Circuit host only | Median shots | Median logical gate applications |
|---|---:|---:|---:|---:|---:|
| AB | 0.889 ms | 0.441 ms | 345.37 ms | 378,451 | 25.27 billion |
| Multiscale | 0.848 ms | 0.472 ms | 347.49 ms | 378,451 | 25.28 billion |

The logical totals multiply the actual instruction count in each generated program by its own shot count. A Toffoli or controlled phase counts once, with measurements excluded. Neither hardware-native gates nor elapsed chip time can be inferred from this number. The host alone was slower on all twelve cases for each schedule. On a separate five-signal signed example with 27 to 29 wires, 10,172 preparations and eleven measured repeats, AB took 0.856 ms for direct Walsh, 1.055 ms for the exact classical AB estimate and 45.10 ms for the circuit host. The corresponding multiscale times were 0.879, 17.21 and 46.69 ms.

### An independent scaling check

On a full grid with $N$ observations and empirical frequencies $p_x$, Parseval gives $S=D\sum_x p_x^2-1$. At most $N$ cells are occupied, so $NS\ge D-N$. When $D\ge2N$ this forces $NS\ge D/2$. With $\tau^2=\log D/N$, $L_*$ grows at least as $D/(2\log D)$ up to rounding. Consequently **the discovery stage alone requires $\Omega(D)$ shots** for this rule, even if no labels survive. The implemented generic loader emits $\Theta(D)$ gates per preparation. That gives $\Omega(D^2)$ logical work in this sparse full-grid regime, compared with $O(Nd+D\log D)$ for the direct classical transform and decoder. This is an operation count for the chosen circuit and budget, independent of Python timings. It does not constrain all possible readouts or specialized loaders.

## 7. What would change the conclusion?

A useful follow-up should first show that the **measured contraction** improves the density when evaluated exactly on held-out datasets, with an equally tuned classical estimator and the same access to observations. This test is inexpensive relative to circuit execution. Next check the complexity of sampling that contraction under alternative bit orderings and sparse input descriptions. A large inter-register rank on its own passes neither test here. The clearest experimental use of this design is the pulse-order check in Section 2. Its predicted signal would validate the implementation, while the density benchmark remains a separate test of computational advantage.
