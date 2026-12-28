# How many correlations does a Droplet estimator need?

**A cycle of $L+1$ interacting density registers produces a fourth-order response that can require all $L+1$ copies.** For a constructed family, even all reduced states on fewer than half the variables miss the response sign. Across a specified balanced split, the response has $2^{d/4}$ equal nonzero singular values.

The computational result is more restrictive. The entire measured law can be calculated from one small Gram matrix and its powers. On 576 fresh datasets, mean Hellinger distance improved over the earlier cubic estimator. The difference from tuned dephasing was inconclusive, and a classical estimator using the same matrix did slightly better. On a separate 192-dataset test of high-order dependence, the circuit beat tuned dephasing but lost to classical spectral shrinkage. No quantum hardware was timed.

![Correlation rank, response size, paired Hellinger differences and CPU time](many_body_results.png)

## 1. From root geometry to an interaction

Fit a histogram with $D=2^{bd}$ cells on the unit cube from ordinary independent observations in $d$ dimensions. The initial mass vector $p$ is the same classically fitted starting law as in the earlier cancellation experiment. Write $p_{ab}=X_{ab}^2$ with $X\geq0$, $\|X\|_F=1$. Block A is the first $\lfloor d/2\rfloor$ coordinates carried by the low address bits. Block B contains the rest. Set

$$
 \rho=XX^\top,\qquad \mu_L=\operatorname{tr}\rho^L,\qquad
 G_L=\rho^{L-1}X-\mu_L X,\qquad F_L=X\odot G_L .
$$

On the unit sphere of roots the tangential gradient of $\mu_L$ is $2L G_L$. Indeed the ambient gradient is $2L\rho^{L-1}X$ and its component along $X$ is $2L\mu_L X$. The signed response moves the spectrum of the correlations between A and B. Its sign controls whether the moment increases or decreases initially. The self-dual ignorance convention gives $2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q)$. This motivates the root sphere. The split, spectral moment and pulse sequence are design choices. The ignorance convention alone does not determine them.

### Physical registers and pulses

Prepare $L+1$ independent registers with amplitudes $X_{ab}$ using the same fitted angles. No unknown input state is cloned. Let $T$ exchange all of copies 1 and 2. Let $V$ cyclically permute the A blocks of copies 2 through $L+1$. For $L>2$ introduce a selector in $|+\rangle$ and define

$$
 S=|1\rangle\langle0|\otimes V+|0\rangle\langle1|\otimes V^\dagger,
 \qquad P=(I-T)/2,\quad Q=(I-S)/2 .
$$

For $L=2$, $S$ is simply a swap of the two A blocks. Both $T$ and $S$ are Hermitian involutions. Their negative eigenspaces therefore give genuine projectors. One flag, two Hadamards and a controlled permutation select each such subspace coherently. For the controlled $S$, apply $V^\dagger$ conditional on the selector, flip the selector conditional on the flag, then apply $V$ conditional on the selector. A cycle uses a chain of controlled swaps. The underlying method is related to [controlled-SWAP measurements of nonlinear state functionals](https://arxiv.org/abs/quant-ph/0203016).

With two memory qubits initialized to zero, use the elementary Hermitian terms

$$
 H_X(R)=R\otimes Y_i X_j,\qquad H_Z(R)=R\otimes Y_i Z_j,
 \quad R\in\{P,Q\}.
$$

The Pauli $X_j$ acts on memory and is distinct from the root matrix. A pulse is $\exp(-itH)$. Form $C_R(t)$ from $+H_X,+H_Z,-H_X,-H_Z$ in chronological order. Define $A=C_P(t)^\sigma$, $B=C_Q(-t)$, where $\sigma=\pm1$. Execute $A,B,A^{-1},B^{-1}$ in that order. An inverse reverses pulse order and negates every angle.

Each inner loop is $I+2t^2R\otimes(-iY_j)+O(t^3)$. Commuting the two second-order generators gives

$$
 U=B^{-1}A^{-1}BA=I+4\sigma t^4[P,Q]\otimes I+O(t^5).
$$

Thus the **full** sixteen-pulse unitary cancels degrees one, two and three. This uses the principle behind [commutator product formulas](https://arxiv.org/abs/1211.4945). For the prescribed input $v$, including the selector but excluding memory, $Tv=v$. Hence $4[P,Q]v=TSv-Sv$. Contracting the other copies and selector against their initial state gives $\rho^{L-1}X$ and $\mu_L X$, respectively. In index notation each contracted A link contributes $\sum_b X_{ab}X_{a'b}=\rho_{aa'}$. A closed cycle gives the trace and an open chain ends in $X$. Either cycle orientation gives the same contraction. Measuring only copy 1 gives

$$
 \boxed{q=p+2\sigma t^4 F_L+O(t^6)} .
$$

The full sequence has an exact shortcut for the measured marginal. The first loop fixes the input, and the last acts entirely on discarded registers. The distributed programs use the middle eight pulses. This preserves the measured law. The shortened joint unitary need not have the full cancellation property.

## 2. Exact output at every angle

Put $u=\sin^2t$, $M=p_Ap_B^\top$, and $c=2\sigma(1-u)u^2(1-3u)$. Then

$$
 \boxed{q=(1-u^4)p+u^4M+c F_L.}
$$

Here $p_A,p_B$ are classical marginals. This is the entire probability law, including the interference and incoherent mixing terms. It implies $\sum F_L=0$, a vanishing response on product roots and zero orientation contrast at $u=1/3$. At the fitted $u=1/4,\sigma=-1$, $u^4=1/256$ and $c=-3/128$.

**Derivation.** Let $J=-iY_iX_j,\ K=-iY_iZ_j,\ N=KJ$ and $e=|00\rangle$. Multiplication in the real four-dimensional memory gives

$$
 C(t)=(1-2u^2)I+2\cos t\sin^3t(J-K)+2(1-u)u N.
$$

Write $A_0=C(t)^\sigma,\ B_0=C(-t)$. Separating the identity and permutation parts of the two active controlled loops gives the state

$$
 v\otimes a+Sv\otimes b+TSv\otimes f,
\quad
 a=(I+B_0)e/2,\quad w=(I-B_0)e/2,\quad
 b=(I+A_0^{-1})w/2,\quad f=(I-A_0^{-1})w/2.
$$

Orthogonality gives $a\cdot w=b\cdot f=0$, $b+f=w$, $\|f\|^2=u^4$ and $2a\cdot f=c$. The diagonal laws are $p,p,M$. The cross terms with $v$ combine to $cF_L$. This also proves the even dependence on $t$ for the measured probabilities.

**Dephased controls.** Copy both memory bits to fresh records between inner loops. Tracing the records gives a classical choice of identity or permutation with permutation probability $u^2$ per loop, since every diagonal entry of $C(t)$ is $1-2u^2$. Only when both active permutations occur does copy 1 change its marginal. The block control is exactly $(1-u^4)p+u^4M$. It equals the mean of opposite orientations and isolates the signed term.

Recording the first memory bit after each elementary pulse distinguishes all flips. Each pulse gives a permutation with probability $\sin^2(t/2)$. The odd-parity probability after four pulses is $(1-\cos^4 t)/2=u-u^2/2$. This control mixes with $M$ at weight $(u-u^2/2)^2$. At the learned angle this weight is 0.04785, versus 0.00391 for block records. That mismatch explains why comparison only to elementary-pulse dephasing is misleading. Both controls can attain the independently calibrated weight 0.003 at different angles.

No record controls another gate. Every final address is counted. The pilot, circuit parameters and signs are entirely specified before execution.

## 3. Three different correlation requirements

### A lower bound on the number of input copies

Consider fixed operations acting on copies of an unknown root state, with arbitrary data-independent ancillas and final measurement. Embed the diagonal root with entries $\sqrt z,\sqrt z,\sqrt{1-2z}$ in blocks of size at least three. For $0<z<1/2$ the first diagonal outcome has probability

$$
 q_{00}=z+u^4(z^2-z)+c\{z^L-z[2z^L+(1-2z)^L]\}.
$$

Its degree-$L+1$ coefficient is $-c(2+(-2)^L)$, nonzero for $L\ge2$ and $c\ne0$. Any event on $m$ input copies is a fixed quadratic form on the $m$-fold root. On this curve it is

$$
 A_m(z)+\sqrt{z(1-2z)} B_{m-1}(z)
$$

with polynomial degrees at most the indicated subscripts. If this expression is a polynomial, $B$ must vanish. Otherwise squaring the isolated radical gives odd multiplicity at zero on one side and even multiplicity on the other. Thus $m\ge L+1$. The circuit saturates this bound for exact universal implementation. The leading coefficient by itself also has this degree as a function of the input.

This theorem covers fixed measurements given copies. A processor with the original observations, a description of $X$, data-dependent gates, or a state-preparation oracle has different access. The bound says nothing by itself about classical time, or about approximate simulation.

### A family invisible to low-order reductions

Take $d=2k$ binary coordinates, $k$ even, and split them evenly. In each half let the first $h=k/2$ bits supply a parity and let the remaining strings be $a',b'$. Put $r=2^k,\ R=2^{k-h}$ and

$$
 C_{ab}=(-1)^{\operatorname{parity}(a_{1:h})+\operatorname{parity}(b_{1:h})+a'\cdot b'},
\qquad
 X_\pm=(\sqrt{1-v}\,\mathbf1\mathbf1^\top\ \pm\sqrt v\,C)/r,\quad 0<v<1/2 .
$$

The laws are $p_\pm=(1\pm2\sqrt{v(1-v)}C)/r^2$ entry by entry. Dropping any of the $2h$ parity bits kills the signed cross term, including in the quantum reduced density matrix, because the uniform and alternating single-bit states are orthogonal. Hence every reduction on fewer than $d/2$ variables is identical for the two signs. The response below reverses sign. At $d=12$, all 792 five-variable quantum reductions agreed within $1.1\times10^{-17}$.

### A growing rank even at fixed relative precision

The matrix $C/r$ is a parity outer product times a normalized Hadamard factor. Its nonzero singular values are $1/\sqrt R$ with multiplicity $R$, and its row and column sums vanish. The root therefore has squared singular values $1-v$ and $v/R$ repeated $R$ times. Substitution gives

$$
 F_{L,\pm}=\mp\frac{C}{r^2}\sqrt{v(1-v)}(1-2v)
 \left[(1-v)^{L-1}-(v/R)^{L-1}\right].
$$

This response has $R=2^{d/4}$ equal nonzero singular values. Retaining relative Frobenius error at most $\epsilon$ requires rank at least $(1-\epsilon^2)R$ across this split. The same rank statement holds for the signed contrast of the two circuit orientations. It is a statement about this matrix representation. The sign pattern itself is compact and a different ordering can simplify tensor contraction.

## 4. Why a growing rank can become difficult to read

For eigenvalues $\lambda_i$ of $\rho$, Cauchy–Schwarz gives

$$
 \|F_L\|_1\le\|G_L\|_F
 =\sqrt{\operatorname{tr}\rho^{2L-1}-\mu_L^2}
 =\sqrt{\operatorname{Var}_{i\sim\lambda}(\lambda_i^{L-1})}.
$$

The last quantity is at most $\lambda_{\max}^{L-1}/2$ by the variance bound for a bounded variable. It is also at most $1/\sqrt{2L-1}$ uniformly. To see this, discard positive cross terms in $\mu_L^2$ and bound the variance by $\sum_i\lambda_i\lambda_i^{2L-2}(1-\lambda_i)\le\max_{x\in[0,1]} x^{2L-2}(1-x)$.

The exact total variation from the block control is $|c|\,\|F_L\|_1/2$. Thus an estimate obtained by dropping the signed term eventually reaches any fixed absolute tolerance. This is a direct limitation of this design.

| Binary variables | Cycle $L$ | Response rank | $\|F_L\|_1$, $v=0.2$ | $\|F_L\|_1$, $v=1/(2L)$ |
|---:|---:|---:|---:|---:|
| 4 | 3 | 2 | 0.15120 | 0.17081 |
| 8 | 5 | 4 | 0.09830 | 0.15746 |
| 12 | 7 | 8 | 0.06291 | 0.14151 |
| 16 | 9 | 16 | 0.04027 | 0.12889 |
| 20 | 11 | 32 | 0.02577 | 0.11892 |

These are exact population examples checked numerically. The second sequence approaches independence and loses signal only as $L^{-1/2}$. For the first sequence, $\lambda_{\max}=0.8$ and loss of contrast is exponential. The fitted samples below need not have these same spectra.

## 5. Paired tests of density estimation

### Protocol and controls

The starting law uses a held-out selection among spectral and histogram pilots, root spectral gains, a refit and a fixed tangential step using four omitted-quarter pilots. For the cycle choose $L=1+\lfloor d/2\rfloor$. This makes the largest test a cycle on seven of eight registers. All estimators have the same access to the observations. There is no quantum random-access memory assumption.

Calibration used 96 earlier datasets, eight in each population and sample-size stratum. Minimizing average Hellinger distance on this development set selected $t=\pi/6$, $\sigma=-1$, and a separately optimized dephasing weight of 0.003. The classical hybrid uses

$$
 q_{\rm hybrid}=(1-\beta)\frac{(X+\eta G_L)^{\odot2}}{\|X+\eta G_L\|_F^2}+\beta M.
$$

Its calibration gave $\eta=-0.0075,\ \beta=0.0035$. This comparator tests the statistical value of coupling the signed step and the mixing weight through a single pulse angle. The exact classical contraction reproduces the circuit itself. Other controls include classical Walsh and Fourier shrinkage, the earlier cubic expansion of repeated writes, and a validation-selected histogram or spectral estimator. The earlier cubic baseline uses different interactions. The third-order truncation of the present circuit gives the starting law.

An initial fixed three-copy study used 576 ordinary and 192 high-order draws. After deriving the growing cycle, we repeated **all** comparisons on a disjoint 576 plus 192 draws. Main results below refer exclusively to this second set. The families are familiar from calibration, so this measures new-sample performance on a specified suite. The high-order families were excluded from calibration. The three-copy arm on the second set allows a paired comparison.

Each ordinary family has 48 independent samples at each of $n=4096$ and $65536$. The two-dimensional curved ridge has 256 cells. The other five laws use 4,096 cells. For the stress test use the binary sign law of Section 3 with $v=0.2$, both signs balanced, 32 samples at each size for each of $d=4,8,12$. Jitter uniformly inside cells, making these continuous piecewise-constant densities.

The primary score is the ordinary Hellinger distance, including within-cell bias,

$$
 H(f,q)=\sqrt{1-\sqrt D\sum_j\sqrt{q_j}\int_{\mathrm{cell}\ j}\sqrt{f(x)}\,dx}.
$$

Blocks and stress scores are exact. The six-way sinusoid uses a converged Fourier integral. Other integrals use eight scrambled Sobol replicates with $2^{19}$ points each. The replicate standard error of the pooled coherent-minus-hybrid comparison was $3.1\times10^{-9}$. Reported 95% intervals are nominal paired intervals with variance estimated within each stratum and Welch degrees of freedom. They exclude tuning uncertainty and do not adjust for multiple comparisons.

### Results

| Estimator | Six families, mean H | High-order tests, mean H |
|---|---:|---:|
| Starting law | 0.17562736 | 0.03344812 |
| Fixed three copies | 0.17543394 | 0.03322618 |
| **Growing coherent cycle** | **0.17542712** | **0.03277447** |
| Opposite orientation | 0.17551050 | 0.03291285 |
| Same angle, record every pulse | 0.17974756 | 0.03549655 |
| Same angle, record between blocks | 0.17543606 | 0.03274263 |
| Independently tuned dephasing | 0.17543053 | 0.03287830 |
| Classical hybrid | **0.17542260** | 0.03280970 |
| Classical two-basis shrinkage | 0.17549613 | **0.02987591** |
| Earlier classical cubic | 0.17548740 | 0.03096409 |
| Simple validation selector | 0.17671174 | 0.03637072 |

| Coherent minus comparator, in millionths of H | Six families, 95% interval | High-order tests, 95% interval |
|---|---:|---:|
| Three copies | −6.83 [−7.10, −6.55] | −451.71 [−471.33, −432.09] |
| Matched block records | −8.94 [−20.94, 3.06] | +31.84 [−30.09, 93.77] |
| Tuned dephasing | −3.42 [−13.33, 6.50] | −103.83 [−153.39, −54.26] |
| Classical hybrid | +4.51 [1.04, 7.98] | −35.23 [−52.71, −17.74] |
| Classical shrinkage | −69.02 [−106.85, −31.19] | +2,898.56 [2,641.22, 3,155.90] |
| Earlier cubic | −60.28 [−100.73, −19.83] | +1,810.38 [1,636.14, 1,984.62] |

Negative favors the circuit. The cycle improved over three copies on both suites. Neither suite resolved a benefit from the signed term alone relative to matched block records. On the ordinary suite the circuit beat tuned dephasing in 271 fits and lost in 305. Against the hybrid the corresponding counts were 258 and 318. The small average gains over the starting law were concentrated at the smaller sample size. At $n=65536$ the ordinary starting law was better by 39.92 millionths [23.84, 56.01].

Mean squared Hellinger distance on the ordinary suite was 0.04925394 for the cycle, 0.04924966 for tuned dephasing and 0.04925145 for the hybrid. On the stress suite, per-pulse recording had the smallest mean square among the controls shown, 0.00163839, despite a worse mean distance. The endpoint matters.

| Family | Growing cycle | Tuned dephasing | Hybrid | Classical shrinkage | Median rank for 99% of response energy |
|---|---:|---:|---:|---:|---:|
| Curved ridge | 0.05247443 | 0.05247499 | 0.05246800 | 0.05205856 | 4 |
| Periodic chain | 0.12552607 | 0.12549571 | 0.12551310 | 0.12528927 | 4 |
| Beta mixture | 0.20623130 | 0.20616986 | 0.20621042 | 0.20652253 | 4 |
| Six-way sinusoid | 0.20291524 | 0.20297679 | 0.20293635 | 0.20286899 | 3 |
| Blocks | 0.02775811 | 0.02783243 | 0.02776382 | 0.02858526 | 4 |
| Bent conditional chain | 0.43765755 | 0.43763342 | 0.43764393 | 0.43765220 | 7 |
| Four-bit sign | 0.00916253 | 0.00939730 | 0.00920188 | 0.00828800 | 2 |
| Eight-bit sign | 0.02565928 | 0.02560954 | 0.02564081 | 0.02250418 | 4.5 |
| Twelve-bit sign | 0.06350160 | 0.06362805 | 0.06358641 | 0.05883556 | 19.5 |

On ordinary fits the median numerical rank of $F_L$ was 64 at relative threshold $10^{-10}$, yet median rank four captured 99% of its squared singular values. That is 10% relative Frobenius error. It need not imply 10% accuracy in Hellinger risk.

## 6. Classical execution and hardware resources

For an $r\times s$ root with $r\le s,\ D=rs$, form $XX^\top$, take a matrix power by squaring, and multiply once more by $X$. The full probability law costs $O(Dr+r^3\log L)$ arithmetic and $O(D+r^2)$ storage after fitting. The explicit grid remains exponential in dimension. No joint tensor of $L+1$ copies is needed. A separate implementation by singular-value decomposition agreed within $2.8\times10^{-17}$ per cell on the 768 growing-cycle fits.

Timing starts with raw observations and ends after 1,024 density queries. We used one numerical library thread, randomized method order, one warm-up and seven timed repetitions per workload. These are medians of the workload medians across 12 ordinary and six stress strata. Truth scoring, data generation and development calibration are outside the timed work.

| Computation | Ordinary CPU ms | Stress CPU ms |
|---|---:|---:|
| Simple selector | 0.78 | 1.37 |
| Starting law | 8.79 | 9.58 |
| Exact classical evaluation of circuit | 8.85 | 9.99 |
| Classical dephased mixture | 8.89 | 9.63 |
| Classical hybrid | 8.92 | 9.53 |
| Two-basis shrinkage | 9.86 | 9.77 |
| Earlier cubic | 12.18 | 12.16 |
| Cached circuit host | 9.02 | 9.62 |
| Host constructing all gates | 11.71 | 9.72 |
| Host constructing recorded gates | 11.74 | 10.00 |

Host estimates include the pilot, angles or gates, normalization of an already available count array and queries. They assign zero time to device execution, transfer and readout. Small differences among methods sharing the same pilot are sensitive to timing variation. The circuit was never run on a quantum processor.

For $m=\log_2 D$ address bits and $k$ A bits, the reduced coherent circuit with $L\ge3$ uses $(L+1)m+4$ qubits. With six CNOTs per Toffoli its CNOT-equivalent count is $(L+1)(D-2)+16m+32(L-1)k+34$ per shot. For $L=2$ the count is $3(D-2)+16(m+k)+32$ on $3m+3$ qubits. The largest stress task needs 100 logical qubits and 34,130 CNOT-equivalents per shot before routing, noise mitigation or error correction.

### Finite readout

Each density histogram averages over six independent multinomial replications at each shot budget. We report the mean of the six distances. No outcome filtering or feedback is used.

| Shots per cell | Ordinary coherent H | Ordinary tuned dephasing H | Stress coherent H |
|---:|---:|---:|---:|
| 16 | 0.20868193 | 0.20862999 | 0.10805842 |
| 256 | 0.17862837 | 0.17862487 | 0.04302438 |
| 4,096 | 0.17566378 | 0.17566667 | 0.03384867 |
| 65,536 | 0.17544195 | 0.17544564 | 0.03284650 |

Even at 65,536 shots per cell, the ordinary circuit exceeded the exact classical hybrid by 19.34 millionths [15.89, 22.80]. This budget is 268,435,456 shots for a 4,096-cell histogram. Estimating a single chosen event has different requirements.

## 7. A smaller physical test

Use the two five-copy programs with opposite orientations. They require 14 qubits and 172 logical CNOT-equivalents per coherent shot. The four input probabilities are $(0.45,0.05,0.05,0.45)$. Count addresses 00 and 11 and divide by **all** shots. The setting $u=(3+\sqrt3)/6$ increases contrast for this test. The primary estimator uses $u=1/4$.

| Event probability | Minus orientation | Plus orientation |
|---|---:|---:|
| Coherent | 0.723523 | 0.766962 |
| Block records | 0.745242 | 0.745242 |
| Every-pulse records | 0.808732 | 0.808732 |

The ideal contrast is 4.34 percentage points. A device test should randomize the program order before taking data and compare this difference with the two recorded controls. Noise can alter each control differently. The separate 20-qubit example has a rank-three input, which probes the distinction between a two-cycle and a three-cycle. An observed contrast would test the mechanism. A speed claim would require actual end-to-end hardware times.

The release includes 20 OpenQASM 2.0 programs. The independent parser and simulator also checked 144 three-copy and 36 growing-copy parameter combinations, including full and reduced programs. The worst cell error in those checks was $6.3\times10^{-15}$. Direct Taylor multiplication on a three-copy joint state gave residual below $10^{-16}$ through degree three and fourth-order density formula error below $2.5\times10^{-16}$.

**Conclusion.** This family meets exact requirements on copy count, correlation order and separation rank. It also illustrates their limits. Its interaction contracts to a power of a single matrix, and its signed contribution shrinks with cycle length. The exact classical formula gives the same Hellinger distance without sampling noise. A new design would need to overcome both limitations before the cost of a larger device could be justified.
