# Repeated Droplet writes in changing address bases

**The repeated writes produced measurable interference and a small mean accuracy gain over dephasing. They did not establish a joint advantage in speed and Hellinger distance over classical inference.** On 576 fresh multivariate datasets the coherent law achieved mean H of 0.17546090. Retuned dephasing gave 0.17547688. A classical third-order calculation gave 0.17546238, statistically indistinguishable at this resolution. It ran in 11.91 ms including fitting and 1,024 queries. No quantum device was accessed.

![Comparison of repeated writes, angle scaling, readout error and runtime](rewrite_results.png)

These experiments use ordinary independent samples on a grid. An offline classical fit chooses all masks, pulse strengths and the initial density. Every circuit then runs without intermediate readout or feedback. All final addresses enter the estimate. There is no selection of a memory state, successful run or particular output. The ideal law, histogram estimates and CPU timings are separate measurements.

## 1. A circuit that changes the address between memory updates

Use $b$ bits per variable in $d$ dimensions, $B=2^b$ bins per axis and $D=B^d$ cells. The estimated density on a cell is $Dq_x$. With the self-dual convention $I_{1/2}=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$, the natural normalized real input is $s=\sqrt p$. The convention motivates the representation. The following penalty, change of basis and interaction are design choices.

The initial $p$ uses the preceding validation-selected pilot and translation-based gradient update. The pilot compares Fourier and cosine smoothers, counts and coarse grids, then compares spectral gains on the root. The update uses a step of 0.375 toward the normalized mean of four leave-one-quarter-out pilot roots. The exact steps are in model.py, turns.py and study.py. The omitted-group fits overlap.

For coordinate $i$ and neighbor $j=(i+1)\bmod d$, let $T_i$ be a reversible XOR from the most significant address bit of $j$ into the least significant bit of $i$. Use the normalized Walsh transform $W$ and the product cyclic Fourier transform $F$. The two frames for step $i$ are $W$ and $S_i=FT_i$. The shear preserves uniform density and is a single CNOT. Its inverse undoes the frame change after each write.

In a frame $U$ set $c=Us$ and $c_\ell=Us^{(-\ell)}$ for the four pilot roots. Use
$$
V_k=\tfrac34\sum_{\ell=1}^4|c_{\ell k}-\bar c_k|^2,\qquad
M_{ik}=\mathbf1\{k_i\ne 0,\ |c_k|^2\le V_k,\ V_k>10^{-22}\}.
$$
Keeping a root coefficient in the penalized fit $\|c-z\|^2+\sum_{z_k\ne0}V_k$ costs $V_k$, while dropping it costs $|c_k|^2$. This identifies unstable modes. We tag them for interaction and retain the full amplitude. Equalize energies and scatter over conjugate Fourier pairs so that the projections are real on real inputs. In the two frames use the respective masks to define
$$
P_i=W^\dagger M_i^W W,\qquad Q_i=S_i^\dagger M_i^S S_i.
$$
The $M$ symbols in these products denote diagonal binary matrices. In particular the two masks are fitted in their own frames.

Prepare $s$ on the address and one zero memory qubit per variable. The local Pauli matrices below act on memory. In chronological order for each $i$ apply
$$
U_i=\exp[-ia\,P_i\otimes Y_iX_j],
\qquad
V_i=\exp[-ib'\,Q_i\otimes Y_iZ_j].
$$
Here $b'$ denotes the second pulse angle. Each write has a spectrally controlled two-memory interaction. The register persists across the whole sequence. One lap uses $2d$ writes. The same pair is visited in two address bases and each neighbor is used again at the next step. The generators obey
$$
[P_i\otimes Y_iX_j,Q_i\otimes Y_iZ_j]=-i\{P_i,Q_i\}\otimes Y_j.
$$
This commutator alone cannot certify that the address projections fail to commute. We test that separately.

### What the changing frames actually break

A single write followed by a memory interaction and an inverse write in one fixed spectral frame preserves the probability of every label in that frame. Here the final Walsh probability vector changed by more than $10^{-10}$ in total variation on **474 of 576** fits. The old fixed-Walsh mechanism cannot reproduce that channel on those inputs. This test does not exclude coincidences in the final measured cell probabilities.

A second simplification arises without the XOR. For any coordinate, the projector selecting nonzero frequency is simply the complement of that coordinate's constant subspace in either frame. These support projectors commute with all masks in both bases. With the same global instability mask per basis, each fixed support sector sees only two projections and zeros. Two orthogonal projections can be simultaneously reduced to invariant blocks of dimension at most two, by pairing the principal vectors of their ranges.

We can falsify such a common reduction directly. In any two-dimensional block a commutator is traceless, so its square is a scalar by Cayley–Hamilton. A joint decomposition into blocks of size at most two requires
$$
[[P_i,Q_i]^2,Q_{i+1}]=0 \quad\text{for every }i.
$$
With the XOR, the maximum norm of this expression on $s$ exceeded $10^{-10}$ on **396 fits**. Without it the largest observed norm was $2.6\times10^{-17}$. The simpler test $\max_i\|[P_i,Q_i]s\|>10^{-10}$ passed on 404 fits. A zero witness on a particular input is inconclusive. Beating this algebraic simplification did not improve accuracy reliably. The unsheared circuit with the same angles gave slightly lower mean H, 0.17545556, with a paired interval spanning zero.

## 2. Where interference comes from

Write a generic pulse as
$$
I\otimes I+(\cos\theta-1)R\otimes I+\sin\theta\,R\otimes J,
\qquad J=-iG,
$$
where $R$ is its address projector and $G$ its memory Pauli product. $J$ is a signed permutation on computational memory words. On a given word the first branch stays and the second flips the known pattern $v$,
$$
v(U_i)=e_i\oplus e_j,\qquad v(V_i)=e_i .
$$
The two address operators are $C=I+(\cos\theta-1)R$ and $A=\sin\theta\,R$. For each binary history $h$, let $z_h$ be the chronologically ordered product of these operators on $s$, including the signs from $J$. The ending word is $y(h)=\bigoplus_{l:h_l=1} v_l$. The coherent and fully inter-write-dephased laws are exactly
$$
\boxed{q_x=\sum_y\left|\sum_{h:y(h)=y} z_h(x)\right|^2},
\qquad
\boxed{q_x^{\rm D}=\sum_h |z_h(x)|^2}.
$$
Two different histories interfere only when their final memory words agree. The first pair has independent flip patterns and therefore exactly zero coherent–dephased difference at equal angles. A short returning sequence is $U_i,V_i,V_j$, whose three flips XOR to zero. For two variables the two $U$ flips also coincide. For three variables the three $U$ flips form another closed path. The order of the projector products matters.

Dephasing can be implemented by copying bit $i$ to a fresh unused record after its write, except at the end. Starting at zero, each previous history specifies the incoming memory word. Bit $i$ always distinguishes a stay from a flip. Induction shows that one new record per boundary separates the full histories. No memory measurement or feedback is needed.

There is also an exact classical dephasing channel for one step on the address density matrix,
$$
\rho'=C\rho C^\dagger+A\rho A^\dagger
=(1-u)\rho+u(I-2R)\rho(I-2R),\qquad u=\sin^2(\theta/2).
$$
Drawing independent Bernoulli reflections therefore samples the dephased law. The tests use exact propagation by reflection histories or a density matrix. Dephasing removes every dependence on the signs of the angles.

### A cheap classical competitor derived from returning paths

For a single lap, let $B$ run over subsets of flipped writes. Define
$$
w_B=\sigma(B)\left(\prod_{l\in B}^{\leftarrow}\theta_l R_l\right)s,\qquad w_\varnothing=s,
$$
where the earliest write is rightmost and $\sigma(B)$ is the memory sign. Expanding the unitary and tracing memory gives the cellwise polynomial through degree three,
$$
q^{[3]}=s^2+\sum_l\theta_l^2\left[(R_ls)^2-s\odot R_ls\right]
+2\sum_{\substack{B<C,\ y(B)=y(C)\\ |B|+|C|\le3}}w_B\odot w_C .
$$
The last sum uses unordered distinct histories, including the empty one. The stay corrections inside a cross term start two powers later. There are no equal-ending histories of total degree one. At degree two and three only the pairs and triples described above contribute. In particular each neighboring triple contributes the empty-versus-three product and three singleton-versus-pair products. The number of these terms is linear in $d$ for a single lap. Projecting a vector costs $O(D\log D)$, giving **$O(dD\log D)$ arithmetic after fitting** for this classical approximation. It stores no quantum memory amplitudes.

The polynomial need not stay positive. Clip negative values and normalize. Only 24 of 576 fits needed a correction above $10^{-10}$ in negative mass. The largest was $3.82\times10^{-8}$. Halving both small angles reduced the raw residual by factors close to 16 in independent checks from two through six variables, as expected for a fourth-order remainder at fixed dimension. No uniform error claim is made for many laps.

The full coherent law is also exactly simulable with a real array of at most $2^dD$ entries. A pulse applies a masked transform to each occupied word and scatters it to the two destinations. Its total cost for $L$ pulses is $O(L2^dD\log D)$, or $O(LD^{1+1/b}\log D)$ on the explicit grid. This bound is polynomial in grid size and exponential in dimension. It is compatible with a possible polynomial speedup in other access models. Breaking the fixed-frame or two-dimensional-block reduction does not imply classical hardness.

## 3. Fresh multivariate benchmark

The primary endpoint is mean ordinary Hellinger distance including within-cell grid error,
$$
H(f,q)=\sqrt{1-\sqrt D\sum_x\sqrt{q_x}\int_{\text{cell }x}\sqrt{f(u)}\,du}.
$$
The six synthetic families are a curved ridge, a periodic chain, a beta mixture, a six-variable sinusoidal interaction with uniform proper marginals, a block distribution, and a bent conditional chain. The first uses 256 cells and the other five use 4,096. The block and six-way cases use analytic integration up to numerical precision. The others use eight scrambled Sobol integrations of $2^{19}$ points. The estimated quadrature standard error on the coherent–retuned difference was $3.6\times10^{-9}$.

Tune on 96 previous draws and use 48 new draws for each family at each of $n=4,096$ and $65,536$. One lap uses $(a,b')=(-0.7,0.8)/\sqrt d$. The separately tuned dephased angles are $(0.8,0.8)/\sqrt d$. The matched control records the memory at the coherent angles. Replacing the two Pauli products with $Y_i$ on single memories gives the independently tuned uncoupled control, $(0.7,0.5)/\sqrt d$. The two-basis classical baseline shrinks the starting root by 0.30 in the global Walsh instability subspace and 0.20 in the unsheared Fourier one, then squares and normalizes. The separately tuned sequential shrinker uses these new $P_i,Q_i$ with gains $(0.4375,0.5)/d$. The cubic proxy inherits the coherent angles without further optimization.

| Estimator | Mean H | Coherent minus estimator, millionths of H, nominal 95% interval |
|---|---:|---:|
| Repeated coherent writes | **0.17546090** | 0 |
| Matched dephasing | 0.17548104 | −20.13 [−28.47, −11.80] |
| Retuned dephasing | 0.17547688 | −15.97 [−24.81, −7.13] |
| Independently tuned uncoupled memories | 0.17547209 | −11.19 [−26.58, 4.20] |
| Previous one-frame memory register | 0.17547010 | −9.20 [−29.22, 10.82] |
| Earlier two-subspace estimator | 0.17546817 | −7.26 [−20.96, 6.43] |
| Classical two-basis shrinkage | 0.17547685 | −15.95 [−30.57, −1.32] |
| Classical sequential shrinkage | 0.17549588 | −34.98 [−55.29, −14.67] |
| Classical third-order approximation | **0.17546238** | **−1.48 [−6.41, 3.45]** |
| Starting gradient estimator | 0.17557135 | −110.44 [−143.09, −77.79] |

All intervals pair estimates on the same observations, weight family-by-size strata equally, and use a Welch approximation for the mean difference. They condition on these synthetic laws and settings. The diagnostic comparisons are exploratory with no multiple-testing correction. The cubic calculation was developed as an explanatory control after examining the primary results. The additional 288-draw growth test below uses fresh inputs.

**Three qualifications matter.**

- The coherent circuit beat retuned dephasing on 261 individual fits, tied within $10^{-12}$ on nine and lost on 306. Large improvements on the curved ridge and bent chain determined the mean. Omitting either individually makes the remaining interval cross zero. In the six-way interaction, dephasing won by 15.13 millionths [7.22, 23.04].
- At 4,096 observations the difference was −30.46 millionths [−48.05, −12.87]. At 65,536 observations it was −1.49 [−3.30, 0.33]. The evidence weakens as data become plentiful.
- Mean squared H was 0.04927350 for coherence, 0.04928267 for retuned dephasing and 0.04926132 for two-basis classical shrinkage. Squaring before averaging places more weight on high-error cases and reverses the ranking against that classical baseline.

Reversing the write order changed the output by more than $10^{-10}$ in H on 556 fits. Dephasing at the same angles changed it on 559. The sign flip $a\mapsto-a$ also changed 556 outputs. Reversing $b'$ leaves the coherent law invariant because every return to a common word differs by an even number of single-bit flips. The matched dephased law is invariant under either sign change. These are useful mechanism checks even where learning quality does not improve.

## 4. Does more depth help?

On the primary benchmark the mean H after the first two writes was 0.17550183, falling to 0.17546090 after a full lap. A second lap at unchanged angles worsened H to 0.17580359. Dividing angles by $\sqrt{2}$ for two laps gave 0.17553051.

For $r$ laps of a fixed sequence, coherent amplitudes can accumulate linearly. With angles $\theta_l/r$, the product formula gives
$$
\left(\prod_l^{\leftarrow}\exp[-i\theta_l H_l/r]\right)^r
\longrightarrow \exp[-i\sum_l\theta_l H_l].
$$
By contrast the probability of a dephased reflection is $\sin^2(\theta_l/2)$. Scaling angles by $1/\sqrt r$ keeps its cumulative leading probability finite. Scaling by $1/r$ makes the corresponding total approach zero. These are different physical controls. We report both equal angles and separate schedules.

### Identical inputs at every depth

For an additional 192 fits on 64 cells in three dimensions we used two exact binned laws. One combines a sinusoid and a signed three-way Walsh interaction with uniform proper marginals. The other is a rough chain with a fixed random perturbation. Both have known cell probabilities. The sample sizes are 256 and 1,024. At a given depth all estimators see the same data. The one-lap angles transfer from the main calibration.

| Writes | Coherent, angles divided by $\sqrt r$ | Coherent, angles divided by $r$ | Dephased, angles divided by $\sqrt r$ |
|---:|---:|---:|---:|
| 6 | 0.113629 | 0.113629 | 0.114963 |
| 12 | 0.117333 | 0.114376 | 0.114906 |
| 24 | 0.129316 | 0.114786 | 0.114880 |
| 48 | 0.150646 | 0.114968 | 0.114867 |
| 96 | 0.160380 | 0.115050 | 0.114861 |

The fixed-total-angle schedule stabilized the deeper circuits. It still gave worse mean H at 96 writes than at six on these identical inputs. The difference was +0.001421 [0.000908, 0.001933]. This comparison holds the fitted data and statistical resolution fixed.

### New draws with depth growing alongside sample size

We then fixed the coherent $1/r$ and dephased $1/\sqrt r$ schedules and tested an independent 288 draws across the same two small-grid families. The dephased base angles were calibrated on the original six-family study. There was no new optimization at each depth.

| Observations | Writes | Coherent | Dephased | Classical cubic, one lap | Classical two-basis | Exact coherent simulation, ms |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 6 | 0.160701 | 0.162755 | 0.161772 | 0.163317 | 1.83 |
| 1,024 | 24 | 0.067276 | 0.067295 | 0.067366 | 0.067835 | 2.39 |
| 4,096 | 96 | 0.032489 | 0.032496 | 0.032496 | 0.032481 | 4.34 |

The pooled coherent mean was 0.08682192, beating the dephased schedule by 0.00069312 [0.00041882, 0.00096741] and the one-lap cubic proxy by 0.00038950 [0.00024988, 0.00052912]. Most of the gain occurred at **six** writes. Across all three sizes the coherent difference versus simply using one lap was −0.00005397 [−0.00011140, 0.00000347]. Declining error across the rows also reflects more observations.

At 4,096 observations, the 96-write version beat one lap on the same data by 0.00006311 [0.00002551, 0.00010070]. At this point its differences from dephasing, the cubic proxy and classical two-basis shrinkage all had intervals crossing zero. It cost more CPU time to simulate than any of the 1.88 ms single-lap, 2.05 ms cubic or 1.69 ms two-basis alternatives. Timing here uses only two workloads per size.

## 5. Runtime and readout

Each main workload starts from the observation array and ends with 1,024 continuous density evaluations. Take one fixed draw from each of the 12 strata. Randomize method order, discard one warm-up, then take the median of seven measurements per workload. The table gives the median of those medians with numerical libraries set to one thread. Generating data, offline angle search and scoring against truth are outside the timed loop.

| Path | CPU milliseconds |
|---|---:|
| Classical two-basis shrinkage | 9.65 |
| Previous two-subspace law evaluated classically | 10.07 |
| Classical sequential shrinkage | 10.64 |
| Classical cubic approximation | 11.91 |
| Exact coherent state simulation | 15.90 |
| Exact dephased reflection enumeration | 31.96 |
| Coherent host, generate elementary gates | 20.52 |
| Dephased host, generate elementary gates | 20.48 |
| Coherent host, bind parameters on a cached template | 10.26 |

Both host routes receive an already available histogram. They include fitting, gate construction or parameter binding, histogram normalization and queries. They charge **zero** for transfer, native routing, hardware execution, device readout and networking. The cached template leaves a small hypothetical time margin versus the cubic method, about 1.65 ms by the difference of medians. It is already slower than the two-basis baseline by the same comparison. None of these are measured quantum runtimes or universal speed bounds. Dephased simulation cost depends on the implementation. A single dephased sample can use random reflections without enumerating histories.

For each shot budget we averaged the H of six independent multinomial histograms per fit. Every shot counts. Negative results here apply to ordinary histogram readout for arbitrarily queryable densities. They do not rule out dedicated measurements of a single functional.

| Shots per cell | Coherent H | Retuned dephased H | Coherent minus exact classical cubic, millionths |
|---:|---:|---:|---:|
| 4,096 | 0.17571489 | 0.17573228 | +252.51 |
| 16,384 | 0.17552995 | 0.17554573 | +67.57 |
| 65,536 | 0.17547931 | 0.17549517 | +16.93 |
| Exact probabilities | 0.17546090 | 0.17547688 | −1.48 |

At 65,536 shots per cell, or **268,435,456 shots** on a 4,096-cell grid, the coherent excess over the cubic approximation was 16.93 millionths [11.86, 22.01]. A six-way grid still requires the original classical fit and repeated state preparation. In the smaller 64-cell growth study the coherent benefit over the cubic approximation survived at 16,384 shots per cell, but the difference from the exact single-lap law was inconclusive.

### Hardware workload and an interference experiment

We use Gray-code multiplexed rotations for state loading and masks, following [Möttönen et al., Transformation of quantum states using uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). In each frame, conjugating the conditional $R_y(2\theta)$ on memory $i$ by a CNOT from $j$ inserts $Z_j$. Two Hadamards on $j$ convert that to $X_j$. For the alternating circuit, $m=\log_2 D$, and $L$ even writes beginning with Walsh, the logical CNOT count of our compiler is
$$
D-2+L(D+2)+\tfrac L2[2+6d\lfloor b/2\rfloor]+(L-1)\mathbf1_{\rm dephased}.
$$
There are also controlled phase rotations, Hadamards and one-qubit rotations. The logical coherent width is $m+d$ and the recorded control adds $L-1$ wires. Counts exclude hardware routing and fault tolerance. The primary timed workloads had a median 73,154 elementary gates per shot. At 16,384 shots per cell the median total was approximately $4.91\times10^{12}$ elementary operations.

The archive contains 14 OpenQASM 2 programs. The small and three-memory programs were checked against explicit path sums and serialized-gate simulation. The 96-write coherent example uses nine qubits and 14,605 gates. Its maximum probability discrepancy was $6.2\times10^{-15}$. The 104-wire dephased program was checked independently by contracting the serialized unitary segments and tracing the spent records. Its maximum discrepancy was $1.64\times10^{-14}$. This calculation kept all record branches and used no physical device.

For a practical **sign test**, use the two six-qubit programs small_minus and small_plus. The observation set and angles were chosen for visible contrast outside the accuracy benchmark. The two circuits differ in the sign of the Walsh write angle, with $(a,b')=(\pm2.4,1.6)$. Count the event $x\in\{2,3,4,6,8,10,12,13\}$ among **all** shots. Use address qubit zero as the least significant bit.

| Program | Predicted fraction |
|---|---:|
| Negative Walsh angle | 0.592728 |
| Positive Walsh angle | 0.465105 |
| Negative angle with records | 0.529531 |
| Positive angle with records | 0.529531 |

The predicted difference is 12.76 percentage points in the coherent pair and zero after dephasing. Each coherent circuit has the same 114 CNOTs and eight controlled phases. At 4,096 shots per arm the ideal sampling standard error of the coherent difference is about 0.011. Interleave signs, fix the event in advance and track drift and sign-dependent control errors. The sign test probes interference. The density-estimation claim still requires a timed statistical benchmark.

**Conclusion.** The change of frame eliminates specific classical reductions. A large fraction of the observed statistical benefit remains accessible through short returning paths. On the principal benchmark the classical cubic calculation matched the coherent accuracy within statistical resolution, and finite readout favored the classical calculation. The small-grid growth result is positive evidence for a useful regularizer. A working quantum speed advantage remains unverified.
