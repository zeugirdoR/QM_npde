# Cancelling low-order responses in interacting Droplets

**A nested sequence of 16 pulses per selected memory pair cancels the first three orders of the entire unitary. Its density generally changes at fourth order. An equal mixture of opposite orientations cancels every density term through seventh order. Neither estimator beat the retuned dephased control and the previous classical cubic estimator in both mean Hellinger distance and runtime.**

The evidence is from simulated circuits, exact classical calculations, finite-shot simulation and measured CPU times. There was no hardware run. All masks and angles are determined before execution. No intermediate outcome controls a later operation. All final addresses count, including on the recorded and randomized circuits.

![Cancellation, paired Hellinger results and CPU time](cancellation_results.png)

## 1. Fix the statistical input before taking an expansion

The input is an ordinary sample of points in the unit cube, with $b$ address bits per coordinate and $D=2^{bd}$ cells. Start from the same classically fitted law $p$ as in the repeated-write experiment. Its normalized root is $s=\sqrt p$. This is the amplitude associated with the self-dual ignorance convention $2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$. Ignorance motivates the root geometry. The pulse sequence and mask rule are engineering choices.

The starting law uses a validation-selected histogram or spectral pilot, spectral gains on the root, and a translation-based gradient step of size 0.375. Four omitted-quarter pilot roots give a normalized mean $s_*$. For each frame $U$ the scatter of the four transformed pilot roots $c_\ell$ is $V_k=(3/4)\sum_\ell|c_{\ell k}-\bar c_k|^2$. A mode is flagged for coordinate $i$ when $k_i\ne0$, $|(Us)_k|^2\le V_k$ and $V_k>10^{-22}$. This compares the squared cost of removing a coefficient with an instability penalty for retaining it. All amplitudes enter the circuit. We use the scatter as a proxy, with no unbiasedness assumption.

For neighbor $j=(i+1)\bmod d$, take $W$ to be the normalized Walsh transform and $S_i=FT_i$ the product cyclic Fourier transform after a reversible XOR from the most significant bit of $j$ to the least significant bit of $i$. Write
$$
P_i=W^\dagger M_i^W W,\qquad Q_i=S_i^\dagger M_i^S S_i.
$$
The $M$ are the diagonal flags just defined. Fourier energies and scatters are paired at conjugate frequencies. This makes both projections real. The two projections need not commute.

Rank ring edges by $\|P_i s\|^2+\|Q_i s\|^2$. Use the top $K=\min(3,d)$, then process them in increasing index order. The three-edge cap makes exact dephased comparison affordable. Every projected mode is multivariate. We also ran the coherent nested circuit on all $d$ edges. Choose the orientation
$$
\sigma_i=\operatorname{sign}\langle s_*-s,[P_i,Q_i]s\rangle
$$
with ties assigned $+1$. This maximizes the projected first change in affinity with the omitted-group target when the root stays positive. It is a classical training heuristic and already computes the direction needed by a classical estimator. A fixed-orientation control removes this choice.

All Taylor expansions below hold the dataset, initial state, masks, selected edges and orientation fixed. The expansion variable $t$ is the common dimensionless pulse area. Orders refer to the state or cell masses. A loss against an unknown truth can have different leading powers, especially near empty cells.

## 2. A Hamiltonian with no first-, second- or third-order operator term

Use a switched Hamiltonian with elementary Hermitian terms, in units with $\hbar=1$,
$$
H_X(R)=R\otimes Y_i X_j,\qquad H_Z(R)=R\otimes Y_i Z_j,
\qquad R\in\{P_i,Q_i\}.
$$
Each pulse is $e^{-itH}$ or its inverse. Reversing a pulse means changing its sign. Inverting a sequence reverses the order and changes every sign. Define $J=-iY_iX_j$, $K_z=-iY_iZ_j$, and $L=K_zJ=-iY_j$. They square to $-I$ and $[K_z,J]=2L$.

For a single address projector $R$, in **chronological** order issue
$$
+H_X(R),\quad +H_Z(R),\quad -H_X(R),\quad -H_Z(R).
$$
The operator on kets is
$$
C_R(t)=e^{-tR\otimes K_z}e^{-tR\otimes J}
        e^{tR\otimes K_z}e^{tR\otimes J}
      =I+2t^2R\otimes L+O(t^3).
$$
Use the two inner loops $A=C_{P_i}(t)^{\sigma_i}$ and $B=C_{Q_i}(-t)$. Issue $A,B,A^{-1},B^{-1}$ in that order. The nested propagator is
$$
U_i=B^{-1}A^{-1}BA
= I + 4\sigma_i t^4 [P_i,Q_i]\otimes I+O(t^5).
$$
This follows by commuting $2t^2Q_i\otimes L$ and $2\sigma_i t^2P_i\otimes L$, using $L^2=-I$. The construction is related to [Childs and Wiebe's product formulas for exponentials of commutators](https://arxiv.org/abs/1211.4945). All elementary Hamiltonians are independent of $t$. The fourth power arises through cancellation of the pulse operations.

For one pass write $T_i=\sigma_i[P_i,Q_i]$ and $T=\sum_i T_i$. Then
$$
U=I+4t^4 T\otimes I+O(t^5),\qquad
\boxed{q(t)=s^2+8t^4 s\odot Ts+O(t^6)}.
$$
At order five the memory factor has zero diagonal in the all-zero word. Products between different nested loops first enter at order eight. The change in total mass at order four is zero because $T$ is real antisymmetric. The exact law is always nonnegative and normalized by unitarity. In integrated-generator notation a leading effective Hermitian generator is $4i t^4T\otimes I$. The physical implementation uses the switched Hamiltonian above.

**The leading surviving term acts on the address alone.** A classical approximation is $(s+\eta Ts)^2/\|s+\eta Ts\|^2$, with $\eta=4t^4$ or independently calibrated. This explains why cancellation alone cannot certify a hard quantum computation.

### A shorter density-only cancellation

The four chronological pulses $+H_X(P_i),+H_Z(Q_i),-H_X(P_i),-H_Z(Q_i)$ give an order-two joint term $\{P_i,Q_i\}\otimes L$. It flips $j$. Every order-three contribution also flips memory. Neither interferes with the initial word in the marginal density at those orders. For $D_i=P_iQ_i+Q_iP_i$ and
$$
M_i=\tfrac14[P_i,Q_i]-\tfrac12(P_iQ_iP_i+Q_iP_iQ_i)-Q_iP_iQ_iP_i,
$$
the leading density is
$$
q_{\rm short}=s^2+t^4\sum_i[(D_i s)^2+2s\odot M_i s]+O(t^5).
$$
The order-two flips are on distinct target bits. Overlapping edges can contribute at fifth order. We also tested a classical fit that replaces $t^4$ with a calibrated scalar, clips any negative values and normalizes.

## 3. Removing the fourth-order density term as well

Before a shot choose all orientations $\sigma_i$ or all $-\sigma_i$ with equal probability. This is a classical randomization of two coherent programs. It requires one program per shot and retains all outcomes, with no subtraction or success conditioning. It produces $q_{\rm mix}=(q_++q_-)/2$.

The inner loop on its selected subspace is exactly
$$
C(t)= (1-2\sin^4 t)I
       +2\cos t\sin^3 t(J-K_z)+2\cos^2t\sin^2t\,L.
$$
Its logarithm near zero is a real linear combination of $J,K_z,L$, all skew-symmetric. The outer group commutator starts at degree two in the inner logarithms, each of which is $O(t^2)$. Every bilinear term changes sign under orientation reversal. In the cubic terms only products with two factors from $A$ and one from $B$ can survive the average. Their memory part has zero diagonal. For pure skew quaternion units $X,Y$, the products $X^2Y$, $YX^2$ and $XYX$ are skew. Thus all terms below eighth order vanish in the averaged density. This is a cancellation in probabilities, not in the unitary of an individual shot.

To obtain the leading coefficient, keep the order-two term of each inner logarithm in the degree-four product. With edges ordered as in the circuit, set
$$
\Gamma_i=\tfrac14[P_i,Q_i]-\tfrac12(P_iQ_iP_i+Q_iP_iQ_i)+Q_iP_iQ_iP_i,
\qquad
G=\sum_i\Gamma_i+\sum_{k>i}T_kT_i .
$$
The $\Gamma_i$ arise from all products with two factors from each inner logarithm. Cross-edge products give the ordered second sum. The result is
$$
\boxed{q_{\rm mix}=s^2+16t^8[(Ts)^2+2s\odot Gs]+O(t^9)}.
$$
For a fixed set of fitted projections, both the fourth- and eighth-order coefficients can be computed with a linear number of masked transforms in $K$. To accumulate the last sum, apply each new $T_k$ to the running sum of the preceding $T_i s$. Even this higher-order term has a short classical description.

### Independent cancellation checks

The verifier multiplies polynomial coefficients of the entire 64-dimensional unitary through degree eight on the two-variable example. It constructs dense projectors and Pauli matrices independently of the fast evolution code.

| Test | Largest absolute coefficient or discrepancy |
|---|---:|
| Nested operator at orders 1 through 3, both orientations | $7.5\times10^{-16}$ |
| Nested density coefficient at order 4, largest magnitude | 0.14819 |
| Nested order-4 formula error | $2.4\times10^{-16}$ |
| Mixed density, orders 1 through 7 | $2.7\times10^{-15}$ |
| Mixed order-8 coefficient, largest magnitude | 0.14993 |
| Mixed order-8 formula error | $8.0\times10^{-15}$ |

Across 576 fits the nested fourth-order coefficient had norm above $10^{-10}$ on 401, and the finite-angle density changed on 517. In some fits the leading commutator acts trivially on the input, leaving higher powers to move the density. At the selected angle $t=0.525$, the mean norm of the discrepancy between $(q-p)/t^4$ and the predicted coefficient was 0.00275, comparable to the mean coefficient norm 0.00279. Halving and quartering the angle reduced this discrepancy to 0.000813 and 0.000219. The fitted circuit operates beyond a reliable leading-term approximation.

## 4. Two exact dephasing controls

For a projector $R$, define the classical reflection $S_R=I-2R$. Dephasing a primitive write on a computational memory word yields
$$
\rho\longmapsto(1-u)\rho+uS_R\rho S_R,\qquad u=\sin^2(t/2).
$$
This follows by adding the two branches with address operators $I+(\cos t-1)R$ and $\sin t\,R$. Copying the target memory bit into an unused qubit after each pulse distinguishes stay and flip. Each history fixes the incoming memory word, so the discarded records implement full inter-pulse dephasing. No last record is necessary.

For the nested circuit use two placements of these records.

- **Every pulse.** Four independent reflections on the same projector reduce to one with odd-parity probability $u_{\rm all}=(1-\cos^4 t)/2$. This reintroduces a second-order response.
- **After each four-pulse block.** Copy both active bits to fresh records at the block boundary. The memory diagonal of $C(t)$ is $1-2\sin^4t$ on every incoming word, so $u_{\rm block}=\sin^4t$. This control also starts at fourth order in the density. It preserves the internal cancellation while removing coherence between blocks.

At the learned $t=0.525$, the probabilities are respectively 0.21966 and 0.06311. Both channels reduce to a sequence of reflections on $P_i,Q_i,P_i,Q_i$. The short circuit has the same dephased sequence with $u=\sin^2(t/2)$. Calibration on earlier observations selected **$u=0.025$**. It is physically realizable by every-pulse recording at $t=0.159804$, block recording at $t=0.408938$, or the short recorded circuit at $t=0.317560$. Thus the retuned comparison is also attainable with a fourth-order-onset dephased estimator. Orientation changes leave the recorded laws invariant.

The exact classical calculation merges repeated reflections, giving at most eight words per edge and $8^K$ paths. This is an implementation for small $K$. A single sample from the dephased law can instead draw the reflection choices directly.

## 5. What happened on fresh data

We used 96 historical draws for calibration, then 48 new datasets per family at each of $n=4,096$ and $65,536$. The six laws were a curved ridge, periodic chain, beta mixture, six-way sinusoid with uniform proper marginals, blocks and a bent conditional chain. Dimensions range from two to six. The ridge uses 256 cells and the other families use 4,096. The primary endpoint includes within-cell error,
$$
H(f,q)=\sqrt{1-\sqrt D\sum_x\sqrt{q_x}\int_{\mathrm{cell}\ x}\sqrt{f(u)}\,du}.
$$
Blocks and the sinusoid use analytic integrations to numerical precision. Other cases use eight scrambled Sobol integrations with $2^{19}$ points. The estimated integration standard error for nested minus retuned H was $2.15\times10^{-8}$. Confidence intervals pair estimators on identical observations, average the twelve strata equally and use a Welch approximation. They are nominal, exclude family and model selection uncertainty, and have no multiplicity adjustment. The eighth-order study is an exploratory extension on the same 576 draws.

| Estimator | Mean H | Nested minus comparator, millionths of H, 95% interval |
|---|---:|---:|
| Starting gradient law | 0.17551057 | −39.08 [−51.39, −26.77] |
| Nested coherent, $t=0.525$ | 0.17547150 | 0 |
| Short coherent, $t=0.60$ | 0.17546582 | +5.68 [0.45, 10.91] |
| Equal orientations, $t=0.525$ | 0.17547140 | +0.10 [−2.84, 3.04] |
| Every pulse dephased, same angle | 0.17609473 | −623.23 [−733.25, −513.21] |
| Four-pulse blocks dephased, same angle | 0.17556002 | −88.52 [−140.67, −36.37] |
| **Retuned dephasing** | **0.17544730** | **+24.20 [3.45, 44.94]** |
| Classical two-basis shrinkage | 0.17545264 | +18.85 [−7.32, 45.03] |
| Previous classical cubic estimator | **0.17542642** | **+45.07 [12.66, 77.48]** |
| Previous coherent repeated writes | 0.17542177 | +49.73 [21.65, 77.80] |

The nested circuit won against retuned dephasing on 164 fits, tied on nine within $10^{-12}$ and lost on 403. The all-edge coherent sensitivity run gave 0.17546807. Fixed orientations gave 0.17546905. The earlier cubic estimator approximates the previous circuit, which deliberately retained lower orders. The new nested circuit's Taylor approximation through third order is exactly its starting law.

The short circuit and its own calibrated classical fourth-order polynomial gave 0.175465816 and 0.175465824. Their paired difference was −0.009 millionths [−3.08, 3.06]. The nested circuit beat its own calibrated fourth-order approximation, which gave 0.17551026. The eighth-order mixture beat its own calibrated leading polynomial, 0.17550100, while losing to retuned dephasing by 24.10 millionths [3.32, 44.88]. These comparisons distinguish a useful finite-angle effect from a general inference advantage.

### The loss function changes the ranking

Mean **squared** H was 0.04921164 for the nested circuit, 0.04924623 for retuned dephasing and 0.04923902 for the classical cubic estimator. The nested-minus-cubic difference was −27.38 millionths [−32.51, −22.25]. This improvement was concentrated in the bent conditional chain. There, mean H was about 0.437 and the squared-risk difference was −254.44 millionths. The other five families each favored the cubic estimator on squared H. Squaring a distance before averaging places more weight on the largest errors. Both metrics are invariant under a common invertible reparameterization of the two laws. The estimator's fixed binning and learned masks need not have that invariance.

## 6. Runtime and readout

Start from each raw observation array and return 1,024 density queries. Use one preselected draw per stratum, randomize method order, discard a warm-up and take seven timed repetitions. The numbers are medians of 12 workload medians using one numerical-library thread. Generation of test data, angle calibration and truth scoring are outside the loop.

| Computation | CPU milliseconds |
|---|---:|
| Two-basis classical shrinkage | 9.83 |
| Previous classical cubic | 11.94 |
| Classical nested fourth-order approximation | 11.45 |
| Classical short fourth-order approximation | 13.28 |
| Short circuit exactly simulated | 19.06 |
| Nested circuit exactly simulated | 26.63 |
| Eighth-order mixture exactly simulated | 42.72 |
| Dephased law by exact word enumeration | 59.33 |
| Nested circuit host, cached parameters | 12.04 |
| Nested circuit host, build gates | 28.93 |
| Retuned recorded host, build gates | 28.84 |
| Eighth-order host, cached parameters | 12.39 |

Device-host times include fitting, constructing gates or binding numerical parameters, normalizing already available counts and answering queries. They charge **zero** for communication, execution and hardware readout. The 0.10 ms difference between the cached host and cubic medians is too small for a reliable hardware comparison. No processor speedup was measured. The slower dephased enumeration is the cost of one exact classical algorithm. It does not show that a physical dephased device is slow.

A nested inner loop is exactly $I+R\otimes(C(t)-I)$. The classical implementation therefore applies only four controlled local matrices per edge. At most $2K$ memory bits are active. Exact cost after fitting is $O(K\,2^{\min(d,2K)}D\log D)$ with fast basis transforms. For the capped benchmark there are at most 64 occupied memory words. The grid still grows exponentially in dimension. No claim is made for arbitrary interaction graphs.

**Histogram readout.** For each budget we simulated six independent multinomial histograms per fit and averaged their H values. Every shot was retained. The eighth-order law uses a fair orientation draw at fixed total budget.

| Shots per cell | Nested H | Short H | Retuned dephased H |
|---:|---:|---:|---:|
| 256 | 0.17865076 | 0.17864477 | 0.17865399 |
| 4,096 | 0.17572123 | 0.17571574 | 0.17570530 |
| 16,384 | 0.17554021 | 0.17553330 | 0.17551646 |
| 65,536 | 0.17549054 | 0.17548466 | 0.17546480 |

At 65,536 shots per cell, or 268,435,456 shots for a 4,096-cell density, nested H still exceeded classical cubic H by 64.12 millionths [31.59, 96.64]. The eighth-order mixture gave 0.17553969 at 16,384 shots per cell. These costs concern a reusable histogram. A single preselected observable can have very different readout costs.

## 7. Experimental witness

For each inner loop a reusable flag computes its mask once, controls the four memory pulses and is uncomputed before changing frames. Preparation and mask synthesis use [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). The nested compiler uses $D-2+K(8D+68+12d\lfloor b/2\rfloor)$ logical CNOTs before routing. The main timing workloads had a median of 192,902 elementary gates per coherent shot.

The separate witness was selected for contrast from two-variable examples. It uses 96 observations, a 16-cell grid and two edges. At $t=1.10$ count the address event $\{0,2,5,7,9,11,12,14\}$ out of all shots, with qubit zero the least significant bit. Invert the orientation of the first inner loop on every edge. Keep the same angles and use the same gate counts.

| Predicted event probability | Original orientations | Opposite orientations |
|---|---:|---:|
| Coherent | 0.647665 | 0.380586 |
| Block records | 0.455735 | 0.455735 |
| Every-pulse records | 0.433031 | 0.433031 |

The predicted coherent contrast is **26.71 percentage points**. Both coherent circuits use seven qubits and 454 CNOTs. The recorded versions use 21 or 38 qubits. At the estimator angle of 0.525 the total variation between orientations was only 0.01549. The large-angle witness detects an interference mechanism. It cannot establish a pure fourth-power law at that angle or a density-learning advantage. For a power test, the total variation divided by $t^4$ was 1.0497 at 0.025 radians, 1.0406 at 0.05 and 1.0044 at 0.10. Smaller angles sharply increase shot requirements.

The release contains 14 serialized OpenQASM programs. A separate density-matrix implementation executed their gate sequences and traced every spent record without conditioning. All predicted address probabilities agreed within $3\times10^{-15}$ per cell. Logical costs omit noise, routing and fault tolerance.
