# Pair creation and annihilation in a Droplet density estimator

**Pair creation worked. A general quantum advantage did not emerge.** The new gates break the excitation-number conservation law of whole-register exchanges. On ordinary density laws the fitted coherent network improved over exchange alone. Its gain over matched dephasing disappeared after independently tuning that control. A classical quadratic estimator achieved lower mean Hellinger distance in less CPU time than the exact circuit simulation.

The primary experiment used 768 new datasets. A second, wider network used 192 more, including 16 fits with 73 logical sites. All reported circuit probabilities are simulated. Wall times refer to CPU work. No quantum processing unit was used.

![Comparison of the ordinary and widest tests](excitation_changing.png)

## 1. From statistical deviations to interacting two-level systems

Let $p$ be a fitted histogram on $D=2^{bd}$ cells, $b$ bits for each of $d$ coordinates. Write $x_0=\sqrt p$. The earlier pilot uses validation to choose a spectral or histogram smoother, applies gains in root space and adds a correction estimated with four omitted-quarter fits. For a Walsh or Fourier transform $T$ these fits give a modal variability estimate
$$
 V_k=\tfrac34\sum_{h=1}^4 |(Tx_{-h})_k-\bar z_k|^2,\qquad
 \bar z_k=\tfrac14\sum_h(Tx_{-h})_k.
$$
For each coordinate $i$, project onto modes with nonzero index in that coordinate and energy $|(Tx_0)_k|^2\le\kappa V_k$, excluding $V_k\le10^{-22}$. Fourier masks use conjugate-pair averages. Call the projector $P_j$. The minimum-displacement unit vector in its null space is
$$
 x_j=\frac{(I-P_j)x_0}{\|(I-P_j)x_0\|}.
$$
Indeed minimizing $\|x_j-x_0\|^2$ maximizes their inner product, so orthogonal projection and normalization solve the constrained problem. For nonnegative roots this squared distance equals $2H^2$. Filtered roots can have signs, so this construction constrains the amplitude representative.

Use $\kappa=1$ and one Walsh and one Fourier leaf per coordinate. For a binary grid the two bases coincide, so keep only one. There are $L=d\min(b,2)$ leaves and $N=L+1$ sites. Order thresholds, then coordinates, then Walsh before Fourier. The reference and local excitation are
$$
 e=\frac{\sum_{j=0}^{L}x_j}{\|\sum_{j=0}^{L}x_j\|},\quad
 c_j=e^\top x_j,\quad s_j=\|x_j-c_je\|,\quad
 t_j=(x_j-c_je)/s_j.
$$
Encode $x_j=c_j e+s_j t_j$ by the logical qubit $\cos\alpha_j|0\rangle+\sin\alpha_j|1\rangle$, with $\alpha_j=\operatorname{atan2}(s_j,c_j)$. For a zero residual take $\alpha_j=0$. If the hub needs an otherwise undefined tangent, project the coordinate vector with smallest $|e_y|$ onto $e^\perp$ and normalize. The code treats residuals below $10^{-12}$ as zero.

**Scope of the model.** This is an engineered two-level interaction for each local plane. In physical address space its raising operator would be $|t_j\rangle\langle e|$. The circuit uses logical qubits and decodes the hub once. Other sites enter through their deviation angles and the common reference. Their individual tangent orientations are not separately processed by the gates. The metric motivates the encoding. It does not uniquely imply the Hamiltonian, connectivity or couplings.

## 2. Hamiltonian and an exact three-qubit test

Let $\sigma^+=|1\rangle\langle0|$, $\sigma^-=(\sigma^+)^\dagger$, $C=\sigma_i^+\sigma_j^+$ and $B=\sigma_i^+\sigma_j^-$. The Hermitian generator
$$
 \boxed{H_{ij}=i\hbar[g_{ij}(C-C^\dagger)+J_{ij}(B-B^\dagger)]}
$$
is the imaginary quadrature of pair creation and exchange. This phase convention gives real amplitude rotations that can change the measured law of real inputs. The even and odd parity blocks act on disjoint subspaces. With $a=\int g_{ij}dt$ and $b'=\int J_{ij}dt$, their rotations are
$$
 R(a)_{\{|00\rangle,|11\rangle\}}\oplus R(b')_{\{|01\rangle,|10\rangle\}},
 \qquad R(u)=\begin{pmatrix}\cos u&-\sin u\\ \sin u&\cos u\end{pmatrix}.
$$
In particular $|00\rangle\mapsto\cos a|00\rangle+\sin a|11\rangle$. Equivalently
$$
 U_{ij}=\exp\{-i[(a+b')Y_iX_j+(a-b')X_iY_j]/2\}.
$$
For $K=\sum_j|1\rangle\langle1|_j$, the commutator is $[K,H_{ij}]=2i\hbar g_{ij}(C+C^\dagger)$. Total parity $(-1)^K$ still commutes with every gate. Starting entirely in a parity sector would force the hub's $X$ expectation to vanish. The fitted product states generally occupy both sectors.

Use every pair among leaves in lexicographic order, followed by the hub interacting with leaves in order. Overlapping pulses generally fail to commute. We set $\sigma^2=N^{-1}\sum_j\sin^2\alpha_j$ and test $a=A\sigma/\sqrt L$ or $a=A$ and $b'=B_0/L$. At small angles the first schedule gives order $\sigma^2$ summed squared pair strength per site. This heuristic sets the pulse scale without assuming independence of the resulting amplitudes. All angles are set before execution. No intermediate measurement controls a gate and every output counts.

**Three-qubit experiment.** Start with $|000\rangle$ in hub, leaf 1, leaf 2 order. Apply $U_{12}(\pi/4,0)$, then $U_{01}(0,\pi/2)$. The state is $(|000\rangle+|101\rangle)/\sqrt2$. A final $U_{02}(\pm\pi/4,0)$ gives the following probabilities.

| Schedule | Ideal hub probability of 1 |
|---|---:|
| Positive final angle | 1 |
| Negative final angle | 0 |
| First two pulses interchanged, positive final angle | 1/4 |
| Independent random signs, averaged over all eight settings | 1/2 |

This checks pair creation, recombination and pulse order with six CNOTs. The three-qubit result cannot establish an inference speedup.

## 3. What is actually measured

For a real reduced hub $\rho=(I+xX+zZ)/2$, decode $|0\rangle\mapsto e$ and $|1\rangle\mapsto t=t_0$. A shot returns one address. Its exact law is
$$
 \boxed{q_y=\tfrac12(1+z)e_y^2+\tfrac12(1-z)t_y^2+x e_y t_y.}
$$
Thus a query at address $y$ returns density $Dq_y$. Nonnegative masses and normalization follow from positivity of $\rho$ and orthogonality. The complete output depends on only two real numbers once the basis is fitted. With $r=\sqrt{x^2+z^2}$ and $\theta=\operatorname{atan2}(x,z)/2$, it is exactly the positive mixture
$$
 q=\tfrac{1+r}{2}(\cos\theta\,e+\sin\theta\,t)^{\odot2}
 +\tfrac{1-r}{2}(-\sin\theta\,e+\cos\theta\,t)^{\odot2}.
$$
This representation alone does not compute $x,z$. It suggests two practical tests. A classical competitor can fit the radius and angle directly. A quantum processor can estimate $X$ and $Z$ on two predetermined sets of shots, then reconstruct the density classically without a quantum address decoder. The latter is a two-observable estimate of the real hub state. It requires no reconstruction of the full network or feedback.

**Independent sign averaging.** Flip both angles of each edge together with an independent fair sign. Define $u=(\cos 2a+\cos 2b')/2$ and $v=(\cos 2a-\cos 2b')/2$. The exact simultaneous marginal updates are
$$
 (z_i,z_j)\gets(uz_i+vz_j,vz_i+uz_j),\qquad
 (x_i,x_j)\gets(\cos(a+b')x_i,\cos(a-b')x_j).
$$
They follow by conjugating the local Pauli operators and cancelling the odd terms. They hold for correlated inputs. The full cost is $O(E+D)$ with $E=N(N-1)/2$ edges. Sign averaging leaves some single-site coherence. A second control completely dephases the logical inputs and each pulse in the computational basis. It uses the same $z$ rule and $x=0$ at readout. Both controls use the same decoder.

The product approximation applies each gate to the product of its two current marginals, retains their updated one-site states and discards intersite correlations. It has the same arithmetic scaling. The independent classical two-parameter fit uses $\theta=w\alpha_0$, $r=\exp(-2\lambda\sigma^2)$.

## 4. Classical simulation and an analytic approximation

The two real rotation blocks have equal determinant and define a matchgate. The usual efficient [nearest-neighbor path simulation](https://arxiv.org/abs/0804.4050) does not automatically cover this graph. The [power of general matchgates on other graphs](https://arxiv.org/abs/1308.1463) also does not prove hardness for this tied-angle sweep or for its one-site output.

**Exact size bound for the primary network.** Since $N=1+d\min(b,2)\le1+bd$, we have $2^N\le2D$. Simulate only the logical sites and evaluate the decoder afterward. Full time is $O(E2^N+D)$ after fitting, with $O(2^N+D)$ storage. This is polynomial in the explicit grid size, which itself grows exponentially in dimension. The grid is already built classically for every method. This rules out a superpolynomial separation on this input representation for the primary construction. It does not compare constant factors.

**A second-order calculation.** Scale all $\alpha_j$ and $a$ together by a small parameter, keeping exchange $b'$ fixed. To first order the non-vacuum amplitudes consist of singleton coefficients $S_j$ initialized to $\alpha_j$ and a symmetric pair array $W_{ij}$ initialized to zero. On each edge $i,j$ rotate $(S_j,S_i)$ by $R(b')$ and likewise $(W_{jk},W_{ik})$ for every other $k$. Add $a$ to $W_{ij}=W_{ji}$ once. The even-sector gate creates this pair from vacuum. The odd-sector gate transports a single excitation.

At second order no term feeds a singleton from the vacuum or the first-order singleton sector. The hub population is $S_0^2+\sum_{j>0}W_{0j}^2$ to this order. Its coherence includes the cross term between a singleton away from the hub and a pair containing the hub. Thus
$$
 x=2\left(S_0+\sum_{j>0}S_j W_{0j}\right)+O(\epsilon^3),\qquad
 z=1-2\left(S_0^2+\sum_{j>0}W_{0j}^2\right)+O(\epsilon^3).
$$
To maintain positivity at finite angles use the exact mixture formula with $\theta=S_0+\sum S_j W_{0j}$ and $r=\exp(-2\sum W_{0j}^2)$. The expansion is at fixed size. The implied constant need not be uniform in $N$. Numerical orders under step halving were 3.003, 3.013, 3.014 and 3.011 at 4, 7, 10 and 13 sites. The calculation takes $O(EN)$ preprocessing for fixed exchange and graph. With the shared $a$ the final angle is a linear form in the inputs for any fixed $a$, and the radial exponent is a constant times $a^2$. Cached coefficients reduce each evaluation to $O(N+D)$ after fitting.

**Tensor simulation.** Start a matrix product state in order $1,\ldots,L,0$. Each leaf moves past later leaves as the lexicographic schedule is applied. After a two-site rotation, swap the order of the tensor legs and split by singular value decomposition. This makes each successive interaction adjacent in the simulator. After the leaf sweep, the hub visits the leaves in the reverse spatial direction. No physical SWAP gates are added. With bond dimension $\chi$ the time is $O(E\chi^3)$ including the canonical-center moves, with $O(N\chi^2)$ storage.

If step $j$ discards squared Schmidt weight $p_j$ of the current normalized approximation, the overlap with the normalized retained state is $\sqrt{1-p_j}$. The triangle inequality and monotonicity of overlap under measurement give the per-fit bound
$$
 |H(f,q)-H(f,\tilde q)|\le H(q,\tilde q)
 \le \min\left(1,\sum_j\sqrt{\frac{p_j}{1+\sqrt{1-p_j}}}\right).
$$
This bounds simulation truncation only. Truncation is a classical approximation. No measurement outcome is selected or rejected in the quantum circuit.

## 5. Experiments

The ordinary laws comprise a curved ridge, periodic chain, beta mixture, six-way sinusoid, block density and bent conditional chain. They use two through six variables with 256 or 4,096 cells. The high-order stress laws use 4, 8 and 12 binary coordinates with uniform within-cell jitter, a parity and inner-product sign pattern $\chi_y$, and masses $(1\pm0.8\chi_y)/2^d$. The two signs are balanced. Scoring includes within-cell error,
$$
 H(f,q)=\sqrt{1-\sqrt D\sum_y \sqrt{q_y}\int_{\mathrm{cell}\ y}\sqrt{f(x)}\,dx}.
$$
The block and stress integrals are exact. The sinusoid uses Fourier integration. The others use eight scrambled Sobol integrations of $2^{19}$ points each. Estimated integration standard error of the mean paired difference against the quadratic filter was $1.73\times10^{-8}$. Hellinger distance is invariant under common invertible transformations of the distributions. The fixed grid and procedure for fitting it need not be equivariant.

**Calibration and splits.** Ninety-six earlier ordinary datasets calibrated the methods. Each pair model searched 3,763 schedules including zero. The coherent rule chose $a=2\sigma/\sqrt L$, $b'=-0.7/L$. Sign averaging chose $a=0.001$, $b'=-3/L$. The product approximation chose $a=0.8\sigma/\sqrt L$, $b'=-0.6/L$. Exchange alone chose $b'=-0.7/L$. The radial classical control searched 1,035 pairs and chose $w=0.45,\lambda=0.5$. No settings were fitted on the stress laws. The classical competitors also include the previous quadratic filter across overlapping bipartitions at scale 0.08 and two-basis shrinkage with Walsh/Fourier reductions of 0.35 and 0.10.

Each population used $n=4,096$ and $65,536$ independent observations. The primary experiment used 48 ordinary and 32 stress replications per population and size. The wider experiment used 12 and 8 respectively. All 960 evaluation seeds are distinct and disjoint from 5,568 earlier seeds. These are fresh draws from familiar families. The results are exploratory and do not establish minimax risk.

### Primary Hellinger results

| Method | Ordinary, 576 fits | High-order, 192 fits |
|---|---:|---:|
| Coherent creation and exchange | 0.17565343 | 0.03155190 |
| Matched sign averaging | 0.17575310 | 0.03326451 |
| Separately tuned sign averaging | 0.17565001 | 0.03242615 |
| Full logical dephasing, tuned | 0.17568716 | **0.03024875** |
| Exchange only | 0.17566502 | 0.03140797 |
| Product approximation, tuned | 0.17565609 | 0.03168289 |
| Two-parameter classical mixture | 0.17565339 | 0.03178263 |
| Classical second-order formula, tuned | 0.17565216 | 0.03178690 |
| Two-basis spectral shrinkage | 0.17564786 | 0.03050615 |
| Classical quadratic filter | **0.17549500** | 0.03336320 |
| Strong nonuniform drive | 0.35070332 | 0.22813230 |

Paired differences below are coherent minus comparator in millionths of Hellinger distance. Negative favors the coherent model. The nominal 95% intervals use equally weighted family/sample-size strata, within-stratum variances and Welch degrees of freedom. They do not adjust for model search or multiple comparisons.

| Ordinary comparison | Mean difference | 95% interval |
|---|---:|---:|
| Matched sign averaging | −99.67 | [−134.18, −65.17] |
| Exchange only | −11.59 | [−14.65, −8.53] |
| Tuned sign averaging | +3.42 | [−4.27, +11.11] |
| Tuned product approximation | −2.66 | [−7.03, +1.71] |
| Tuned classical second-order formula | +1.27 | [−4.09, +6.64] |
| Classical quadratic filter | +158.42 | [+110.27, +206.58] |

**Sensitivity.** Using one global policy, the pair network beat the quadratic filter by 0.000148 at the larger sample size and lost by 0.000465 at the smaller one. When the methods were calibrated separately by sample size, the coherent mean improved to 0.17548832, but the product approximation reached 0.17546458. The paired shortfall was $2.37\times10^{-5}$ with interval $[0.74,4.00]\times10^{-5}$. The size-specific comparison with tuned dephasing was unresolved. Even the favorable cases do not show a joint runtime and accuracy advantage. With mean squared Hellinger as the endpoint the pooled coherent versus exchange-only ordering also reverses slightly.

**How much many-body activity survived?** For the ordinary fits the mean probability above two excitations rose from $2.06\times10^{-8}$ to $1.43\times10^{-4}$. The mean excitation count rose from 0.00190 to 0.01119. Parity was conserved to $10^{-14}$. Turning off pair creation changed the measured law by mean total variation 0.000279. Reversing all edges changed it by 0.000580. A bond-eight simulation had mean Hellinger distance $9.00\times10^{-10}$ from the exact output, maximum $1.73\times10^{-8}$. These are distances between predicted laws, distinct from errors against truth.

With the deliberately strong settings $a_{ij}=0.22(1+0.25\cos(i+j))$ and $b'_{ij}=0.31(1+0.2\sin(2i-j))$, mean probability above two excitations reached 0.1911 on ordinary fits. Hellinger performance deteriorated sharply. A separate synthetic test at 20 sites with small independent initial angles had 70.8% above two excitations. Retaining 99.9% of the Schmidt weight on its alternating cut required rank 448. A rolling bond-128 simulation nevertheless reproduced the hub within trace distance $8.08\times10^{-5}$. Strong synthetic runs at 32 and 48 sites have no reliable error certificate at the tested bond dimensions. These tests give no general hardness proof.

### Wider networks and the 73-site check

To go beyond the primary width bound, repeat the projector construction at $r=\lceil d/2\rceil$ logarithmically spaced thresholds from 0.5 to 2, using only 1 when $r=1$. Each threshold has its own leaves. Recompute the common reference and use the same calibrated rules. With $L=rd\min(b,2)$, logical width can now grow quadratically in dimension. All thresholds reuse the original observations.

Use exact simulation through 17 sites and bond 24 above that. On 144 ordinary fits the coherent mean was 0.17563574 with a mean truncation bound of $6.93\times10^{-10}$. The transferred sign-averaged estimate gave 0.17563258 and the classical quadratic filter 0.17549091. On 48 stress fits the coherent estimate gave 0.03322745, sign averaging 0.03433285 and classical two-basis shrinkage 0.03148595. The mean truncation bound was $8.59\times10^{-6}$ or less.

For the 12-dimensional stress population the circuit contains **73 sites and 2,628 edges**. We repeated the 16 largest fits with bond 48.

| Method | Mean H on the same 16 fits |
|---|---:|
| Sign averaging, transferred tuning | 0.06701595 |
| Coherent, bond 48 | 0.06542128 |
| Quadratic filter | 0.06520038 |
| Product approximation | 0.06324133 |
| Spectral shrinkage | **0.06099210** |

The mean Hellinger bound for the bond-48 calculation was $1.27\times10^{-7}$ and the largest bound was $9.58\times10^{-7}$ or less. Mean distance between the bond-24 and bond-48 predictions was $7.85\times10^{-11}$. The bound uses the discarded singular values, independently of this agreement. Coherent minus spectral shrinkage was +0.004429 with nominal paired interval [+0.002642, +0.006216]. A bond-48 run took a median 1.79 seconds for the tensor propagation and decoding, excluding input fitting, during parallel evaluation. This is evidence of a practical approximation on these fitted inputs. It gives no universal complexity guarantee for all widths and drives.

## 6. Runtime, data access and finite shots

We timed raw observations through 1,024 queries on a CPU. Two datasets per family and sample size, one warm-up and seven randomized repeats per method, one BLAS thread. We took a median within each stratum and then a median over strata. The dense network used an optimized C++ propagation kernel called from Python. Other methods used NumPy and SciPy. Small differences depend on implementation and machine load.

| Method | Median ms on ordinary data |
|---|---:|
| Fast classical selector, mean H 0.17700542 | 0.77 |
| Classical quadratic filter | 8.93 |
| Two-basis spectral shrinkage | 9.77 |
| Classical second-order formula with cached coefficients | 10.27 |
| Product approximation | 10.35 |
| Sign averaging | 10.36 |
| Exact coherent simulation | 10.42 |
| Bond-eight simulation | 12.17 |
| Two-observable device host work only | 10.31 |
| Address circuit host work only | 11.18 |

The final two rows include fitting, cached parameter binding, processing prerecorded counts and density queries. They exclude physical state preparation, gate execution, reset, routing, noise, queueing and device communication. No hardware time or speedup is established. The classical pilot construction and the explicit grid are substantial costs shared by all circuit runs.

**Direct address readout.** Our exact two-column isometry uses signed real rotations. For $m=bd\ge2$ the emitted circuit uses $N+m-1$ qubits and $2E+5D/2-4$ CNOTs before routing. With six dimensions and two bits per variable that is 24 qubits and 10,392 CNOTs per shot. A simple histogram at 4,096 shots per cell required 16,777,216 shots on a 4,096-cell grid and yielded mean H 0.17590944 across the ordinary suite.

**Two-observable readout.** The same six-dimensional model uses 13 logical qubits and 156 CNOTs per shot when the decoder runs on the CPU. Split the budget evenly between hub $X$ and $Z$. Estimate each by the balanced difference in its two outcome frequencies. Project the noisy vector radially onto the unit disk if its length exceeds one. Apply the exact law in Section 3 with these two estimates. Every shot is used. The classical reconstruction is part of the cost.

| Total shots per fitted dataset | Coherent H | Independently tuned sign averaging H |
|---:|---:|---:|
| 256 | 0.18039990 | 0.18047981 |
| 4,096 | 0.17605987 | 0.17606911 |
| 65,536 | 0.17568228 | 0.17568436 |
| 1,048,576 | 0.17565579 | 0.17565248 |
| Exact expectations | 0.17565343 | 0.17565001 |

These are ideal binomial simulations with 24 repetitions per dataset and budget. At each budget the paired interval against sign averaging included zero. Direct histogram experiments used six independent multinomial repetitions per budget. No physical noise model was imposed.

## 7. Reproduction and interpretation

The package contains the fitted and synthetic simulations, saved observations' seeds, calibration grids, per-fit results, raw timings, error bounds and 17 OpenQASM 2 examples. All 17 serialized examples were replayed. Another 64 compiler tests and 192 signed program instances agreed with independent amplitude or density calculations to within $7.2\times10^{-15}$ in probability or matrix entries. Independent tests of 288 accelerated schedules agreed within $5.2\times10^{-15}$.

The three-qubit pulse sequence is a small, falsifiable interference experiment. The two-setting decoder is a practical way to avoid reconstructing a high-dimensional histogram from quantum shots. Neither result establishes a general quantum advantage. The main limitation is now statistical as well as computational. The hub can change just two numbers after a classical fit has already chosen both density directions. A more discriminating follow-up would have to show that increasing the number of independently learned directions improves out-of-sample Hellinger loss while keeping data preparation, readout and classical simulation in the comparison.
