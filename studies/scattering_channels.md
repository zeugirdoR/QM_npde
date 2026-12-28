# Dimension-dependent scattering for multivariate density estimation

## Findings

The new learner uses up to $d(d-1)/2$ independently weighted quartic scattering generators per total-momentum sector. Their order changes a directly observable probability. With unrestricted programming and repeated sweeps these generators support universal quantum computation. Estimating the resulting output law for every gate program would be a much stronger task than simulating the particular programs learned from observations.

On 256 paired data sets the fitted rule gave mean Hellinger distance 0.17023. A classical grid selector reached 0.14892 and was faster on all 256 CPU comparisons. The best of three additional depths gave 0.16928. On a separate 48-variable chain, 1,120 active channels were amenable to classical tensor-network simulation with a numerical bound below 0.00081 in Hellinger distance from the circuit. The circuit's distance from the true density was at least 0.44218, while a fitted classical forest scored 0.25435 on the entire joint law. These are different comparisons and use different reference distributions.

All circuits are ideal simulations. No shot is discarded. The hardware runtime is unknown. The calculations give evidence against an advantage for this learner. They leave open the complexity of the fitted family in the worst case.

## 1. Statistical input and design choice

Use classical observations on $[0,1)^d$, with $B=2^b\ge4$ equal intervals per axis. Write $G=(\mathbb Z_B)^d$, $M=B^d$, $m=bd$, and $p_x=n_x/N$ for empirical cell probabilities. The output is $Mq_x$ on cell $x$. Let $H^2(P,Q)=1-\sum_x\sqrt{P_xQ_x}$ on the grid and replace the sum by the corresponding integral for continuous densities.

As in the previous construction, the self-dual discrepancy $4H^2(\delta_x,p)=4(1-\sqrt{p_x})$ in the escort action with unit reference and exponents $1/2$ gives the root-space cost $2\|y-\sqrt p\|^2+2M-2$. It supplies an empirical root. The following regularizer, encoding and control law are new statistical and engineering choices. They are not uniquely implied by ignorance minimization.

**Change from the previous circuit.** The previous design used independent copies of the empirical root and only one collective internal scattering direction per nonzero total momentum. Here both species start at the same observed cell,

$$
|\Psi_0\rangle=\sum_y\sqrt{p_y}\,|y,y\rangle.
$$

This is obtained by copying a computational basis label coherently with CNOTs, without cloning a general quantum state. In relative coordinates $(\delta=x-y,y)$ the input is $|0\rangle\otimes|\sqrt p\rangle$. The center label remains available throughout. This change permits smoothing into unseen cells, but also gives a useful classical reduction. It is not an isolated modification of the previous Hamiltonian.

## 2. Generators and the learning rule

### Relative displacement modes

Let $L=2I-T-T^\dagger$ be the Laplacian on a cycle, with $T$ a one-cell shift. For each coordinate, choose two real orthonormal vectors

$$
u_t(z)=\sqrt{[e^{-tL}]_{z0}},\qquad
v(z)=\frac{\mathbf1_{z=1}-\mathbf1_{z=-1}}{\sqrt2}.
$$

The first is even and the second is odd. Define the local isometry $D_t=(u_t,v)$ and $D=D_t^{\otimes d}$. A displacement pulse starts in the logical even state and mixes signed odd components on pairs of axes. Without pulses the output kernel is the ordinary product heat kernel. At $t=0$ even and odd components have disjoint support, which makes a compact order experiment possible.

For every ordered axis pair with $i<j$ define a logical generator $G_{ij}=Y_iX_j$ using Pauli matrices. There are $\binom d2$ linearly independent Pauli strings. They are not all mutually noncommuting. In particular,

$$
[G_{ij},G_{jk}]=2iY_iZ_jX_k\quad(i<j<k).
$$

Its operator norm is 2. Overlapping directed paths create order effects. For two dimensions there is only one such generator, so our two-dimensional benchmark is a smoothing control. The noncommuting cases start at three dimensions.

The primary circuit applies the gates $\exp(-i\theta_{ij}G_{ij})$ in increasing lexicographic order of $(i,j)$, then applies $D$. Each pulse is a rotation between feature strings differing on those two bits. Branches can meet again with opposite signs. The reference remains coherent through repeated sweeps. Each pulse is real in the logical computational basis.

### Lifting to quartic, momentum-conserving scattering

Let $F$ be the unitary Fourier transform on $G$. Use species $a,b$ in their one-excitation sectors. For any relative-position Hermitian operator $A$, its lifted operator is

$$
\mathcal L(A)=
\sum_{K\in G}\sum_{p,q\in G}
[FAF^\dagger]_{pq}\,
a_p^\dagger b_{K-p}^\dagger b_{K-q}a_q.
$$

Within a sector, the quartic factor is $|p,K-p\rangle\langle q,K-q|$. The block preserves both species numbers and total momentum. In position coordinates, simultaneous translation of $x,y$ changes only the center, so $\mathcal L(A)$ acts as $A$ on $x-y$ and the identity on $y$. Use $A_{ij}=D G_{ij}D^\dagger$, zero outside the selected subspace. The physical Hamiltonian for pulse duration $\Delta t$ is $\hbar\theta_{ij}\mathcal L(A_{ij})/\Delta t$. The lift preserves commutators. These are genuinely different matrices within each $K$ sector. The same set of matrices is used for every $K$, an important limitation.

One may first prepare the relative heat root and use the physical generators. The compiled equivalent applies the logical pulses before the local isometry. The local embedding and total-momentum representation therefore require no dense Fourier matrix on the machine. This is a digital implementation of a proposed mode Hamiltonian. It does not assume elementary optical four-wave mixing with arbitrary coefficients.

### Learning without the true density

For two independent draws $x,x'$ from the empirical rows, form $s_i=\sin[2\pi(x_i-x'_i)/B]$ using the discrete bin indices. Let $\rho_{ij}$ be the normalized second moment of $s_i,s_j$, zero when either variance vanishes. For $z_i=e^{2\pi i x_i/B}$,

$$
\mathbb E[s_i s_j]=\tfrac12\left(|\mathbb E[z_i\bar z_j]|^2-|\mathbb E[z_i z_j]|^2\right).
$$

This follows from the cosine difference formula and independence of the two draws. Computing these moments costs $O(Nd^2)$ arithmetic without constructing all observation pairs. The statistic is translation invariant on the chosen grid. It describes dependence in displacements and is a proxy for a smoothing direction. It is not an estimator of the optimal density Hessian.

For an isolated pair of logical zeroes, the pulse produces $\cos\theta|00\rangle+\sin\theta|11\rangle$ and its $X_iX_j$ expectation is $\sin(2\theta)$. Fitting that isolated moment to $\rho_{ij}$ gives the smallest-magnitude angle $\frac12\arcsin\rho_{ij}$. We shrink this solution,

$$
\theta_{ij}=\frac{\gamma}{2}\min(1,\sqrt{M/N})\arcsin\rho_{ij}.
$$

The primary rule uses $\gamma=1$. The shrink factor turns off pair smoothing in a well-sampled fixed grid. Simultaneous moment matching is not guaranteed after other noncommuting gates act. An inferred angle can be statistically harmful. Tiny numerical correlations below $10^{-13}$ are treated as zero and values within $10^{-12}$ of unit magnitude are rounded to the endpoint.

The primary rule selects $t$ by validation log loss on the uncoupled product heat kernel, using the last quarter of the observations for validation. The candidate times are $0,1/64,1/32,1/16,1/8,1/4,1/2,1,2,4,32$. The tuned variant jointly selects the time and $\gamma\in\{0,1/8,1/4,1/2,1\}$ on the actual coupled output and refits on all rows. A uniform weight 0.001 is used only for validation stability. The tuning uses classical evaluation of the model. It chose full coupling 140 times, half coupling once and zero coupling 115 times. At high dimension we test the primary rule using sparse validation, without a joint probability table.

## 3. What the machine measures

Write $U$ for the logical pulse sequence, $w=DU|0^d\rangle$ and $\kappa_\delta=|w_\delta|^2$. Restore the original signal by adding the center coordinatewise modulo $B$. The joint state is

$$
|\Psi\rangle=\sum_{y,\delta}\sqrt{p_y}w_\delta\,|y+\delta,y\rangle.
$$

Tracing the center gives the exact normalized marginal

$$
\boxed{q_x=\sum_y p_y\kappa_{x-y}.}
$$

No success bit, measurement condition or discarded trajectory is involved. Amplitudes interfere inside the displacement kernel. Different center labels are orthogonal, so the output is a positive mixture of translated copies of this kernel. This changes the representation compared with the preceding two-root experiment.

For sampling, one can draw the center classically from a uniformly chosen observation, run only the displacement program and add the two labels. This saves the entire coherent row loader. The two methods have exactly the same marginal. For a dense query table, a classical program evolves $2^d$ feature coefficients, expands the $d$ local isometries and performs an FFT convolution. Its cost for one trained circuit is $O(Nd^2+d^2 2^d+dM+M\log M)$ up to bandwidth fitting. The grid can be exponentially large. This dense computation alone would be insufficient to decide classical tractability.

## 4. A small circuit that isolates order

Use three four-bin coordinates. Alternate rows $(0,0,0)$ and $(1,1,1)$ eight times, giving $N=16$. The validation choice is $t=0$. All three correlations are 1 and all three angles are $\pi/4$. Apply $(0,1),(0,2),(1,2)$ and compare with the reverse order. The logical forward state is $(|000\rangle+|011\rangle)/\sqrt2$ and the reverse state is $(|011\rangle+|101\rangle)/\sqrt2$, with axis 0 in the least significant bit. These follow by applying the three plane rotations. At $t=0$ the first two output coordinates therefore have equal parity with probabilities 1 and 1/2 respectively. The empirical shifts preserve this event.

| Experiment | Forward | Reverse |
|---|---:|---:|
| Equal-coordinate data, exact probability | 1 | 0.5 |
| Equal-coordinate data, hits in 4,096 simulated shots | 4,096 | 2,077 |
| Perturbed data, exact probability | 0.685377 | 0.610542 |
| Perturbed data, hits in 4,096 simulated shots | 2,770 | 2,516 |

The perturbed example fits $t=0.125$ and angles $(0.463648,0.321751,0.463648)$ radians. Full-distribution H between orders is 0.707107 and 0.150627 respectively. The first example uses 72 elementary gates on 16 wires in the joint circuit, or 27 gates on six wires for the displacement only. The perturbed case uses 206 and 105 gates. The examples demonstrate order dependence. They are not accuracy tests or witnesses against all classical models.

A separate interpreter replayed 58 serialized OpenQASM programs, checking work-bit cleanup and all output masses. Maximum absolute mass errors were $4.45\times10^{-16}$ for joint programs and $2.39\times10^{-15}$ for displacement programs. For 24 small cases an independent calculation explicitly constructed and evolved every conserved total-momentum block. The maximum joint amplitude difference was below $3.89\times10^{-16}$. The full root loader uses prefix-controlled rotations, related to [controlled-rotation state preparation](https://arxiv.org/abs/quant-ph/0407010). Each logical pair pulse needs two Hadamards, two CNOTs and one $R_y$ in the compiled basis.

## 5. Three distinct statements about simulation

### 5.1 Freely programmable pulses are universal, conditionally ruling out a general classical sampler

This proposition allows a polynomial number of sweeps with independently specified angles, including zero, at each occurrence. It does **not** assume the moment fitter can learn those angles.

Encode a logical bit string $x$ by appending its parity in the highest-index bit $r$. Within the even-parity subspace, $Y_iX_r$ acts as logical $Y_i$, and $Y_iX_j$ with $i<j<r$ acts as the same logical pair generator. Every individual gate can be isolated by setting all other angles of a sweep to zero. Logical $Y$ rotations conjugate $X_j$ to $Z_j$ and hence provide $Y_i Z_j$.

Add one logical bit at index 0 to carry the real and imaginary parts of a complex state. A complex operator $A$ is represented on this extra real bit by

$$
\mathrm{Re}(A)\otimes I+\mathrm{Im}(A)\otimes(-iY_0).
$$

A real $Y_i$ rotation is available directly. Couplings $Y_0 X_i$ and $Y_0 Z_i$ give the real representation of arbitrary complex $X_i$ and $Z_i$ rotations by choosing the appropriate sign. For $i<j$, $Y_i$ and $Y_iZ_j$ give the controlled rotation generated by $Y_i(I-Z_j)/2$. With an appropriate control phase this yields controlled $Y$, which becomes CNOT by target conjugation. Hadamards on both qubits reverse the CNOT direction. The unitary identities are verified in **programmable.py**. The construction uses standard real-amplitude encoding, related to [Aharonov's real-gate universality proof](https://arxiv.org/abs/quant-ph/0301040).

Use $B=4$, $t=0$ and a training table concentrated at zero. Then even and odd offsets reveal each logical measurement bit by parity. Ignoring the parity and phase bits gives the output distribution of the encoded computation. Every shot is usable. An efficient classical sampler within $H\le0.05$ for **all programs** would change any decision-event probability by at most $\sqrt2 H\le0.071$. A bounded-error quantum decision with acceptance at least $2/3$ or at most $1/3$ could be decided by classical repetition. This would imply $\mathrm{BQP}\subseteq\mathrm{BPP}$.

There is no unconditional separation here. On that same point-mass data set the actual moment fit has zero couplings, and the empirical estimator is perfect if the population is the point mass. The computation programmed by hand is unrelated to the statistical optimum.

### 5.2 A fitted example forces large tensor rank in one ordering

Take $d=3r$, $B=4$. Construct an array with $r$ distinct nonconstant Walsh bit columns on the $2^\ell$ binary inputs of length $\ell=\lceil\log_2(r+1)\rceil$. Copy the array horizontally three times. Repeat that whole set of rows vertically four times so the training and validation frequencies agree. This uses $N=4\cdot 2^\ell=O(r)$ observations. Heat validation selects zero since the empirical law maximizes the validation likelihood here. For distinct columns the bits are independent and balanced. Each column has correlation one with its two copies and zero with the others. The primary fitted circuit separates into $r$ independent noncommuting triples as in §4.

Project the output to the parities of the first $r$ and the second $r$ variables. The parity strings coincide and are uniform, giving the matrix $2^{-r}I_{2^r}$. A physical address shift adds a common bit to each matched pair, preserving that law. Consequently a tensor train of the **probability law** in the stated variable order needs bond dimension at least $2^r$ across the first cut. Summing out variables and grouping by parity cannot increase the rank across this cut.

If an approximate probability matrix is within $H\le\epsilon$, its total absolute error is at most $2\sqrt2\epsilon$. A row with absolute error less than $2^{-r}$ has its diagonal entry larger than the sum of its off-diagonal magnitudes. At least $(1-2\sqrt2\epsilon)2^r$ rows have this property. Their principal submatrix is strictly diagonally dominant and invertible. This proves a robust rank bound, including for tensor factors with signed entries. For $r=32$ and $\epsilon=0.05$ the bound is at least 3,687,567,197. This number follows by extrapolation from the proof. We checked the learned controls through 96 variables and the full projected law through six.

An efficient classical sampler nevertheless draws one row and independently simulates each three-variable block. Reordering adjacent triples also removes this cut obstruction. The bound is for one ordering of the probability tensor and is not a lower bound for arbitrary classical inference. The tensor experiment below compresses the displacement **amplitude** before convolving with the empirical data.

### 5.3 Two practical simulations of the learned circuit

**Truncated paths.** Each gate is $\cos\theta\,I-i\sin\theta\,G$. The second term maps one bit string to another with a signed scalar. Keep paths with at most $k$ flips and collect equal feature strings, including cancellations. An upper bound $\delta$ on discarded vector norm is the sum of coefficients above degree $k$ in

$$
\prod_e\big(|\cos\theta_e|+s|\sin\theta_e|\big).
$$

For total action $A=\sum_e|\theta_e|$, $\delta\le e^A A^{k+1}/(k+1)!$. The script uses the tighter polynomial coefficients. If $\delta<1$ the normalized retained vector has overlap at least $\sqrt{1-\delta^2}$ with the exact unit vector by projecting onto the retained ray. Measurement and common random shifts cannot reduce classical affinity below this overlap. Thus

$$
H(q,q_k)\le\sqrt{1-\sqrt{1-\delta^2}}.
$$

For fixed $k$ there are polynomially many paths in the gate count. Sequential sampling groups product terms by their common unmeasured suffix. Orthogonality supplies normalized conditional probabilities. No trajectory is rejected. In the 256 primary fits, maximum $A$ was 0.25381. Second order gave a worst numerical bound 0.000699 and a worst measured H discrepancy 0.00002536. The approximation's mean risk was 0.17022515 against 0.17022523 for the exact model. On the more correlated 48-dimensional chain $A=4.88$, so the same order provided no useful guarantee.

**Matrix product simulation.** In a lexicographic sweep all edges leaving axis $i$ commute. Their product has the exact form

$$
P_{i,+}^{Y}\otimes\bigotimes_{j>i}e^{-i\theta_{ij}X_j}
+
P_{i,-}^{Y}\otimes\bigotimes_{j>i}e^{+i\theta_{ij}X_j}.
$$

This has operator bond dimension at most two. Applying it to a matrix product state at most doubles each affected bond. We orthogonalize the suffix, truncate by singular value decomposition and retain the unnormalized approximation. This is a standard use of [matrix product simulation](https://arxiv.org/abs/quant-ph/0301063) with a specific factorization for this circuit.

Write $e_i$ for the square root of the sum of squared singular values discarded across the left-to-right orthogonal truncation after group $i$. These discarded components are orthogonal within a sweep. The triangle inequality and unitarity of subsequent pulses bound the final vector error by $\sum_i e_i$. Normalization and measurement give $H\le\min(1,\sum_i e_i)$ by the preceding ray argument. The reported bounds use floating-point singular values. They are numerical estimates of an exact-arithmetic inequality and do not enclose roundoff. Cost at cap $\chi$ is $O(d^2\chi^3)$ time and $O(d\chi^2)$ memory for one sweep. There is no general promise that a fixed cap suffices. Forty dense checks up to $d=12$ confirmed the error accounting.

| Correlated chain | Active channels | Bound at bond 16 | Bound at bond 64 |
|---|---:|---:|---:|
| 16 variables | 120 | 0.0000179 | $4.36\times10^{-9}$ |
| 32 variables | 493 | 0.007655 | 0.000113 |
| 48 variables | 1,120 | 0.035729 | 0.000801 |

These are distances from the circuit, not from the true density. Each large instance used 1,024 rows with $B=4$. The 48-dimensional grid has $4^{48}=2^{96}$ cells. At cap 64 the classical compilation of its amplitude approximation took about six seconds on the test CPU, excluding angle fitting. The reference label need never enter the tensor network. To draw an output, sample the local isometry sequentially from the compressed state and add a random observed row.

## 6. Comparing high-dimensional statistical error without a full table

For the correlated chain, the first bin is uniform and each subsequent bin adds an independent cyclic increment with probabilities $(0.45,0.25,0.05,0.25)$. Within-cell offsets can be taken uniform. We also tested independent uniform coordinates. Each dimension and family uses one reproducibly generated sample, so this is a stress test rather than a population average across fits.

An exact small marginal gives a lower bound on full Hellinger distance by data processing. For the first $k$ axes in the lexicographic sweep, later groups do not act on these axes. Expand the control of each of the first $k$ groups in its $Y$ eigenbasis with signs $s_i\in\{-1,1\}$. Define $z_j(s)=\sum_{i<j, i\le k}s_i\theta_{ij}$ with axes numbered from 1. The branch amplitude and reduced density matrix are

$$
a_s=2^{-k/2}\prod_{j\le k}(\cos z_j(s)-s_j\sin z_j(s)),\qquad
R_{s,u}=a_s a_u\prod_{j>k}\cos(z_j(s)-z_j(u)).
$$

Indeed, the untouched suffix in each branch is a tensor product of $X$ rotations on zeroes. Its pairwise overlaps give the cosine factors. Transform $R$ through the local isometries from the $Y$ basis and take the diagonal. Convolve that marginal with the empirical prefix. The calculation uses all the learned edges touching the prefix. It does not fit a separate seven-dimensional rule. We checked this expression on 22 dense marginals.

The classical Chow–Liu estimator chooses its tree, number of edges and smoothing by validation without the true graph. It recovered the chain order in all three chain instances. Multiplying the four-by-four matrices of entrywise square roots of true and fitted transition products gives its full Hellinger affinity. The full-dimensional forest error is therefore directly comparable to the Droplet's lower bound.

| Variables | Droplet H, lower bound from first seven | Classical forest H, full law | Droplet fit ms | Forest fit ms |
|---|---:|---:|---:|---:|
| 16 | 0.36364 | 0.14593 | 27.7 | 0.91 |
| 32 | 0.43971 | 0.19843 | 41.7 | 2.43 |
| 48 | 0.44218 | 0.25435 | 62.2 | 5.06 |

Bounds are rounded down. These three medians of three timings measure only classical fitting of controls and forest parameters. They exclude circuit execution, tensor compression, scoring and sampling. The forest already wins on these three chains even with those costs excluded. On uniform inputs the Droplet's prefix bounds were 0.000093, 0.006965 and 0.005575 approximately. The full forest errors were 0, 0 and 0.054319. The last case is inconclusive from that lower bound alone.

### Resolving the uniform case

For uniform truth one can also obtain an upper bound. Write $q_0$ for the same fitted heat rule without interactions, $h=u_t^2$, and $X_a$ for observation $a$. By the arithmetic–geometric mean inequality,

$$
M q_0(x)\ge
\exp\left(\sum_j\min_z N^{-1}\sum_a\log[B h(z-X_{aj})]\right)=l .
$$

Use $l=0$ if any heat entry vanishes. Define $g(s)=B\sum_z h(z)h(z+s)$. Squaring the empirical convolution gives

$$
\chi^2(q_0,U)=N^{-2}\sum_{a,b}\prod_jg(X_{aj}-X_{bj})-1,
\qquad
H(q_0,U)\le\frac{\sqrt{\chi^2(q_0,U)/2}}{1+\sqrt l}.
$$

The second inequality follows by rationalizing the square-root difference pointwise. Let $a_0$ be the overlap of the normalized, bond-32 simulated feature state with the zero string and $e$ its simulation bound. Then $H(q,U)\le H(q_0,U)+\sqrt{1-|a_0|}+e$ by the triangle inequality and contraction under measurement and random shifts. The resulting numerical upper bounds were 0.005871, 0.032691 and **0.049359**. Thus the fitted law beat the selected forest in H on the single 48-variable uniform sample, although its classical fit took longer. The heat-only rule had an upper bound of 0.031672 there. Comparing upper bounds alone cannot order those two errors. Uniform prediction itself is exact on this population. No quantum advantage follows.

## 7. Paired continuous-density benchmark

The primary comparison used 32 new training sets at each of two sample sizes, 4,096 and 65,536, for four distributions. These were a two-dimensional curved periodic ridge with 16 bins per coordinate, a four-dimensional periodic chain and a four-dimensional beta mixture with eight bins, and a six-way cosine interaction with four bins and uniform proper marginals. The high-dimensional tests in §6 are separate. The models had no access to the population formula.

The score includes within-cell error,

$$
H^2(f,\widehat f)=1-\sum_x\sqrt{q_x}\int_{\mathrm{cell}\ x}\sqrt{M f(z)}\,dz.
$$

For the first three families we used eight independently scrambled Sobol integrations of $2^{19}$ points each. The last family used Fourier quadrature with a convergence check. The maximum estimated integration standard error in H was $4.04\times10^{-6}$. The metric is invariant to common invertible changes of coordinates. This estimator depends on coordinate choice, binning, axis order and periodic boundaries.

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Classical grid selector | **0.148919** | 0.742 |
| Classical Wiener-like shrinkage | 0.154066 | 1.122 |
| Earlier nonlinear spectral Droplet | 0.155767 | 1.490 |
| Chow–Liu forest | 0.170154 | 0.431 |
| Reversed channel order | 0.170222 | 1.499 |
| Primary scattering rule | 0.170225 | 1.431 |
| Jointly tuned scattering | 0.170272 | 8.649 |
| Heat kernel without channels | 0.170885 | 1.133 |
| Dephased feature paths | 0.170910 | 1.490 |
| Previous two-pulse quartic rule | 0.172393 | 0.465 |
| Primary, 65,536 simulated shots | 0.185178 | 1.895 |
| Empirical histogram | 0.254091 | 0.157 |

All timings are CPU measurements on an Intel Core i9-14900HX with one numerical thread. We measured binning, fitting, any validation and 1,024 density queries, excluding target generation and scoring. We took the median of three interleaved repeats per fit then the median over data sets. The primary row computes the exact convolution classically. The shot row adds multinomial draws and a query table. It does not measure a physical circuit. The grid selector validates thresholded Fourier, cosine, empirical and dyadic estimators. All models received the same rows within a trial.

| Primary minus comparator | Mean paired H difference | Nominal 95% interval |
|---|---:|---:|
| No scattering | −0.000660 | [−0.000666, −0.000653] |
| Dephased paths | −0.000684 | [−0.000691, −0.000678] |
| Previous quartic | −0.002168 | [−0.002601, −0.001735] |
| Forest | +0.000071 | [−0.000191, +0.000333] |
| Grid selector | +0.021307 | [+0.020758, +0.021855] |

The intervals use within-group paired variances and a Welch–Satterthwaite approximation across eight equally weighted groups, conditional on numerical integration. They are descriptive, without adjustment for multiple comparisons. In 4 of 256 trials the primary H was lower than the grid selector's. In none was the primary CPU time lower. A dephased path evolves the feature probabilities with the squared gate elements, ignoring interference. Most of the improvement over the heat rule came from the four-variable chain at $N=4096$, where mean H fell from 0.17598 to 0.17091. The six-variable interaction had almost no response because the learner uses pairwise displacement statistics and all population pair marginals are uniform. A finite-sample bandwidth or a different rotation order does not supply a missing high-order signal.

Repeating the same learned sweep 3, 9 and 33 times gave respective mean H of 0.16928, 0.17104 and 0.17819. Those additional comparisons are exploratory. At 4,096, 65,536 and 1,048,576 simulated shots the primary table reached 0.36602, 0.18518 and 0.17116. The 65,536-shot table had larger error than direct evaluation of the same law in all 256 cases. With squared Hellinger loss, concavity of affinity implies that a random output histogram cannot improve on the risk of its mean law in expectation.

The median full compiled circuit had about 89,513 gates, including 49,871 Toffolis. The displacement-only circuit had a median of 582 gates and used at most 13 wires on the benchmark. It is the more economical implementation for ordinary observations. The resource counts exclude native synthesis, routing, noise and error correction. The classical algorithm likewise need only sample the displacement when the user wants draws. If a complete density table is required, the output cost has to be paid by either approach.

## 8. Interpretation and limits

The two useful outcomes are a small physical test of order dependence and an explicit separation between programmability and statistical learning. The freely controlled family contains universal circuits. The fitted examples were tractable, even where the lower-order path expansion alone failed. The analysis neither proves a polynomial simulation of every possible fitted instance nor rules out quantum advantage for all density estimators.

For fixed dimension the primary rule can be used in a consistent refining-grid scheme. Let the dyadic bin count grow with $M/N\to0$. Then the empirical histogram converges in Hellinger distance by the bound $\mathbb E\|\sqrt p-\sqrt P\|^2\le M/N$ on true cell masses and convergence of dyadic cell averages. The maximum heat time is fixed in lattice units, so the corresponding continuous kernel width vanishes uniformly over the finite time list. Translation continuity in $L^1$ and contraction of convolution give convergence of the heat-smoothed law. The total absolute pulse angle is at most $\binom d2(\pi/4)\sqrt{M/N}\to0$, so unitary evolution, measurement and the shared random shift add a vanishing error. This argument offers no dimension-independent rate. The stress tests show why simply increasing the number of channels need not learn higher-order dependence.
