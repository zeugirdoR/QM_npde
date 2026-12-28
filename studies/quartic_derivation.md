# Interacting Droplets with quartic mode scattering

## What the experiment establishes

Two species with one excitation each implement genuine four-wave scattering. Two explicit number-conserving Hamiltonians fail to commute, and the measured density depends on their order. In a 24-qubit ideal circuit the final two-register state had numerical Schmidt rank 64 out of 64. A classical algorithm nevertheless reproduces the entire address distribution at arbitrary depth for this family, including when the grid has exponentially many cells relative to dimension.

The primary rule improved over empirical counts on average. Its mean continuous Hellinger distance was 0.17175 against 0.14930 for a classical grid selector. Among the 256 paired samples, the primary formula ran faster on a CPU in all 256 and had lower error on 50. Its tuned version lost to the grid selector in both aggregate measures. **There is no demonstrated quantum advantage.** Timings measure classical computations. The circuit tests use ideal gate simulation. No physical device or postselection was used.

## 1. Estimation target

Use ordinary observations in $[0,1)^d$ with $B=2^b$ equal bins per coordinate. The joint grid is $G=(\mathbb Z_B)^d$ with $M=B^d\ge4$, $m=\log_2 M$ address bits. Let $n_x$ be counts from $N$ observations, $p_x=n_x/N$, $v_x=\sqrt{p_x}$ and $c=Fv$ for the unitary discrete Fourier transform on $G$. All mode arithmetic is coordinatewise modulo $B$. No factorization of the statistical distribution into marginals is assumed.

The earlier self-dual ignorance discrepancy $I_{1/2}(P:Q)=2\|\sqrt P-\sqrt Q\|^2$ gives $D_x=I_{1/2}(\delta_x:p)=4(1-v_x)$. With the same unit reference and escort exponents $1/2$, the action in the unnormalized root $y$ is

$$
\sum_x D_xy_x+2\sum_x(y_x-1)^2=2\|y-v\|^2+2M-2 .
$$

This supplies the empirical root as the target. The Fourier geometry, periodic boundaries, threshold, two species, and couplings below are explicit estimator design choices. They do not follow uniquely from the ignorance principle. The two regularization steps have different objectives. Neither sees the true density.

## 2. Two quartic Hamiltonians

Let $a_k,b_l$ be annihilation operators of two distinguishable species. In the sector with one excitation of each species,

$$
|k,l\rangle=a_k^\dagger b_l^\dagger|\mathrm{vac}\rangle,\qquad
|i,j\rangle\langle k,l|=a_i^\dagger b_j^\dagger b_l a_k .
$$

The identity on the right holds after restricting to that sector. Thus every transition below is quartic in the mode operators. A compact digital implementation uses two address registers of $m$ two-level Droplets. Quartic order describes the mode Hamiltonian, not the number of address qubits per compiled gate. No direct optical Kerr hardware is assumed.

Prepare $|c\rangle_A|c\rangle_B$ from the same count table, once per register. Each comes from a tree of conditional $R_y$ rotations followed by a product Fourier transform. For a prefix whose child counts are $n_0,n_1$, the angle is $2\operatorname{atan2}(\sqrt{n_1},\sqrt{n_0})$. This uses [controlled-rotation state preparation](https://arxiv.org/abs/quant-ph/0407010). All loads are counted.

### Weak-mode exchange

Define $L=\{0\}\cup\{k:|c_k|^2\ge\tau^2\log(M)/N\}$ and $W=G\setminus L$. The primary rule uses $\tau=1/2$. These are strong and weak empirical coefficients, not necessarily low and high spatial frequencies. For unitless pulse area $\theta$ use $U_E=\exp(-i\theta H_E)$, where

$$
H_E=i\sum_{w\in W,l\in L}
\left(a_l^\dagger b_w^\dagger b_l a_w
-a_w^\dagger b_l^\dagger b_w a_l\right).
$$

In the ordered pair $(|w,l\rangle,|l,w\rangle)$ the unitary is a real rotation with first row $(\cos\theta,-\sin\theta)$. Initially the two amplitudes are equal. Write $\nu=\cos\theta-\sin\theta$, $\mu=\cos\theta+\sin\theta$ and $\eta=\sum_{w\in W}|c_w|^2$. The signal's weak-band population after exchange is

$$
P_A(W)=\eta^2+\nu^2\eta(1-\eta).
$$

The choice $\theta=\pi/4$ minimizes this population and gives $\eta^2$. Information lost from the signal can remain in the reference. The weak–weak component is unchanged. This last fact proves important on sparse data.

### Scattering into distinct mode pairs

For each nonzero total momentum $K$, define

$$
|A_K\rangle=|K,0\rangle,\quad |B_K\rangle=|0,K\rangle,\quad
|R_K\rangle=\frac1{\sqrt{M-2}}\sum_{j\ne0,K}|j,K-j\rangle .
$$

Drive the rotation $U_S=\exp(-i\beta H_S)$ with

$$
H_S=i\sum_{K\ne0}(|B_K\rangle\langle R_K|-|R_K\rangle\langle B_K|)
=\frac{i}{\sqrt{M-2}}\sum_{\substack{K\ne0\\j\ne0,K}}
\left(a_0^\dagger b_K^\dagger b_{K-j}a_j-\mathrm{h.c.}\right).
$$

For instance, along a cyclic axis of length eight this connects $(1,2)$ to $(0,3)$. The unordered pair of mode indices changes. Both drives conserve species numbers and total momentum. Each $R_K$ is one normalized superposition. The internal combinations orthogonal to it are invisible to this pulse.

For any $K\in W$, $H_E|A_K\rangle=i|B_K\rangle$, $H_S|A_K\rangle=0$ and $H_S|B_K\rangle=-i|R_K\rangle$. Therefore

$$
[H_E,H_S]|A_K\rangle=-|R_K\rangle .
$$

This gives a unit lower bound on the commutator norm when $W$ is nonempty. It does not by itself guarantee order dependence of every measured observable. Section 4 checks the actual density.

### Fitting the scattering angle

After exchange write $B_K,R_K$ for the complex amplitudes on those directions, set their zero entries to zero and use $a=\|B\|^2$, $r=\|R\|^2$, $z=\operatorname{Re}\langle B,R\rangle$. The scattering pulse acts by

$$
B'=\cos\beta\,B+\sin\beta\,R,\qquad
R'=\cos\beta\,R-\sin\beta\,B .
$$

Maximizing the final signal's constant-mode population is equivalent to maximizing $\|B'\|^2$, since the $(0,0)$ amplitude is unchanged. The two-by-two real eigenproblem gives

$$
\boxed{\beta_*=\tfrac12\operatorname{atan2}(2z,a-r)},\qquad
\|B'\|^2=\tfrac12\big(a+r+\sqrt{(a-r)^2+4z^2}\big)
$$

with $\beta_*=0$ at the tie $a=r,z=0$. This is the optimal common angle for this single roughness criterion. It need not minimize Hellinger risk and may undo part of the weak-band improvement. The mask and the angle are calculated from the data classically. Section 5 shows that the classical computation already contains what is needed to output the density.

## 3. Unconditional readout and digital circuit

For spectral amplitude matrix $C$ of the pair after both pulses, put $Y=F^\dagger C(F^\dagger)^\mathsf T$. Measure the signal in position space and ignore the reference,

$$
q_x=\sum_y |Y_{xy}|^2,\qquad \widehat f(t)=M q_x\quad (t\in\text{cell } x).
$$

Unitarity gives $\sum q_x=1$. The reduced signal can be mixed. The probability root is the vector of row norms. There is no claim that a pure positive root remains in the signal. Applying the inverse Fourier transform to the reference is optional. The QASM omits it. Every shot returns one address, including addresses outside the observed support. There is no success flag, rejection or retry.

The compiler uses classical lookup gates for membership in $L$. For mixed pairs it sorts the addresses reversibly, rotates the orientation bit and undoes the sorting and flags. To implement scattering, first compute $(j,l)\mapsto(j,K=j+l)$. A reversible linear transformation on the bits of $j$, selected by $K$, sends $K$ to address 1 and fixes address 0. This maps the internal set of labels to $2,\ldots,M-1$. An inverse preparation maps their uniform superposition to address 2 and fixes 0. Rotate 0 against 2 only for $K\ne0$ and undo all changes of basis. The uniform preparation first sets the most significant one with the correct power-of-two weights and then fills its lower bits with equal amplitudes. These steps avoid listing every four-mode transition.

The compiler uses CNOT, Toffoli, single-qubit gates and controlled phases. The controlled address transforms synthesize the stated unitary, including the many-body interaction. This is an ideal digital construction. No hardware-specific compilation, error model or physical realization of a new elementary interaction was assumed.

## 4. A direct experimental check

On an $8\times8$ grid, use counts 8, 3, 1 at addresses 0, 1, 9, respectively, and zero elsewhere. Here $\theta=\pi/4$ and $\beta_*=1.1868611868$. Run the two 24-qubit programs with the **same fitted angles**. Only the pulse order changes. Record membership in $\{0,1,9\}$, dividing by all shots.

| Quantity | Exchange then scatter | Scatter then exchange |
|---|---:|---:|
| Ideal probability on those cells | 0.624308 | 0.734542 |
| Seeded simulated hits out of 4,096 | 2,556 | 3,030 |
| Total logic gates before native decomposition | 692 | 692 |

The full address laws differ by TV 0.122118 and Hellinger distance 0.104123. These distances compare the two circuits to each other. They do not measure accuracy against a population. At 4,096 independent shots per order, a one-sided difference of at least 0.055 in these event frequencies has probability at most $\exp(-4096\cdot0.055^2)<4.2\times10^{-6}$ under equal event probabilities, by Hoeffding's inequality for the difference. The ideal gap is 0.110234. A future physical test should interleave both orders and investigate differential noise. This is an illustrative test chosen for a visible effect. It is not evidence against classical computation.

The first circuit gave 64 nonzero Schmidt coefficients above $10^{-10}$, with the smallest about 0.01598 and bipartite entropy about 1.04 bits. Full rank does not imply maximal entanglement. Even a failure of a small exact Schmidt decomposition leaves other simulation methods available. Compare the sufficient conditions in [Vidal's simulation result](https://arxiv.org/abs/quant-ph/0301063).

A sparse gate interpreter replayed 27 serialized programs including alternative dimensions, reversed order and longer pulse strings. It tracked the scratch wires and verified that they returned to zero. Maximum absolute probability and state-amplitude differences against an independent pair-momentum simulation were below $1.3\times10^{-15}$ and $1.1\times10^{-15}$. The witness shots are multinomial draws from the resulting ideal probabilities.

## 5. Why classical simulation succeeds

### One round in almost linear grid time

Let $\ell=F^\dagger(1_L c)$, $h=v-\ell$, and $e=\mathbf1/\sqrt M$. All spatial fields here are real by conjugate symmetry. The position amplitude after exchange is

$$
Y_E=\ell\ell^\mathsf T+hh^\mathsf T+\mu\ell h^\mathsf T+\nu h\ell^\mathsf T.
$$

Use $D(x)=x-\mathbf1\,\mathrm{mean}(x)$ and $t=(M-2)^{-1/2}$. In the next equations tildes mean inverse transforms over the total momentum. Direct substitution gives

$$
\widetilde A=D[c_0(\ell+\nu h)],\quad
\widetilde B=D[c_0(\ell+\mu h)],\quad
\widetilde R=t\big[\sqrt M\,D(\operatorname{diag}Y_E)-\widetilde A-\widetilde B\big].
$$

The last equation follows because the sum over all pairs of total $K$ Fourier-transforms to the real-space diagonal times $\sqrt M$. Remove the two endpoints and omit the $K=0$ sector. Compute the angle using these spatial vectors by Parseval. Write $\Delta B=\widetilde{B'-B}$, $\Delta R=\widetilde{R'-R}$. The full amplitude is exactly

$$
Y=Y_E+e\Delta B^\mathsf T
-t(\Delta R e^\mathsf T+e\Delta R^\mathsf T)
+\sqrt M t\operatorname{Diag}(\Delta R).
$$

This is a matrix of rank at most four **plus a diagonal**. The diagonal can give full Schmidt rank. Writing $Y=JK^\mathsf T+\operatorname{Diag}(d)$ with four columns in each factor gives the complete output in linear time after the transforms,

$$
q_x=J_x(K^\mathsf TK)J_x^\mathsf T+2d_x J_x K_x^\mathsf T+d_x^2 .
$$

The code uses $J=[\ell,h,e,-t\Delta R]$, $K=[\ell+\mu h,\nu\ell+h,\Delta B-t\Delta R,e]$. Counting and fitting require $O(Nd+M\log M)$ arithmetic with $O(M)$ grid storage. The circuit and this ordinary classical estimator have exactly the same statistical risk, data set by data set, before shot noise. Eighty direct checks against the full two-register state gave error below $3.4\times10^{-16}$.

### Reusing the same two registers at arbitrary depth

The test reuses both registers coherently with fixed $L,W$ and any pulse sequence with real angles common to all momentum sectors. Exchange acts on every mixed pair by the same two-dimensional rotation. Each scattering pulse adds one constant amplitude to every internal pair with total $K$. After any number of pulses the internal entries consist of the exchange-only solution at cumulative exchange angle plus three corrections per $K$. They apply to pairs of the same class, weak–strong pairs and strong–weak pairs. The two endpoints are tracked separately. This closure follows by induction under each of the two rotations. At $K=0$ scatter is the identity and corrections vanish.

For a reproducible recurrence let $L^+=L\setminus\{0\}$, let $*$ denote ordinary circular convolution, and for $K\ne0$ define

$$
r_K=(c*c)_K-2c_0c_K,\quad
m_K=((1_Wc)*(1_{L^+}c))_K,\quad
j_K=(1_W*1_{L^+})_K.
$$

Call the three corrections $f,g_1,g_2$, initially zero. Exchange rotates $(g_1,g_2)$ exactly as the mixed pairs, updates the cumulative angle $\alpha$, and rotates the endpoint pair $(A_K,B_K)$ when $K\in W$. Immediately before scattering the internal amplitude is

$$
R_K=\frac{r_K+2(\cos\alpha-1)m_K+(M-2-2j_K)f_K+j_K(g_{1K}+g_{2K})}{\sqrt{M-2}} .
$$

Rotate $(B_K,R_K)$ and add $(R'_K-R_K)/\sqrt{M-2}$ to all three corrections. Arbitrarily many rounds therefore require only a constant number of length-$M$ vectors for propagation.

To evaluate row norms, define the spatial strong projection $P=F^\dagger 1_L F$. Correcting the endpoints by two outer products, the final spatial matrix has the form

$$
Y=JK^\mathsf T+\operatorname{Diag}(d)+(I-P)\operatorname{Diag}(u)P+
P\operatorname{Diag}(w)(I-P),
$$

where $d,u,w$ are $\sqrt M$ times the inverse transforms of $f,g_1-f,g_2-f$. The last two matrices have row vectors in orthogonal subspaces. Their diagonals are given by convolutions with the squared projection kernel. Their cross terms with $JK^\mathsf T$ use only projections of a few columns. For their row norms let $V_L$ be the retained columns of $F^\dagger$, so $P=V_L V_L^\dagger$. The first squared row norm is that of $(I-P)\operatorname{Diag}(u)V_L$. The second is the diagonal of $P\operatorname{Diag}(w^2)P$ minus the squared row norm of $P\operatorname{Diag}(w)V_L$. Processing the columns in bounded batches gives $O(DM+(1+|L|)M\log M)$ time and $O(M)$ working memory for $D$ pulses. The implementation in **repeat.py** passed 96 independent comparisons with the full pair calculation, with maximum probability error $7.8\times10^{-16}$.

### Large grids admit an exact sparse algorithm

Let $S$ be the number of occupied cells. For nonnegative empirical roots,

$$
|c_k|^2\le|c_0|^2=\frac{(\sum_x\sqrt{p_x})^2}{M}\le S/M.
$$

If $S/M<\tau^2\log(M)/N$, the mask must be $L=\{0\}$. Otherwise $M\le SN/(\tau^2\log M)$. In the latter case even dense pair simulation is polynomial in sample count for a fixed positive threshold scale. This is an arithmetic bound. A polynomial-size table can still be impractically large.

In the sparse branch each nonzero $K$ sees the same three-dimensional rotation on $(A_K,B_K,R_K)$. All other directions are stationary. Initially,

$$
\widetilde A=\widetilde B=c_0(v-c_0e),\qquad
\widetilde R=\frac{\sqrt M(p-\mathbf1/M)-2\widetilde A}{\sqrt{M-2}} .
$$

These vectors are constant across all unseen cells. Multiply the $3\times3$ rotation matrices once. Apply their product to the $S$ occupied entries and a single representative for the other $M-S$ entries. In the spatial update formula start from $vv^\mathsf T$ and include $\Delta A e^\mathsf T$ as well as $e\Delta B^\mathsf T$. Weight the unseen entry by $M-S$ when computing the Gram matrix. The algorithm needs $O(D+S)$ arithmetic after counting. Sorting the occupied addresses enables density queries and draws without allocating the full table. The sampler maps a random rank among unseen addresses to the corresponding missing address by binary search. No proposal is rejected. Sixty small-grid checks agreed with dense simulation within $2.3\times10^{-15}$.

This yields **polynomial classical inference for every grid size and pulse depth** under the stated common-angle, fixed-mask construction, in real arithmetic with address handling polynomial in $m$. The claim concerns the chosen measurement and standard classical input. It does not cover arbitrary momentum-dependent coupling tensors, extra interacting species or coherent oracle input. A finite-precision implementation must resolve any near ties in threshold comparisons consistently.

### Statistical obstruction on sparse grids

The invariant active weight in this sparse sector is

$$
w=2a(1-a)+\|\widetilde R\|^2,\qquad a=c_0^2.
$$

The state changes by at most $2\sqrt w$ in Euclidean norm at any depth. Since the initial state has no signal amplitude on unseen cells, the final mass on unseen cells is at most $4w$. Against the uniform law $U$, Cauchy–Schwarz on the occupied and unoccupied sets yields

$$
H(q,U)\ge \sqrt{\left[1-\sqrt{S/M}-2\sqrt w\right]_+}.
$$

Take $d=32,B=4,N=S=4096$, one observation per occupied cell. Then $M=2^{64}$, $w\approx0.000244140625$, and **every depth and angle sequence in this family has $H(q,U)>0.9842$**. The fitted one-round law gives $H=0.992157$ with only 0.0244% mass on unseen cells. Under a uniform truth, the chance of any training collision is at most $\binom{4096}{2}/2^{64}<4.55\times10^{-13}$. This failure occurs with overwhelming probability on a particularly simple population. The uniform estimator is exact there. The previous spectral filter approached uniform on such grids. This new interaction has the opposite failure mode, preserving the empirical spikes.

### Fixed-dimensional limit

These sparse-grid failures are compatible with consistency for the primary one-round rule at fixed dimension. Take refining dyadic grids with $M\log M=o(N)$. The weak population is bounded by $M\tau^2\log M/N$, so exchange changes the joint state by a vanishing norm. Before exchange, the initial internal collective norm is bounded by $(\sqrt M\|p\|+2)/\sqrt{M-2}$. For a density, the maximum true cell mass vanishes and $\mathbb E\|p\|^2$ is at most that maximum plus $1/N$. The collective norm after exchange therefore also tends to zero in probability.

To check scattering, its squared change is $2(1-\cos\beta_*)(a+r)$ in the notation of §2. This is at most $6r$ when $a\le2r$. Otherwise $|\beta_*|\le |z|/(a-r)\le2\sqrt{r/a}$, giving the same bound. Thus the entire one-round state converges in norm to the original pair. Taking row norms is contractive. For true cell probabilities $P$, $\mathbb E\|\sqrt p-\sqrt P\|^2\le M/N$, and the dyadic population histograms converge in $L^1$, hence in Hellinger distance. The estimator is consistent under that schedule. A table from $L_s$ unconditional shots has additional expected squared root error at most $M/L_s$ relative to its generating law. This result gives no dimension-independent rate.

## 6. Statistical and runtime experiment

There were 32 fresh independent training sets per family and sample size. We used $N=4096$ and $65{,}536$. The four families were a two-dimensional curved periodic ridge with $B=16$, a four-dimensional periodic chain with $B=8$, a four-dimensional beta mixture with $B=8$, and a six-way cosine interaction with $B=4$ whose proper marginals are uniform. The grid and density output contract were held fixed within each group. Synthetic truth was used only to draw rows and score the result.

The target metric was continuous Hellinger distance with $0\le H\le1$,

$$
H^2(f,\widehat f)=1-\sum_x\sqrt{q_x}\int_{\text{cell }x}\sqrt{M f(y)}\,dy .
$$

This includes the within-cell approximation error. Eight independently scrambled Sobol integrations of $2^{19}$ points each were used for the first three problems. The cosine family used Fourier integration checked at two cutoffs. The largest estimated integration standard error of H was $4.90\times10^{-6}$. The metric is invariant under common invertible reparameterizations, while the fitted grid and periodic convention remain coordinate choices.

The tuned version chooses $\tau$ from 0.25, 0.375, 0.5, 0.75 and 1 and a multiplier on $\beta_*$ from 1, 0.5 and 0. It scores the final quarter of the training data after fitting the first three quarters, then refits on all rows. A uniform floor of 0.001 is used in validation log loss only. The tuning selected full scattering on 195 data sets and switched it off on 61. The primary fixed rule retains both pulses throughout. Classical competitors include the earlier nonlinear spectral rule, validated heat smoothing, Wiener-like shrinkage, a Chow–Liu forest and a selector over Fourier, cosine, empirical and dyadic grids.

| Method | Mean H | Median CPU ms |
|---|---:|---:|
| Classical grid selector | **0.149304** | 0.734 |
| Classical Wiener-like filter | 0.153494 | 1.153 |
| Earlier nonlinear Droplet | 0.155686 | 1.464 |
| Heat smoothing of roots | 0.162903 | 1.567 |
| Classical Chow–Liu forest | 0.170006 | 0.440 |
| Tuned quartic rule | 0.170736 | 4.695 |
| Both quartic pulses | 0.171750 | 0.473 |
| Exchange alone | 0.171777 | 0.459 |
| Both pulses, 65,536 simulated shots | 0.190079 | 0.798 |
| Raw empirical law | 0.253643 | 0.157 |

Timings cover binning, training, any validation and 1,024 queries. We took the median of three interleaved repeats per trial and then the median over 256 trials. The host was an Intel Core i9-14900HX with one numerical thread. Population scoring and data generation are outside timing. The Droplet rows use the **classical formula** in §5. The finite-shot row additionally draws a multinomial table. None of these numbers measure a quantum device, queue, circuit compilation or noise mitigation.

| Mean paired H difference | Estimate | Nominal 95% interval |
|---|---:|---:|
| Both pulses minus exchange alone | −0.00002781 | [−0.00002841, −0.00002720] |
| Both pulses minus classical grid | +0.022446 | [+0.021965, +0.022926] |
| Tuned quartic minus classical grid | +0.021432 | [+0.020946, +0.021919] |
| Both pulses minus earlier nonlinear rule | +0.016064 | [+0.015435, +0.016692] |

The intervals use paired within-group variances, equal group weights and a Welch–Satterthwaite approximation. They describe variation in the training data for this fixed suite, conditional on the numerical integration, without multiple-testing correction. The small mean benefit of scattering is about 0.016% relative to exchange alone. Its median change to the output law was only 0.0000351 in H. On the six-way example at $N=4096$, the primary rule scored 0.28641 and the grid selector 0.20392. The complete group table and win counts appear in **report.txt**.

### Larger angles, repeated interactions and finite readout

The angle maximizing signal DC power had median 0.002859 radians in the main benchmark, with range −0.010415 to +0.031202. The separate circuit witness was chosen to make order dependence visible and has a much larger fitted angle. To test whether the small benchmark angles explained the result, we repeated the same two pulses coherently on the same registers. We held the angle fixed across rounds, with no intermediate readout. Round counts 1, 9 and 33 give identical exchange-only evolution because eight applications of the exchange alone give a full turn. These are exploratory comparisons.

| Angle rule | 1 round | 9 rounds | 33 rounds |
|---|---:|---:|---:|
| Fitted once | 0.171750 | 0.171512 | 0.175633 |
| Fixed $\pi/4$ | 0.172438 | 0.219934 | 0.232069 |

A single fixed $\pi/16$ pulse achieved 0.170255. The stronger $\pi/2$ transfer gave 0.215321. These results show that maximizing DC population buys little in this suite and is an imperfect surrogate for Hellinger risk.

At 4,096, 65,536 and 1,048,576 shots, the primary table had mean H of 0.35945, 0.19008 and 0.17307. The table at 65,536 had higher H than its own generating law in every trial. For any fixed true density, expected squared H of the empirical output histogram cannot improve over its mean law, by concavity of the square root. A task requiring only draws would avoid table reconstruction. The sparse classical sampler in §5 also offers that output directly.

### Gate budget

For the fixed two-pulse circuit the direct compiler requires 32–48 logical qubits across the suite. Median gate count was 183,158 per sample, including 102,172 Toffoli gates and 11,770 single-qubit $R_y$ gates. This includes the two input preparations, band lookup, both interactions, uncomputation and inverse signal transform. Counts were calculated from the compiler structure and matched actual generated gate lists on one fit from each group. They are implementation costs, not lower bounds. Native gate synthesis, connectivity, readout latency, repetition overhead, noise, fault tolerance and fitting the classical controls would also matter in an end-to-end comparison.

## 7. Interpretation

Noncommutation, interference and substantial entanglement can change a density without making its observable expensive to reproduce. The structural restriction here is that the scattering pulse couples only one collective direction per total momentum and uses the same angle across sectors. Exchange distinguishes just two spectral classes. These properties close the recurrence in §5. The same restricted dynamics also barely changes sparse empirical data.

This argument is specific to the constructed family. More general interacting-particle dynamics can support [universal quantum computation](https://arxiv.org/abs/1205.3782), which alone says nothing about the difficulty of the density marginal or the quality of its risk. A stronger candidate would need to couple many independent internal directions and move probability into statistically plausible unseen regions. It would still have to outperform a classical algorithm with identical input and output access. Neither property follows from increasing the number of quartic pulses here.
