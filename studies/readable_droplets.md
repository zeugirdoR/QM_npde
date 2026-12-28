# Independently readable Droplets for multivariate density estimation

**The network can reveal many distinct correlations in a single measurement setting. The tested estimator gained little from using them.** On 576 ordinary fits, retaining the full pair information changed mean Hellinger loss by only $+4.94\times10^{-8}$ relative to preserving the same one-site means. A classical quadratic estimator had lower average loss and took less CPU time. On 192 high-order stress tests, the network beat the separately tuned dephased control but lost to a dephased control with matched angles and to classical dual shrinkage. A classical matrix product state also approximated the density on 24 additional 78-site examples.

These are numerical experiments on classical hardware. The study tests a proposed circuit design inspired by square-root density estimation. The ignorance principle alone does not uniquely specify the gates, coupling strengths, basis partition or readout. The construction uses a classical pilot, quantum features and a classical density decoder. There is no experimental quantum timing or demonstrated quantum advantage.

![Paired Hellinger differences for ordinary and stress-test families](readable_droplets.png)

## 1. How to read every excitation

Use $b$ bits for each of $d$ variables on the unit cube. With $D=2^{bd}$ equal-volume cells, a vector of cell masses $q$ defines a density $Dq_y$ in cell $y$. Let $v=\sqrt{p}$ be the square root of the normalized pilot masses. Partition its real orthonormal Walsh expansion into a fixed component $r_0$ and $N$ variable components $r_i$, each supported on a disjoint set of modes in the transform domain. Then

$$
v=r_0+\sum_{i=1}^N r_i,\qquad
\langle r_i,r_j\rangle=0\quad(i\ne j),\qquad
\sum_{i=0}^N\|r_i\|^2=1.
$$

The fixed component is a classical reference. Each variable component has its own qubit. Use indices 1 through $N$ for qubits in the mathematics and 0 through $N-1$ in code. A site has a ground state and one excitation, with $n_i=(I-Z_i)/2$. Its phase-sensitive readout is $X_i=|0\rangle\langle1|+|1\rangle\langle0|$. Thus each excitation is addressed separately through its quadrature. The experiment does not simultaneously measure occupation and quadrature.

Prepare each site in $\cos\alpha_i|0\rangle+\sin\alpha_i|1\rangle$. Apply one pulse on every unordered pair. The real antisymmetric generators are the rotations $|11\rangle\langle00|-|00\rangle\langle11|$ and $|10\rangle\langle01|-|01\rangle\langle10|$. Exponentiating them gives

$$
U_{ij}(a,c)=\exp\{-i[(a+c)Y_iX_j+(a-c)X_iY_j]/2\}.
$$

The even sector rotates by $a$ and creates or annihilates a pair. The odd sector rotates by $c$ and exchanges a single excitation. The pulse conserves parity while allowing total excitation number to change. Overlapping gates generally fail to commute, as $[Y_iX_j,Y_jX_k]=2iY_iZ_jX_k$. In code order, apply the pairs among sites 1 through $N-1$ lexicographically, then $(0,j)$ in increasing $j$. All sites receive a final $R_y(-\pi/2)$ and computational readout.

Write $s_i=1-2\,\mathrm{bit}_i$. One shot defines the entire mass vector

$$
q_s(y)=\left[r_0(y)+\sum_{i=1}^N s_i r_i(y)\right]^2.
$$

Orthogonality gives $\sum_y q_s(y)=1$ for every sign pattern. It is safe to use every shot. With $x_i=\mathbb E s_i$ and $M_{ij}=\mathbb E(s_i s_j)$, the average equals

$$
q=\sum_{i=0}^N r_i^2+2\sum_i x_i r_0 r_i+
2\sum_{i<j}M_{ij} r_i r_j .
$$

Products here are cellwise. One setting estimates all $N(N+1)/2$ features. Their sampling errors can be correlated. The sample average is normalized, nonnegative and unbiased for $q$, although Hellinger loss itself is nonlinear. No tomography, intermediate measurement, measurement-dependent pulse or discarded outcome is needed. A shot supplies a vector of coefficients for a classical density, rather than a direct draw from the target distribution.

### Independent readout and independent control

There is an analytic local controllability check. Expand about the vacuum with small independent input angles and pair creation angles and with exchange initially zero. To first order,

$$
|\psi\rangle=|0^N\rangle+\sum_i\alpha_i|i\rangle+
\sum_{i<j}a_{ij}|ij\rangle+O(\|\theta\|^2).
$$

Here $|i\rangle$ and $|ij\rangle$ mark the excited sites. Hence $x_i=2\alpha_i+O(\|\theta\|^2)$ and $M_{ij}=2a_{ij}+O(\|\theta\|^2)$. The moment Jacobian is twice the identity in these controls at the origin. Independent small changes are physically possible. Their effect on the density is limited by the rank of the columns $2r_i r_j$ for $0\le i<j\le N$, at most $\min(D-1,N(N+1)/2)$.

On the 576 ordinary fits the median rank rose from 8 for one-site columns to 36 including pairs, with a maximum of 78. We also differentiated the actual circuit in 54 fits. For a 12-site six-variable fit with seed 3470502378, the decoder and independent edge derivatives both had rank 78. Two shared pulse strengths gave rank 2, or 14 allowing all input angles to vary independently at fixed basis. The primary estimator ties angles and does not fit 78 free parameters. Rank used an absolute singular-value cutoff of $10^{-10}$. The maximum directional derivative discrepancy against central differences was $1.57\times10^{-10}$.

A three-site demonstration isolates the effect. From vacuum apply $U_{12}(\pm\pi/4,0)$ and $U_{01}(\pi/4,\pi/4)$ in code indices. All three means vanish. The three pair moments are $(1,\pm1,\pm1)$. Using the four rows of a Walsh sign matrix divided by four, the decoded laws are $(5,1,1,1)/8$ and $(1,1,1,5)/8$. Their total variation is $1/2$. Independent edge signs give the uniform law. This verifies a measurable pair effect even when all one-site histograms agree.

## 2. Training without circuit feedback

The common pilot selects a histogram smoother by a 75/25 training and validation split, fits root spectral gains, refits on the observations and applies the existing tangent correction using leave-one-quarter-out roots. The exact recipe is in model.pilot, study.tangent and turns.source. For real Walsh transform $W$, let $z=Wv$ and let $z_{-h}$ be the four transformed leave-one-quarter-out pilot roots. Compute

$$
E_k=z_k^2,\qquad V_k=\tfrac34\sum_{h=1}^4(z_{-h,k}-\bar z_k)^2 .
$$

Select nonconstant modes with $10^{-26}<E_k\le V_k$ and $V_k>10^{-22}$. Sort by increasing $E_k/V_k$ and split into $N$ nearly equal-count blocks. Reconstruct $r_i=W^T 1_{B_i}Wv$ and put all remaining modes in $r_0$. Sum $E_k,V_k$ within blocks to get $E_i,V_i$. Encode the signal-to-noise ratio via

$$
2\alpha_i=\operatorname{atan2}(\sqrt{E_i},\sqrt{\tau V_i}),\quad
a=A/(N-1),\qquad c=C/(N-1).
$$

Empty blocks have zero input angle. The primary width is $N=d\min(b,2)$. For the larger test use $m=bd$ and $N=m(m+1)/2$. That choice separates network width from the logarithm of grid size. The same pilot and feature basis are available to the controls.

We searched 3,645 schedules on 96 previously available development datasets from the ordinary families. The selected $(\tau,A,C)$ were $(1,1.5,0.6)$ for the coherent network, $(0,0.125,2)$ for independent edge-sign randomization and $(1,1.5,-0.25)$ for the product-state approximation. The dephased optimum initializes every nonempty site in the plus state. Its density basis still depends on data. Calibration uses simulated population scores on the development suite. The trial observations and scores are separate. This is an offline benchmark with familiar population families, so out-of-family performance remains open.

An exploratory variant adapts each edge before execution. Let $c_{ij}$ be the cosine between the four centered leave-one-quarter-out root fluctuations projected onto $r_i$ and $r_j$, and $h_i=E_i/(E_i+V_i)$ with zero for empty blocks. The 99-point development search selected

$$
a_{ij}=\frac{A+0.125 c_{ij}}{N-1},\qquad
c_{ij}^{\rm pulse}=\frac{C+0.5(h_i-h_j)}{N-1}.
$$

These pulses use classical training observations. No output from the circuit participates in constructing them. The variant was explored on the same primary test suite and needs a new test for confirmation.

## 3. The fundamental limitation of this decoder

To isolate pair information, keep the exact coherent means and replace $M_{ij}$ by $x_ix_j$ for $i\ne j$. This gives the valid density

$$
q_{\otimes}=(r_0+\textstyle\sum_i x_i r_i)^2+
\sum_i(1-x_i^2)r_i^2,
\qquad q-q_{\otimes}=2\sum_{i<j}\operatorname{Cov}(s_i,s_j)r_i r_j .
$$

This diagnostic still uses the coherent means. It is distinct from the efficiently computed product-state control. For $B=\sum_{i>0}\|r_i\|^2$, there is a bound independent of the entanglement and the number of pairs,

$$
\operatorname{TV}(q,q_{\otimes})\le
\sum_i (1-x_i^2)\|r_i\|^2\le B .
$$

**Proof.** Both densities contain the same squared mean. The remaining variance at each cell is nonnegative in both cases. Its total mass is identical by orthogonality, since all cross terms integrate to zero. Half the absolute difference of two nonnegative vectors with this common mass cannot exceed it.

In the ordinary tests the mean of $B$ was 0.000658 and the mean observed total variation was 0.0000534. The mean largest absolute connected pair moment was 0.500. Even strong correlations operate on a very small part of the fitted root. The mean Hellinger distance *between* the two fitted laws was 0.000538. Their mean losses *against truth* differed by only 0.000000049. A large observable change and a useful reduction in statistical error are different criteria.

A second bound transfers a simulation error to the output. For sign laws $P,Q$ decoded with a common basis and kernel $K(s,y)=q_s(y)$,

$$
H(PK,QK)\le\min(1,2\sqrt B)H(P,Q).
$$

**Proof.** Let $p=\sqrt P$, $t=\sqrt Q$ and $u_s=\sum_i s_i r_i$. The matrix $F_P$ with columns $p_s(r_0+u_s)$ has row norms $\sqrt{PK}$. Rotate the sign coordinate of $F_Q$ on the right by $O^T$, with $Ot=p$ using the minimal plane rotation, or the identity if equal. This preserves row norms and cancels the common $r_0$ term in the difference. Since $\|u_s\|=\sqrt B$ and $\|I-O\|_2=\|p-t\|_2$, changing the weights and then rotating the residual each cost at most $\sqrt B\|p-t\|_2$ in Frobenius norm. The distance of row norms is bounded by this matrix distance. Division by $\sqrt2$ proves the second factor. Comparing the unrotated matrices similarly proves the factor 1. The archive checks both inequalities on fitted records and 1,176 random orthogonal examples.

## 4. Accuracy against dephased and classical estimators

The six ordinary families were a 2D curved ridge, a 4D periodic chain, a 4D beta mixture, a 6D sinusoidal interaction with uniform proper marginals, a 3D block density and a 4D bent conditional chain. They used 256 or 4,096 cells. There were 48 fresh draws per family at each sample size, 4,096 and 65,536. Three stress families used 4, 8 and 12 binary coordinates with high-order parity and inner-product interactions, with uniform jitter in each cell and 32 draws per family and size. The sign of the interaction was balanced. The primary 768 seeds and 24 additional wide seeds were disjoint from the previous runs listed in read_excluded.json.

For continuous truth $f$ we used

$$
H(f,q)=\left[1-\sqrt D\sum_y\sqrt{q_y}\int_{C_y}\sqrt{f(u)}\,du\right]^{1/2}.
$$

Thus a histogram incurs error even if it has the right cell masses but misses within-cell variation. Block and sign weights are exact, the sinusoid uses a converged Fourier calculation and the remaining continuous weights use eight scrambled Sobol integrations of $2^{19}$ points. Uncertainty intervals are nominal paired 95% intervals stratified by family and sample size with a Welch degrees-of-freedom approximation. They measure variation across datasets from the selected families, conditional on fixed integration tables. They are exploratory and unadjusted for multiple comparisons. Mean $H$ is the main criterion. The archive also reports mean $H^2$.

**Controls.** The matched dephased circuit assigns one independent fair random sign to both angles of every edge. The separately tuned control uses the same channel with its own development optimum. This phase randomization is a specific noise channel, distinct from completely erasing every off-diagonal matrix element. For this gate order the entire sign-averaged X law factorizes. Each occurrence of site $i$ as first endpoint attenuates $x_i$ by $\cos(a+c)$, and as second endpoint by $\cos(a-c)$. READ_GATES.md proves this and gives an order where higher moments fail to factor. The product approximation instead replaces the state by the product of its one-site marginals after each coherent gate.

The classical dual estimator shrinks unreliable Walsh components of the root by 35%, then unreliable Fourier components by 10%, squares the result and normalizes. The classical quadratic estimator splits the address into three blocks. For each two-block cut $M$, reshape $v$ as $X_M$ and let $L_M$ act by left multiplication by $X_M X_M^T$ in that reshape. Its masses are the positive part of

$$
p+0.08^2\sum_M\left[(L_M v)^2-v\,(L_M^2 v)\right]
$$

renormalized to sum to one. Both controls use the same pilot, and their settings were inherited from earlier comparisons. A faster validation-selected classical smoother is included as a lower-cost point of reference.

| Estimator | Ordinary mean H | Stress mean H | Ordinary CPU ms | Stress CPU ms |
|---|---:|---:|---:|---:|
| Coherent, exact simulation | 0.17563978 | 0.03084993 | 10.959 | 7.852 |
| Same coherent means, independent signs | 0.17563973 | 0.03085406 | 10.852 | 8.017 |
| Matched dephased | 0.17568649 | **0.02957164** | — | — |
| Tuned dephased | 0.17564666 | 0.03191445 | 10.837 | 7.904 |
| Product approximation | 0.17564655 | 0.03144577 | 10.953 | 8.259 |
| Previous single-hub estimator | 0.17566975 | 0.03147383 | — | — |
| Classical quadratic | **0.17554663** | 0.03339199 | 9.695 | 7.468 |
| Classical dual shrinkage | 0.17567630 | 0.03039170 | 10.621 | 8.056 |
| Fast classical smoother | 0.17704787 | 0.03765302 | 0.864 | 1.388 |
| Exploratory data-dependent edges | 0.17563816 | 0.03052286 | 11.413 | 8.250 |

The coherent network improved on the previous hub in ordinary mean H by $29.97\times10^{-6}$, with a nominal interval for improvement of $[7.66,52.28]\times10^{-6}$. The comparison with the matched sign control also favored coherence. Once dephasing received its own calibration, the difference in loss, coherent minus comparator, was $-6.88\times10^{-6}$ with interval $[-16.48,2.72]\times10^{-6}$. Against the classical quadratic estimator the difference was $+93.15\times10^{-6}$ with interval $[53.90,132.40]\times10^{-6}$.

**The critical ablation** keeps the exact coherent means. The ordinary difference was $+0.049\times10^{-6}$ with interval $[-1.72,1.82]\times10^{-6}$. On the stress suite, retaining pairs helped by $4.14\times10^{-6}$ with nominal interval $[0.70,7.58]\times10^{-6}$. The stress result is small relative to the $1,278\times10^{-6}$ advantage of the matched sign control. The edge-specific extension also had little pair benefit. Its ordinary difference from retaining just its own means was $+0.108\times10^{-6}$ with interval $[-1.69,1.91]\times10^{-6}$.

There is a real change with sample size. On the ordinary suite the coherent estimator lost to the classical quadratic correction by 0.000290 at 4,096 observations and beat it by 0.000104 at 65,536. At the larger size it still failed to establish a gain over tuned dephasing. A separate development calibration by sample size gave an aggregate coherent-minus-dephased difference of $-3.72\times10^{-6}$ with interval $[-13.59,6.15]\times10^{-6}$.

### Finite shots

For each dataset and budget, twelve independent multinomial draws from the ideal joint law were decoded. This preserves the correlations between simultaneously measured estimates. The reported values average losses over replicates. There is no hardware noise model.

| Accepted shots, equal to attempted shots | Ordinary coherent | Ordinary tuned dephased | Stress coherent | Stress tuned dephased |
|---:|---:|---:|---:|---:|
| 64 | 0.17564603 | 0.17565307 | 0.03090664 | 0.03195133 |
| 1,024 | 0.17564039 | 0.17564732 | 0.03085319 | 0.03191479 |
| 16,384 | 0.17563977 | 0.17564675 | 0.03085146 | 0.03191387 |
| 262,144 | 0.17563979 | 0.17564667 | 0.03085006 | 0.03191472 |

For $K=N(N+1)/2$ bounded sign statistics, Hoeffding's inequality and a union bound give simultaneous absolute error at most $\epsilon$ with probability at least $1-\delta$ once $S\ge 2\epsilon^{-2}\log(2K/\delta)$. This controls individual moments. Resolving a very small improvement in population loss can take much more information. Every ordinary finite-shot interval against tuned dephasing included zero.

## 5. Classical simulation and resource accounting

The primary width is at most $\log_2 D$. Exact state-vector propagation costs $O(N^2 2^N)$ here, already bounded by $O(N^2D)$ relative to the explicit grid. The decoder can form its moment matrix by streaming $S$ shots in $O(SN^2)$ time and $O(N^2)$ storage. Evaluating every cell naively costs $O(DN^2)$, in addition to constructing and storing the $O(ND)$ basis. The pilot and grid already incur a dimensionality problem. A quantum device does not eliminate it in this implementation.

The real pair rotations are parity-preserving matchgates. [Jozsa and Miyake](https://arxiv.org/abs/0804.4050) analyze efficient simulation for nearest-neighbor matchgates on a line. [Brod and Childs](https://arxiv.org/abs/1308.1463) show universality for general matchgate circuits on a much wider class of graphs. Neither result settles the difficulty of this restricted, one-pass family with linked pulse strengths. We attacked the actual observable directly.

The simulator moves the active site through a matrix product state, applying each gate and swapping tensor positions before truncation. With maximum bond dimension $\chi$, propagation and contraction of all one- and two-site moments cost $O(N^2\chi^3)$ plus density synthesis. At $\chi=8$ the mean Hellinger discrepancy from the exact ordinary fitted density was $1.59\times10^{-7}$ and the maximum was $2.57\times10^{-6}$. The stress mean was $1.40\times10^{-6}$.

### A wider test with a quantitative error bound

For 12 grid bits we used 78 sites, 3,003 edges and 6,006 logical CNOTs per shot. We kept the primary calibration and drew four new datasets at each sample size in each of three families. We compared bonds 24, 48 and 80. No dense 78-qubit reference is assumed. If truncation $j$ discards squared Schmidt weight $p_j$, the normalized retained state has overlap $\sqrt{1-p_j}$ with its pre-truncation state. Apply the triangle inequality over unitary steps, bound the measured Hellinger distance by the state-vector distance divided by $\sqrt2$, then use the decoder contraction above. This gives

$$
H(q_{\rm exact},q_{\chi})\le
\min(1,2\sqrt B)\min\left(1,\sum_j\sqrt{\frac{p_j}{1+\sqrt{1-p_j}}}\right).
$$

This bound uses the actual discarded weights in the canonical tensor sweep. It covers mathematical truncation, with floating-point roundoff outside the bound. It also bounds the absolute error of Hellinger loss against any fixed truth by the triangle inequality.

| Family, eight fits each | Coherent mean H, bond 80 | Largest truncation bound | Matched dephased | Tuned dephased | Quadratic | Dual |
|---|---:|---:|---:|---:|---:|---:|
| Six-way sinusoid | 0.20295760 | 0.00000127 | 0.20294990 | 0.20295942 | 0.20303131 | 0.20294907 |
| Bent conditional chain | 0.43737794 | 0.00000201 | 0.43781281 | 0.43737507 | 0.43734267 | 0.43749329 |
| 12-bit sign | 0.06563289 | 0.00000349 | 0.06042511 | 0.06662210 | 0.06474402 | 0.06154121 |

On the first fit of each wide family, the normalized decoder ranks were 31, 3,081 and 3,081 respectively. The rank test excluded columns of norm below $10^{-13}$ and counted normalized Gram eigenvalues above $10^{-10}$. Some retained columns were only $1.76\times10^{-12}$ in norm before normalization. These ranks quantify possible directions, not usable signal at a given shot budget. The 78-site conclusion is specific to these inputs. Additional strong nonuniform synthetic pulses gave inconclusive truncation bounds at 32 and 48 sites up to bond 64. There is no general polynomial simulation theorem here.

### Runtime and device requirements

The table reports single-threaded Linux CPU wall time from an in-memory observation matrix to 1,024 density queries. We timed 24 ordinary and 12 stress datasets, two per family and size, with one warmup and seven randomized-order repeats. The summary is the median of stratum medians. The coherent row includes an optimized classical simulator. Dephased rows use analytic moments. Small timing differences should be treated cautiously. Development, generation of synthetic truth and scoring are outside these timings.

On the ordinary inputs, preparing the fitted basis and pulse parameters, processing 1,024 already available bit strings and querying the law took 10.944 ms even with device execution and transfer omitted. This is a measurement of this host implementation, not a fundamental lower bound. The classical quadratic comparator took 9.695 ms. In the wide tests the bond-80 propagation and moment contraction took median times of approximately 10.3 to 12.9 seconds per family under concurrent workers. Those timings have a different scope.

A logical program uses $N$ qubits, $N(N-1)$ CNOTs, $2N^2$ Y rotations and $N$ measurements per shot before routing and optimization. The 12-site program uses 132 CNOTs. The 78-site program needs over 6.15 million logical CNOT executions for 1,024 shots. Hardware compilation, routing, reset, control, readout, noise and latency remain unmeasured. The supplied OpenQASM 2 examples were replayed locally. All 15 agreed with direct parity-block calculations to better than $6\times10^{-15}$ in maximum joint probability discrepancy.

## 6. What to test next

The useful design target is a readout whose connected correlations interfere directly with a large reference component. In the current decoder each pair enters as a product of two small residuals. Enlarging the network leaves the total-variation bound intact. A concrete next test would allocate disjoint root components to pair parities $s_i s_j$ themselves, so their means multiply the reference in the squared law. A fair control would use the identical components with classically predicted parity means. Such a redesign still admits classical simulation attempts and would need a new held-out suite. No gain for that proposal is assumed.

The archive includes the experiment code, the saved observations of loss and time, the seed lists, original fitting and simulation modules, elementary gate checks, examples and a reproducibility script. The separate circuit archive contains the 15 programs, fitted bases, reference probabilities and a NumPy decoder.
