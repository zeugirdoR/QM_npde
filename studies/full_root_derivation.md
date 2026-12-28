# Learning the full multivariate square-root density with interacting Droplets

## Result

A sequence of addressed, noncommuting rotations writes the empirical square-root law of the **whole joint address** into a single pure state. Repeated observations add probability to the same amplitude. A second stage smooths amplitudes before squaring. I give two ways to run it without discarding shots. One is exact in ideal arithmetic with a computed normalization. The other uses a fixed number of coherent passes and keeps the entire residual distribution.

The resulting statistical method is consistent at fixed dimension under a refining-grid schedule. It has an exact classical simulation of the inference output, including every flag and every interference cross term. Paired tests found no simultaneous Hellinger and runtime advantage over the classical alternatives. All timings are CPU measurements. No QPU was used.

## 1. Statistical target and what the ignorance principle determines

Bin $d$ continuous coordinates in $[0,1)^d$ into $B=2^b$ bins each. There are $M=B^d$ cells and $m=db$ address qubits. A cell of volume $1/M$ is represented by one basis state. For counts $n_x$ from $N$ rows, write $b_x=\sqrt{n_x/N}$, using the subscript to distinguish the amplitude from bit depth. A nonnegative unit vector $a$ represents the density $\widehat f(y)=M a_x^2$ on cell $x$. Its amplitude is exactly the coefficient of $\sqrt{\widehat f}$ on the orthonormal cell indicator $\sqrt M\,\mathbf1_x$. There is no conditional independence or bounded-context assumption.

At the self-dual exponent use the convention $I_{1/2}(P:Q)=2\|\sqrt P-\sqrt Q\|^2=4H^2(P,Q)$. In the escort action of *Spacetime From Ignorance*, take $\nu=\beta=1/2$, counting measure and unit reference. For the specific empirical discrepancy $D_x=I_{1/2}(e_x:\widehat P)=4(1-b_x)$ the unnormalized action in root variables $v_x=\sqrt{u_x}$ is

$$
\mathcal A'(v)=\sum_x D_x v_x+2\sum_x(v_x-1)^2
=2\|v-b\|^2+2M-2.
$$

This gives the empirical root. Choosing the full empirical measure as the reference in the discrepancy is consequential. Averaging the discrepancies to individual point masses would instead lead to a sharpened law proportional to $n_x^2$.

For smoothness introduce the periodic grid Laplacian $L_\Sigma=\sum_j L_j$ with $L=2I-T-T^\dagger$ for a cyclic shift $T$. Choose the positive penalty $2v^\top(e^{\tau L_\Sigma}-I)v$. The unique cone minimizer is $v=e^{-\tau L_\Sigma}b$ by the normal equations. It is nonnegative since the heat semigroup is the transition kernel of a random walk. Normalizing the cone solution gives

$$
A=e^{-\tau L},\quad v=A^{\otimes d}b,\quad p=\|v\|^2,\qquad
|\psi_\tau\rangle=\frac{1}{\sqrt p}\sum_x v_x|x\rangle .
$$

This normalization follows the unconstrained fit. The equivalent constrained objective is to maximize $(b^\top a)^2/(a^\top e^{\tau L_\Sigma}a)$ over nonnegative unit vectors by Cauchy–Schwarz. The periodic geometry, the penalty, the bandwidth and the hardware choices are extra statistical or engineering assumptions. The ignorance principle does not select them uniquely. The periodic boundary is natural for some examples and can bias ordinary bounded data at the edges.

## 2. An actual observation-by-observation state update

Use a marker and an address. The reservoir is $|V\rangle=|0\rangle|0^m\rangle$, and $|x\rangle$ below abbreviates $|1\rangle|x_1\ldots x_m\rangle$. The horizon $N$ is known. Start entirely in $|V\rangle$. After $t$ observations the invariant is

$$
|\Psi_t\rangle=\sqrt{\frac{N-t}{N}}|V\rangle+
\sum_x\sqrt{\frac{n_x(t)}{N}}|x\rangle .
$$

If the next address is $x$, let $c=n_x(t)$ and $u=N-t$. On the two-dimensional span of $|V\rangle,|x\rangle$ use

$$
\theta=\operatorname{atan2}(\sqrt{c+1},\sqrt{u-1})
       -\operatorname{atan2}(\sqrt c,\sqrt u),\qquad
U_x=\exp[\theta(|x\rangle\langle V|-|V\rangle\langle x|)] .
$$

The two components $(\sqrt u,\sqrt c)$ rotate to $(\sqrt{u-1},\sqrt{c+1})$ because both have norm $\sqrt{u+c}$. Other amplitudes are untouched. Induction proves the invariant. At $t=N$ the reservoir is empty and flipping the marker resets it exactly. For pulse duration $\Delta$, the Hermitian generator is $H_x=i\hbar\theta(|x\rangle\langle V|-|V\rangle\langle x|)/\Delta$. Generators for different addresses do not commute. The final empirical state remains permutation invariant because the controller recalculates the increments for each observation order.

**Gate synthesis.** For each set bit of $x$, use a CNOT from the marker to that bit. This takes the chosen valid address to address zero while leaving the vacuum unchanged. Perform an all-zero-address controlled $R_y(2\theta)$ on the marker and undo the CNOTs. Clean workspace gates implement the conjunction. These are explicit [elementary controlled operations](https://arxiv.org/abs/quant-ph/9503016). A row costs $O(m)$ controlled gates in this implementation. The input is a sequence of classical labels. No preloaded amplitude state is assumed.

**Where the history lives.** The efficient controller stores occurrence counts for the occupied addresses, or uses an array on the small grids. This can already answer classical empirical probability queries. For a separate 17-qubit program, internal.py instead stores reversible count registers on the circuit. The host specifies the raw label, the step and the known horizon, and emits the angles for all possible old counts. A controlled rotation selects the appropriate increment, followed by a reversible counter increment. Inverse increments clean up the counters, which remain definite computational-basis records for classical inputs. Cleanup requires the recorded label stream. This explicit demonstration uses $M\lceil\log_2(N+1)\rceil$ counter qubits and a quadratic-in-$N$ list of count cases. It tests the mechanism and is expensive.

A solitary unknown empirical root cannot perform this exact update for arbitrary histories. For a binary example, append a one to counts represented by either $|0\rangle$ or $|1\rangle$. The two required output roots have overlap $1/\sqrt{n+1}$. A physical isometry mapping orthogonal inputs to these pure outputs must put orthogonal records in the environment. An interior input superposition then gives a mixed output after tracing out the records, contradicting the required pure root. Appendix B proves fixed-copy and more general streaming memory bounds. This obstruction concerns exact coherent learning. Measurement probabilities alone are easier to update.

## 3. Smoothing without postselection

Apply a Fourier transform separately to each coordinate. Its heat multiplier at frequency $k$ is $a_k=\exp[-4\tau\sin^2(\pi k/B)]$. Control a flag rotation $R_y(2\arccos a_k)$ by the frequency and invert the Fourier transform. The coordinate isometry is

$$
|z\rangle|0\rangle\ \longmapsto\ A|z\rangle|0\rangle+C|z\rangle|1\rangle,
\qquad C=\sqrt{I-A^2}.
$$

There are $d$ flags. The all-zero component has unnormalized root $v$ and weight $p$. Let $U$ include the observation rotations, cleanup and all these filters. The circuit does not measure flags and then wait for an all-zero result.

### Exact, calibrated option

Compute $p$ from the observations. Set $j=\lceil\pi/(4\arcsin\sqrt p)-1/2\rceil$ for $0<p<1$ and $j=0$ at $p=1$. Multiply the first-axis gain by $\sin[\pi/(4j+2)]/\sqrt p\le1$. The normalized all-zero direction is unchanged. Its initial angle is now $\pi/(4j+2)$. After $j$ ordinary amplitude-amplification iterations the angle is $\pi/2$. The final state is the pure normalized root, up to global phase, with no residual flags. There are $2j+1$ calls to the forward or inverse preparation. The required norm calculation is charged to the classical controller. It already supplies much of the work needed to calculate the answer directly.

### Fixed-point option without prior knowledge of the norm

Use [Grover's fixed-point phase construction](https://arxiv.org/abs/quant-ph/0503205). For $R_s$ and $R_g$ phases of $\pi/3$ on the source and the all-zero-flag subspace, put $U_0=U$ and $U_{\ell+1}=U_\ell R_s U_\ell^\dagger R_g U_\ell$. If the old residual weight is $e$, the residual amplitude is multiplied by $1+(z-1)[(1-e)z+e]$ with $z=e^{i\pi/3}$. Since $1+z^2-z=0$, its modulus is $e$, so the residual weight becomes $e^3$. No estimated norm is needed.

For $T=3^\ell$ preparations and inverses, the residual weight is $(1-p)^T$. The component directions in the two subspaces are unchanged up to phase. If $q_0$ denotes the initial joint law of cells and flags, the entire final law is

$$
q_T(x,f)=(1-w)\mathbf1_{f=0}\,\frac{v_x^2}{p}+w q_0(x,f),
\qquad w=(1-p)^{T-1}.
$$

All output addresses count, including those associated with nonzero flags. Tracing flags gives an approximate density. At finite $T$ the address register is generally mixed. Its Hellinger distance to the target obeys $H^2\le 1-\sqrt{1-(1-p)^T}$ by the all-zero contribution alone.

**Physical resources.** Both amplification methods use global source and flag phase operations decomposed into gates, and replay the data through $U$ and $U^\dagger$. Only the raw learner and single unamplified pass avoid these operations. No unknown-state reflection, free data oracle or postselection is assumed. A one-pass source that cannot be replayed would need stored controls or a different smoothing procedure.

## 4. Can the inference be simulated?

Yes. For $S$ occupied cells $z_i$, weights $b_i$ and $G=A^2$, define a distribution on ordered pairs,

$$
D_{ij}=\frac{b_i b_j}{p}\prod_{a=1}^d G_{z_{ia},z_{ja}} .
$$

Each term is nonnegative and the sum is one. Draw a pair, then draw each coordinate independently from the normalized product $A_{y,z_{ia}}A_{y,z_{ja}}/G_{z_{ia},z_{ja}}$. The resulting law is precisely $v_x^2/p$. This reproduces the off-diagonal interference terms. The square-root state may be highly entangled. Its measured law still has a classical positive mixture.

Appendix A gives a second sampler for the signed complementary amplitudes and thereby an exact sampler for the full fixed-point flag and cell law. After binning, the pair table costs $O(dS^2)$ arithmetic, plus one-axis kernels and suffix grouping. A smoothed draw uses $O(dB+\log S)$ work after setup, and the raw isometry draw uses $O(dBS)$. A target probability query costs $O(dS)$ once $p$ is known. This is polynomial in the explicit data support, axes and per-axis resolution. It avoids the $B^d$ table. A dense Fourier implementation is faster on the small grids. Arithmetic identities here are exact, while the supplied computations use floating point.

A separate lower bound illustrates why testing tensor networks alone could mislead. Under a high-probability isolation condition on random sparse supports, a 96-bit learned empirical law in Appendix C requires matrix product state bond at least 64,901 in **every bit ordering** to reproduce its probabilities to $H\le0.05$. Yet choosing a training row uniformly samples that same empirical law exactly. The large bond scales with occupied support and does not imply exponential cost in input length. The bound is conditional on the support event, not an exhaustive enumeration of 96-bit cuts.

## 5. Accuracy and runtime tests

The main experiment used 256 fresh training sets, 32 at each combination of four continuous populations and $N=4,096$ or $65,536$. The populations were a sinusoidal ridge in two dimensions ($B=16$), a periodic chain and a beta mixture in four dimensions ($B=8$), and a six-way interaction with all proper marginals uniform ($B=4$). The primary bandwidth $\tau=B^2N^{-2/(d+4)}/32$ is a specified smoothing heuristic. An additional version selected a bandwidth using a 75/25 split and refit on the full data.

For known continuous population $f$ and fitted cell probabilities $Q_x$ the score uses

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{Q_x}\int_{C_x}\sqrt{M f(y)}\,dy}.
$$

This includes variation inside each cell. Integration used eight scrambled Sobol designs of $2^{19}$ points per population or a Fourier integral checked at two truncations for the six-dimensional law. The maximum estimated numerical standard error for $H$ was $4.19\times10^{-6}$ or less. The loss is invariant under a common invertible coordinate transformation. A fixed grid and a chosen Laplacian need not transform equivariantly.

### Hellinger distance and CPU cost

| Estimator or simulation | Mean $H$ | Mean $H^2$ | Median CPU ms |
|---|---:|---:|---:|
| Classical grid smoother | 0.148767 | 0.026165 | 0.811 |
| Root smoothing, validated bandwidth | 0.163365 | 0.031483 | 1.716 |
| Classical Chow–Liu forest | 0.169984 | 0.034069 | 0.480 |
| Exact smoothed root, direct classical calculation | 0.170671 | 0.034915 | 0.294 |
| Same root, replaying observation rotations | 0.170671 | 0.034915 | 1.247 |
| Classical heat kernel on probabilities, validated | 0.170830 | 0.034608 | 1.633 |
| Two fixed-point levels, all terminal probabilities | 0.170670 | 0.034915 | 1.378 |
| Two levels, histogram from 65,536 shots | 0.187224 | 0.041469 | 1.695 |
| Raw empirical root | 0.253540 | 0.086687 | 0.176 |

The smoothed root improves substantially over the raw histogram. The rotation replay and direct classical calculation differed by at most $6.94\times10^{-17}$ in a fitted cell probability. The mean excess $H$ of the exact default root over the grid smoother was 0.021903, with paired 95% interval $[0.021394,0.022412]$. For the validated root it was 0.014597, interval $[0.013788,0.015407]$. The validated root improved on smoothing probabilities by 0.007466 on average. The gain is available to both the circuit and the classical root algorithm. The finite-shot estimate had higher loss and took more CPU time than the matched direct calculation in all 256 cases.

Intervals use within-data-set differences, equal weighting of the eight groups and Welch–Satterthwaite degrees of freedom. They summarize this suite, conditional on the test choices. They are not minimax guarantees. The grid comparison selects a Fourier, cosine, empirical or dyadic smoother. The forest selects edges and smoothing. The bandwidth searches use held-out log score. All methods train on the same ordinary rows. The full-grid methods have exponential worst-case table space in dimension.

**Timing convention.** Timings cover reading supplied in-memory rows, fitting and 1,024 density queries. They exclude synthetic generation and population integration. They are medians of per-sample medians of three interleaved runs on an Intel Core i9-14900HX with numerical libraries restricted to one thread. The replay row executes the forward observation rotations with compiled code and reduces the final filter analytically. The fixed-point row sums the small-grid flag components and uses the exact amplification formula. The shot row then uses one multinomial draw. The direct classical row computes the empirical root and its heat smoothing by a fast Fourier transform. None of these timings measures a QPU or establishes a physical lower bound.

### State preparation and readout

With the default bandwidth the initial all-zero weight ranged from 0.5666 to 0.9833. The exact schedule used three preparation or inverse calls in every main case. Two fixed-point levels used nine. The largest remaining nonzero-flag probability was 0.000540. Across all fits the largest Hellinger distance between the exact target and the all-outcome two-level prediction was 0.000413 or less.

| Readout of the two-level estimator | Mean $H$ |
|---|---:|
| 4,096 output shots | 0.362717 |
| 65,536 output shots | 0.187224 |
| 1,048,576 output shots | 0.171674 |
| Population probabilities of the circuit | 0.170670 |

One measurement gives one joint cell. These shot tests make a reusable density by counting every sampled address, without further regularization. Other readouts might be preferable for a particular observable. A general sampler and a complete classical density table are different outputs.

The emitted host-controlled synthesis uses $2(m+d+1)-1$ qubits including clean conjunction workspace. One unamplified data update uses $2(m-1)$ Toffoli gates, two $R_y$ rotations and $2+2\operatorname{popcount}(x)$ CNOTs along with single-qubit flips. The median exact program used 1,511,907 Toffoli gates per fresh state. The median two-level program used 4,535,706. These counts are for the supplied decomposition before routing and optimization. They are not hardware lower bounds. Counting duplicate cells first and grouping their rotations can reduce the pulse count, at the expense of explicit classical preprocessing. Performing a destructive readout repeatedly requires fresh preparations.

### Hellinger comparison without constructing a table

An alternative use for the pure learned states is to compare two fitted distributions $P,Q$ directly. If $U_P,U_Q$ return clean workspaces, apply $U_Q^\dagger U_P$ and measure every wire. The probability of returning to all zeros is

$$
p_0=|\langle\sqrt Q|\sqrt P\rangle|^2=(1-H^2(P,Q))^2 .
$$

Every nonzero outcome contributes a failure to the frequency estimate. Estimating a frequency requires no rejection. In the supplied two-dimensional example, the gate-law $H$ was 0.48521622317, agreeing with the classical evaluation to $3\times10^{-15}$. A simulated 65,536-shot readout gave 38,341 returns and 27,195 nonreturns, hence a plug-in estimate 0.484895. This compares two fitted laws. It cannot measure the distance to an unknown true law without an additional source of information. Nonlinear conversion can also amplify noise near the endpoints.

## 6. Sparse high-dimensional stress test

We used 4,096 rows from a population uniform over 64 hidden cells in 32 coordinates with $B=4$, so the joint grid had $2^{64}$ cells. This deliberately tests a nonsmooth sparse law. No dense joint table was allocated. With $h=B^{-1}\sum_k e^{-8\tau\sin^2(\pi k/B)}$, positivity and Cauchy–Schwarz give $h^d\le p\le\min(1,S h^d)$. At fixed positive bandwidth and small support the overlap can shrink exponentially.

| Bandwidth | Initial $p$ | Exact iterations | Exact $H$ | Two-level $H$ |
|---|---:|---:|---:|---:|
| Default 0.314980 | $4.73\times10^{-13}$ | 1,141,485 | 0.97059 | 0.98973 |
| 0.025 | 0.04416 | 4 | 0.14850 | 0.48305 |
| Capped 0.010830 | 0.25378 | 1 | 0.07777 | 0.14405 |
| Validation choice 0 | 1 | 0 | 0.04808 | 0.04808 |

The cap is an analytic resource safeguard. Jensen gives $h\ge e^{-4\tau}$, so choosing $\tau\le\log(4)/(4d)$ ensures $p\ge1/4$ and at most one exact amplification iteration. The cap increased mean $H$ on the main suite to 0.195946. It is not uniformly statistically beneficial. The separate sparse validation search selected zero diffusion. In that case sampling a training row is enough. The million-iteration figure follows from the schedule, without executing those iterations. Appendix A verifies the sampler for the finite version, with both zero and nonzero flags.

## 7. Consistency for general multivariate densities at fixed dimension

Let $f$ be any density on the unit cube, $d$ fixed, and let $B$ increase dyadically with $M=B^d=o(N)$. Let $P$ be the true cell masses. For the empirical masses $\widehat P$,

$$
\mathbb E\|\sqrt{\widehat P}-\sqrt P\|_2^2
\le\sum_{x:P_x>0}\mathbb E(\widehat P_x-P_x)^2/P_x
\le M/N.
$$

The true cell-average density converges to $f$ in $L^1$ by refining-partition convergence, so its square root converges in $L^2$. The heat operator is an $L^2$ contraction. Embedded as cell functions, its output is the average of periodic translations by a random walk with mean squared unwrapped displacement $2d\tau/B^2$. If $\tau/B^2\to0$, translation continuity in $L^2$ makes this averaged operator approach the identity on $\sqrt f$. This holds for the primary schedule at fixed dimension. The triangle inequality gives $v\to\sqrt f$ in mean squared norm in the cell embedding, and $p\to1$ in probability. Since $\|v/\|v\|-u\|\le2\|v-u\|$ for a unit target $u$, normalization preserves consistency. The fixed-point law converges too by its residual bound. Bounded Hellinger loss then gives convergence of expected $H$ to zero.

For a full histogram reconstructed from $R$ shots, the same argument adds an expected squared root error at most $M/R$, conditional on the fitted law. Thus $M=o(R)$ suffices. These are consistency conditions, without any claim of optimal rates or a dimension-independent cost.

## 8. Reproducibility and limits

The independent gate interpreter checked 35 programs, including raw, exactly amplified and fixed-point forms. Maximum discrepancies in the all-zero-flag root amplitudes after removal of a global phase and in the unconditional address probabilities were below $4.89\times10^{-15}$. Two further examples with 17 qubits tested the reversible counter bank. A separate simulation checked every flag and cell in 27 small cases against the sparse sampler. The main grid benchmarks use exact reductions of these circuits rather than a gate simulation for millions of repetitions.

The construction gives a general finite-resolution root learner and an unconditional readout. Its measured law has an explicit classical simulation. Large entanglement, highly accurate coherent root preparation and a useful Hellinger comparator can all coexist with this limitation. An advantage claim for other interactions or quantum-native inputs would require a separate analysis.

# Appendix A. Classical simulation without a dense joint grid

This construction samples the entire terminal distribution, including every flag. It applies to the empirical root with sparse support, the tensor product of one-dimensional heat filters, and the specified amplification steps. It does not simulate arbitrary intermediate measurements or arbitrary changes to the circuit.

## Output identity

Let the $S$ occupied addresses be $z_i$ with amplitudes $b_i=\sqrt{n_i/N}$, and let $B$ be the number of bins along each of $d$ axes. On one axis let $A=e^{-\tau L}$, $C=\sqrt{I-A^2}$ and $G=A^\top A=A^2$. Here $L$ is the periodic Laplacian. The matrix $A$ has nonnegative entries since $-L$ is the generator of a continuous-time random walk. The entries of $C$ may have either sign.

Write $u$ for the normalized input on its occupied addresses, $v=A^{\otimes d}u$, $p=\lVert v\rVert^2$, and $q_0(x,f)$ for the raw probability of cell $x$ and flag word $f$ after the product isometry $|z\rangle\mapsto A|z\rangle|0\rangle+C|z\rangle|1\rangle$ on each axis. With $T=3^\ell$, the fixed-point step preserves the directions in each of the all-zero and complementary flag subspaces, with probabilities $1-(1-p)^T$ and $(1-p)^T$. Thus for $w=(1-p)^{T-1}$ the entire readout law is

$$
q_T(x,f)=(1-w)\,\mathbf1_{f=0}\frac{v_x^2}{p}+w\,q_0(x,f).
$$

Indeed $q_0(x,0)=v_x^2$, and $1-w+wp=1-(1-p)^T$. The $T=1$ case has $w=1$. The exact deterministically amplified target uses only the first distribution. The two samplers below can be selected by one ordinary coin without a rejection step.

## Positive pair sampler for the target

The matrix of pair weights
$$
D_{ij}=b_ib_j\prod_{a=1}^d G_{z_{ia},z_{ja}}
$$
is nonnegative and sums to $p$. Draw an ordered pair with probabilities $D_{ij}/p$. Conditional on that pair, draw the coordinates independently with probabilities
$$
\Pr(X_a=y\mid i,j)=\frac{A_{y,z_{ia}}A_{y,z_{ja}}}{G_{z_{ia},z_{ja}}}.
$$
Zero-weight pairs are never chosen. Multiplying the conditionals and summing over pairs gives $v_x^2/p$, including the interference cross terms. Set every flag to zero. No rare event has to be observed. A single target probability query can also be computed as $[\sum_i b_i\prod_a A_{x_a,z_{ia}}]^2/p$ in $O(dS)$ arithmetic once $p$ is known.

## Raw sampler with signed amplitudes

At each axis, store one signed amplitude per distinct remaining suffix. Initially these are $b_i$. Suppose the incoming amplitudes are $a_{j,s}$, where $j$ indexes the next bin and $s$ the rest of that suffix. For each prospective flag $f$ and bin $y$, form
$$
r_s(f,y)=\sum_j (M_f)_{yj}\,a_{j,s},\qquad M_0=A,\quad M_1=C.
$$
Choose $(f,y)$ with probability $\sum_s r_s(f,y)^2$. Normalize the selected vector $r$ and continue to the next axis. These are the Born probabilities because the remaining suffix states are orthogonal and the unprocessed operations are local isometries. The identity $A^\top A+C^\top C=I$ ensures that the probabilities sum to one. Each step retains the selected observation and correctly combines amplitudes with coincident suffixes. The number of suffixes cannot increase. This avoids sampling signed weights.

For independent verification of prefix probabilities, define
$$
R_a(y;i,j)=A_{y,z_{ia}}A_{y,z_{ja}}+C_{y,z_{ia}}C_{y,z_{ja}}.
$$
For a prefix of length $r$ the raw cell mass summed over flags is
$$
\sum_{ij}b_ib_j\prod_{a\le r}R_a(x_a;i,j)
\prod_{a>r}\mathbf1_{z_{ia}=z_{ja}}.
$$
For the target, replace $R_a$ by its $A$ term alone, replace the remaining equality factors by $G_{z_{ia},z_{ja}}$, and divide by $p$. The same mixture provides the amplified prefix mass.

## Costs and a small-overlap obstruction

After counting the rows, the pair table needs $O(dS^2)$ arithmetic and $O(S^2)$ storage. Sorted suffix identifiers can be built in $O(dS\log S)$ time. An ordered pair can be drawn by a cumulative table and binary search. Generating one target sample then costs $O(\log S+dB)$ and one raw sample costs $O(dBS)$ with cached suffix groups. A prefix query by direct contraction costs $O(dS^2)$. One-dimensional matrices use $O(B^2)$ storage and can be formed by their circulant spectra. The demonstration uses an ordinary dense $B\times B$ multiplication for $G$. Overall storage after input aggregation is $O(B^2+dS+S^2)$ including the cached suffix identifiers and one $O(BS)$ temporary array. This is polynomial in the observed support, dimension and bins per axis. It can be expensive when many distinct cells occur. The analysis counts arithmetic operations, not arbitrary precision bit operations. The implementation uses double precision and does not certify arbitrary relative errors on tiny probabilities.

There is also a bound on the amplitude-amplification cost. Let
$$
h=G_{00}=\frac1B\sum_{k=0}^{B-1}\exp[-8\tau\sin^2(\pi k/B)].
$$
Every diagonal element of $G$ equals $h$, and $0\le G_{ij}\le h$ by Cauchy–Schwarz. Keeping diagonal terms in $p$ gives a lower bound. Bounding all terms and applying $(\sum_i b_i)^2\le S$ gives
$$
h^d\le p\le \min(1,S h^d).
$$
For fixed $B\ge2$, fixed $\tau>0$ and polynomially growing $S$, $h<1$ and the all-zero weight is exponentially small. The specified exact amplification schedule uses order $1/\sqrt p$ iterations. The fixed-point schedule needs order $1/p$ packet uses to reach a fixed all-zero probability. These costs concern those schedules. They are not lower bounds for all ways to prepare the target. The conclusion can change when the bandwidth shrinks with dimension.

## Numerical checks

Run **python3 simulator.py** in this directory. The saved **checks.json** and **checks.txt** use one numerical thread. The small test builds the dense isometry independently by matrix exponentials and eigendecomposition, applies the coherent phase recursion directly to the complex vector, and enumerates all terminal cells and flag words. Across 27 cases the maximum absolute joint error was below $1.34\times10^{-15}$ and maximum prefix error below $4.00\times10^{-15}$.

The larger test uses 4,096 independent observations from a uniform law on 64 random addresses, with 32 coordinates of four bins each. There are $2^{64}$ possible cells. Neither truth scoring nor simulation enumerates that grid. Since the true law has mass $1/64$ on each of the 64 addresses, its Hellinger affinity with the prediction is the sum of $\sqrt{q(x)/64}$ over just these addresses. This stress case has isolated support and deliberately violates a smooth-density assumption. The empirical histogram achieved $H=0.04808$.

| Filter time | Levels | Initial $p$ | Final zero-flag weight | Target $H$ | Unconditional $H$ |
|---:|---:|---:|---:|---:|---:|
| 0.025 | 0 | 0.04416 | 0.04416 | 0.14850 | 0.58845 |
| 0.025 | 2 | 0.04416 | 0.33398 | 0.14850 | 0.48305 |
| 0.025 | 4 | 0.04416 | 0.97422 | 0.14850 | 0.17140 |
| 0.314980 | 2 | $4.73\times10^{-13}$ | $4.26\times10^{-12}$ | 0.97059 | 0.98973 |

The last row uses $\tau=B^2N^{-2/(d+4)}/32$. The exact amplification schedule then requires 1,141,485 iterations. For $\tau=0.025$ and two levels, the sample run needed about 7 ms of CPU setup and 42 ms for 96 full draws. All 96 were used, including 67 with nonzero flags. Tested prefix sums agreed within $1.12\times10^{-16}$ across the four configurations. These sparse timings depend on the machine and workload, and exclude quantum-device operations.

# Appendix B. Can an unknown root state update itself?

These bounds concern the **pure joint root** $|r_c\rangle=\sum_i\sqrt{c_i/N}\,|i\rangle$ for cell counts $c$, where $N=\sum_i c_i$. All measurement outcomes are retained. Fresh ancillas, feedback and discarding systems are permitted. An accessible classical counter or retained sample is memory. If a controller has such information for free, the memory bounds below do not apply to the smaller quantum register in isolation.

## One copy cannot be updated exactly

Consider a two-cell histogram after $n\ge2$ observations, $p=k/n$, and let the arriving observation be 1. The desired update sends

$$
|r(p)\rangle=(\sqrt{1-p},\sqrt p)^T
\quad\longmapsto\quad
|r((np+1)/(n+1))\rangle .
$$

If the input root is the only history, any deterministic physical operation has an isometric dilation $V$ independent of $k$. A pure output on each of the two endpoint inputs forces $V|j\rangle=|f_j\rangle|e_j\rangle$ for $j=0,1$, where $f_j$ are the required updated roots. They have nonzero overlap $1/\sqrt{n+1}$. Isometry therefore requires $\langle e_0|e_1\rangle=0$. Tracing out this environment for an interior input gives a nontrivial mixture of two distinct pure states. This contradicts the required pure output.

In contrast, the channel $\rho\mapsto(n\rho+|1\rangle\langle1|)/(n+1)$ gives exactly the requested **basis probabilities**. A classical reservoir sample does too. Requiring the square roots with a common phase is a stronger objective.

### Tight asymptotic trace error

Let $\epsilon_n$ be the least worst-case trace distance $\tfrac12\|\rho-\sigma\|_1$ over such one-copy channels. Write $\theta=\arcsin\sqrt p$ and $f(\theta)=\arcsin\sqrt{(np+1)/(n+1)}$. The angular increment decreases from $\delta=\arcsin(1/\sqrt{n+1})$ to zero, since $f'(\theta)=\sqrt n\sin\theta/\sqrt{1+n\sin^2\theta}\le1$ in the interior. Rotating every root by $\delta/2$ gives

$$
\epsilon_n\le U_n=\sin(\delta/2).
$$

This upper bound is optimal within unitary updates on the two-level system. The angular distance $\arccos|\langle a|b\rangle|$ between the two endpoint targets is $\pi/2-\delta$, whereas unitary images of the endpoints are orthogonal. The triangle inequality requires at least one endpoint angular error $\delta/2$.

For every channel, let $\rho(p)=|r(p)\rangle\langle r(p)|$. Choose grid points $0<x<u<1$, set $l=\sqrt{x(1-x)/(u(1-u))}$, $a=1-x-l(1-u)$ and $b=x-lu$. Then $\rho(x)=a\rho(0)+b\rho(1)+l\rho(u)$. Any linear channel preserves this identity. The target off-diagonal entry is $h(p)=\sqrt{n(1-p)(1+np)}/(n+1)$. Its real part is the expectation of $X/2$, whose error is bounded by trace distance. Hence

$$
\epsilon_n\ \ge\ L_n=
\frac{|h(x)-a h(0)-b h(1)-l h(u)|}{1+|a|+|b|+l}.
$$

Take $x=\lfloor\sqrt n\rfloor/n$ and $u=\lceil n/2\rceil/n$ for large $n$. Then $l\to0$, $a\to1$, $b\to0$. For $p=x,u$, $h(p)=\sqrt{p(1-p)}+O(1/(n\sqrt p))$. The leading terms cancel in $h(x)-l h(u)$, leaving $o(n^{-1/2})$, while $h(0)\sim n^{-1/2}$. Both bounds give $\epsilon_n\sim 1/(2\sqrt n)$. This is a one-step bound for state preparation. Accumulated estimation loss under a stream of approximate operations requires separate analysis.

### A fixed number of copies of the old root

Even with $K$ identical copies of the old root and no other history, exact updating is impossible when $n>2K$. For finite $t=\sqrt{p/(1-p)}$, remove the common normalization factor from $|r(p)\rangle^{\otimes K}$. Every Kraus operator produces a pair of polynomials $A(t),B(t)$ of degree at most $K$. Exact purity means each nonzero branch is proportional to the target. The input $p=1$ requires the leading coefficient of $A$ to vanish. The other $n$ possible counts require

$$
n B(t)^2=[1+(n+1)t^2]A(t)^2.
$$

Both sides have degree at most $2K$, so if $n>2K$ the equality must hold identically. A simple complex root of the bracket would have odd multiplicity on the right and even multiplicity on the left. Thus both polynomials vanish for every Kraus operator, contradicting trace preservation. The argument gives a necessary condition only.

## Arbitrary intermediate encoding and terminal preparation

Now permit arbitrary intermediate states, requiring the exact root only at the end of one pass through $N$ raw classical labels in $M\ge3$ cells. A device may receive any number of fresh copies of the current label. After it moves on, every record that can affect later operations must be included in its retained memory of Hilbert dimension $D$. There is no rereading the stream. Put $m=\lfloor N/4\rfloor$. Then

$$
\boxed{D^2\ge 1+(M-1)m+\binom{M-1}{2}m^2.}
$$

In particular the required dimension grows at least as $\Omega(MN)$, or $\log_2 M+\log_2 N-O(1)$ qubits of total memory. This does not prove that a full histogram of classical counters is necessary.

**Proof.** Reserve the last cell for padding. At time $2m$, consider prefixes with zero, one or two nonpadding cells occupied, and each positive nonpadding count in $1,\dots,m$. Complete the prefix with padding, choosing one canonical ordering for each count pattern. There are exactly as many prefixes as on the right of the bound.

For each pair $i<j$ of nonpadding cells and $u,v=0,\dots,m$, append a suffix containing $u,v$ new visits to these cells, filled out with padding to length $N-2m$. Test the terminal coherence with $X_{ij}/2=(|i\rangle\langle j|+|j\rangle\langle i|)/2$. The response on prefix $c$ must be

$$
A_{c,(i,j,u,v)}=\sqrt{(c_i+u)(c_j+v)}/N .
$$

Each suffix and measurement induces a linear functional of the prefix memory state. The response matrix thus has rank at most $D^2$, the real dimension of Hermitian $D\times D$ matrices.

The matrix $H_{au}=\sqrt{a+u}$ for $0\le a,u\le m$ is invertible for $m\ge1$. For every nonzero real $z$ of sum zero,

$$
z^T H z=-\frac{1}{2\sqrt\pi}\int_0^\infty
\left(\sum_a z_a e^{-ta}\right)^2 t^{-3/2}\,dt<0.
$$

This follows by integrating the identity for $\sqrt x$ with integrand $(1-e^{-tx})t^{-3/2}/(2\sqrt\pi)$. The matrix also has a positive direction, hence no zero eigenvalue. For each pair, the suffix columns span every function of $(c_i,c_j)$ by the invertibility of $H\otimes H$. They isolate each two-cell prefix by its two positive counts. Single-cell indicators follow by subtracting the already isolated two-cell prefixes from marginal indicators. The remaining all-padding row follows from the constant function. The rows are independent, proving the bound. When $m=0$ the bound is trivial.

A fixed common additive pseudocount $\alpha\ge0$ also works in this terminal argument. Replace $H_{au}$ by $\sqrt{\alpha+a+u}$, insert $e^{-\alpha t}$ in the quadratic form and divide the responses by $N+M\alpha$.

**Approximation caveat.** For uniform terminal trace error $\varepsilon$, every matrix entry can change by at most $\varepsilon$. The best rank-$D^2$ Frobenius approximation therefore gives the lower bound $\varepsilon\ge(\sum_{j>D^2}s_j(A)^2)^{1/2}/\sqrt{\#\text{entries of }A}$ for decreasing singular values $s_j$. Small singular values make this much weaker than the exact rank bound. For $M=8,N=12$ the exact response has rank 211, while $D=8$ allows rank at most 64. The computed trace error lower bound is only about 0.000250. This is not a lower bound on the Hellinger loss of measured populations.

### Binary terminal memory

For $M=2$ choose prefixes and suffixes with $i,j=0,\dots,\lfloor N/2\rfloor$ ones. The measured terminal coherence is $G_{ij}=g((i+j)/N)$, $g(x)=\sqrt{x(1-x)}$. Again $G$ has full rank, so $D^2\ge\lfloor N/2\rfloor+1$ for $N\ge2$. To see this, $-g''(x)=[4x^{3/2}(1-x)^{3/2}]^{-1}$. The gamma integrals for the two inverse powers give, for real $z$ of sum zero,

$$
z^T G z=-\frac1\pi\int_0^\infty\!\int_0^\infty
\sqrt{uv}\,e^{-v}
\left[\sum_i z_i\int_0^{i/N}e^{(v-u)s}\,ds\right]^2du\,dv .
$$

This follows by integrating the mixed derivative of $g(x+y)$ over $[0,i/N]\times[0,j/N]$. The integrable corner singularities can also be handled by limits. The bracket cannot vanish identically for nonzero $z$, since after multiplication by $v-u$ it is a polynomial in $e^{(v-u)/N}$. Thus the zero-sum subspace is strictly negative and there is a positive direction.

## Reproduction and scope

Run **python3 limits.py** to reproduce **limits.txt**. It checks the one-step inequalities and the ranks at modest sizes, where the singular values are numerically resolvable. The analytic rank proof applies independently of numerical conditioning. These results concern pure empirical roots, or in the stated extension fixed-pseudocount roots. External counters, multiple passes, unrestricted stored samples and approximate alternative fits require separate resource accounting. A purification of a histogram with distinguishable row labels generally leaves a mixed state when those labels are traced out.

# Appendix C. How an accurately learned root can need large bonds in every ordering

Consider an unknown distribution uniform on a hidden set of joint cells. Each cell is a word with $L$ bits. Coordinates within the chosen cell are independent uniform offsets. For instance $L=96$ can encode 24 variables with four bits each. The population is piecewise constant on a grid of $M=2^L$ cells. The estimator is given ordinary independent observations. It is not given a dictionary, a factorization or a rule relating the bits.

With $N$ rows and counts $c_x$, consider the learned law and positive root

$$
p_x=(1-\lambda)c_x/N+\lambda/M,\qquad
|r\rangle=\sum_x\sqrt{p_x}|x\rangle .
$$

Raw counts use $\lambda=0$. Giving each cell a pseudocount $1/M$ (total prior mass one) gives $\lambda=1/(N+1)$. For the chosen within-cell population the continuous Hellinger distance is exactly the Hellinger distance between cell masses. No numerical integration is needed.

## A lower bound for the probability law, allowing arbitrary phases

Fix a bipartition of the bits. A support word is *isolated* if each of its two projections occurs only once among the distinct support words on its respective side. If there are at least $s$ such words, pick any $s$ of them. Their projected addresses define a square submatrix. Only the matched diagonal cells of this submatrix can have training counts. All off-diagonal probabilities in the submatrix equal $\lambda/M$.

Let $B$ be the normalized complex amplitude matrix of a proposed simulator at that cut, so $q_{ij}=|B_{ij}|^2$. An open matrix product state (MPS) of bond $\chi$ has $\operatorname{rank}B\le\chi$ at that link. To test the measured law regardless of its phases, define $A_{ij}=\sqrt{p_{ij}}\exp(i\arg B_{ij})$, with any phase at zero. Then $\langle A,B\rangle_F=1-H^2(p,q)=u$. If $H(p,q)\le\epsilon$, then

$$
\|A-uB\|_F=\sqrt{1-u^2}\le\delta=\sqrt{2\epsilon^2-\epsilon^4}.
$$

Restrict to the selected submatrix. Removing its off-diagonal part costs $\eta=\sqrt{s(s-1)\lambda/M}$ in Frobenius norm. Thus the remaining diagonal matrix is within $\delta+\eta$ of a rank-$\chi$ matrix. Its singular values are the square roots of the selected probabilities. The squared error of the best rank-$\chi$ approximation equals the sum of the smallest $s-\chi$ probabilities when $\chi<s$.

Sort all the support probabilities increasingly as $p_{(i)}$. Define $t$ as the largest number whose first $t$ probabilities sum to at most $(\delta+\eta)^2$. Every choice of $s-\chi$ selected probabilities weighs at least as much as the smallest $s-\chi$ overall. Consequently

$$
\boxed{\chi\ \ge\ \max(0,s-t).}
$$

This concerns a single Born MPS with local computational readout. Local unitary changes of basis preserve its bond bound. It does not impose a lower bound on arbitrary classical samplers, mixtures of MPS, or general networks with loops.

## Many isolated words simultaneously

Draw $m$ independent uniform binary words once to generate the unknown support. For a fixed subset of $a$ positions, expose words one at a time. The chance that a word repeats an earlier projected value, given any history, is at most $(m-1)2^{-a}$. A union bound over sets of $r$ repeated indices, then over all subsets of positions of size at least $a_0=\lfloor L/3\rfloor$, gives the failure probability

$$
2^L\binom mr\left[(m-1)2^{-a_0}\right]^r.
$$

Outside that event every such projection has at most $r-1$ repeated indices. A class of $j\ge2$ colliding words contributes $j-1$ repeats and $j\le2(j-1)$ nonsingletons. On any partition with both sides at least $a_0$, at least $s=m-4(r-1)$ words therefore have both projections unique. In particular this applies at the middle link of every bit ordering, even if the ordering was chosen after looking at the sample. The same argument applies at a balanced edge of a binary tensor tree with the measured bits as leaves. Such an edge exists by going to a centroid and taking the largest adjacent component.

At $L=6b,m=2^b$, the failure bound is at most $2^{6b}/r!$, so $r=O(b)$ suffices. With comparable cell weights, fixed small Hellinger tolerance and a nonvanishing empirical fraction, the necessary bond can grow as $2^b$. The sample size in this example also grows with $m$.

## Numerical checks

The script **sparse.py** uses seeded independent hidden words, then samples their indices independently with replacement. Counting the sampled indices is equivalent to counting the observed bit strings because the generated words were verified distinct. Cell interiors integrate out exactly. Both trials happened to observe every support cell. These are demonstrations on realized samples, not risk estimates averaged across all training sets.

| Bits | Support cells | Rows | Isolation calculation | Minimum bond at $H\le0.05$ | Raw $H$ to truth | Prior-one $H$ to truth |
|---:|---:|---:|---|---:|---:|---:|
| 20 | 64 | 4,096 | $s=41$ by exhaustive balanced cuts | 41 | 0.043833 | 0.045201 |
| 96 | 65,536 | 4,194,304 | $s\ge65,388$ on the stated high-probability event | 64,901 | 0.044256 | 0.044257 |

The reported bond bound holds with and without the prior in each row. The first trial checks all 92,378 distinct balanced bipartitions and an explicit singular-value check at the worst cut. In the second, the counts ranged from 32 to 102 and $r=38$ gives failure probability below $1.51\times10^{-16}$ over the original random support. The 96-bit bond bound combines that event with the realized weights. It is not an exhaustive certificate on the particular pseudorandom codebook. The probability concerns support isolation only, independently of learning the counts.

**Exact classical simulation of the measured law.** With probability $\lambda$, generate a uniform address. Otherwise choose one of the training rows uniformly and return its cell. For a continuous sample add fresh uniform offsets in the selected cell. This procedure retains every draw and costs $O(L)$ bit work per address given row access. A sparse count dictionary gives point queries. Even the exact positive root is a sum of at most $m+1$ product vectors, a uniform background and one correction per occupied cell. The lower bound is exponential in the number of bits and at most linear in the support size. Large bonds alone give no computational separation for inference on these classical rows.

Run **python3 sparse.py** in this directory with NumPy to regenerate **sparse.json**. The text log **sparse.txt** includes additional mixtures.
