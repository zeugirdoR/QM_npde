# Interacting Droplets with nonlinear spectral regularization

**Result.** Two interacting quantum registers implement the unique minimizer of a fixed nonlinear penalty on the empirical square-root spectrum. The output violates inequalities obeyed by every positive mixture of the earlier heat kernels centered on the observations. Yet a classical program computes exactly the same law, including the residual from finite coherent amplification. It also admits a polynomial-cost approximation in Hellinger distance when the full grid is large. These results apply to the circuit derived here.

On 256 paired synthetic data sets, tuning the new rule reduced mean Hellinger distance from 0.16321 for the earlier heat smoother to 0.15540. A classical selector achieved 0.14862 and took less CPU time than the tuned rule. All measurements here are numerical simulations or CPU benchmarks. No quantum processor was used.

## 1. From the empirical root to a nonlinear penalty

Use ordinary observations on $[0,1)^d$. Divide each coordinate into $B=2^\ell$ equal intervals. Write $M=B^d$, $m=\log_2 M$, $n_x$ for the joint counts, $N=\sum_x n_x$, and $b_x=\sqrt{n_x/N}$. A probability vector $q$ describes the density $Mq_x$ in cell $x$. The full joint address can encode interactions of every order. Periodic boundaries are a design choice and may bias data near ordinary edges.

Start with the preceding self-dual convention $I_{1/2}(P:Q)=2\|\sqrt P-\sqrt Q\|_2^2=4H^2(P,Q)$. At escort exponents $\nu=\beta=1/2$, with unit reference and counting measure, take $D_x=I_{1/2}(\delta_x:\widehat P)=4(1-b_x)$. In the unnormalized root $a=\sqrt u$ the action is

$$
\mathcal A'(a)=\sum_x D_xa_x+2\sum_x(a_x-1)^2
=2\|a-b\|^2+2M-2.
$$

This motivates the empirical root as the target. We extend the quadratic fit to a signed field with complex Fourier coefficients. This enlarges the feasible domain. The choice of empirical discrepancy, extension, penalty and apparatus are modeling decisions. The original ignorance principle does not uniquely fix them.

Let $F$ be the unitary product Fourier transform and $c=Fb$. For a dyadic integer $R\ge2$, introduce the following function with $W_R(0)=1$ by continuity,

$$
W_R(p)=\left[\frac{\sin(R\arcsin\sqrt p)}{R\sqrt p}\right]^2,\qquad
g_R(p)=1-W_R(p),\qquad
h_R(r)=r\,g_R(r^2).
$$

The circuit in §2 generates $W_R$ by interference between different numbers of interactions. A **single penalty fixed for each R** realizes this response,

$$
\Phi_R(t)=2\int_0^t\big[h_R^{-1}(u)-u\big]\,du,\qquad
\mathcal J(z)=\sum_k |z_k-c_k|^2+\sum_{k\ne0}\Phi_R(|z_k|),\qquad |z_k|\le1.
$$

The constant mode is protected. At $R=2$ the law is especially simple. We have $h_2(r)=r^3$, $\Phi_2(t)=\tfrac32t^{4/3}-t^2$, and $z_k=c_k|c_k|^2$ for $k\ne0$. The penalty is nonlinear in the trial amplitudes even with the data held fixed.

**Existence and uniqueness.** Put $\theta=\arcsin r$ and $A=\sin(R\theta)/(R\sin\theta)$. The inequality $|\sin(R\theta)|\le R\sin\theta$ gives $0\le h_R(r)\le r$. Differentiation gives

$$
h_R'(r)=1+A^2-\frac{2\sin(2R\theta)}{R\sin 2\theta}
=1+A^2-2A\frac{\cos R\theta}{\cos\theta}.
$$

For $0<\theta\le\pi/(2R)$, $A>0$ and $\cos R\theta<\cos\theta$, giving $h_R'>(1-A)^2$. In the middle interval up to $\pi/2-\pi/(2R)$, $R\sin 2\theta\ge R\sin(\pi/R)\ge2$, so $h_R'\ge A^2$, with derivative 1 when $A=0$. In the final interval $\sin(2R\theta)\le0$ since $R$ is even. Thus $h_R$ is strictly increasing from 0 to 1. Its inverse exists and $\Phi_R$ is nonnegative. The penalty alone is nonconvex near one.

The optimal phase aligns with $c_k$ whenever nonzero. The radial derivative of the whole summand is $2(h_R^{-1}(t)-|c_k|)$, strictly increasing with a unique zero, including endpoint optima. Hence

$$
z_0=c_0,\qquad z_k=c_k\,g_R(|c_k|^2)\quad(k\ne0),\qquad
v=F^\dagger z,\quad s=\|z\|^2,\quad q_*(x)=|v_x|^2/s .
$$

For fixed $R$ the small-amplitude response is $h_R(r)=(R^2-1)r^3/3+O_R(r^5)$. It suppresses weak coefficients while retaining phase. The fitted $v$ is real by conjugate symmetry but can have negative entries. The density root on the grid is $|v|/\sqrt s$. The variational result is for the unnormalized field, before normalization, squaring and residual mixing. We found negative entries with squared mass above $10^{-17}$ in 122 of the 256 fixed-rule fits. The largest such mass was 0.00366.

## 2. How the Droplets interact

A digital Droplet here is a two-level mode with local rotations and controlled interactions. Use a signal address, a reference address, a small clock, a marker and reversible work bits. Classically count the rows. At each binary prefix apply a controlled $R_y$ through angle $2\operatorname{atan2}(\sqrt{n_1},\sqrt{n_0})$ using the two subtree counts. Product Fourier gates then give a preparation $P|0\rangle=|c\rangle$. This requires repeated access to $P$ and $P^\dagger$ on separate registers. There is no unknown-state cloning or free data oracle.

For a signal mode $k$, let the reference undergo the two reflections

$$
G_k=(2|c\rangle\langle c|-I)(I-2|k\rangle\langle k|).
$$

The second factor is an equality phase between the two addresses. The first uses the preparation, its inverse and a zero-state phase. The factors generally fail to commute. They rotate the reference in the marked and unmarked plane with eigenphases $\pm2\theta_k$ for $\sin^2\theta_k=p_k=|c_k|^2$. This is the geometry of [quantum amplitude amplification](https://arxiv.org/abs/quant-ph/0005055).

Prepare a uniform clock over $0,\ldots,R-1$, apply $G_k^t$ controlled by its value $t$, then apply Hadamards again. The probability of zero on the clock is

$$
\left|\frac1R\sum_{t=0}^{R-1}e^{2it\theta_k}\right|^2=W_R(p_k).
$$

Both eigenphases give the same probability. Mark the zero-clock event only when $k\ne0$, then reverse the reference and clock computation while keeping the mark. For the forward circuit $V_k$ and pass projector $\Pi_k$, the all-zero return **amplitude** equals $\langle0|V_k^\dagger\Pi_k V_k|0\rangle=g_R(p_k)$, or 1 at DC. This is why the desired gain appears without taking an extra square root. Each gate is linear. The nonlinear dependence on the observed law arises from using the same preparation in the interacting registers and their reflections.

## 3. Readout with every outcome retained

Let $U_0$ be the preceding preparation and return test. Clean work has weight $s$, with signal proportional to $z$. Following [Grover's fixed-point method](https://arxiv.org/abs/quant-ph/0503205), define

$$
U_{j+1}=U_j S_{\rm start} U_j^\dagger S_{\rm clean} U_j ,
$$

where the two phase shifts multiply the corresponding subspaces by $\omega=e^{i\pi/3}$. For bad weight $b_{\rm err}$ the bad amplitude is multiplied by $1+(\omega-1)[\omega(1-b_{\rm err})+b_{\rm err}]=\omega b_{\rm err}$. The bad weight therefore cubes. The normalized good direction is preserved up to a common phase.

Write $T=3^j$ and $e=(1-s)^T$. Coherently copy the frequency to a tag only on the residual work subspace. Tracing out that tag removes all off-diagonal terms between different residual frequencies. Each individual Fourier mode has uniform spatial probability. After applying $F^\dagger$ to the signal, measuring just the address gives exactly

$$
\boxed{q_T=(1-e)q_*+eU,\qquad U_x=1/M.}
$$

The work subspaces are orthogonal. No measurement, retry, survival condition or discarded shot is needed. The main experiment uses $j=2$, so $T=9$. The resulting signal is generally mixed. A finite $T$ can intentionally act as extra shrinkage toward uniform.

A second circuit attains $q_*$ exactly in ideal arithmetic if $s$ is supplied. For $s<1$, choose $j_*=\lceil\pi/(4\arcsin\sqrt s)-1/2\rceil$, attenuate the good amplitude with an extra flag by $\sin(\pi/(4j_*+2))/\sqrt s$, and use $j_*$ ordinary amplification steps. The final angle is $\pi/2$. At $s=1$ no steps are required. This variant computes $s$ classically in the supplied implementation and can cost order $1/\sqrt s$ coherent passes.

## 4. What kind of positive mixture is excluded?

An unrestricted positive mixture always exists since $q=\sum_x q_x\delta_x$. The useful question concerns the permitted components and how their weights are obtained. We tested two substantial classes.

**Arbitrary adaptive mixtures of the earlier heat components.** On an $8\times8$ torus put 32 observations at each of $(0,0)$ and $(0,3)$ using row and column notation. The joint address is $8\,\mathrm{row}+\mathrm{column}$. Compare columns 1 and 2 with 5 and 6, all in row zero. The nearer cell in each comparison is no farther from either occupied center. Every mixture of products of nonnegative radially decreasing heat profiles centered at those sites puts at least as much mass on the near pair. This survives arbitrary data-dependent mixture weights, bandwidths and numbers of components.

At $R=8$ the unconditional circuit puts **0.454% on the near pair and 8.303% on the far pair**. Exact rational arithmetic gives $H>0.1107313$ and $\mathrm{TV}>0.0392468$ from every law in that family. Appendix A proves the gap. With 4,096 independent simulated shots from the gate calculation, 23 were near, 343 far and 3,730 elsewhere. A score of +1 far, −1 near and 0 elsewhere has observed mean 0.078125. A prespecified rejection threshold of 0.04 has a worst-case false-positive bound below 3.8% for ideal independent draws from the stated null. This tests a mechanism. If the two observed atoms are the truth, the unsmoothed law is exact and the new circuit moves 24.25% of its mass off their support.

**Fixed positive combinations of input monomials.** Any ratio of sums with fixed nonnegative coefficients in empirical root monomials, with positive denominator, has output support determined solely by input support. The two count vectors $(0,10,0,10)$ and $(0,4,0,16)$ have the same support. The first gives zero for output cell zero and the second gives strictly positive mass there, even with all outcomes retained. Appendix B gives quantitative versions and states the input restrictions. Appendix C shows on a separate example why even a large lower bound on the number of independent latent components can coexist with fast classical sampling.

## 5. Classical simulation and the large-grid limit

For $R=2^j$, repeated angle doubling gives $W_R=\prod_{i=0}^{j-1}\cos^2(2^i\theta)$. Starting with $a=1-p$, multiply the running product by $a$, then replace $a$ by $(2a-1)^2$. A classical FFT, these scalar operations, an inverse FFT and squaring compute $q_T$ including the residual. For fixed $T$ this takes $O(Nd+M(\log M+\log R))$ arithmetic and $O(M)$ working storage for a dense grid after streaming the data. This exact identity holds for every input. Sampling or building cumulative probabilities is straightforward once the table exists.

**A stronger bound avoids exponential storage at fixed Hellinger accuracy.** Let $S\le N$ be the number of occupied cells, $a=|c_0|^2=(\sum b_x)^2/M\le S/M$ and $C_R=(R^2-1)/3$. Because $b_x\ge0$, the triangle inequality gives $p_k\le a$ for every frequency. Expanding the squared clock sum,

$$
g_R(p)=\frac{4}{R^2}\sum_{0\le i<j<R}\sin^2((j-i)\theta)
\le C_R p .
$$

Here $|\sin(n\theta)|\le n|\sin\theta|$ and $\sum_{i<j}(j-i)^2=R^2(R^2-1)/12$. Consequently the surviving nonconstant energy satisfies

$$
\delta=s-a=\sum_{k\ne0}p_k g_R(p_k)^2\le C_R^2 a^2.
$$

The affinity of $q_*$ with uniform is $\sum_x|v_x|/\sqrt{Ms}\ge\sqrt{a/s}$, because the protected DC coefficient gives $\sum_x v_x=\sqrt{Ma}$. Therefore

$$
H^2(q_*,U)\le 1-\sqrt{a/s}\le\frac{\delta}{2a}.
$$

By concavity of the square root and $1-(1-s)^T\le Ts$, we also have $H^2(q_T,U)\le [1-(1-s)^T](1-\sqrt{a/s})\le T\delta$. Both estimates give

$$
\boxed{H(q_T,U)\le\min\!\left(1,C_R\sqrt{\frac{S}{2M}},\sqrt T\,C_R\frac{S}{M}\right).}
$$

For the ideal normalized law omit the third entry. If the bound is at most $\epsilon$, return an implicit uniform sampler or query rule. Otherwise $M<C_R^2 S/(2\epsilon^2)$ and the dense computation is polynomial in $N,d,R,1/\epsilon$ in the arithmetic model. The circuit itself uses order $R$ interactions per pass. One can use the coarser $S\le N$ test without even building the sparse histogram. For tuning over bounded candidate scales the maximum scale bounds all candidates. This argument controls the output law in Hellinger distance, hence its error against any truth changes by at most $\epsilon$. It does not imply relative accuracy for rare-cell queries or cheap enumeration of a requested exponential table. The supplied program caps its dense branch at $2^{24}$ cells.

For $d=32$, $B=4$, $N=4096$, $R=16$, **every** training set gives $H(q_9,U)\le5.663\times10^{-14}$ and $H(q_*,U)\le8.957\times10^{-7}$. The regularizer loses nearly all structure in this regime, even if the truth is highly structured. The bound passed 1,728 numerical checks. Large input dimension alone cannot rescue this circuit.

**Fixed-dimensional consistency.** A different limit refines dyadic grids while $M\log M=o(N)$ and $R$ scales as $\sqrt{N/\log M}$. Since $pW_R(p)\le1/R^2$, Parseval gives $\|v-b\|^2\le M/R^2\to0$. Normalization changes this root error by at most a factor two, taking moduli is contractive, and the residual tends to zero. For true cell masses $P$, $\mathbb E\|b-\sqrt P\|^2\le\sum_{P_x>0}\mathrm{Var}(n_x/N)/P_x\le M/N$. Dyadic cell averages converge in $L^1$ for any integrable density, hence in Hellinger distance. These estimates give consistency in probability for the fixed rule. A frequency table from $L$ shots adds at most $M/L$ in expected squared root error relative to its generating law. Consistency along such a schedule offers no dimension-independent rate.

## 6. Paired Hellinger and runtime checks

Each of four families contributed 32 independent training sets at each of $N=4096$ and $65{,}536$. The families were a two-dimensional periodic curved ridge ($B=16$), a four-dimensional periodic chain and a four-dimensional beta mixture ($B=8$), and a six-way cosine interaction with uniform proper marginals ($B=4$). The grid and boundary choices were held fixed within a family. The suite contains structured examples and is too small to represent all multivariate laws.

The fixed rule rounds $2\sqrt{N/\log M}$ to the nearest power of two on a log scale, with a floor of 2. The tuned rule uses a 75/25 split and refits on all rows after selecting $R$ by validation log loss. A uniform floor of 0.001 enters the validation score only. The Wiener-like gain $p/(p+3/R^2)$ and the hard cutoff at $3/R^2$ share the candidate scales. The grid selector chooses among thresholded Fourier or cosine estimates, empirical cells and coarser dyadic histograms. Validation uses classical computations, including for the tuned circuit law.

We evaluated the continuous target, including within-cell approximation error,

$$
H^2(f,\widehat f)=1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(y)}\,dy .
$$

The first three families use eight scrambled Sobol integrations of $2^{19}$ points each. The six-way example uses Fourier quadrature checked at two cutoffs. The largest estimated numerical standard error in $H$ was $4.43\times10^{-6}$. The metric is invariant under common invertible changes of variable. The fitted estimator still depends on binning and coordinate choices.

| Method | Mean H | Median CPU ms |
|---|---:|---:|
| Classical grid selector | **0.148617** | 0.745 |
| Classical Wiener-like shrinkage | 0.153946 | 1.127 |
| Tuned Droplet, unconditional | 0.155397 | 1.558 |
| Classical hard cutoff | 0.158312 | 1.129 |
| Fixed Droplet, unconditional | 0.159749 | 0.321 |
| Fixed Droplet, ideal normalized law | 0.159762 | 0.317 |
| Earlier heat smoother | 0.163208 | 1.629 |
| Chow–Liu forest | 0.170151 | 0.429 |
| Fixed Droplet, 65,536 simulated shots | 0.178378 | 0.632 |
| Empirical frequencies | 0.253410 | 0.160 |

Each timing includes binning, fitting, any validation and 1,024 density evaluations, measured with one numerical thread on an Intel Core i9-14900HX. We took the median of three interleaved repeats per data set, then the median over sets. Test data generation and population scoring are excluded. Droplet timings are for the **classical Fourier implementation**. The finite-shot row adds a multinomial draw and table reconstruction. No gate execution time or device latency has been measured.

For tuned Droplet minus heat the paired mean difference was −0.007811 with nominal 95% interval [−0.008580, −0.007042]. Against the grid selector the difference was +0.006780 [+0.006145, +0.007415], and against Wiener-like shrinkage +0.001451 [+0.000930, +0.001972]. These are equal-stratum paired intervals using estimated variances within each of the eight groups and a Welch–Satterthwaite approximation, without multiplicity correction. Tuned Droplets had lower H than the grid selector on 70 of 256 trials and lower CPU time on none. The fixed FFT rule was faster than the grid selector on every trial and had lower H on 64. Any such speed belongs to an ordinary classical algorithm.

With 4,096, 65,536 and 1,048,576 simulated shots, the fixed table's mean H was 0.35493, 0.17838 and 0.16105. At 65,536 it lost in both H and CPU time to direct evaluation of its own law on all 256 trials. For fixed data, expected squared Hellinger loss of the random frequency table is at least that of its mean law, by concavity of affinity. This statement concerns squared loss in expectation. A sampler need not reconstruct a table to produce a draw.

At $T=1,3,9,27$ the exact-law means were 0.16738, 0.15723, 0.15975 and 0.15976. Less leakage can remove useful uniform regularization. This retrospective check did not change the primary $T=9$ comparison.

## 7. Circuit checks and resource costs

We replayed 17 serialized OpenQASM 2 programs and compared probabilities, clean amplitudes up to common phase, and residual weights with the independent spectral calculation. Maximum absolute discrepancies were $1.29\times10^{-13}$, $1.05\times10^{-13}$ and $4.64\times10^{-14}$, respectively. The small circuits also used an independent sparse simulator. The larger replay compresses reversible binary conjunctions and checks their cleanup, treats tags explicitly as labels and applies the final Fourier gates as a small matrix. The 39-qubit witness has 25,604 gates including 7,344 Toffoli gates before native decomposition. The 4,096 draws were generated from that simulated distribution.

The compiler uses $T(4R-1)$ preparation or inverse calls per shot. Across the 256 fixed fits, compiling by this construction would require a median of 73 logical qubits, 3,447 such calls and 57,040,416 Toffoli gates **per shot**. These counts use a direct prefix tree and reversible AND ladders. They are implementation costs, separate from any hardware lower bound. They exclude routing, synthesis into a device gate set, error correction and classical preprocessing. The 256 full benchmark laws were computed by the exact reduction.

The technically useful outcome is a nonlinear estimator with an explicit objective and a direct experimental test against the previous mixture model. The same derivation identifies the obstruction to an inference advantage. The interactions resolve into scalar operations on Fourier energies, and crucially the large-grid errors can be controlled without enumerating all frequencies. A future candidate would have to retain meaningful joint structure in the sparse regime and justify the cost of its actual output against a classical algorithm with the same data.

---

## Appendix A. A measurable gap from every adaptive heat-pair mixture

The previous root smoother admitted a positive mixture over pairs of occupied cells. Here is a two-dimensional obstruction for the new circuit. It applies even if the old representation is allowed new data-dependent weights and different nonnegative diffusion times for every component, endpoint and coordinate. It also gives a direct test with 4,096 unconditional output measurements.

### An inequality preserved by mixing

Use an $8\times8$ periodic grid, with 32 observations at $(0,0)$ and 32 at $(0,3)$. Write $A_t=\exp(-tL)$ for the one-dimensional nearest-neighbor cycle heat kernel with $L=2I-S-S^{-1}$. For any observed endpoints $i,j$, the old component is a product over coordinates of normalized functions of the form

$$
A_t(y,i_a)\, A_u(y,j_a).
$$

Allow arbitrary convex combinations and arbitrary $t,u\ge0$ for each factor. Only well-defined normalized products and their limits are needed. The one-dimensional kernel is nonincreasing in cyclic distance from its center. For a direct proof, let $h_r$ be its value at distance $r=0,\ldots,4$ and set $d_r=h_r-h_{r+1}$. The heat equation gives

$$
d'=
\begin{pmatrix}
-3&1&0&0\\
1&-2&1&0\\
0&1&-2&1\\
0&0&1&-3
\end{pmatrix}d,\qquad d(0)=(1,0,0,0)^\top.
$$

Adding $3I$ to the generator gives a nonnegative matrix, so the exponential of the original generator preserves nonnegativity. Column 1 has distances $(1,2)$ to centers $(0,3)$ while column 5 has distances $(3,2)$. Column 2 has distances $(2,1)$ while column 6 has distances $(2,3)$. Thus every candidate law $Q$ satisfies

$$
Q(0,1)\ge Q(0,5),\qquad Q(0,2)\ge Q(0,6).
$$

This holds for any mixture of products of nonnegative, radially nonincreasing profiles centered at occupied sites, including mixtures of single such profiles. Integrating over arbitrarily many components does not change either inequality.

### Circuit result and a rational check

For the unitary discrete Fourier transform $F$ of the empirical root $b$, let $c=Fb$, $p_k=|c_k|^2$. Protect the constant mode and multiply each other mode by $g_8(p)=1-f(p)$, where

$$
f(p)=\left[\frac{\sin(8\arcsin\sqrt p)}{8\sqrt p}\right]^2
=(1-p)(1-2p)^2(1-8p+8p^2)^2.
$$

The expression at zero is defined by continuity. Call the resulting spectrum $z$ and put $s=\|z\|^2$. The ideal normalized prediction is $P_*(x)=|(F^\dagger z)_x|^2/s$. The all-outcome law at $T=9$ is $P_9=(1-(1-s)^9)P_*+(1-s)^9/64$, where the last term denotes equal mass in every cell.

For this input, $s=0.19733178301948$. Set $a=P(0,5)=P(0,6)$ and $b'=P(0,1)=P(0,2)$. Both laws reverse both heat inequalities.

| Law | Near cell $b'$ | Far cell $a$ | Certified TV gap above | Certified H gap above |
|---|---:|---:|---:|---:|
| Normalized target | 0.0001258750 | 0.0456717839 | 0.0455459 | 0.1439295 |
| All outcomes, $T=9$ | 0.0022694159 | 0.0415162905 | 0.0392468 | 0.1107313 |

The script **certify.py** constructs these probabilities with exact fractions. Let $\delta_j$ denote a cyclic impulse on eight columns. The sequence $p_k$ is independent of the row frequency and is the ordinary one-dimensional Fourier transform of $P=(2\delta_0+\delta_3+\delta_5)/128$. Evaluate the polynomial $f(P)$ by cyclic convolution with unit $\delta_0$. The array $\sqrt2 F^\dagger z$ has row zero equal to $(\delta_0-f(P))*(\delta_0+\delta_3)$ before restoring the protected constant mode. All other rows start at zero. Add the rational correction $2f(2/64)/64$ to every cell. Squaring and dividing by two now gives the unnormalized cell masses. A separate floating-point Fourier calculation checks this construction.

### Distance bounds and a falsifiable readout

Give score $+1$ to either far cell, $-1$ to either near cell and $0$ to **every other shot**. The expected score under a heat mixture is nonpositive, while under the circuit it is $2(a-b')$. Since the score has absolute value at most one, $\mathrm{TV}(P,Q)\ge a-b'$.

For the Hellinger bound, take the vector of square roots of $P$ and replace the two entries within each near–far pair by the arithmetic mean of their square roots. The change has squared length $(\sqrt a-\sqrt{b'})^2$ across both pairs. The discarded vector has nonpositive inner product with $\sqrt Q$ for every heat mixture. Cauchy–Schwarz on the retained vector gives

$$
H(P,Q)\ge
\sqrt{1-\sqrt{1-(\sqrt a-\sqrt{b'})^2}} .
$$

The script verifies the tabulated strict lower bounds by rational comparisons after squaring. Run **python3 certify.py** in this directory to reproduce **values.json**.

For an independent-shot experiment fixed in advance, reject the heat-mixture null if the average score over 4,096 measured addresses is at least 0.04. Hoeffding's inequality bounds the false-positive probability by $\exp[-4096(0.04)^2/2]<0.038$. Under the ideal $T=9$ law, the probability of failing to reject is below $\exp[-4096(2\times0.0392468-0.04)^2/2]<0.049$. Hardware errors, drift or correlated measurements would require their own analysis. No outcome is dropped.

This witness rules out the stated occupied-center heat mechanism. An unrestricted classical sampler can calculate the same spectrum. The new law assigns appreciable mass far from the observations, which can hurt density estimation. The witness addresses representability, not accuracy or speed.

---

## Appendix B. Which positive mixtures does the interference law exclude?

The negative result below concerns **fixed nonnegative weights on observations**. An arbitrary fitted probability vector is always a positive mixture of point masses, using the fitted probabilities themselves as weights. No test on one ordinary output distribution can exclude such a representation. This distinction is critical for the computational interpretation.

### The class and its testable restriction

Write $b_i=\sqrt{P_i}$ for the empirical root. A finite positive input-monomial representation has the form

$$
Q_x(b)=\frac{\sum_j a_{xj} b^{\alpha_j}}{\sum_{y,j} a_{yj} b^{\alpha_j}},
\qquad a_{xj}\ge0,\quad \alpha_j\ge0,\quad |\alpha_j|_1\le D .
$$

Here $b^{\alpha}=\prod_i b_i^{\alpha_i}$. The coefficients and exponents are fixed independently of the empirical frequencies and the denominator is positive on the domain being tested. This includes arbitrary nonnegative interaction kernels, with any spatial dependence, applied to pairs of populated cells with root weights $b_i b_j$. Those have $D=2$. Sampling $m$ iid labels and applying any fixed randomized decision rule uses $D=2m$. Counts as side information would change the class.

For positive normalized roots $b,b'$, put $u=\min_i b'_i/b_i$, $v=\max_i b'_i/b_i$. Since $u\le1\le v$, each monomial changes by a factor in $[u^D,v^D]$, as do its nonnegative sums. Consequently

$$
Q_x(b')\le (v/u)^D Q_x(b).
$$

This also applies to integrals of nonnegative weights with bounded total degree. At a fixed support face where both denominators exist, the zero pattern of the output cannot depend on the positive frequencies.

### Exact obstruction for ideal and unconditional readout

On a $2\times2$ grid the unitary Fourier transform is the Walsh matrix divided by two. Use the protected DC coefficient and put $W_R(p)=1-g_R(p)$, where $g_R$ is the gain of the main experiment. Consider two equally sized data sets with cell counts

$$
(0,10,0,10),\quad (0,4,0,16).
$$

Their root vectors are $b=(0,1,0,1)/\sqrt2$ and $b'=(0,1,0,2)/\sqrt5$. For the first law, only the DC and one nonconstant coefficient have nonzero energy, each $1/2$. If $R$ is a multiple of four, $W_R(1/2)=0$ and the output is unchanged, with unit all-zero weight $s$. Cell zero has probability zero.

For the second vector the spectrum is $(3,-3,-1,1)/\sqrt{20}$ up to the axis convention. Write $p=9/20$. The two smaller coefficients cancel at address zero. The DC term and the opposite coefficient leave amplitude $\sqrt p\,W_R(p)/2$. This is nonzero for every finite positive integer $R$. Indeed, with $\theta=\arcsin\sqrt p$, $2\cos(2\theta)=1/5$. If $\sin(R\theta)=0$, this rational number would be the sum of a root of unity and its reciprocal, hence an algebraic integer and therefore an integer. For $R=8$ the normalized probability is $3.32215\times10^{-6}$ and $s=0.944849$. Mixing this output with uniform probability on the residual branch leaves it positive for every $T\ge1$. The first law has no residual. This contradicts the common-support property for both implementations. The automatic scale at $N=20$ and four cells is $R=8$.

Even if a putative denominator vanishes at a face, the continuous fixed-$R$ map cannot have a bounded-degree representation on the strictly positive interior. Replace the two zero components in each unnormalized vector by $\varepsilon>0$ and renormalize. Then $v/u=2$ independently of $\varepsilon$. Sending $\varepsilon$ to zero contradicts the ratio bound for every fixed finite $D$. This statement concerns a fixed rule on the interior. It does not assume that all continuous inputs are available at one fixed data size.

### A destructive zero with all four input cells positive

Fix $R=8$. Double-angle identities give $W_8(p)=(1-p)(1-2p)^2(1-8p+8p^2)^2$. Let $b(t)=(t,1,1,3)/\sqrt{d}$ with $d=t^2+11$. Its spectrum is $(t+5,t-3,t-3,t+1)/(2\sqrt d)$. Define $A=W_8((t-3)^2/(4d))$ and $B=W_8((t+1)^2/(4d))$. The output amplitude before normalization and its total squared norm are

$$
f_0(t)=\frac{4t+2(3-t)A-(1+t)B}{4\sqrt d},
\qquad
s(t)=\frac{(t+5)^2+2(t-3)^2(1-A)^2+(t+1)^2(1-B)^2}{4d}.
$$

The numerator of $f_0$ is strictly negative at $0.12450816304570$ and strictly positive at $0.12450816304572$. Thus the ideal probability $f_0^2/s$ has an interior zero while it is positive at $t=1$. The unconditional probability $(1-e)f_0^2/s+e/4$, $e=(1-s)^T$, need not have this exact interior zero. The same-support argument above covers that case.

### Finite-sample robustness

Use $N=53{,}293$ and counts $(k,a,a,9a)$, $a=(N-k)/11$, so $t=\sqrt{k/a}$. These are all strictly positive counts. The following are targeted counterexamples at fixed $R=8$, independent of the main bandwidth selection. The bounds hold for the ideal output and for every unconditional $T\ge9$. Each number lower-bounds the maximum error in reproducing the circuit law over the indicated inputs.

| Root degree cap $D$ | Values of $k$ | Hellinger error exceeds | TV error exceeds |
|---:|---|---:|---:|
| 2 | 75, 4464 | 0.02427 | 0.001467 |
| 8 | 75, 163 | 0.002111 | 0.0000125 |
| 32 | 75, 86 | 0.000447 | 0.00000064 |

For the two laws, write $q_i$ for the circuit probability of cell zero, $r_i$ for its approximation, and $K=(t_1/t_0)^D$. Since $r_1\le K r_0$, TV error at most $v$ requires $q_1-v\le K(q_0+v)$. Hellinger error at most $h$ requires $\sqrt{q_1}-\sqrt2h\le\sqrt K(\sqrt{q_0}+\sqrt2h)$ because the root difference in a single cell cannot exceed $\sqrt2h$.

**A sharper test for ordinary resampling.** Suppose the only input is at most $m$ independent draws with replacement from an empirical law $P_i$. Allow arbitrary computation, randomization and early stopping. Pad out unused draws. If $r_i$ is the probability of output zero, then for three laws

$$
r_1^2\le C r_0r_2,\qquad C=\left(\max_x\frac{P_1(x)^2}{P_0(x)P_2(x)}\right)^m.
$$

Apply the likelihood-ratio inequality pointwise on words of length $m$, multiply by the nonnegative conditional probability of output zero, sum and use Cauchy–Schwarz. The same error substitutions now require $(q_1-v)_+^2\le C(q_0+v)(q_2+v)$ and $(\sqrt{q_1}-\sqrt2h)_+^2\le\sqrt C(\sqrt{q_0}+\sqrt2h)(\sqrt{q_2}+\sqrt2h)$.

| Draw cap $m$ | Values of $k$ | Hellinger error exceeds | TV error exceeds |
|---:|---|---:|---:|
| 16 | 75, 471, 2847 | 0.005337 | 0.000101 |
| 64 | 75, 284, 1065 | 0.003773 | 0.0000553 |
| 1,024 | 75, 130, 229 | 0.001399 | 0.00000836 |

Run **python3 witness.py** for the certificates in **witness.txt**. All inequalities use outward-rounded integer intervals with 42 fractional decimal places, including square roots by integer square root. The printed floating-point endpoints are summaries. The bounds use $0\le e\le(1-s)^9$ and therefore hold uniformly for the listed readouts. These are simulation errors relative to the circuit, not risks relative to an unknown density. Full-data classical estimators, including a direct spectral implementation, have access to more information than the resampling-only model.

---

## Appendix C. A Hellinger-robust barrier for mixtures of independent blocks

### What this result tests

A positive mixture over unrestricted laws always exists. Even a single component can carry the desired joint law. A more demanding question asks how many terms must be used when each component has the form $a(X)b(Y)$, allowing arbitrary dependencies within each block and requiring conditional independence across the two blocks. This section gives a separate, deliberately structured example. Its lower bound does not automatically transfer to the fitted density experiments.

For $k\ge20$, let $n=k^2$. A label $X$ or $Y$ is a $k$-subset of $[n]$. Thus there are $L=\binom nk$ addresses on each side. The labels could also denote equal-volume bins with uniform offsets. Put $t=|X\cap Y|$. With $U$ the independent uniform law on the two labels, take the positive-root Born law

$$
P(X,Y)=\frac{(1-t)^4}{L^2 Z_4},\qquad Z_4=\mathbb E_U(1-t)^4.
$$

Its square-root matrix has ordinary rank at most $1+n+\binom n2$, since $(1-t)^2=1-t+2\binom t2$ is a sum of that many signed products of incidence features. Yet **every mixture of $r$ product distributions satisfying $H(P,Q)\le0.05$ must obey**

$$
r\ \ge\ \frac{e^{k/144}}{51{,}000\sqrt{2k+1}}.
$$

This is exponential in $k$, or stretched exponential in the $2n$ indicator bits. Using the shorter address representation takes $O(k\log k)$ bits. The explicit constants become useful only at large sizes. For $k=16,384$, the elementary bound exceeds $2^{141}$ terms, while the amplitude rank is below $2^{56}$. This is a mathematical extrapolation, not a simulation of that size.

The lower bound also survives a positive perturbation of the root. Replace $(1-t)^2$ by $(1-t)^2+0.005$ and renormalize. The Hellinger change is at most $\sqrt2\,(0.005)/\sqrt{Z_4}<0.0075$ by the norm inequality for normalizing vectors and $Z_4\ge\mathbb E_U(1-t)^2=(k-1)/(k+1)$. Thus the same bound holds for approximations to the perturbed law at $H\le0.04$. This perturbed law has full support.

### Proof

The construction uses the intersection matrix familiar from [Kaibel and Weltge](https://arxiv.org/abs/1307.3543). The following derivation adapts the random-partition method of [Braun, Fiorini, Pokutta and Steurer, Lemma 4](https://arxiv.org/pdf/1204.0957#page=10). The fourth power, sparse set sizes, clipping argument and constants are specified here to control Hellinger error of the **normalized probability law**.

**Step 1.** Let $\mu_0,\mu_1$ be uniform on pairs with $t=0,1$, respectively. For a rectangle $R=\mathcal X\times\mathcal Y$,

$$
\mu_1(R)\ge \frac18\mu_0(R)-\frac12D,\qquad D=(2k+1)e^{-k/72}.
$$

It suffices to prove this on a universe of size $4k-1$. Restrict to a uniformly random subuniverse of that size and average. By symmetry, each conditional uniform law mixes back to $\mu_0$ or $\mu_1$.

Randomly partition the smaller universe into $S,T,\{i\}$ of sizes $2k-1,2k-1,1$. Let $p_0,p_1$ be the fractions of $k$-subsets of $S\cup\{i\}$ in $\mathcal X$, conditional on excluding or including $i$. Define $q_0,q_1$ analogously for $T$ and $\mathcal Y$. By symmetry $\mathbb E p_0q_0=\mu_0(R)$ and $\mathbb E p_1q_1=\mu_1(R)$.

Fix $W=S\cup\{i\}$, so $i$ is uniform in $W$ and $q_0$ is fixed. Let $\delta$ be the density of $\mathcal X$ in the $k$-subsets of $W$. Then $\mathbb E_i p_0=\delta$. For $\delta<D$ the contribution to $p_0q_0$ is at most $D$ on average. Otherwise the uniform member of this restricted family has entropy at least $2k\ln2-k/72$ by the central binomial bound $\binom{2k}k\ge4^k/(2k+1)$. If $\eta_j$ is its inclusion probability at index $j$, entropy subadditivity and $h(u)\le\ln2-2(u-1/2)^2$ for binary entropy in nats imply

$$
2\sum_{j\in W}(\eta_j-1/2)^2\le k/72.
$$

When $p_1<p_0/2$, $\eta_i=p_1/(p_0+p_1)<1/3$. Thus at most $k/4$ indices are bad. Since $p_0\le2\delta$, their average contribution to $p_0q_0$ is at most $\delta q_0/4$. Averaging over $W$ gives at most $\mu_0(R)/4+D$ from a bad first side. The other side has the same bound. On the remaining partitions $p_1q_1\ge p_0q_0/4$, proving the inequality. Integrating level sets of each factor gives the same inequality for nonnegative products, with the additive term multiplied by the supremum of the product.

**Step 2.** Write $\alpha=U(t=0)$ and $\beta=U(t=1)$. The hypergeometric law gives
$$
\alpha\ge(1-1/(k-1))^k\ge(18/19)^{20}>1/3,\qquad
\beta/\alpha=k^2/(k-1)^2\ge1.
$$
The middle bound follows because $x\log(1-1/(x-1))$ increases for $x>2$. The falling factorial moments $m_j=\mathbb E_U(t)_j=(k)_j^2/(k^2)_j\le1$ give $Z_4=m_4+2m_3+m_2\le4$. Consequently $P(t=0)\ge1/12$, $P(t=1)=0$ and both marginals of $P$ are uniform.

Suppose $Q=\sum_{i=1}^r w_i a_i b_i$ is within $H\le0.05$ of $P$. Then $\mathrm{TV}(P,Q)\le\sqrt2 H<0.071$. Keep only rows and columns where the corresponding $Q$ marginal is at most $64/L$. The deleted region has $P$ mass at most $2(0.071)/63$, since the marginal excess there is at least 63 times the uniform mass. By the triangle inequality for restricted root vectors, the remaining disjoint event has $Q$ mass at least $(\sqrt{1/12-2(0.071)/63}-0.071)^2$. Also discard mixture terms of weight below $0.002/r$. Call the resulting subprobability $Q'$. Thus

$$
Q'(t=0)>0.04368,\qquad Q'(t=1)\le 2H^2\le0.005.
$$

On the retained rectangle each surviving product density relative to $U$ is bounded by $w_iL^2 a_i(X)b_i(Y)\le64^2/w_i$, using the two marginal bounds. Apply Step 1 to each such product and sum. It follows that

$$
0.0004<\frac{Q'(t=0)}{8\alpha}-\frac{Q'(t=1)}{\beta}
\le \tfrac12D\,64^2 r^2/0.002 .
$$

Rearrangement gives the stated lower bound.

### Why this does not imply a runtime advantage

A central classical processor samples $X$ uniformly. It draws $t$ with weights $\binom kt\binom{n-k}{k-t}(1-t)^4$ and samples $t$ elements of $X$ and $k-t$ elements of its complement uniformly to form $Y$. No event is rejected. This is a polynomial-size conditional procedure. A probability query only requires $t$ and a normalization constant. A coherent preparation can use the same probabilities in square-root rotations. Generate a uniform $k$-subset sequentially using the ratio of remaining required to available positions, prepare the tilted $t$, and generate $Y$ by the analogous two quotas. Uncompute $t$ from $X,Y$ and clear the counters. This produces a positive-root state in ideal arithmetic with no postselection.

The example separates a restricted representation cost from centralized inference. It is a specified probability family, not evidence for a speedup or an accuracy gain when learning an unknown density.

### Reproduction

Run **python3 witness.py** with NumPy and SciPy. The script checks all pairs through $k=4$ ($1,820$ rows and columns), verifies the marginals and feature decomposition, and compares the sampler law to the Born probabilities. The largest discrepancy was below $10^{-18}$. At $k=20$, 12,000 independent draws gave disjoint frequency 0.11925 versus 0.11988 expected. The Hellinger distance between observed and predicted **intersection-size** frequencies was 0.01260. The script also checks the algebraic constants and perturbation sizes. Numerical checks are separate from the asymptotic proof.
