# Driven dissipative Droplets for multivariate density estimation

## Finding

Dissipation fixes a specific problem with persistent memory. The memory converges to a distribution that depends on the observations. Four cycles are sufficient for high precision in the design tested here. The stationary transformation gives a small accuracy improvement over matched counts in the test suite. A classical program can calculate it directly. Sampling the circuit 4,096 times per occupied split erased the improvement.

The most general negative result concerns the **observable**. When each site receives an identical independent local drive, any intervening unitary that conserves excitation number is invisible to the complete probability law of the total count. This includes entangling gates with density–density interactions. This result does not address arbitrary measurements or the cost of reconstructing the full state.

All numerical results come from classical computation. There are no device timings or experimental claims. The reproducible implementation includes a three-qubit OpenQASM program, a gate-level interpreter, a small end-to-end fit and population tests against separate classical estimators.

## 1. What follows from the ignorance functional

Use the conventions in *Spacetime From Ignorance*, equations labeled **I-delta**, **two-actions**, **droplet**, and the unit-normalized part of the on-shell theorem in the local TeX source. For probability vectors,

$$
I_{1/2}(P:Q)=2\|\sqrt P-\sqrt Q\|_2^2=4H^2(P,Q),\qquad
H^2(P,Q)=1-\sum_y\sqrt{P_yQ_y}.
$$

Consider one binary conditional decision. Use counting measure on the two hypotheses $y=0,1$, unit reference density, $\nu=1/2$, and normalized weights $u_0+u_1=1$. Let a random local batch generate a pilot distribution $P_K$. Define the fixed discrepancy and the mean root by

$$
D_y=\mathbb E I_{1/2}(e_y:P_K)=4(1-a_y),\qquad
a_y=\mathbb E\sqrt{P_K(y)}.
$$

Here $e_y$ is a point mass. The expectation is conditional on the observed training rows. Apply the escort action at $\beta=1/2$,

$$
\mathcal A'(u)=2\beta\sum_y D_y\sqrt{u_y}
       +2\sum_y(\sqrt{u_y}-1)^2=6-4\sum_y a_y\sqrt{u_y}.
$$

By equality in Cauchy–Schwarz, the unique minimizer is

$$
h=a_0^2+a_1^2,\qquad u_y^*=\frac{a_y^2}{h},\qquad q_*:=u_1^*.
$$

Equivalently the unnormalized Droplet has weight $[1-D_y/4]_+^2=a_y^2$, and normalization divides by $h$. This also gives the minimizer of $\mathbb E H^2(u,P_K)$, since that objective is $1-a\cdot\sqrt u$. It is a local result. Minimizing these local criteria does not establish global Hellinger optimality for a fitted multivariate density.

**Scope of the derivation.** The reference, discrepancy, pilot, exponents, coupling strength, partition and physical dynamics are explicit modeling decisions. The variational principle specifies the equilibrium once these are fixed. It does not select a unique generator, clock rate or hardware implementation. If one varies both the predicted probability and an unnormalized escort weight for each observed point, the action changes. Appendix A solves that problem separately. For example, at an input frequency of 0.60 the fully joint point model gives 0.79087 for $\beta=0.25$, or 0.99852 for $\beta=0.49$. At $\beta=1/2$ the joint point model selects a majority vertex in the absence of a tie. The circuit below implements the fixed-discrepancy solution.

### Why batches matter

For a tree node visited $n$ times with $k$ ones let $p=(k+w/2)/(n+w)$. At depth $\ell$ of a $B$-leaf binary tree with root depth zero, $w=B/2^{\ell+1}$. This assigns half a count to each leaf. One can draw a Bernoulli bit of probability $p$ by choosing uniformly from two copies of the observed bits and $w$ extra bits of each kind. This needs a way to draw local rows with replacement. It creates no new observations.

Use $K\sim\mathrm{Binomial}(m,p)$, $P_K(1)=(K+\alpha)/(m+2\alpha)$ and $P_K(0)=1-P_K(1)$. With single point observations $(m,\alpha)=(1,0)$ the stationary response is $p^2/[p^2+(1-p)^2]$. It sharpens even an accurately estimated probability. With the choice $(16,1/4)$ used here, an interior expansion explains the calibration. For fixed $p$ away from 0 and 1, the binomial mean and variance in the Taylor expansion give

$$
a_1=\sqrt p+
\frac{4\alpha(1-2p)-(1-p)}{8m\sqrt p}+O(m^{-2}).
$$

At $\alpha=1/4$ the correction is $-\sqrt p/(8m)$. The same scale multiplies $\sqrt{1-p}$ in $a_0$ and cancels upon normalization, giving $q_*=p+O(m^{-2})$ in the interior. Near the boundary this cancellation does not give a uniform second-order bound. For $p=0$ the response is $\alpha/(m+2\alpha)=1/66$ for the selected batch. Fixed batch size, finite readout and fixed resolution prevent a general consistency claim.

## 2. A driven dissipative realization

Choose excitation and loss jump operators

$$
L_+=\sqrt\gamma\,a_1|1\rangle\langle0|,\qquad
L_-=\sqrt\gamma\,a_0|0\rangle\langle1|,\qquad
\dot\rho=\sum_{s=\pm}\left(L_s\rho L_s^\dagger-\tfrac12\{L_s^\dagger L_s,\rho\}\right).
$$

For any $\gamma>0$, $\dot q=\gamma[a_1^2(1-q)-a_0^2q]$ and $\dot\rho_{01}=-\gamma h\rho_{01}/2$. Thus $q(t)=q_*+[q(0)-q_*]e^{-\gamma ht}$. The diagonal objective is strictly convex inside the interval, and its derivative has the sign of $q-q_*$. The population motion decreases the objective strictly until equilibrium. The bath supplies the excitation as well as removing it, which allows a data-dependent equilibrium.

### Discrete gate implementation

A [repeated interaction circuit](https://arxiv.org/abs/2106.11974) can produce the same equilibrium without calculating $a_y$ first. We specify the finite channel directly. Equality of its fixed point with the Lindblad fixed point suffices here. We do not require equality of the two channels on coherences.

1. Initialize the memory $M$ to $I/2$ by applying a Hadamard on $M$, copying the computational bit to a zero auxiliary with a controlled-X, then unconditionally resetting that auxiliary.
2. In each cycle draw **two independent batches** giving counts $k,l$. For each count $b$ use a fresh zero flag. Conditional on $M=x$, rotate that flag around $Y$ by $2\arcsin(P_b(1-x)^{1/4})$. Its probability of one is $\sqrt{P_b(1-x)}$. Two rotations and two controlled-X gates implement each multiplexed rotation.
3. Flip $M$ with a Toffoli controlled by both flags. Reset both flags without recording a success event. If a flip does not happen, the retained memory still contributes.
4. Repeat for $T=4$ cycles and measure $M$ once. Use every zero and every one. Draw fresh schedules independently on subsequent shots. Repeating a single saved program estimates a different, schedule-conditional probability.

Conditional on the input bit $x$ and the two counts the flip probability is $\sqrt{P_k(1-x)P_l(1-x)}$. Averaging over independent draws gives $a_{1-x}^2$. Reusing one batch twice would give $\mathbb E P_K(1-x)$ instead. The trace over flags removes interference between distinct flip histories. For a fixed flag word and a given output memory bit there is only one possible input bit, so input coherences never contribute to output populations. Consequently

$$
q_{t+1}=a_1^2+(1-h)q_t,\qquad
q_T=q_*+(1/2-q_*)(1-h)^T.
$$

Every iteration is trace preserving. The probability moves monotonically toward the stationary minimum in the averaged channel. An individual random schedule need not decrease the action at every step. The population maps at $p=0.2$ and $0.8$ have a nonzero commutator with Frobenius norm 1.16435.

### Settling time and measurement noise

Jensen's inequality and $\sqrt{x}\ge x$ on $[0,1]$ imply $1/2\le h\le1$. More sharply, $1-h=\sum_y\operatorname{Var}\sqrt{P_K(y)}$. For $p_1=p$ and $p_0=1-p$, upper bound each variance by the mean squared distance to $\sqrt{\mathbb E P_K(y)}$, then rationalize the difference of square roots. This gives

$$
\operatorname{Var}\sqrt{P_K(y)}
 \le\frac{mp_y(1-p_y)}{(m+2\alpha)(mp_y+\alpha)}
 \le\frac{1-p_y}{m+2\alpha}.
$$

A deterministic zero has zero variance. The resulting uniform bound for the primary design is $|q_4-q_*|\le 1/[2(16.5)^4]<6.75\times10^{-6}$. A scan of 10,001 equally spaced input probabilities gave a maximum $2.31\times10^{-8}$ or less. In contrast, the single-split readout standard deviation at 4,096 shots can reach $1/128=0.0078125$. These are local errors. Model selection can amplify small errors if two validation scores are nearly tied.

## 3. Classical simulation and the role of interactions

### Exact simulation of the estimator

For $s_k=\sqrt{(k+\alpha)/(m+2\alpha)}$ the only required sums are

$$
a_1=\sum_{k=0}^m {m\choose k}p^k(1-p)^{m-k}s_k,\qquad
a_0=\sum_{k=0}^m {m\choose k}p^k(1-p)^{m-k}s_{m-k}.
$$

After counting the input bits, $O(m)$ arithmetic per split gives the rates. One binomial draw with parameters $(S,q_T)$ reproduces the entire **count statistic used by training**, including the effects of finite sampling on validation and refitting. This follows conditionally at each successive call, including those chosen by earlier outcomes. It assumes fresh independent batches per shot and ideal operations. A prescribed tape is also easy to simulate. Replace the rates at each step by the two conditional flip probabilities and propagate one scalar. This latter method uses exactly the same raw input access. There is no exponential simulation obstacle in either model.

For a fixed training set the pointwise mean of a randomized fitted density has no larger expected squared Hellinger loss by concavity of the square root. This observation concerns the mean over the entire randomized fitting procedure. It need not coincide with substituting mean probabilities before nonlinear selection. The measured comparison below includes selection in each method.

### A count theorem for interacting Droplets

Allow $K$ memories. At each period apply **any** unitary $U_t$ with $[U_t,N]=0$, $N=\sum_{i=1}^K |1\rangle_i\langle1|$. Then apply independent identical copies of the local channel. With probability $r$ at each site apply the pump, otherwise apply identity, without discarding either branch. Set $u=r a_1^2$, $d=r a_0^2$. For a computational input word of weight $s$, the output count has the law

$$
N' \mid s\ \sim\ \mathrm{Binomial}(s,1-d)+\mathrm{Binomial}(K-s,u)
$$

with independent terms. The statement also holds for arbitrary quantum input, in the sense of propagating the distribution of $N$, even if $N$ was never measured at the preceding step.

**Proof.** Let $\Pi_s$ project onto the sector with $s$ excitations. The local adjoint maps diagonal observables to diagonal observables, as proved from the flag circuit above. The adjoint of the product channel applied to $\Pi_j$ is therefore diagonal. Its diagonal entries depend only on the incoming weight $s$ by identical independent driving. They equal the probabilities $B_{js}$ from the displayed binomial sum. Thus $\mathcal E^{\otimes K\,\dagger}(\Pi_j)=\sum_s B_{js}\Pi_s$. Conjugation by $U_t$ leaves every $\Pi_s$ unchanged. Taking expectations proves the recursion for the entire count distribution, for all input states. In particular, $\mathbb E N'/K=u+(1-u-d)\mathbb E N/K$. Starting from a known count law, a classical sampler uses just two binomial draws per period. With fixed positive rates below one, the unique stationary count law is $\mathrm{Binomial}(K,q_*)$, since this is also the kernel for independent binary Markov chains.

**Numerical stress test.** The script collective.py constructs all four matrix units of the channel from the actual flag gates and averages over $17^2$ pairs of counts. It tests $K=2,4,6$, $p=0.37$, $r=1$ and $0.16$, 16 time-dependent layers, alternating product inputs and random pure inputs. Bonds contain $XX+YY$ exchange and a tunable $ZZ$ interaction. Switching $ZZ$ on changed the six-site density matrix by up to 0.742 in Frobenius norm at $r=0.16$. The six-site partial-transpose negativity across the first site reached 0.343 after partial driving from a product input. Across all checks, the count law differed from the classical prediction by less than $2.3\times10^{-14}$. This theorem is independent of any free-particle approximation.

The theorem assumes a common independent drive and a count readout. Site-specific drives, correlated baths, operations that change $N$, and readout of off-diagonal observables may invalidate the proof. None automatically confers a useful speedup.

### A separate test with a boundary drive

A complementary test drops the uniform-drive assumption. A fresh output of the three-qubit pump feeds just one end of a chain with alternating $XX+YY$ exchanges. In the integrated four-site test, 18 ones in 49 visits gave a smoothed $p=0.37$ and $q_4=0.3698228711$. After two periods a neighboring pair had negativity 0.003507. A dense spin simulation agreed with the covariance calculation and all terminal word probabilities to $6.7\times10^{-16}$ over 32 periods.

Appendix B establishes convergence and a polynomial classical sampler for this particular chain with vacuum initialization. The method exploits quadratic fermionic evolution, a structure also used in [Prosen's treatment of open quadratic systems](https://arxiv.org/abs/0801.1257). In a separate 64-site test with a supplied bath probability of 0.37, the coherent chain took 9,918 periods to reach 99% of its equilibrium mean, the dephased chain took 7,600, and a classical full-swap conveyor took 323. The last comparison counts periods and uses different pulse areas. These are transport results, separate from the runtime measurements of density fitting.

## 4. A queryable estimator for multivariate data

For $X\in[0,1)^d$, bin each coordinate into $B=2^b$ intervals, with index $Z_j=\lfloor BX_j\rfloor$. A local rule can use the marginal distribution, a single earlier coordinate, a context formed by leading bits of recent predecessors, the difference from the previous coordinate, or the difference from the sum of predecessors modulo $B$. Uniform prediction is a candidate throughout. Each nontrivial rule builds a local binary tree over the corresponding symbol. Unvisited nodes use probability $1/2$. At visited nodes fit the pump or the chosen control.

Use the first 75% of rows to fit candidates and choose the rule per coordinate by held-out log probability, with a 0.001 uniform mixture for scoring only. Refit the selected rules on all rows. Each conditional row has unit mass because its binary branch probabilities add to one. Denote by $C_j$ the context and by $s_j$ any modular shift determined by predecessors. The reported continuous density is

$$
\widehat f(x)=B^d\prod_{j=1}^d T_j\big((Z_j-s_j)\bmod B\mid C_j\big).
$$

Successively summing the last coordinate establishes normalization. The fitted model stores up to $B+(d-1)B^2$ numerical entries plus rule indices. Queries cost $O(d)$ at fixed $B$. With all single-parent candidates the number of tested rules is $O(d^2)$. A fixed-resolution implementation has a quadratic routing cost in dimension even before resampling. The estimator can process arbitrary rows on the cube, but the restricted context dictionary can miss high-order dependencies. Full conditioning on the entire past would allow arbitrary binned laws at exponential worst-case storage. An invertible preprocessing transform for other domains would also require its density Jacobian.

The pilot and context selection are classical operations. No coherent database, precomputed quantum density state or amplitude tomography across $B^d$ cells is assumed. The readout still has to resolve many local probabilities.

## 5. Accuracy and runtime

The main suite uses 32 independently generated training sets at each of $n=4{,}096$ and $65{,}536$ for four continuous populations. The populations are a sinusoidal ridge in two dimensions ($B=16$), a four-dimensional periodic chain and a four-dimensional beta mixture ($B=8$), and a six-dimensional interaction with all proper marginals uniform ($B=4$). This gives 256 paired comparisons. The rule dictionary includes modular relations useful for the chain and six-dimensional populations. These synthetic tasks do not establish distribution-free performance.

For cell masses $Q_z$, compute

$$
H^2(f,\widehat f)=1-\sum_z\sqrt{Q_z}\int_{\mathrm{cell}\ z}\sqrt{B^d f(x)}\,dx.
$$

This includes within-cell approximation error. Integration uses eight independent scrambled Sobol rules of $2^{19}$ points per population, or a Fourier integral checked at two truncations for the six-way law. Maximum estimated quadrature standard error in $H$ was $3.31\times10^{-6}$. The displayed scores average $H$ itself. The separate column averages $H^2$. Hellinger distance between two probability measures is invariant under a common invertible change of coordinates. A fixed binning and a restricted model family need not transform equivariantly.

| Estimator | Mean $H$ | Mean $H^2$ | Median CPU ms | Median entries |
|---|---:|---:|---:|---:|
| Classical grid smoother | 0.149266 | 0.026261 | 0.838 | 4,096 |
| Matched conditional counts | 0.157141 | 0.028699 | 0.955 | 140 |
| Droplet equilibrium by classical formula | 0.157115 | 0.028687 | 1.680 | 140 |
| Four-cycle mean by classical formula | 0.157115 | 0.028687 | 1.782 | 140 |
| Four cycles, 4,096 shots per visited split | 0.158021 | 0.028944 | 2.203 | 168 |
| Classical Chow–Liu forest | 0.170094 | 0.034092 | 0.416 | 200 |
| Single-point Droplet equilibrium | 0.276159 | 0.080586 | 1.319 | 24 |

**Timing convention.** Each time includes binning the provided in-memory training rows, fitting candidates, selection, refitting and 1,024 density queries. Times are medians of per-data-set medians of three interleaved runs on an Intel Core i9-14900HX, with single-threaded numerical libraries. Data generation, population integration, physical transmission and device execution are excluded. The sampled row uses exact classical binomial emulation of the ideal circuit. It is neither a QPU measurement nor a hardware lower bound. Timings vary with software and machine. The forest validates its edge count and smoothing. The full-grid control selects a Fourier, cosine, empirical or dyadic estimator. It is competitive on these small grids and has exponential memory in dimension.

### Paired findings

* Equilibrium improved mean $H$ over matched counts by 0.00002656, about 0.017%. The paired difference, equilibrium minus counts, had a 95% interval of $[-0.00003295,-0.00002017]$. Both methods used almost the same rules, differing on one data set. The full fitted four-cycle mean and equilibrium differed by at most $4.12\times10^{-8}$ in Hellinger distance.
* The sampled circuit had **higher** mean $H$ than counts by 0.00087952, with paired 95% interval $[0.00073913,0.00101990]$. It had lower $H$ on 32 of 256 sets and lower CPU time on zero. Sampling changed the selected rules on 92 of 256 sets relative to equilibrium.
* The sampled circuit was more accurate on average than the compact forest, which ran faster. Against the grid smoother, mean $H$ was higher by 0.008755. There were zero simultaneous wins in accuracy and CPU runtime against any of these three controls.
* The intervals use differences within training sets, equal weighting of the eight population and sample-size groups and a Welch–Satterthwaite approximation. They describe sampling variation for this fixed suite, conditional on integration rules and design choices. They offer no guarantee on unseen populations.

### Cost of readout

The median fit called the circuit on 525 occupied splits during selection and refitting. At 4,096 shots each this is **2,150,400 shots**, **8,601,600 cycles** and **275,251,200 resampled bits**. In the supplied implementation each shot uses one Hadamard, 16 $R_y$, 17 controlled-X, four Toffoli, nine unconditional resets and one measurement. A six-controlled-X decomposition per Toffoli gives 41 controlled-X per shot before routing or optimization. Fresh schedules mean changing angles, even when a device supports parameterized programs. A fit may parallelize shots and use batched submissions. The resource counts are for this construction, not universal lower bounds.

The first data set in each group was also run by drawing raw indices with replacement and propagating every conditional shot separately. Median CPU time was 977.65 ms over eight fits, without serializing the gates or using hardware. This is one explicit replay algorithm. The far cheaper count-based simulation is the relevant classical competitor.

A 64-set sensitivity sweep used the first eight data sets per group. The mean difference in $H$ from matched counts was +0.010850 at 256 shots per split, +0.000940 at 4,096, +0.000064 at 65,536, and −0.000004 at 262,144. At the largest budget the interval includes zero. The corresponding equilibrium difference was −0.000022. At 525 occupied splits 262,144 shots would require 137,625,600 separate terminal samples. These results use the same populations as the main study.

### 32-dimensional stress test

Four bins per dimension give $4^{32}=2^{64}$ joint cells. The compact fits avoid enumerating them. At 4,096 rows and eight data sets per population the scores were as follows.

| Population | Matched counts | Equilibrium | 4,096 shots | Forest |
|---|---:|---:|---:|---:|
| Noisy modular tree | 0.105874 | 0.104974 | 0.113791 | 0.107625 |
| Two distant parents | 0.341608 | 0.341638 | 0.343155 | 0.327354 |

The sampled fit plus queries took median CPU times of 41.84 and 42.07 ms, compared with 12.31 and 12.18 ms for counts and 4.17 and 3.68 ms for the forest. These checks used one timing per case. For scoring, integrate $(\sqrt f-\sqrt{\widehat f})^2/(f+\widehat f)$ under $(f+\widehat f)/2$ with 32,768 samples from each component, then take the square root. The largest estimated standard error in $H$ was below 0.00048. The second population depends on a specific distant pair of parents outside the context dictionary. The uniform forecast alone has $H\approx0.327263$. This illustrates why small output storage is insufficient for general accuracy.

## 6. Verification and implications

The gate interpreter implements resets by summing both diagonal blocks of the discarded qubit. Across 642 serialized programs, including exhaustive short schedules and 256 four-cycle schedules, the maximum discrepancy in final probability from the scalar law was below $10^{-15}$. Across the enumerated cases the independent average over schedules differed by at most $3.41\times10^{-16}$. Direct numerical minimization of the action agreed in probability to $8.8\times10^{-9}$ and in objective value to $4.5\times10^{-16}$. A separate three-dimensional fit used 48 raw rows, 17 calls for split estimates and 128 one-shot programs per call. All 2,176 outcomes were consumed. The learned density integrated to 1. The exported example is **one schedule for one shot**.

The estimated stationary probability is accessible without waiting for a rare outcome. It is also accessible by a short classical sum. Increasing conservative interaction depth cannot change the homogeneous count law at any time. A useful next experiment would require an informative observable outside that closed law. A minimal test would drive distinct contexts differently, introduce terms that change total number, and compare a phase-sensitive readout to its dephased counterpart and to direct classical conditional estimates. Before scaling, verify that changing the interaction improves held-out accuracy at the same data budget. Detecting entanglement by itself would leave the inference question unresolved.

The appended calculations identify two different limits of these results. Appendix A treats joint optimization of escorts and the predictive law. Appendix B analyzes transport when only one site is driven.

# Appendix A. Full self-dual escort at a binary split

Consider an ordinary sample of point models $F_i=e_{y_i}$, $y_i\in\{0,1\}$ with $c_i=1$. Write $f=(1-t,t)$ for their normalized frequencies and $r=(\sqrt{1-q},\sqrt q)$. Use unnormalized escort roots $z_i\ge0$. Put $b=2\beta\in(0,1)$ and $a=1-b$. Here $t$ denotes the fraction of ones. The variable $\tau$ below denotes time in units with unit total drive.

## The static solution

The full joint action is

$$
\mathcal A=2\sum_i(z_i-1)^2+4b\sum_i z_i(1-r_{y_i})
=2\sum_i\left[(z_i-a-br_{y_i})^2+1-(a+br_{y_i})^2\right].
$$

Thus $z_i^*=a+b r_{y_i}$ is positive. Eliminating $z$ gives the equivalent maximization

$$
\Phi(x)=\sum_{j=0}^1 f_j(2a\sqrt{x_j}+b x_j),\qquad x_j=r_j^2,\quad \sum_j x_j=1 .
$$

For $0<t<1$ strict concavity and infinite inward derivatives at the endpoints give a unique interior optimum. For $t=0,1$ the optimum is the corresponding vertex. The multiplier satisfies

$$
 r_j^*=\frac{a f_j}{\lambda_*-b f_j},\qquad
 \sum_j\left(\frac{a f_j}{\lambda_*-b f_j}\right)^2=1,\qquad
 \lambda_*>b\max_j f_j .
$$

The sum decreases from infinity to zero in this interval. The same solution can be found by bisecting the angle in $[0,\pi/2]$ using the force below. A direct classical computation needs two counts and $O(\log(1/\epsilon))$ scalar evaluations to reach probability accuracy $\epsilon$. Empty cells require a chosen prior or fallback. Half a point per label corresponds to $t=(c+1/2)/(n+1)$ after $c$ ones among $n$ observations. Fractional copies replicate the **whole** action summand with that weight and do not change the definition of $z_i^*$.

## Two autonomous gain controllers

The action specifies a stationary objective. The following mechanisms are engineering choices. They are deterministic, dissipative classical amplitude equations, also interpretable as nonlinear mean-field controllers. They require the two empirical drives to remain available during relaxation. For example, integrators can accumulate ordinary observations and hold the normalized drives. A new, random bit at every instant would create a stochastic process with a different analysis. Neither construction conditions on a measurement result or rejects runs.

Let $g_j=f_j(a+b r_j)$. The term $a f_j$ injects an amplitude, and $b f_j r_j$ gives linear stimulated gain. Both follow from eliminating the full escort variables. The common loss term enforces the norm.

**Instantaneous common saturation.** Use $\dot r=g-(r^\top g)r$ with $\|r(0)\|=1$. This projects the gradient of $\Phi(r^2)/2$ onto the unit circle. The norm is preserved, amplitudes stay nonnegative, and $d\Phi/d\tau=2\|\dot r\|^2$. Writing $r=(\cos\theta,\sin\theta)$ gives

$$
\dot\theta=F_t(\theta)
=a[t\cos\theta-(1-t)\sin\theta]
+b(2t-1)\sin\theta\cos\theta .
$$

The sign of $F_t$ points toward the maximizer since $q=\sin^2\theta$ is increasing and $\Phi$ is strictly concave for interior frequencies. Endpoint frequencies have the same sign property directly. Starting at $\theta(0)=\pi/4$ with $t\ge1/2$, the solution stays in $[\pi/4,\pi/2]$. There $F'_t=-a[t\sin\theta+(1-t)\cos\theta]+b(2t-1)\cos(2\theta)\le-a/2$. Interchanging labels proves the other half. Hence

$$
|q(\tau)-q_*|\le|\theta(\tau)-\theta_*|\le(\pi/4)\exp(-a\tau/2).
$$

The bound assumes ideal continuous gain and unit total drive. It is a settling-time statement. It does not time routing, data acquisition, readout, physical control bandwidth, or numerical conversion.

**Integral norm feedback.** An alternative avoids an instantaneous inner product and uses an adjustable gain or loss $\lambda$,

$$
 \dot r_j=f_j(a+b r_j)-\lambda r_j,\qquad
 \dot\lambda=\gamma\left(\sum_j r_j^2-1\right),\qquad\gamma>0 .
$$

For positive initial amplitudes let $x=r^2$, $x_*=(r^*)^2$ componentwise, and set

$$
 V=\tfrac12\sum_j \left[x_j-x_j^*-x_j^*\log(x_j/x_j^*)\right]
       +\frac{(\lambda-\lambda_*)^2}{2\gamma}.
$$

A term with $x_j^*=0$ uses its continuous limit $x_j$. Since $\dot x_j=2x_j[f_j(a/\sqrt{x_j}+b)-\lambda]$, the cross terms cancel and

$$
 \dot V=\sum_j(x_j-x_j^*)[f_j(a/\sqrt{x_j}+b)-\lambda_*]\le0 .
$$

Every summand with $f_j>0$ is nonpositive because its bracket decreases strictly to zero at $x_j^*$. A zero-frequency term gives $-\lambda_* x_j$. The sublevel sets bound all amplitudes and $\lambda$ and keep every supported coordinate away from zero. The only invariant set where $\dot V=0$ is $(r^*,\lambda_*)$, so LaSalle's principle gives global convergence from positive initial amplitudes. For an unsupported component, use the continuous extension at zero. During relaxation $\lambda$ can be negative and the total intensity need not equal one. Only the stationary solution has the required normalization.

## Why finite linear pumping encounters an obstruction

Consider a fixed finite-dimensional time-homogeneous classical Markov or quantum Lindblad generator whose entries are rational functions of continuous $t$. Assume the stationary linear equations together with trace one determine a unique solution. This covers ordinary linear superpositions of fixed per-label pumps and fixed finite products of such drives when the normalized stationary solution is unique. Solving the linear system makes the probability of every fixed measurement rational in $t$ wherever a nonsingular minor is available.

For $0<b<1$ the full self-dual response $q_*(t)$ is **not rational on any open interval**. To see this, abbreviate $A=t/\sqrt{q_*}$ and $B=(1-t)/\sqrt{1-q_*}$. Stationarity gives $A-B=(b/a)(1-2t)$. If $q_*$ were rational, both squares would be rational, hence $A+B=(A^2-B^2)/(A-B)$ would be rational away from $t=1/2$. Both amplitudes and $u=r_1/(1+r_0)$ would then be rational functions of $t$. Yet stationarity also gives the inverse relation

$$
t=T(u)=\frac{r_1(a+b r_0)}{r_1(a+b r_0)+r_0(a+b r_1)},
\qquad r_0=\frac{1-u^2}{1+u^2},\quad r_1=\frac{2u}{1+u^2}.
$$

This rational map has $T(0)=T(\infty)=0$. A rational inverse satisfying $u(T(s))=s$ on an interval must satisfy the identity as rational functions everywhere they are defined, forcing incompatible limits at zero and infinity. Thus a finite uniquely stationary rational-rate pump with fixed linear readout cannot produce this exact law for continuous $t$.

This obstruction leaves open approximations, rates computed nonrationally in advance, nonlinear control, unbounded state spaces, time-dependent programs, nonunique stationary behavior, and interpolation on a finite grid of counts at fixed $n$. The normalized gain controller above uses an explicitly nonlinear operation. The result also distinguishes full escort adjustment from fixed escorts, whose response is rational.

## Bias and numerical checks

For $t>1/2$, the maximizer has $r_1>r_0$ and

$$
\frac{r_1}{r_0}=\frac{t}{1-t}\frac{a+b r_1}{a+b r_0}>\frac{t}{1-t}.
$$

Consequently $q_*(t)>t^2/[t^2+(1-t)^2]>t$ in the open upper half. The inequalities reverse below $1/2$. The middle expression is the fixed-escort optimum. The derivative of the full response at $1/2$ is $2+\sqrt2 b/a$, about 71.30 at $\beta=0.49$. For iid observations the empirical drive converges to the population probability, so this sharpening persists even with unlimited data, except at the endpoints and the exact midpoint. The formula for $T$ inverts the calibration perfectly with ideal readout and returns the original input frequency.

Run **escort.py** using Python, NumPy and SciPy. The saved **escort.txt** includes 1,005 stationary solutions, an independent scalar minimization of the original action, two sets of 32 ODE integrations, and exact binomial sums for the squared Hellinger risk $1-\sqrt{pq}-\sqrt{(1-p)(1-q)}$. The largest stationarity residual was below $6.2\times10^{-16}$. For $t=0.60$, fixed escorts give $0.69231$, and the full optimum gives $0.79087$ at $\beta=0.25$ and $0.99852$ at $\beta=0.49$. At true probability $0.30$ with 128 observations and a half-count per label, the respective mean squared Hellinger risks are $0.000968$ for ordinary smoothed counts, $0.01682$ for fixed escorts, $0.04716$ for full $\beta=0.25$, and $0.15464$ for full $\beta=0.49$. These comparisons concern a single split with point models. They do not establish the behavior of models formed from broader distributions.

# Appendix B. A dissipative interacting chain with a single fresh boundary input

Each period uses two layers of nearest-neighbor gates and one fresh two-level bath system. Only site 0 is directly thermalized. Occupations at the other sites must be transported through the array. This test concerns the physical memory after an input occupancy has been supplied. It does not assume that the unknown probability can be calculated for free.

## Model

Let $n_j=(I-Z_j)/2$ on an open chain of $K$ sites initialized in vacuum. On bonds $(j,j+1)$ apply the local gates

$$
V_j=\exp[-i\theta_j(X_jX_{j+1}+Y_jY_{j+1})/2],
\qquad \theta_j=0.8+0.15\sin(1.7j+0.1)
$$

first for even $j$, then for odd $j$. Next apply the same exchange gate between a fresh left-end auxiliary bit and site 0 at angle $\arcsin\sqrt\gamma$, discard the auxiliary system unconditionally and repeat. The bath state is $\tau_q=\operatorname{diag}(1-q,q)$, independently supplied each period, with $0<q<1$ and $0<\gamma\le1$. The numerical choices were $q=0.37$ and $\gamma=0.6$. A classical input bit $b_t$ corresponds to the pure occupation state $|b_t\rangle$. Independent Bernoulli bits with parameter $q$ realize the same averaged channel. The signal is $K^{-1}\sum_j\langle n_j\rangle$.

The local contact is generalized amplitude damping. Its adjoint maps $n_0$ to $(1-\gamma)n_0+\gamma qI$ and off-diagonal single-site operators to $\sqrt{1-\gamma}$ times themselves. Number conservation makes $\sigma=\tau_q^{\otimes K}$ stationary because each gate commutes with every function of total occupation, including the product thermal density of the chain and the fresh bath.

## Exact covariance dynamics and convergence

Write $c_j=(\prod_{i<j} Z_i)(X_j+iY_j)/2$ and $C_{ij}=\langle c_j^\dagger c_i\rangle$. The nearest-neighbor generator is $c_j^\dagger c_{j+1}+c_{j+1}^\dagger c_j$. Its one-particle gate has diagonal $\cos\theta_j$ and off-diagonal $-i\sin\theta_j$. With one-particle layers $E,O$, set $U=OE$, $D=\operatorname{diag}(\sqrt{1-\gamma},1,\ldots,1)$, $A=DU$, and $P=|0\rangle\langle0|$ in the one-particle site basis. The exact recursion is

$$
C_{t+1}=A C_t A^\dagger+\gamma q P,\qquad
C_t-qI=A^t(C_0-qI)(A^\dagger)^t.
$$

The identity follows from $I-AA^\dagger=\gamma P$. It holds for arbitrary initial chain states because the Jordan–Wigner strings of two bulk operators cancel at site 0, and boundary coherences acquire the single-site damping factor. The mean is not a closed scalar recursion. Its increment is $\gamma[q-(U C_t U^\dagger)_{00}]/K$.

All eigenvalues of $A$ have modulus below one. Equality in $\|DUv\|\le\|v\|$ for a unit-modulus eigenvector would give $Uv=\lambda v$ and $v_0=0$. This is impossible. Put $w=Ev$. Then $w_0=\lambda v_0=0$ implies $v_1=w_1=0$, since $\sin\theta_0\ne0$. The first odd bond then implies $w_2=v_2=0$. Alternating even and odd equations forces every component to vanish. This also proves that the rows $\langle0|U^j$ span all $K$ directions. Otherwise their common kernel would contain a nonzero $U$ eigenvector.

**Full-state uniqueness.** The bath adjoint is diagonal in the orthogonal boundary operator basis $I,n_0-qI,\sigma^+,\sigma^-$ for the inner product $\langle X,Y\rangle_\sigma=\operatorname{Tr}(\sigma X^\dagger Y)$. The eigenvalues are $1,1-\gamma,\sqrt{1-\gamma},\sqrt{1-\gamma}$. Conjugation by the coherent spin circuit $V$ preserves this norm. Any eigenoperator of the full adjoint with eigenvalue of modulus one must therefore act as identity on the boundary and satisfy $V^\dagger X V=\lambda X$. It commutes with $c_0,c_0^\dagger$ and all their unitary iterates. The spanning property just proved gives commutation with every $c_j,c_j^\dagger$. These operators generate the full matrix algebra, so $X$ is scalar. The contraction excludes nontrivial peripheral Jordan blocks. In finite dimension every initial chain state converges to the unique $\sigma$.

## Entanglement and exact classical output sampling

After period one only site 0 has occupation $\gamma q$. During period two the coherent layers split one excitation onto sites 1 and 2. Their reduced state is

$$
(1-p)|00\rangle\langle00|+p|\phi\rangle\langle\phi|,\quad
p=\gamma q\sin^2\theta_0,\quad
|\phi\rangle=\cos\theta_1|10\rangle-i\sin\theta_1|01\rangle.
$$

The last boundary contact leaves this pair marginal unchanged. The magnitude of the negative partial-transpose eigenvalue is

$$
\mathcal N=\tfrac12\left(\sqrt{(1-p)^2+p^2\sin^2(2\theta_1)}-(1-p)\right)
=0.00351094.
$$

For vacuum input, diagonal independent bath systems and quadratic exchange, the full state remains a gauge-invariant fermionic Gaussian state. This follows by adjoining the diagonal bath mode at the left end, applying the one-particle unitary and restricting to the chain. Wick factorization gives $\langle\prod_{i\in S}n_i\rangle=\det C_{S,S}$, preserved under these operations. This stronger statement about all outcomes requires the Gaussian input assumption. Covariance closure alone would not imply it for arbitrary initial states.

One can sample the joint bit string without constructing $2^K$ probabilities. Write the current covariance as $((p,w^\dagger),(w,B))$ in block form. Draw the first bit with probability $p$ for 1. Keep the outcome and update the remaining covariance to $B-ww^\dagger/p$ for 1 or $B+ww^\dagger/(1-p)$ for 0. These are the determinant Schur complement and its complementary event, respectively. Zero-probability branches need never be selected. Repeating gives an exact draw in $O(K^3)$ arithmetic and $O(K^2)$ storage. This is classical conditional sampling with no rejected trials. One update of the covariance can use the two sparse layers in $O(K^2)$ time. For a fixed bath law the script instead uses dense repeated squaring to evaluate the mean at arbitrary times in $O(K^3\log t)$.

## How quickly does the measured mean approach its target?

For vacuum input its relative shortfall is
$$
\delta_t=1-\frac{\operatorname{Tr} C_t}{Kq}
=\frac{\|A^t\|_F^2}{K}.
$$

This is a **mean** criterion. The table gives the first period with $\delta_t\le0.1$ or $0.01$, not the mixing time of the full state in trace distance. The matched dephasing control removes off-diagonal entries after each bond layer and has classical transfer matrix $D^2|O|^{\odot2}|E|^{\odot2}$, with the same injection. The permutation control changes every angle to $\pi/2$, which cycles the sites under the two alternate layers. A classical conveyor of bits realizes this control. It uses the same site graph, bath contacts and layer count, but stronger pulse areas. The comparison counts periods and does not assert equal analog pulse durations.

| K | 90% coherent | 90% dephased | 90% permutation | 99% coherent | 99% dephased | 99% permutation |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 10 | 12 | 8 | 21 | 23 | 16 |
| 8 | 32 | 62 | 21 | 88 | 129 | 41 |
| 16 | 100 | 235 | 42 | 399 | 491 | 81 |
| 32 | 597 | 917 | 84 | 8,998 | 1,921 | 162 |
| 64 | 775 | 3,623 | 168 | 9,918 | 7,600 | 323 |

The coherent circuit improved the 90% transient over its dephased version, but the 99% ordering reversed at larger sizes. The difference isolates the role of coherence within this implementation. It does not isolate entanglement as the causal resource.

By the arithmetic–geometric mean inequality for squared singular values, $\delta_t\ge|\det A^t|^{2/K}=(1-\gamma)^{t/K}$. The bound holds for any sequence of passive one-particle unitaries with the same single boundary contact at each step. A permutation conveyor has $\delta_{aK+r}=(1-\gamma)^a(1-\gamma r/K)$ for $0\le r<K$. It saturates the bound every $K$ steps. At $K=64$ the bound requires at least 322 periods for 99%, and the classical conveyor uses 323.

## What a finite input stream actually contributes

For a supplied bit stream, replace $q$ by $b_t$ at each injection. The exact conditional mean from vacuum is the weighted sum

$$
\bar n_t=\sum_{r=0}^{t-1} w_r b_{t-r},\qquad
w_r=\frac{\gamma}{K}\|A^r e_0\|^2,\qquad
\sum_r w_r=1-\delta_t.
$$

Dividing the conditional mean by the sum of weights makes it unbiased for iid Bernoulli inputs. Its variance is $q(1-q)/N_{\rm eff}$ with $N_{\rm eff}=(\sum_r w_r)^2/\sum_r w_r^2\le t$. Any additional quantum measurement noise adds conditional variance. At $K=64$, 9,918 bits gave $N_{\rm eff}=275.85$ at the 99% mean threshold. The classical empirical fraction uses all 9,918 iid bits equally. This calculation concerns estimating one population and does not by itself benchmark a density estimator.

## Reproduction

Run boundary.py with NumPy and SciPy in this directory. It writes network.json and prints the numerical checks recorded in network.txt. The independent dense spin construction used explicit tensor products, matrix exponentials, a fresh bath density matrix and a partial trace for $K=3,4,5,6$. Across 18 periods its covariance error was below $3.89\times10^{-16}$ and all-output probability error on the checked periods was below $2.50\times10^{-16}$. The largest size used the covariance model. No quantum device was used.
