# A coherent Hellinger gain for interacting Droplets

## Result

A quantum circuit can estimate the benefit of an individual pulse without learning the current amplitude vector. A second register can use the result coherently to apply or skip a proposed pulse. The circuit keeps every outcome. The proposal and its data loader are explicit below.

The tests found no joint advantage in accuracy and execution time. With 1,024 phase values, 2,032 of 2,095 accepted validation moves reduced the numerically integrated population Hellinger loss before refitting. Yet the final density had larger mean Hellinger distance than a classical Walsh estimator in each of eight settings. A version supplied with exact scores also lost on all eight group means. The numerical experiments used a CPU and ideal quantum laws. Physical QPU time remains unmeasured.

## 1. Which quantity can the data provide?

For probability masses on a common grid, use

$$
H^2(p,q)=\tfrac12\|\sqrt p-\sqrt q\|_2^2=1-\sum_x\sqrt{p_xq_x}.
$$

For a fixed target the signs of the changes in $H$ and $H^2$ coincide. Their magnitudes differ. A posterior expectation of $H^2$ also has a different objective from a posterior expectation of $H$.

A useful limitation follows from two cells. Let the population be $(p,1-p)$ and compare the two point masses. The improvement in squared Hellinger loss on moving from the first to the second is $\sqrt{1-p}-\sqrt p$. With a fixed number $N$ of ordinary observations, the mean of any integrable statistic of the observations is a polynomial of degree at most $N$ in $p$. This follows by conditioning on each data sequence, and still holds if the conditional procedure is quantum. The required improvement is not a polynomial. Hence a universal exactly unbiased population-gain meter cannot be built from that input. This argument allows approximation and consistent estimation. It does not apply to a supplied coherent population oracle.

For the experiment, partition the unit cube into $M=2^m$ equal cells, $m=db$ for $d$ variables at $b$ bits per coordinate. Write $n_x$ for counts, $N=\sum n_x$. Use the earlier symmetric Dirichlet regularizer with one-half pseudocount per cell. With

$$
a_x=n_x+1/2,\quad A=N+M/2,\quad
r(z)=\Gamma(z+1/2)/\Gamma(z),\quad
t_x=E[\sqrt{p_x}\mid n]=r(a_x)/r(A),
$$

the final equality follows by integrating the Beta marginal. We keep the length of $t$ because the absolute loss change matters. For a nonnegative real state $\psi$ of norm one, the posterior cell risk is

$$
R(\psi)=E[H^2(p,\psi^2)\mid n]=1-\langle t|\psi\rangle.
$$

Cauchy–Schwarz gives the unrestricted optimum $q_x=t_x^2/\|t\|_2^2$. A classical computer can form it directly from counts. A restricted model may regularize more effectively against a smooth population. This is an empirical question. In the experiment a held-out count table supplies a separate score during validation. Reusing it adaptively introduces model selection effects.

## 2. One interference measurement for the complete difference

A digital Droplet here means a two-level logical mode. In the one-excitation subspace of two bosonic modes, $Z=n_a-n_b$ and $Y=-i(a^\dagger b-b^\dagger a)$. We assume controllable logical rotations and entangling gates. This design is an engineering choice. The circuit makes no assumption that the original ignorance principle uniquely supplies these physical couplings.

For a target $j$ and control mask $S$ excluding $j$, let

$$
P=Y_j\prod_{k\in S} Z_k,\qquad H_P(t)=\hbar u(t)P,\qquad \theta=\int u(t)\,dt .
$$

Here $P^2=I$, $U_\theta=\exp(-i\theta P)$, and $[Y_0,Z_0Y_1]=2iX_0Y_1$. A parity network of CNOT gates, $R_y(2\theta)$, and the reversed network implements the pulse. Different pulses can fail to commute. Let $U$ and $V$ be the prefix and suffix around an insertion, with preparation included in $U$. Define $|\psi_\theta\rangle=V U_\theta U|0\rangle$ and require both endpoint states to be nonnegative in the cell basis. The operator identity

$$
U_\theta-I=2\sin(\theta/2)\,U_{\pi/2+\theta/2}
$$

follows by expanding sine and cosine. Therefore the whole improvement is

$$
\boxed{\Delta R=R(\psi_0)-R(\psi_\theta)
=2\sin(\theta/2)\,\mathrm{Re}\langle t|w_\theta\rangle,\qquad
|w_\theta\rangle=V U_{\pi/2+\theta/2}U|0\rangle .}
$$

The probe may have either sign in each cell. It is never treated as a candidate square root. Estimating this signed overlap avoids differencing two noisy, near-unity affinities. Its noise is scaled by $2|\sin(\theta/2)|$. Dropping endpoint positivity would generally replace Hellinger affinity by a phase-sensitive overlap.

## 3. An explicit loader that never discards the flag

Let $c=\sqrt{\max_x a_x}$ and $\lambda=\sqrt M c/r(A)$. The Gamma expectation of a square root gives $r(a)\le\sqrt a$ by Jensen's inequality. Load the integer count of a uniform cell into a reversible register, rotate a flag through $2\arccos(r(a_x)/c)$ and uncompute the count. The data branch becomes

$$
|D\rangle=\frac1{\sqrt M}\sum_x|x\rangle
\left[\frac{r(a_x)}{c}|0\rangle+
\sqrt{1-\frac{r(a_x)^2}{c^2}}|1\rangle\right].
$$

The controller computes one angle per distinct integer count. The explicit implementation still stores counts on the grid and embeds a table of occupied addresses into the circuit. It never assumes a free coherent memory.

Prepare $(|0\rangle_h|D\rangle+|1\rangle_h|w_\theta\rangle|0\rangle)/\sqrt2$ and apply a Hadamard on $h$. Call the whole preparation $F$, its output $|s\rangle$, and the selector observable $Z_h$. Then

$$
\mu=\langle s|Z_h|s\rangle=\mathrm{Re}\langle t|w_\theta\rangle/\lambda,
\qquad \Delta R=2\lambda\sin(\theta/2)\,\mu .
$$

The orthogonal flag term is included in the probability law. It has zero cross term. No flag is checked for success. Every selector outcome contributes $+1$ or $-1$. A concentrated data set can make $\lambda$ large, diluting the normalized signal. Avoiding postselection does not remove this cost.

## 4. A Hamiltonian with the gain as an eigenvalue

Define the reflection, the query unitary and its Hermitian part on the logical score system. Work wires are returned to zero.

$$
R_s=I-2|s\rangle\langle s|=F(I-2|0\rangle\langle0|)F^\dagger,
\qquad Q=R_s Z_h,\qquad K=-\tfrac12(Q+Q^\dagger).
$$

Direct multiplication gives $Q|s\rangle=Z_h|s\rangle-2\mu|s\rangle$ and $Q^\dagger|s\rangle=-Z_h|s\rangle$. Consequently

$$
K|s\rangle=\mu|s\rangle,\qquad
\boxed{H_{\rm gain}=2\hbar\Omega\lambda\sin(\theta/2)K,\quad
H_{\rm gain}|s\rangle=\hbar\Omega\Delta R\,|s\rangle .}
$$

This makes the signed gain an eigenvalue. A global phase alone is unobservable. A reference arm or coherent phase register is needed. The supplied circuits implement controlled queries to $Q$ and decode its cosine. They do not assume a primitive analog interaction for $K$. The reflection on the logical zero word is global and the circuit synthesizes it from gates.

### Using a score to drive learning

For a pulse inserted at zero angle the affinity derivative is

$$
B_\ell=\mathrm{Re}\langle t|V_\ell(-iP_\ell)U_\ell|0\rangle.
$$

Use the probe angle $\pi/2$ to get $B_\ell=\lambda_\ell\mu_\ell$. On a separate model register put $\widetilde P_\ell=V_\ell P_\ell V_\ell^\dagger$. An effective learning Hamiltonian for one frozen set of scores is

$$
\boxed{H_{\rm learn}=\hbar\kappa\sum_\ell\lambda_\ell
K_\ell^{\rm probe}\otimes\widetilde P_\ell^{\rm model}.}
$$

Each term has a separate prepared score workspace. Acting on their product of eigenstates, the effective generator on the model is $\hbar\kappa\sum B_\ell\widetilde P_\ell$. The instantaneous derivative of $R$ is $-\kappa\sum B_\ell^2$ for fixed data and exact coefficients in the positivity interior. With a single frozen term the model pulse angle after time $\tau$ is $\kappa\tau B_\ell$. The probes are prepared from known circuits on fresh registers. There is no cloning. A general exponential of the sum would require Hamiltonian simulation. Updating scores as the model changes requires new work. This establishes a local feedback law, with no guarantee of autonomous convergence.

The supplied 14-qubit coherent example realizes a discrete alternative. It estimates the finite gain in a phase register and controls the proposed pulse on a fresh model precisely on positive decoded gain. Zero keeps the old model. The only measurements are the final model wires. Tracing out the score yields the full mixture of the two possibilities. This test uses neither the sign of an unmeasured exact number nor conditioning the final output on a favorable bit. It is a single proposed step. The multistep benchmark reads scalar estimates between moves and uses a classical controller.

## 5. A finite coherent estimator with a controlled error

On the span of $|s\rangle,Z_h|s\rangle$, the query has phases $\pm\phi$ with $\cos\phi=-\mu$. Endpoint cases follow by continuity. For $L=2^b\ge4$ phase codes prepare

$$
w_j=\sqrt{2/L}\sin(\pi j/L),\quad 0\le j<L.
$$

Use uniform low bits $k$ and an initially set high bit. A multiplexed $R_y(-2\pi k/L)$ on the high bit supplies the sine and cosine weights for $k$ and $k+L/2$. Apply controlled powers of $Q$, then the inverse Fourier transform. The distribution on one eigenbranch is

$$
p_y(\phi)=L^{-1}\left|\sum_{j=0}^{L-1} w_j e^{ij(\phi-2\pi y/L)}\right|^2.
$$

The two branches give mirrored distributions and identical cosine moments. For $z=\pi/L$, decode all outcomes by

$$
\widehat\mu_y=-\cos(2\pi y/L)/\cos z.
$$

The cyclic first Fourier moment has no wrap term since $w_0=0$. Its coefficient $\sum_{j=0}^{L-2}w_j w_{j+1}=\cos z$. Thus $E\widehat\mu=\mu$. Do not clip extreme codes. Set the two mathematical zeros at $L/4$ and $3L/4$ exactly to zero. The second moment uses
$\sum_{j=0}^{L-3}w_jw_{j+2}=\cos(2z)+2\sin^2(z)/L$ and $w_{L-1}w_1=2\sin^2(z)/L$. This gives

$$
\operatorname{Var}(\widehat\mu)=\tan^2 z\left[
1-\mu^2+\frac{\cos(2\phi)+\cos((L-2)\phi)}{L}\right]
\le(1+2/L)\tan^2 z.
$$

The gain standard deviation is bounded by $2\lambda|\sin(\theta/2)|$ times the square root of that bound. Its **sign** can still be uncertain near zero. For estimating $\mu$ to root mean square error $\epsilon$, this costs $O(1/\epsilon)$ calls to $F$ or its inverse. Independent one-bit readings cost $O(1/\epsilon^2)$ in the worst case. For a desired error in gain, account for the prefactor as well. Small gains can require substantial precision.

One shot with $L=1024$ uses $2L-1=2047$ preparations or inverses, 1,023 controlled reflections, and 10 phase wires. Its worst-case standard deviation bound for $\mu$ is 0.003071. The one-bit comparator at 65,536 independent shots has worst-case standard deviation 0.003906. The resulting reduction in query count applies to this scalar comparison. It does not price the data loader, the coherent depth, or competing classical estimators.

## 6. Positivity, the actual training rule and a classical control

In the benchmark each mask $S$ uses only wires with index below its target. Pulses are sorted by target. This restricts the earlier unrestricted circuit to obtain a transparent positivity certificate without reconstructing amplitudes. Starting from the uniform product state, define

$$
\alpha_j(x_{<j})=\pi/4+\sum_S\theta_{j,S}(-1)^{\sum_{i\in S}x_i},\qquad
\psi_x=\prod_{j=0}^{m-1}(\cos\alpha_j)^{1-x_j}(\sin\alpha_j)^{x_j}.
$$

The formula follows by conditioning on the lower bits, which serve only as controls after their own rotations. The sum of absolute pulse angles on each target is capped at $\pi/4-0.005$. Thus every accepted model has positive amplitudes. Noncommuting terms and entanglement are possible. The single shifted probe may leave that range.

The data split is 75% for proposals and 25% for validation. The controller ranks nonconstant raw integer Walsh correlations on the proposal set and takes at most $4m$ terms. Each mask's highest bit is its target and the other set bits are controls. At an insertion the training affinity has form $C\cos\theta+B\sin\theta$ with $0<C\le1$. It uses $\theta=\arctan(\widehat B)$ clipped to the remaining angle budget. With exact training statistics this is no larger in absolute value than the maximizing angle $\operatorname{atan2}(B,C)$ and has the same sign. A separate finite-difference probe decides whether validation gain is positive. Selected terms are refitted on the full counts. There is no claim of monotonic population improvement or of a global optimizer.

### A classical scalar estimator also avoids tomography

For this ordered family a classical program can evaluate any signed probe amplitude $w_x$ in $O(m+T)$ word operations for $T$ pulses, using a machine-word parity operation per mask. The cost grows with mask storage if the mask exceeds a word. It can also sample a fitted distribution by sequential Bernoulli draws with conditional probabilities $\sin^2\alpha_j$. Choose $x$ from $g_x=a_x/A$ by mixing a uniform training row with a uniform grid cell in proportions $N$ and $M/2$. With count lookup, set $\xi=t_x w_x/g_x$. Then

$$
E\xi=\langle t|w\rangle,\qquad
E\xi^2=\sum_x\frac{t_x^2 w_x^2}{g_x}
\le\frac{A}{r(A)^2}\le 1+\frac{1}{2A}.
$$

The last step uses $r(A)r(A+1/2)=A$ and $r(A+1/2)\le\sqrt{A+1/2}$. This bound has no $\lambda^2$ penalty. The exact classical comparator instead sums the entire finite grid. It can also sample the phase law given that scalar. These controls explain why noncommutation by itself is insufficient to infer a speed advantage. They do not establish an efficient simulation of every possible Droplet circuit.

### Resource accounting

With $K_0$ occupied cells, $D$ distinct count symbols including zero when present, and $k=\max(1,\operatorname{bitlength}(\max n_x))$, each explicit preparation or inverse uses

$$
T_F=4(m-1)K_0+2kD
$$

logical Toffoli gates. Each equality test computes and uncomputes an AND chain. Loading and unloading the integer word gives the first term. Count-controlled flag rotations give the second. For a scalar phase estimate, the total is $(2L-1)T_F+(L-1)(2m+1)$ and the logical width is $m+k+2+\max(m-1,k)+\log_2 L$. This count is specific to the supplied circuit. Better memory synthesis could reduce it. Other gates, routing, error correction, initialization, resets, calibration and communication also take time. These counts are neither a universal lower bound nor a measured duration.

Input binning costs at least reading the supplied rows in this implementation. Raw proposal ranking scans a length-$M$ transform. Producing a full cell table costs at least $M$ writes. The compact option returns a pulse program and admits direct classical point evaluation. The benchmark gives the circuit a favorable ideal probability-table evaluation in addition to the sampled result.

## 7. What was verified

The four-cell check with two label qubits uses counts $(3,1,0,2)$, existing angles $0.14$ for $Y_0$ and $-0.19$ for $Z_0Y_1$, and a proposed insertion on $Y_0$. The source QASM was serialized, parsed, and replayed gate by gate with an independent state-vector interpreter.

| Proposed angle | Direct posterior gain | Signed circuit gain | Chance of applying the move at 16 codes |
|---|---:|---:|---:|
| −0.11 | +0.00687323 | +0.00687323 | 16.63% |
| +0.11 | −0.01811656 | −0.01811656 | 0.85% |

This low-resolution example illustrates how an unbiased readout can still miss a beneficial move. The full distribution of the coherent step agreed with the mixture over all codes to within $1.3\times10^{-14}$ per cell. The $K$ eigenvalue residual was below $5\times10^{-16}$. A separate tensor-product evolution check verified the frozen pulse angle and the initial derivative $-B^2$ to within $10^{-12}$. An additional 300 randomized algebraic tests gave maximum gain discrepancy below $2\times10^{-16}$. The larger benchmark samples the analytic circuit distributions on a CPU. It does not simulate billions of gates individually. All final pulse programs were independently replayed. The simulator uses amplitude arrays internally. The device controller receives counts, circuit instructions and single scalar scores.

### Population evaluation

The four laws are a 2D sinusoidal ridge, a 4D periodic chain, a 4D mixture of products of Beta densities and a 6D joint interaction whose proper marginals are uniform. The grid is respectively $16^2$, $8^4$, $8^4$, and $4^6$. The benchmark uses 16 independent data sets per law and sample size, paired across all methods. A cell mass $q_x$ corresponds to density $M q_x$ on the cell. Continuous Hellinger distance is evaluated as

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(z)}\,dz}.
$$

Eight scrambled Sobol rules with $2^{19}$ points each estimate the integrals independently of fitting. The largest estimated integration standard error in $H$ among the primary fits is $5.29\times10^{-5}$. The numerical sign of the population gain was positive on every scramble for the same 2,032 retained moves. These correlated local decisions are descriptive. The independent units are the 128 data sets.

| Test law | Rows | Gaussian | Walsh | Exact pulse scores | Phase 1,024 | Phase 8,192 | Phase 1,024 plus final sampling |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2D ridge | 4,096 | .06959 | .07201 | .07962 | .08221 | .07947 | .08563 |
| 2D ridge | 65,536 | .05099 | .04886 | .07391 | .07356 | .07396 | .07644 |
| 4D chain | 4,096 | .16788 | .17854 | .20703 | .28861 | .21232 | .30068 |
| 4D chain | 65,536 | .13791 | .12560 | .12715 | .13274 | .12731 | .16137 |
| 4D mixture | 4,096 | .22614 | .29806 | .36003 | .40774 | .36620 | .41374 |
| 4D mixture | 65,536 | .20344 | .19969 | .29032 | .30196 | .29017 | .31353 |
| 6D interaction | 4,096 | .23864 | .22163 | .22946 | .23640 | .23023 | .25195 |
| 6D interaction | 65,536 | .21716 | .20359 | .20909 | .21003 | .20907 | .22762 |

Entries are mean ordinary $H$ across the 16 fits per row. The extra 8,192-code run is a sensitivity check on the same observations. The Gaussian filter and Walsh estimator choose smoothing by validation log loss and are refitted on the complete data. The Walsh estimator uses both powers of two and intermediate cutoffs. All methods return the same class of grid tables. The simulation also compared a histogram, a tuned Dirichlet estimator and 65,536 independent selector shots per score. The angle cap and shortlist were set before these trials. No exhaustive tuning or claim about all other classical algorithms is intended.

### Accuracy and time

The 1,024-code learner retained 2,095 of 4,439 scored validation proposals. Of the retained moves 2,067 improved the exact validation posterior risk and 2,032 improved the integrated population loss before refitting. There were 1,702 exact zero codes. All were retained as observations and interpreted as no change. An exploratory implementation had let floating-point signs of cosines at the two zeros affect decisions. The reported runs explicitly enforce both zeros. Of 128 final primary fits, 83 contained a noncommuting pair.

On the pooled tests, mean $H$ was 0.16397 for Gaussian smoothing, 0.16850 for Walsh, 0.19708 with exact pulse scores, 0.20793 for direct one-bit scoring and 0.21666 for 1,024-code coherent scoring. At 8,192 codes the mean was 0.19859. Full frequency readout with 65,536 final shots gave 0.22887 at 1,024 codes. The 1,024-code fit beat Walsh on one data set and beat Gaussian smoothing on 45. It never beat both on the same data set. After frequency readout it beat Walsh once and Gaussian smoothing zero times.

Median measured CPU times per table were 2.17 ms for Gaussian smoothing, 5.04 ms for Walsh, 16.63 ms with exact pulse scores, 17.66 ms for the one-bit simulator, 20.01 ms for the phase simulator and 20.36 ms with final frequency sampling. Timing includes fitting and output. It excludes generating test data, computing true loss, QASM serialization and independent checks. The primary simulator won zero pairs on both time and $H$ against either Walsh or Gaussian smoothing. Replay of the classical controller alone, with precomputed instantaneous scores, took a median 1.48 ms and was faster than Walsh in all trials. This leaves a possible time budget for a real device, which was not available for testing.

Median logical Toffoli executions for training were 13.30 billion at 1,024 codes and 121.75 billion at 8,192 codes. On the 4D chain at 65,536 rows the primary medians were 42 logical qubits, 34.94 billion Toffolis and 2.29 ms of controller time, against 5.56 ms for Walsh. Under serial controller and device execution, the median of the per-fit ratios of Toffoli count to remaining time was about $1.06\times10^{13}$ Toffolis per second before other costs. The calculation is an implementation-specific break-even test. It makes no assumption about any particular hardware clock.

Better precision resolves part of the gap. Even at exact precision the selection rule and model restriction are insufficient on these tests. A stronger test would first require a family that beats the best fixed classical comparisons on independent populations with exact scores, then an equal-input hardware race that charges the entire data path. The current results support the coherent scalar observable and disfavor this implementation for general density learning.

## Related methods

The interference measurement uses the signed Hadamard test as discussed in [Kiser et al., section V.A](https://arxiv.org/pdf/2312.09872#page=4). The coherent query model follows [Brassard, Høyer, Mosca and Tapp on amplitude estimation](https://arxiv.org/abs/quant-ph/0005055). For context on decomposing controlled rotations, see [Möttönen et al.](https://arxiv.org/abs/quant-ph/0407010). All finite-window coefficients, the pulse comparison, and the resource counts used here are derived above or checked in the accompanying code.
