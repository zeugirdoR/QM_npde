# Collective Droplet interference for multivariate density estimation

**The pooled density can genuinely depend on all eight observations in a group. A classical algorithm can still compute its expected value at any requested cell in polynomial time.** Eight coherent observations improved on coherent pairs and random pair swaps in the principal accuracy test. Full dephasing was more accurate on average, and simple randomized shuffling was statistically indistinguishable in mean Hellinger distance. Neither the fixed eight-row design nor the growing group schedule established a speed and accuracy advantage.

![Accuracy by group size and end-to-end CPU times](collective_transport.png)

## 1. A circuit that uses the entire group

Take $g$ observations in $d$ dimensions on the half-open unit cube. Encode each coordinate with $b$ dyadic bits, so a row has $m=db$ qubits and the density has $D=2^m$ cells. Group the qubits by bit significance and coordinate. Column $k$ holds the bit at position $j(k)=(k\bmod d)b+\lfloor k/d\rfloor$ from every row. A circuit uses $gm$ qubits, initialized directly from the observed labels.

On two adjacent rows within column $k$, use the excitation exchange

$$
H_{i,k}=i\left(|10\rangle\langle01|-|01\rangle\langle10|\right)_{(i,k),(i+1,k)},
\qquad R_{i,k}=\exp[-i\theta_k H_{i,k}/2],
\qquad \theta_k=a\,2^{-u\lfloor k/d\rfloor}.
$$

Apply these rotations down the column and back up, in the order $0,1,\ldots,g-2,g-2,\ldots,1,0$. Write the resulting column transformation as $V_k$. Adjacent rotations overlap and generally fail to commute. The forward sweep on every column gives $V=\bigotimes_k V_k$. The phase couples neighboring columns within each row. With $n_{i,k}=|1\rangle\langle1|_{i,k}$ the complete circuit is

$$
\boxed{U_g=V^\dagger\exp\!\left(i\phi
\sum_{i=0}^{g-1}\sum_{k=0}^{m-2} n_{i,k} n_{i,k+1}\right)V},
\qquad \phi\in\{\pi,\pi/2\}.
$$

For joint input $x$ and output $y$ its amplitude is
$$
\langle y|U_g|x\rangle=\sum_z V^*_{zy}\,e^{i\phi E(z)} V_{zx}.
$$
The phase depends on how the redistributed excitations align across columns. All intermediate configurations leading to the same output interfere. With zero phase the reverse sweep restores the input. The phase is nonlinear in the occupations, and the quantum evolution is linear in the state. This design deliberately preserves each column's total occupation. In contrast to the earlier cross-coordinate pair circuit, horizontal links now carry phases, while exchanges move vertically among observations. The symmetry makes the statistical effect of collective mixing testable.

**Read every row.** The conditional expected frequency of a cell $y$ is
$$
T_y(x_1,\ldots,x_g)=\frac1g\sum_{r=1}^g\Pr(Y_r=y\mid x_1,\ldots,x_g).
$$
With iid observations of law $p$, the population map is
$$
Q_y(p)=\sum_{x_1,\ldots,x_g} T_y(x_1,\ldots,x_g)\prod_{i=1}^g p_{x_i}.
$$
For $L$ shots, use the actual counts $C_y$ over all $B=gL$ output labels, including repeated labels. The reported cell law and piecewise-constant density are
$$
\widehat q=(1-\lambda)\widehat p+\lambda C/B,
\qquad \widehat f(t)=D\widehat q_{x(t)}.
$$
The empirical frequency vector $\widehat p$ is computed from the original observations. A row within one shot is generally correlated with other rows in that shot. The analysis retains those dependencies. No branch is rejected, measured outcomes never change gates or later groups, and no amplitudes are reconstructed from device measurements.

### How the parameters are chosen

Use $H^2(f,\widehat f)=1-\int\sqrt{f\widehat f}$ and the square-root ignorance objective $\mathcal I=4H^2$. For cell weights $w_j=\sqrt D\int_{\mathrm{cell}\,j}\sqrt f$ and $\Delta=C/B-\widehat p$,
$$
\mathcal I(\lambda)=4\left(1-\sum_j w_j\sqrt{\widehat p_j+\lambda\Delta_j}\right),
\quad \mathcal I''(\lambda)=\sum_j\frac{w_j\Delta_j^2}{(\widehat p_j+\lambda\Delta_j)^{3/2}}\ge0 .
$$
The derivative holds in the positive interior, ignoring identically zero cells. A derivative bisection with endpoint checks chooses the active weight for each candidate on separate synthetic development data. We then freeze the best settings within each family and sample size. The Hamiltonian, coding, group schedule and candidate menu are engineering choices. Ignorance minimization calibrates them within that design and does not uniquely imply this interaction.

## 2. Is the response genuinely collective?

For $p_t=(1-t)\delta_{0^m}+t\delta_{1^m}$ and an event measured on a uniformly chosen output row, let $F_x$ be its probability for input flags $x\in\{0,1\}^g$. The highest coefficient is
$$
[t^g]Q(t)=\sum_x(-1)^{g-|x|}F_x .
$$
A fixed rule given at most $g-1$ independent observations cannot have a nonzero coefficient at this order. The same degree survives averaging without replacement over a finite empirical sample, with a known falling-factorial correction. This distinction concerns a fixed kernel with restricted input count. Classical methods with access to the data can also use $g$ observations.

A six-bit example uses $a=2\arctan(3/4)$, $u=0$ and $\phi=\pi/2$. Measure the event that both middle bits of the two triples of columns are one in the chosen row. Exact integer arithmetic gave the following coefficients.

| Rows | Coherent top coefficient | Midpoint and full dephasing | Best uniform approximation error at degree $g-1$ |
|---:|---:|---:|---:|
| 4 | −0.06004669 | 0 | $4.69\times10^{-4}$ |
| 6 | −0.02888120 | 0 | $1.41\times10^{-5}$ |
| 8 | −0.00355047 | 0 | $1.08\times10^{-7}$ |
| 10 | −0.00004422 | 0 | $8.43\times10^{-11}$ |

The leading coefficient proves an exact distinction. Its size overstates the irreducible signal. Subtracting the appropriate shifted Chebyshev polynomial gives uniform scalar error $|[t^g]Q|/2^{2g-1}$. This scalar approximation need not be a probability kernel. At $t=1/2$ the true event probability is 0.5. The eight-row active circuit returned 0.304316, so the additional response also weakened a real correlation. A separate positive five-observation sampler approximated a six-row law on a particular three-bit, two-point family to within $9.25\times10^{-5}$ in Hellinger distance. It emulates the pooled law only on that family.

The [group-order derivation](GROUP_DEGREE.md) proves existence at every finite $g$ on sufficiently wide grids. Rational tests cover $g=2$ through 12. For a fixed $k$-bit marginal a restriction survives. Its input-law degree is at most $\min(g,5k)$, and for both dephased controls it is at most $\min(g,k)$.

## 3. Experimental design

The main study uses 60 development datasets, 240 held-out ordinary datasets and 48 held-out signed-interaction datasets. All test seeds are distinct from the earlier interleaved pair study. The primary five families are a four-variable periodic chain, a four-variable beta mixture, a bent four-variable conditional beta chain, a six-way joint interaction with uniform proper marginals, and three-variable random blocks. The stress family has 12 binary coordinates with high-order signed dependencies. The continuous benchmarks use dyadic grids totaling 4,096 cells. All distances include within-cell approximation error to the generating density. Weights were integrated exactly for piecewise-constant cases, by Fourier integration for the six-way case, and by averaging eight scrambled Sobol calculations for the other smooth families. The true laws are used in offline development and scoring only.

Each family has three sample sizes, 256, 4,096 and 65,536, with 16 test replications per sample size. All group methods use **65,536 input row labels and 65,536 output row labels per fit**. The primary protocol independently permutes the data once per complete pass and splits the result into groups. Thus each example is seen 256, 16 or 1 times respectively. The alternative uses the same row budget with independent draws from the empirical law, with replacement. It has a separate calibration on the same development datasets. Both protocols are fixed before readout. The first is a without-replacement average within each pass. The displayed product-law formula applies to iid draws or to the unconditional population law of one balanced group.

The parameter search uses nine angles, three scale exponents, two coherent phases, and group sizes 2, 4 and 8. The fixed-size models are calibrated separately. A growing schedule uses $g=n^{1/4}/2$ at these three sample sizes, giving 2, 4 and 8. This is a design choice for testing growth, with no optimality claim. A separate model chooses the size on the development set. Generalization beyond the tested sizes remains open.

* **Midpoint dephasing** removes off-diagonal terms just at the occupation phase. The interference inside the forward and reverse sweeps remains. The phase has no effect after this dephasing.
* **Full dephasing** removes coherence between every consecutive pair of exchange layers. Each elementary rotation then acts as a classical swap with probability $\sin^2(\theta_k/2)$. We compare both matched angles and separately tuned controls.
* **Classical randomized controls** swap corresponding bits in pairs, randomly permute selected columns within groups of eight, or use stochastic nearest-neighbor exchanges in a down-and-back walk. Each preserves the same column counts. Each has independent probability and scale calibration.
* **Conventional estimators** are the empirical histogram, a validation-selected classical pilot and spectral shrinkage of a square-root density. They receive the original training rows. The grouped methods also have fixed-weight-one versions calibrated separately.

## 4. Accuracy and runtime

The main table reports the mean of unsquared Hellinger distance $H$. CPU time includes raw-data encoding, observation scheduling, state simulation or the classical calculation, normalization and 1,024 density queries. Both columns favor smaller numbers.

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Growing coherent groups, 2 to 8 | 0.304790 | 11.43 |
| Growing fully dephased groups | 0.300230 | 5.87 |
| Growing midpoint-dephased groups | 0.301075 | 5.88 |
| Two coherent rows | 0.305591 | 11.26 |
| Four coherent rows | 0.300365 | 11.58 |
| Eight coherent rows | 0.299080 | 147.66 |
| Eight rows, midpoint dephasing | 0.298236 | 5.48 |
| Eight rows, full dephasing | 0.297870 | 5.54 |
| Random pair swaps | 0.300673 | 3.76 |
| Random shuffle in groups of eight | 0.299105 | 2.34 |
| Random exchange walk, eight rows | 0.301292 | 5.07 |
| Classical pilot | 0.247328 | 1.80 |
| Classical spectral shrinkage | 0.245871 | 10.42 |
| Histogram | 0.478926 | 0.05 |

For the growing schedule the coherent excess over full dephasing was **0.004559**, with paired 95% interval $[0.004406,0.004713]$. Its excess over pair swaps was 0.004117, with interval $[0.003965,0.004270]$. The combined runtime median hides a jump. The coherent growing schedule took 11.31, 11.03 and 150.73 ms at the three sample sizes. Each eight-row simulation ran on a CPU, with no measurement of a quantum processor.

The eight-row model improved over coherent pairs by 0.006511 in mean $H$ and over random pair swaps by 0.001593, with paired interval $[0.001392,0.001793]$ for the latter improvement. Its difference from a simple eight-row random shuffle was $-0.000025$ with interval $[-0.000228,0.000178]$. Full dephasing improved on eight coherent rows by **0.001210** with interval $[0.001058,0.001362]$. It had lower average error in four of the five ordinary families. Coherence won the bent-chain comparison. The conventional spectral estimator improved over the eight-row coherent model by 0.053209.

| Training rows | Two coherent | Four coherent | Eight coherent | Eight fully dephased | Random pair swaps |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.405707 | 0.392416 | 0.385678 | 0.383541 | 0.394968 |
| 4,096 | 0.295819 | 0.293449 | 0.296348 | 0.294835 | 0.291852 |
| 65,536 | 0.215247 | 0.215229 | 0.215214 | 0.215234 | 0.215199 |

The eight-row improvement over pairs came mostly at 256 observations. The selected eight-row active weights were 1.000000, 0.874261 and 0.015952. At 65,536 observations the model relies largely on the empirical histogram. Removing that bypass and recalibrating gave mean H of 0.299963 for coherence and 0.299908 for full dephasing. The high-entanglement stress settings $a=1.57$, $u=0$, $\phi=\pi$ with weight one scored 0.461217.

**Why matching the physical settings alone can mislead.** Fully dephasing the coherent eight-row settings without retuning produced 0.314400, clearly worse than the coherent result. Retuning full dephasing improved the score to 0.297870. Midpoint dephasing at the coherent settings already scored 0.298140. The independently fitted midpoint version scored 0.298236. Allowing development data to choose the group size produced 0.299091 for coherence and 0.296902 for full dephasing.

**A real gain on a restricted family.** On 48 signed 12-dimensional tests the growing coherent schedule reached 0.236521 versus 0.243078 for full dephasing and 0.245091 for random pair swaps. Its paired improvement over full dephasing was 0.006557 with interval $[0.006128,0.006985]$. Coherence won all 48 of those comparisons. A fixed four-row coherent model scored 0.233371, better than the separately tuned four-row dephased model at 0.237788. The classical spectral estimator scored **0.147015**. These are accuracy comparisons. Timings were taken on ordinary datasets only.

**Changing the sampling scheme.** With replacement, eight-row coherence scored 0.299824 versus 0.298397 for full dephasing and 0.299462 for random shuffling. Balanced scheduling and its own calibration improved ordinary coherent mean H by 0.000744, while mean H on signed data increased by 0.001126. The comparison changes the fitted settings as well as the drawing rule. The fixed-setting risk diagnostic below isolates the effect of scheduling.

Intervals are paired, computed within family and sample-size strata with equal weights and a Satterthwaite correction. They are pointwise and condition on fitted settings and integration weights. No multiplicity adjustment was made. The conclusions concern synthetic families and finite grids. Hellinger distance itself is invariant under a common invertible change of variables, while the dyadic circuit construction depends on the coordinates.

## 5. Classical simulation of the statistical readout

### Exact joint sampler for the benchmark

Each column has $g$ bits and fixed excitation count $w$, so its active basis has $\binom{g}{w}$ states. Vertical sweeps are precomputed only within those sectors. After processing earlier columns let $\psi$ be the current conditional column amplitude, and let $v$ be the next column's untouched forward amplitude. For current output word $y$ and next intermediate word $z$ the unnormalized next amplitude is
$$
b_y(z)=v(z)\sum_x (V_k)_{xy}^*\psi(x)e^{i\phi x\cdot z}.
$$
A valid cross-column draw can be produced by first drawing an auxiliary $z$ from $|v|^2$, then drawing $y$ from the corresponding current-column probabilities. This samples the exact marginal $\sum_z |b_y(z)|^2$. Discard the auxiliary draw and keep the full normalized vector $b_y$ over all $z$ for the next step. Internal conditional sampling belongs only to the classical simulator. The hardware circuit has a single final readout of every row.

The resulting sampler needs work at most quadratic per column in the largest sector size, after building the vertical matrices. For $g=8$ that size is at most 70. Its exponential dependence on group size motivates the separate polynomial calculation below.

### The density query admits a stronger simplification

For a fixed group and one requested output row, the projector for a one in column $j$, propagated backwards through the final exchanges, is
$$
V_j n_r V_j^\dagger
=\sum_{u,v}G_j[u,r]G_j[v,r] c_u^\dagger c_v .
$$
Here $G_j$ is the $g$-dimensional one-particle rotation of that column. Use the identity minus this expression for zero. There are at most $g^2+1$ terms per column. Pulling a transfer through the horizontal phase produces occupation factors in the two neighboring columns. The state before the phase is a product of column Slater determinants. The expectation in each column is therefore a determinant of order at most five, depending only on that column's transfer and its two neighbors.

A chain calculation retaining adjacent pairs of term indices costs **$O(mg^6)$ arithmetic for one row and one cell**, or for one sampled row via conditional prefixes. Averaging the $g$ row probabilities costs $O(mg^7)$ per input group per cell. For $L$ groups and a table of $D$ cells the direct cost is $O(LDmg^7)$. This is polynomial in the explicit output size and can be expensive. The complete [simulation derivation](GROUP_RANK.md) covers the arithmetic model, numerical precision and software checks. This procedure does not reproduce every joint correlation among measured rows.

There is a direct statistical consequence. For the same fixed input groups let $q_{\rm cl}=\mathbb E[\widehat q\mid\text{training data and input groups}]$ be the classically computed conditional law. Concavity of the square root implies
$$
H^2(f,f_{q_{\rm cl}})\le
\mathbb E[H^2(f,f_{\widehat q})\mid\text{training data and input groups}].
$$
Thus the classical calculation removes readout noise and can only improve or preserve expected squared Hellinger risk. It also yields a point-query implementation. This statement gives no runtime comparison with a physical quantum processor and no general inequality for mean unsquared Hellinger distance.

### Entanglement and truncation tests

To challenge tensor-network approximations, place alternating occupied rows on both sides of a column cut and take $a=\pi/2,u=0,\phi=\pi$. The central Schmidt terms required to retain 99.9% of the squared norm grew as follows.

| Group size | 4 | 6 | 8 | 10 | 12 | 14 |
|---|---:|---:|---:|---:|---:|---:|
| Terms required | 3 | 9 | 32 | 103 | 328 | 1,041 |

On two columns with 12 rows, retaining just 16 terms gave Hellinger error 0.5071 on the entire group output and only 0.001734 on the pooled row law. Both compare to the exact circuit, separately from statistical estimation error. On the first eight-row group from each ordinary dataset the median of the largest rank over all 11 cuts was 19.5, 10 and 6 at the three sample sizes. The matched strong test had median maxima 31, 31 and 31.5. These spectra show that a small fixed bond can miss the full state. No general lower bound follows for sampling all measured rows when both dimensions grow.

## 6. What changes about observation and readout noise?

For balanced schedules, a shot's output has exactly the same number of ones as the input in each column. Thus every pooled single-bit mean equals the corresponding empirical mean exactly after each pass. A law of independent Bernoulli bits is fixed in population, even when biases differ by bit. With one balanced pass and $\lambda=1$ the output histogram on this family has exactly the same distribution as the input histogram.

Near uniformity, let $h=D-1$, let $R$ be the derivative of the expected active density in orthonormal nonconstant Walsh coordinates, and put $A=(1-\lambda)I+\lambda R$. For bounded isotropic local perturbations at scale $n^{-1/2}$ with coefficient covariance $\tau^2 I$, and $e$ balanced passes, the leading risk is
$$
\lim_{n\to\infty}8n\,\mathbb E H^2
=\tau^2\|A-I\|_F^2+\|A\|_F^2+
\frac{\lambda^2}{e}\left(h-\|R\|_F^2\right).
$$
Drawing the same number of rows independently with replacement replaces the last bracket by $h$. The gain comes from controlling row reuse. Increasing $g$ at fixed row budget does not automatically suppress the readout penalty. This result fixes the grid, group size and pass count for the limit. It is separate from testing an increasing group schedule at finite sizes.

A 1,024-replication test on three bits and four rows at $n=4,096$, one pass and $\lambda=0.7$, gave mean H 0.015795 for independent draws, 0.013854 for balanced counts and 0.012710 for the exact conditional mean on balanced groups. A simple half-uniform shrinkage rule calibrated to this isotropic test reached 0.010121. See the [risk derivation and additional tests](GROUP_RISK.md).

## 7. Physical resources and what was verified

At $m=12,g=8$ the selected coherent model uses 96 qubits and 8,192 group preparations and measurements per fit. Each circuit has $4m(g-1)$ exchange rotations before merging and $g(m-1)$ horizontal phases. Combining coincident rotations at sweep reversals saves $8m$ CX gates. At the selected phase $\pi$ this leaves **1,336 two-qubit gates per shot**, or 10,944,512 across the measured fit, before hardware routing. Matching the randomized shuffle time would require roughly 3.5 million completed groups per second even with no classical overhead. This is a break-even calculation. Device throughput, noise, routing, reset, transfer and native gate timings are unmeasured.

Measured CPU times use a single thread on an Intel Core i9-14900HX with Python 3.12.3 and NumPy 1.26.4. The balanced timing subset has 30 ordinary datasets, two for each family and training size. The with-replacement timing check uses 15. Methods ran in randomized order with one warmup and three measured repetitions per dataset. We report the median of the per-dataset medians. Offline calibration, simulated data generation, library loading and true-density evaluation are excluded. These timings compare the optimized ideal joint sampler and the classical estimators, independently of the polynomial reference query implementation.

* An independent interpreter replayed 117 small OpenQASM examples with a maximum discrepancy of $8.44\times10^{-15}$. The nine larger fitted examples were checked for program text, qubit count, gate count and associated measurement probabilities. They were not physically run.
* The native simulator checked 631,296 joint entries from small groups. Maximum coherent joint discrepancy was below $4.45\times10^{-16}$. For the nine fitted settings, 36 Monte Carlo events agreed with independent probability queries within the predeclared tolerance of six estimated standard errors plus four divided by the shot count. The maximum absolute difference was 0.002492.
* The polynomial row calculation was checked on 1,088 small label probabilities, 4,256 prefixes, and 48 separately calculated probabilities from wider circuits representing up to 160 qubits. The last comparison agreed to within $6.78\times10^{-15}$. These selected queries avoid constructing the full state.

The full archive contains the scripts, settings, scoring weights, per-dataset results, raw timings, compiler and verification commands. The experiments establish collective interference, a restricted benefit on signed correlations, and an efficient classical calculation of the expected density. They leave full joint sampling at jointly growing sizes open and give no evidence of a quantum speed and accuracy advantage for general density estimation.
