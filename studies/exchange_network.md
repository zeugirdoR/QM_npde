# Growing Droplet networks with noncommuting pairwise exchanges

**The exchanges produce measurable interference. Neither network established a quantum advantage.** A star with a fresh Droplet at each interaction is exactly classically simulable, including its joint output samples. In a complete graph the fresh-input argument fails. For the fitted Droplets, excitation-number conservation still gives a practical classical approximation with a per-dataset Hellinger guarantee.

Across 1,152 new datasets, both networks improved mean Hellinger distance over removing coherence at the same angles on the ordinary laws. The gain disappeared when the dephased controls were calibrated separately. A classical quadratic estimator had lower mean Hellinger distance and took less CPU time than either simulation. No quantum hardware was run.

![Paired Hellinger comparisons](exchange_network.png)

## 1. Constructing the Droplets

Take independent observations in $[0,1)^d$, with $b$ address bits per coordinate, $m=bd$ and $D=2^m$ equal cells. The output is a queryable density with value $Dq_y$ on cell $y$. Data access is ordinary classical access. We charge for the classical fit and angle binding. No coherent database is assumed.

The pilot $p$ follows the preceding overlapping-cuts study. A fixed 75/25 validation split selects among spectral filters and histograms, followed by a root-space gain choice, refitting and an omitted-quarter gradient correction. Write $x_0=\sqrt p$. Four fits omitting different quarters estimate the variability of each Walsh and Fourier coefficient. For each transform $T$ let
$$
 E_k=|(Tx_0)_k|^2,\quad V_k=\tfrac34\sum_{h=1}^4 |(Tx_{-h})_k-\bar z_k|^2,\quad
 \bar z_k=\tfrac14\sum_h(Tx_{-h})_k.
$$
Average the Fourier diagnostics over conjugate pairs. For coordinate $i$, let $P_{Ti}$ project onto modes with nonzero index in coordinate $i$, $E_k\le V_k$ and $V_k>10^{-22}$. A multivariate mode can appear in several projectors. The DC coefficient is retained.

Among real unit vectors $z$ with $P_{Ti}z=0$, minimizing the squared displacement from $x_0$ maximizes $\langle z,x_0\rangle$. Cauchy–Schwarz gives
$$
 x_{Ti}=\frac{(I-P_{Ti})x_0}{\|(I-P_{Ti})x_0\|}.
$$
The denominator is positive because the DC component survives. For nonnegative roots the squared displacement equals twice squared Hellinger distance. The leaves here allow signed amplitudes, so the constraint is on the amplitude representative. The physical leaf masses are $x_{Ti,y}^2$. The choice of projectors, signs and graph schedules is a design decision. Ignorance minimization alone does not uniquely specify them.

Order the leaves Walsh then Fourier within each coordinate. With $L=2d$ this produces $L+1$ registers in the product $\bigotimes_{j=0}^{L}|x_j\rangle$. Loading the same pure state everywhere would make the product a simultaneous $+1$ eigenstate of all exchanges and destroy any measurable response.

## 2. Exchange physics and controls

Let $S_{ij}$ exchange two full $m$-qubit registers. During a pulse take $H(t)=\hbar g(t)S_{ij}$ and $a=\int g(t)\,dt$. Since $S_{ij}^2=I$,
$$
 U_{ij}(a)=\cos a\,I-i\sin a\,S_{ij}.
$$
From labels $(A,B,C)$ the operators $S_{01}S_{02}$ and $S_{02}S_{01}$ yield $(B,C,A)$ and $(C,A,B)$. Thus the exchanges themselves fail to commute. Disjoint exchanges commute. This uses the partial-SWAP primitive in [Ziman and colleagues' quantum homogenization](https://arxiv.org/abs/quant-ph/0110164). The weak-pulse limit is related to [density matrix exponentiation](https://arxiv.org/abs/1307.0401).

- **Star.** Exchange register 0 successively with $1,\ldots,L$. The two angles per coordinate are $(A/d,B/d)$. A leaf never returns.
- **Complete graph.** First exchange every pair $1\le i<j\le L$ in lexicographic order at angle $\pi/(2L)$. Then run the hub sweep. There are $L(L+1)/2$ pulses in total. The incoming leaves can now be entangled.
- **Readout.** Keep the computational address of register 0 on every shot. No gates depend on observations made during the circuit. There are no success flags or acceptance tests. A uniform average over output registers would erase the signal exactly, since every exchange commutes with $\sum_i |y\rangle\langle y|_i$ for each address $y$.
- **Dephasing.** Average each pulse independently over signs $\pm a$ with equal probability. The resulting channel is $R\mapsto c^2R+s^2 S_{ij}RS_{ij}$, with $c=\cos a$ and $s=\sin a$. This removes identity–exchange interference. It is a stochastic exchange, equivalent to recording the choice in an ignored ancilla. For arbitrary graphs the two affected marginal laws are mixed with weights $c^2,s^2$. One can propagate the convex weights backwards from the hub in $O(E+LD)$ time for $E$ exchanges.

### A four-qubit experimental test

Use three one-qubit inputs $x_0=x_2=(1,\sqrt3)/2$ and $x_1=(1,-\sqrt3)/2$. All have probability $1/4$ for zero. Every stochastic exchange schedule predicts $1/4$. With an extra reusable flag, two coherent pulses give the following ideal results.

| Chronological pulses | Hub probability of zero |
|---|---:|
| $U_{01}(\pi/4)$ then $U_{02}(\pi/4)$ | $5/32$ |
| $U_{01}(\pi/4)$ then $U_{02}(-\pi/4)$ | $11/32$ |
| $U_{02}(\pi/4)$ then $U_{01}(\pi/4)$ | $1/4$ |
| Sign averaging with explicit records | $1/4$ |

For real roots the first exchange adds an imaginary off-diagonal term. A second converts part of it into probability. If $G_{ij}=\langle x_i,x_j\rangle$, the difference from matched dephasing at address $y$ is exactly
$$
 -2c_1s_1c_2s_2\,x_{2y}G_{10}(G_{21}x_{0y}-G_{20}x_{1y}).
$$
The sign reversal changes $P(0)$ by $3/16$. A second example uses strictly positive, independent roots $(1,1,2,3),(1,1,3,2),(1,3,2,1)$ divided by $\sqrt{15}$. Every convex mixture gives $225/3375$ on address zero. The coherent settings give $218/3375$ and $232/3375$. This excludes a positive mixture of the input laws. It leaves other classical algorithms available.

## 3. Exact simulation of the star

Let $P_j=x_jx_j^\dagger$ and $R$ be the current hub matrix. Trace one spent leaf after expanding $U(R\otimes P_j)U^\dagger$. The two cross terms give $P_jR$ and $RP_j$, so
$$
 \boxed{R'=c^2R+s^2P_j-ics[P_j,R].}
$$
No later gate touches this leaf, and the next input is independent. That last condition fails for the complete graph.

For an exact factor $R=FF^\dagger$, start at $F=x_0$. Put $u=x_j^\dagger F$. Append one column,
$$
 \boxed{F'=[\,cF-isx_ju,\quad s\sqrt{1-\|u\|^2}\,x_j\,],\qquad
 q_y=\sum_\ell |F_{y\ell}|^2.}
$$
Multiplication recovers the channel. With linearly independent inputs and nonzero $cs$, the new column is outside the previous span. Subtracting its multiples from the other columns shows rank increases by exactly one. The $2^L$ identity–swap histories can all be different while rank grows only to $L+1$. The factor needs $O(DL^2)$ arithmetic and $O(DL)$ storage. This cost is polynomial in the explicit input size. It is still exponential in the address bit count $m$.

The fast implementation forms $X$ with the roots as rows, $G=XX^\top$ and $R=X^\top C X$ for real inputs. For $g=(G_{0j},\ldots,G_{j-1,j})^\top$, append the block
$$
 C'=\begin{pmatrix}c^2 C & ics Cg\\-ics g^\top C&s^2\end{pmatrix}.
$$
This version takes $O(DL^2+L^3)$ time. Its maximum disagreement with the independent factor formula on 768 fits was below $1.3\times10^{-16}$ per cell.

**Even the joint output admits a classical sampler.** From current pure hub $v$ and incoming root $x$, the unnormalized hub after sampling spent-leaf address $z$ is $w_z=cx_zv-isv_zx$. Its probability is
$$
 \|w_z\|^2=c^2|x_z|^2+s^2|v_z|^2+2cs\,\mathrm{Im}(\bar x_z v_z\langle v|x\rangle).
$$
Compute one inner product, sample $z$ with these weights, and update $v$ to $w_z/\|w_z\|$. Measuring the spent leaf early commutes with all later gates. This is a simulator identity. Every branch is retained. Streaming time is $O(LD)$ for a joint shot and working memory is $O(D)$ beyond the outputs. Exhaustive joint probabilities agreed to $5.56\times10^{-16}$ over 20 small tests.

**A cheaper classical comparator.** A single complex vector can undergo $v\leftarrow v+(e^{-ia_j}-1)P_jv$. Each update costs $O(D)$. In the $P_j\oplus P_j^\perp$ decomposition the collision moves $s^2(1-p)$ mass to $P_j$ and scales the off-diagonal block by $ce^{-ia_j}$ instead of $e^{-ia_j}$, where $p=\langle v|P_j|v\rangle$. The one-step trace distance is at most $s^2(1-p)+(1-c)\sqrt{p(1-p)}\le 5a_j^2/4$. Contractivity bounds total variation after the sweep by $5(A^2+B^2)/(4d)$. This bound is loose at small $d$. For fixed $A,B$ the many-register correction to this phase calculation vanishes as dimension grows.

## 4. An error bound for arbitrary exchange graphs

Let $e=\sum_j x_j/\|\sum_jx_j\|$ and define an excitation as membership in $e^\perp$. The excitation number
$$
 K=\sum_i (I-|e\rangle\langle e|)_i
$$
commutes with every whole-register exchange, including repeated visits, arbitrary signs and cycles. For the product input its distribution is given exactly by
$$
 \sum_k p_k t^k=\prod_i(1-u_i+u_i t),\qquad u_i=1-|\langle e,x_i\rangle|^2.
$$
Exchanges can redistribute these excitations or entangle them. They cannot transfer weight between different total counts. The fitted directions were close, making high counts rare.

Choose cutoff $k$. Evolve the coherent sum of sectors $0,\ldots,k$ and add the omitted weight $\delta=\sum_{s>k}p_s$ as an **incoherent** vacuum contribution. This is a normalized classical approximation to the unconditioned law. No event is removed from the circuit. In an orthonormal basis spanning the inputs and $e$, let $r$ count the basis vectors orthogonal to $e$. With $N=L+1$ sites, at most $\sum_{s=0}^k\binom Ns r^s$ coefficients are needed. Each exchange permutes these entries and combines them with the identity. For fixed $k$ this is polynomial even on the complete graph. Factoring out the vacuum phase leaves $v\gets v-is e^{ia}(S_{ij}v-v)$.

**Hub-specific guarantee.** In the final state let $a$ be the squared norm in sector $k$ with the hub along $e$. Obtain it from retained amplitudes. Group the discarded registers by their excitation count. If that count is less than $k$, the exact and simulated hub outputs share an identical positive contribution of mass $1-a-\delta$. For counts at least $k$, the simulated remainder is $(a+\delta)|e\rangle\langle e|$. The exact remainder has the same trace and at least $a$ overlap with $e$. Cauchy–Schwarz on the measurement amplitudes and superadditivity of the square-root overlap give
$$
 \begin{aligned}
 |H(f,q)-H(f,\tilde q)|&\le H(q,\tilde q),\\
 H^2(q,\tilde q)&\le a+\delta-\sqrt{(a+\delta)a}
 =\frac{\delta}{1+\sqrt{a/(a+\delta)}}.
 \end{aligned}
$$
Use zero when $a+\delta=0$. This analytical truncation bound is separate from floating-point error, numerical integration, device noise and sampling uncertainty.

In general $\Pr(K>k)\le(\sum_i u_i)^{k+1}/(k+1)!$ by the factorial moment bound. If the expected excitation count stays bounded, a fixed cutoff suffices for any fixed accuracy, independent of graph depth. A growing count can invalidate that argument. This result does not establish efficient simulation for all inputs, partial-register exchanges or gates changing $K$.

**Checks.** Use $k=3$ when $\binom N3\min(N,D-1)^3\le100{,}000$, otherwise $k=2$. For the two-dimensional ridge, also sum the full permutation expansion and use that exact answer in the scores. On 48 such cases at the transferred angles the largest Hellinger difference from the third-order approximation was $8.0\times10^{-12}$. On 96 small tests with shuffled and repeated edges the projected laws agreed with a full simulation projected independently to $1.67\times10^{-15}$ per cell. All observed full-state errors satisfied the bound.

## 5. Density estimation results

The primary endpoint is mean Hellinger distance with range zero to one. For continuous truth $f$ it includes within-cell error,
$$
 H(f,q)=\sqrt{1-\sqrt D\sum_y\sqrt{q_y}\int_{\mathrm{cell}\ y}\sqrt{f(x)}\,dx}.
$$
The ordinary laws were a curved ridge, a periodic chain, a beta mixture, a six-way sinusoid, a block density and a bent conditional chain. They cover two through six dimensions and 256 or 4,096 cells. The high-order stress laws use 4, 8 and 12 binary coordinates with within-cell jitter. Cell masses are $(1\pm0.8\chi_y)/2^d$ with orientations balanced and the sign pattern defined in trials.py. It combines parity with a binary inner product. The stress laws were absent from calibration. The block and stress integrals are exact. The sinusoid uses a converged Fourier calculation. Other scores use eight scrambled Sobol integrations of $2^{19}$ points. The paired integration standard error for star minus quadratic filter was $1.76\times10^{-8}$.

Each population used sample sizes 4,096 and 65,536. The star had 48 independent ordinary and 32 stress repetitions per population and size. The complete graph had 24 and 16 respectively, on another independent set. All 1,152 seeds are disjoint from one another and the 4,416 excluded historical and development seeds. Methods within each comparison saw the same observations. The families were familiar from prior work, so this is an exploratory benchmark.

**Calibration.** We reused 96 separate ordinary development datasets. The star searched 761 signed angle pairs, including zero. The selected $(A,B)$ was $(0.65,0.35)$. Its dephased comparator chose $(1.2,0.1)$. The fully connected study first transferred these settings, then recalibrated both estimators using only development data. The coherent search screened the 761 pairs at cutoff one and rescored twelve finalists at cutoff two. It chose $(0.65,0.20)$. The graph-specific dephased choice was $(1.4,0)$. Both stochastic searches were checked with 800 choices spanning $1/d$ and $1/\sqrt d$ scaling. The winning scales were $1/d$. This finite search does not establish optimal tuning. The complete graph's screening approximation can affect the choice.

**Classical comparators.** The two-basis filter successively shrinks unreliable Walsh and Fourier coefficients by $0.35$ and $0.10$ of their values, then squares and normalizes. The quadratic filter comes from the previous overlapping-bipartition experiment. Reshape the pilot root $x$ into a matrix $X_M$ across each of three cuts $M=AB,BC,CA$, let $H_M=X_MX_M^\top\otimes I$ in that ordering, and use
$$
 q_{\rm quad}\propto\left[p+0.08^2\sum_M\big((H_Mx)^{\odot2}-x\odot H_M^2x\big)\right]_+ .
$$
The three coordinate groups are as equal as possible, with the second coordinate split by resolution for the two-variable case. The pilot, a fast classical model selector, convex root and probability pools, a single-vector phase calculation, reversed schedules and sample-size-specific calibrations are in the logs.

### Ordinary population means

| Estimator | Star study, 576 fits | Complete graph study, 288 fits |
|---|---:|---:|
| Coherent, separate calibration | 0.17552603 | 0.17567440 |
| Sign averaging at coherent angles | 0.17556251 | 0.17573611 |
| Sign averaging with its own calibration | 0.17551513 | 0.17564399 |
| Classical quadratic filter | **0.17539005** | **0.17557165** |
| Classical two-basis shrinkage | 0.17554823 | 0.17568631 |

The independent sets have different difficulty. Compare rows within a column. For the recalibrated complete graph the mean absolute score error from truncation is bounded by $1.753\times10^{-6}$ on these particular fits. The following intervals capture sampling variation of the computed scores. The numerical bound is reported separately.

| Coherent minus comparator, in millionths of H | Star, nominal 95% interval | Complete, nominal 95% interval |
|---|---:|---:|
| Matched dephasing | −36.48 [−56.04, −16.92] | −61.70 [−86.44, −36.97] |
| Tuned dephasing | +10.91 [−0.34, +22.15] | +30.41 [+12.55, +48.28] |
| Quadratic filter | +135.99 [+93.74, +178.24] | +102.75 [+43.69, +161.82] |

Negative favors the coherent circuit. These are paired intervals using within-population and sample-size variances, equal stratum weights and Welch degrees of freedom. There is no correction for searching models, multiple comparisons or the repeated use of the population families. The numerical bounds control the difference of the observed means. They are not population confidence intervals.

Three qualifications matter.

1. **Order was observable.** Reversing the star changed the law by mean total variation 0.000911. The mean TV against matched dephasing was 0.002586. On 567 of 576 ordinary fits a numerical separating vector excluded all convex mixtures of the input probability vectors at tolerance $10^{-10}$. We used the least-squares residual $r$ of $q$ on their span. For any convex mixture $v$, TV is at least $(r^\top q-\max_j r^\top x_j^{\odot2})/(\max r-\min r)$ when the denominator is positive. Nevertheless, the mean weight outside the hub's leading eigenvector was only $1.10\times10^{-7}$.
2. **The statistical result depends on the target.** At 65,536 observations the star beat the globally tuned dephased law by $7.06\times10^{-6}$ on average. At 4,096 observations it lost by $2.89\times10^{-5}$. With sample-size-specific calibration the pooled difference was again unfavorable, $+1.01\times10^{-5}$. The single-vector phase estimator gave 0.17552565 overall. Its difference from the star was unresolved. Scoring mean $H^2$ instead of mean $H$ even reverses the matched-dephasing comparison, 0.04928992 versus 0.04927912. Both metrics are invariant under common invertible transformations of the fitted laws. The fixed grids and pilot themselves need not be equivariant.
3. **The denser graph was also tested without recalibration.** With the original star angles the complete network gave 0.17566245 on its own data. The exact star on those same data gave 0.17565096. The dephased graph using the star's stochastic angles gave 0.17565710. Adding all leaf–leaf interactions did not improve the pooled result.

### High-order stress means

| Estimator | Star, 192 fits | Complete, 96 fits |
|---|---:|---:|
| Coherent | 0.03195911 | 0.03249947 |
| Matched dephasing | 0.03397128 | 0.03397414 |
| Dephasing tuned on ordinary laws | 0.03351506 | 0.03327234 |
| Classical quadratic filter | 0.03338902 | 0.03339380 |
| Classical two-basis shrinkage | **0.03062013** | **0.03065184** |

The complete graph's mean truncation bound here is 0.00027792. It is smaller than both the observed improvement over the graph-specific dephased control and the shortfall against classical shrinkage. The star also lost to a simple fixed dephased schedule with probability one half on every edge, which obtained 0.03082062. Performance on these laws cannot establish a general advantage.

## 6. Runtime, loading and readout

**Host measurements.** Median wall time in milliseconds for independent CPU tests, starting with observations and ending with 1,024 density queries. Two fits in each family and sample-size stratum, one warm-up, seven randomized repeats and one BLAS thread. We took the median within each stratum and then the median across strata. Small timing differences should be interpreted cautiously.

| Computation, ordinary data | Star study | Complete graph study |
|---|---:|---:|
| Classical quadratic filter | 8.68 | 9.04 |
| Dephased law | 9.95 | 10.31 |
| Coherent law on CPU | 10.16 exact | 17.81 bounded approximation |
| Device host only, with counts supplied | 11.08 | 11.37 |

The host row fits inputs, binds signed loading rotations to a cached template, normalizes prerecorded counts and answers queries. It excludes transfer, physical initialization, gate execution, resets, measurement latency, routing and queueing. These host times depend on the implementation. They provide no hardware lower bound or demonstrated quantum speedup.

**Independent scaling.** With supplied positive synthetic roots, alternating $\pm0.15$ angles and 4,096 cells, the exact Gram simulator took 0.047, 0.723, 9.55 and 40.20 ms for 4, 32, 128 and 256 leaves. At 256 leaves it produced the complete hub law with numerical rank 257 despite 3,084 unrolled address qubits. One joint sample in the independent streaming implementation took 13.75 ms. The scaling tests exclude fitting. These scaling tests address simulation feasibility only.

**Circuit accounting.** The compiler uses signed real rotations, a reversible SWAP eigenvalue flag, a Z rotation by $2a$ and flag uncomputation. A dephased program uses a fresh ignored rotation record per edge. With $E$ exchanges the coherent program uses $(L+1)m+1$ qubits and $(L+1)(D-2)+14mE$ CNOT equivalents, counting six per Toffoli before routing. The dephased version uses $(L+1)m+E$ wires and $(L+1)(D-2)+8mE$ CNOT equivalents. These counts describe the supplied circuits and are not optimality claims. The star can recycle a spent leaf unconditionally using $2m+1$ total wires. The complete graph needs more live registers.

For $d=6,b=2$ there are 4,096 cells, 13 inputs and 157 unrolled coherent qubits. The star uses 55,238 CNOT equivalents per shot. The complete graph uses 66,326. At $d=12,b=1$ the complete graph reaches 301 qubits, 300 pulses and 152,750 CNOT equivalents per shot.

**Finite-shot readout.** We sampled ideal multinomial histograms, six replicates per dataset and budget, with no smoothing, rejection or outcome conditioning. These are star results for the ordinary laws.

| Shots per cell | Shots at 4,096 cells | Coherent H | Tuned dephased H |
|---:|---:|---:|---:|
| 16 | 65,536 | 0.20858161 | 0.20865028 |
| 256 | 1,048,576 | 0.17871953 | 0.17871636 |
| 4,096 | 16,777,216 | 0.17577862 | 0.17577266 |
| 65,536 | 268,435,456 | 0.17554571 | 0.17553444 |
| Ideal law | — | 0.17552603 | 0.17551513 |

These budgets measure one explicit readout strategy. They do not establish a necessary shot count for every inference task. Even the ideal law lost to the classical quadratic filter. A sampling-only application changes the output requirement, but the exact joint sampler still applies to the star.

**Reproduction.** The archive contains both gate compilers, 14 checked OpenQASM 2 examples, the data generators, pilot, independent endpoint calculations, seeds, calibration results, per-dataset comparisons and raw timings. Tests replayed 54 star programs and 30 arbitrary-graph programs, with maximum reported error below $7.1\times10^{-15}$. The four-qubit sign test is the smallest experiment worth running to check order-sensitive interference. The evidence does not justify a claim of faster or more accurate general density estimation.

**Design implication.** For whole-register swaps, increasing the number of edges leaves the excitation distribution unchanged. A follow-up seeking a simulation barrier should first verify a growing population of distinguishable deviations, or use an interaction that changes the conserved count. Either change still needs a statistical benefit against equally resourced classical estimators.
