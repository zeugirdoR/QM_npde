# Interleaved nonlinear phases in Droplet density estimation

**The second phase opens new correlation channels. The tested circuit still loses to independently tuned dephasing and random bit swaps in average Hellinger accuracy.** A fixed number of these stages admits an exact, linear-time classical sampler per observation pair. Strong, growing-depth circuits defeated small tensor-network approximations on selected inputs, but the settings that gave the best density fits were much easier to approximate.

![Entanglement and paired Hellinger differences](interleaved_transport.png)

## 1. The interaction

Encode two independent draws from the empirical training distribution into registers A and B. On the unit cube in $d$ dimensions, use $b$ binary digits for each coordinate, $m=db$ bits per row and $D=2^m$ cells. Arrange the $2m$ qubits on an open chain as

$$
A_{p(0)},B_{p(0)},A_{p(1)},B_{p(1)},\ldots,
\qquad p(j)=(j\bmod d)b+\lfloor j/d\rfloor .
$$

Thus edge $i$ with even index exchanges the same bit between observations. An odd edge transports an excitation between coordinates. Define the adjacent generators and interaction energy, in units with $\hbar=1$, by

$$
H_i=i\left(|10\rangle\langle01|-|01\rangle\langle10|\right)_{i,i+1},
\quad n_i=|1\rangle\langle1|_i,
\quad E=\sum_{i=0}^{2m-2}n_i n_{i+1}.
$$

Each stage uses an even exchange layer followed by an odd one. Let $V_r$ be their product in that time order. The chosen layer angles are

$$
\theta_{ri}=(-1)^{r\,\mathbf1_{i\ {\rm even}}}
a\,2^{-u\lfloor i/(2d)\rfloor}
\left[1+0.35\sin((2r+(i\bmod2))(i+1))\right].
$$

The elementary rotation is $\exp(-i\theta_{ri} H_i)$. Apply the nonlinear occupation phase $P=\exp(i\phi E)$ and reverse that stage's exchange network. With stage zero first, the whole circuit is

$$
U=U_{K-1}\cdots U_0,\qquad U_r=V_r^\dagger P V_r,
\qquad \phi\in\{\pi,\pi/2\}.
$$

All terms conserve total excitation. Only the exchanges transfer population. The phase comes from a two-site interaction, quartic in fermion operators. Evolution remains linear in the quantum state. If every $V_r$ were identical, adjacent inverses would cancel and the product would collapse to $V^\dagger P^K V$. Stage-dependent signs and angles leave a nontrivial rotation $V_{r+1}V_r^\dagger$ between phases.

For two stages and a joint final state $w=(y,v)$ the measured paths are explicit,

$$
\langle w|U_1 U_0|x,x'\rangle=
\sum_{z,t} (V_1)_{tw}^{*}
e^{i\phi E(t)}(V_1 V_0^\dagger)_{tz}
e^{i\phi E(z)}(V_0)_{z,(x,x')}.
$$

The two occupation phases affect the same amplitude. Reversing the stages changed the A distribution by total variation 0.165120 for $d=m=2$, $x=x'=1$, $a=0.65$, $u=0$ and $\phi=\pi$. The A label 2 had probability 0.765011 coherently, 0.361565 with only the interstage coherence erased, 0.319949 with dephasing at the two phase layers and 0.232765 with full dephasing. For two independent observations from $(\delta_0+\delta_3)/2$, the coherent and interstage-dephased outputs still differed by total variation 0.158214 after averaging all four input pairs.

### What ignorance minimization determines

For empirical cell probabilities $p$, the active distribution, estimated mass and density are

$$
Q_y(p)=\sum_{x,x'}p_xp_{x'}\sum_v |\langle y,v|U|x,x'\rangle|^2,\quad
q=(1-\lambda)p+\lambda Q(p),\quad
\widehat f(t)=Dq_{x(t)}.
$$

Under finite sampling replace $Q$ by $C/S$ where $C$ counts all $S$ visible A outcomes. Observations are selected by independent classical row indices with replacement. Duplicate pairs count. B is left unread. Fresh random phase masks implement dephasing in expectation. Pair choices, masks and all gates can be fixed before measurement. There is no measurement feedback, postselection, amplitude tomography or coherent training-data oracle.

Use $H^2=1-\int\sqrt{f\widehat f}$ and the square-root ignorance loss $\mathcal I=4H^2$. With $w_i=\sqrt D\int_{\mathrm{cell}\,i}\sqrt f$ and $\delta=Q-p$,

$$
\mathcal I(\lambda)=4\left(1-\sum_i w_i\sqrt{p_i+\lambda\delta_i}\right),
\qquad
\mathcal I''(\lambda)=\sum_i\frac{w_i\delta_i^2}{(p_i+\lambda\delta_i)^{3/2}}\ge0.
$$

The second derivative holds in the positive interior, with constant zero cells omitted. We minimized development-set mean ignorance by bisection and endpoint checks for each candidate, including for simulated shot frequencies. The hardware topology, pulse schedule and grid are design choices. Ignorance minimization selects the settings within this family. It does not uniquely derive the interaction. All settings were frozen before scoring the corresponding test cohort.

## 2. Hellinger accuracy and runtime

The study used 144 development datasets and 432 distinct held-out datasets, with some observations reused across resolutions. The ordinary families contain a curved ridge, periodic chain, beta mixture, six-coordinate interaction, random blocks and a bent beta chain. The signed families have high-order binary interactions in 4, 6 or 12 dimensions. The estimators see only finite training observations at test time. Scores compare to the generating density, including within-cell approximation error. The integration uses exact cell weights for piecewise-constant cases, Fourier integration for the six-way model and eight scrambled Sobol calculations for the remaining smooth cases. Hellinger distance is invariant to an invertible change of variables applied to both densities. The chosen grid and the exchange circuit are coordinate dependent.

### Main comparison on 4,096 cells

The main 24-qubit comparison used $K=2$ against a separately fitted $K=1$ circuit, three dephasing comparisons, and randomized pair estimators. All fitted alternatives had the same training rows and, for pair methods, the same 65,536 ordered pairs per fit. The dephased control replaces each exchange by a swap with probability $\sin^2\theta_{ri}$. Interstage dephasing retains coherent interference inside both stages. Random crossover copies individual bits of the other row with independently calibrated scale-dependent probabilities. The randomized chain walk uses independently selected probabilities on even and odd edges in one forward and reverse pass. The pilot and spectral estimators use the same raw observations with no need for pair sampling.

Sixty ordinary development datasets from the original development split were used at this resolution. The grid compared the two phases, five amplitudes, two scale exponents, and separately calibrated stochastic rules. Validation used 65,536 simulated draws for every candidate. The table shows the selected coherent settings.

| Observations | Stages | Phase | $a$ | $u$ | Active weight |
|---:|---:|---:|---:|---:|---:|
| 256 | 2 | $\pi$ | 0.48 | 1 | 0.961026 |
| 4,096 | 2 | $\pi$ | 0.18 | 1 | 0.947986 |
| 65,536 | 2 | $\pi$ | 0.18 | 0 | 0.013496 |

The primary test included 240 ordinary datasets, five families by three observation counts by 16 repetitions. The curved ridge uses a different resolution and appears in the compact comparison. Mean $H$ and median CPU time are both better when smaller.

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Two coherent stages | 0.306629 | 631.13 |
| One coherent stage | 0.307275 | 67.16 |
| Dephase only between stages | 0.308251 | 128.67 |
| Full dephasing with coherent parameters | 0.302684 | 24.17 |
| Separately tuned full dephasing | 0.302328 | 23.87 |
| Independent random bit swaps | 0.301017 | 3.59 |
| Random chain transport | 0.320449 | 21.54 |
| Local interference approximation | 0.310329 | 9.11 |
| Classical validation pilot | 0.246161 | 1.89 |
| Classical spectral shrinkage | 0.245013 | 10.56 |
| Unsmoothed histogram | 0.478787 | 0.06 |

**Interstage interference measurably helped against a restricted control.** Its paired mean $H$ difference against dephasing only between stages was $-0.001623$ with 95% interval $[-0.001806,-0.001440]$. Against one stage the difference was $-0.000646$ with interval $[-0.000870,-0.000423]$. These gains depend on the loss aggregation. Mean $4H^2$ favored the one-stage rule, and the interstage comparison for that loss included zero.

**The stronger controls reversed the result.** Relative to independently calibrated full dephasing the coherent excess was $+0.004300$ with interval $[0.004078,0.004522]$. Relative to random bit swaps it was $+0.005612$ with interval $[0.005346,0.005877]$. Both controls also won on mean $4H^2$. Full dephasing had lower mean $H$ in all five families. Random bit swaps won four family means. The coherent rule beat swaps by 0.001225 in the six-way family, where full dephasing still beat coherence by 0.003334. The coherent rule beat the random chain walk by 0.013821 on average.

| Training rows | Coherent | Only interstage dephasing | Tuned full dephasing | Random bit swaps |
|---:|---:|---:|---:|---:|
| 256 | 0.399187 | 0.401039 | 0.387123 | 0.395510 |
| 4,096 | 0.305568 | 0.308536 | 0.304741 | 0.292441 |
| 65,536 | 0.215131 | 0.215179 | 0.215121 | 0.215100 |

On 48 additional signed 12-dimensional datasets the two-stage result was 0.248838, versus 0.248775 for full dephasing, 0.244965 for bit swaps, 0.240589 for one coherent stage and 0.147240 for spectral shrinkage. The paired difference against full dephasing included zero. In a shot-budget sensitivity check on the ordinary data, using only the first 4,096 draws without retuning gave 0.406347 for coherence, 0.413055 for tuned dephasing and 0.389708 for bit swaps. With 65,536 shots and the empirical bypass removed without retuning, the corresponding errors were 0.350082, 0.343312 and 0.333440.

Intervals are paired within family and sample-size strata, with equal stratum weights and a Satterthwaite correction. They are pointwise, conditional on the fitted settings, chosen families and integration weights. There is no multiplicity correction. These experiments cannot establish a universal ranking over all densities.

### Compact grids with growing phase count

Here every ordered input pair and its entire output distribution were integrated exactly. The grids had 16 or 64 cells. The search compared $K=1,2,3,m$ on separate development draws and selected $K=m$ among the multistage candidates for both 256 and 4,096 observations. For 256 rows it selected $a=0.18,u=1,\phi=\pi/2,\lambda=1$. For 4,096 rows it selected $a=0.10,u=0,\phi=\pi/2,\lambda=0.050642$. At 65,536 observations the selected weight was zero. The large-grid experiment did not test $K=m$ for full density fits.

| Exact mean H | Ordinary, 288 datasets | Signed 4D and 6D, 96 datasets |
|---|---:|---:|
| Selected multistage | 0.329593 | 0.058625 |
| Single stage | 0.329588 | 0.055870 |
| Only interstage dephasing, matched | 0.332381 | 0.080843 |
| Only phase-layer dephasing, matched | 0.336743 | 0.102198 |
| Full dephasing, matched | 0.336887 | 0.101113 |
| Full dephasing, independently fitted | 0.329384 | 0.059371 |
| Independent bit swaps | 0.329474 | 0.056539 |
| Random chain transport | 0.329267 | 0.055194 |
| Local interference approximation | 0.329537 | 0.060131 |
| Classical spectral shrinkage | 0.327826 | 0.049005 |
| Strong coherent circuit, $K=m$, no bypass | 0.420015 | 0.292523 |

The signed distributions show a substantial benefit over erasing coherence at fixed parameters. It shrinks sharply when dephasing is independently calibrated. The signed mean difference to calibrated full dephasing was $-0.000746$ with interval $[-0.001520,0.000028]$. Both randomized bit swaps and the chain walk were more accurate on that cohort. With 65,536 draws the selected coherent scores were 0.329655 and 0.058614. The numerical record also includes a separate compact calibration with $\lambda=1$.

## 3. Simulation and the newly accessible correlations

**The single-phase degree bound really breaks.** A product of $k$ measured occupations remains a sum of products of $k$ creation and $k$ annihilation operators under each free exchange network. Passing one such product backwards through the phase can introduce at most $4k$ neighboring spectator occupations. Iterating gives a bound of $5^K k$ on the multilinear input degree. Locality and total parity often tighten this bound. On six binary coordinates at $a=0.8$, $u=0$, $\phi=\pi$, enumerating all 4,096 two-row words gave maximum one-bit degrees 5, 10 and 11 at $K=1,2,3$. The maximum absolute degree-ten coefficient at two stages was 0.0900.

For independent draws from $p_\eta(x)=2^{-6}(1+\eta(-1)^{|x|})$, every proper marginal is uniform. At two stages, the visible bit A4 moved from $1/2$ to $1/2-0.000138232\eta$. At three stages A3 moved to $1/2-0.000623442\eta$. The high-order effect survives averaging over independent inputs. Its sign and location are misleading for estimating these balanced marginals. Both shifts at $|\eta|=1$ are below one standard error for a raw bit measured 65,536 times. This one-bit observation does not bound joint inference.

**The full output remains easy to sample at two stages.** Group corresponding A and B bits as sites of dimension four. Each stage has two layers crossing the boundaries of these sites. The diagonal phases on odd edges can be combined with the adjacent exchanges, while even phases act inside a site. On a left-to-right sweep, the next output pair can be finalized once at most $2K$ further pairs have been loaded. Its two bits may then be sampled jointly and its B bit ignored. This is internal conditioning in the classical simulation. All physical gates are fixed.

The required window holds at most $4^{2K+1}$ amplitudes and costs $O(mK4^{2K+1})$ arithmetic per pair. At $K=2$ this is 1,024 amplitudes for any row length, and for $K=O(\log m)$ the cost is polynomial. The bound concerns a single Born draw. A full table still requires allocating $D$ entries. In addition, a classical local swap approximation matches all one-hop probabilities through second order in the drive, with fourth-order error at fixed grid and depth. IP_THEORY.md gives its rates, numerical checks and the degree calculation.

**Growing depth can defeat a small tensor network.** The following distances compare approximate simulations with the ideal measured law for the same pair. They measure emulation error, separately from the preceding density-estimation scores. For inputs 0 and 1,023 on 20 qubits with $a=0.8,u=0,\phi=\pi$, the central cut has at most 1,024 Schmidt terms.

| Phase stages | Terms for 99.9% weight | H error at MPS bond 32 | H error using matched dephasing |
|---:|---:|---:|---:|
| 1 | 8 | below $10^{-13}$ | 0.219081 |
| 2 | 41 | 0.020479 | 0.212056 |
| 10 | 829 | 0.217876 | 0.051115 |
| 20 | 883 | 0.227908 | 0.043802 |

At 20 stages the matched stochastic approximation was closer to the measured law than this truncated matrix product state. Large entanglement across a cut alone cannot establish hardness of sampling the marginal.

In a pool of 32 four-variable chain pairs with two bits per coordinate and $K=m=8$, the compact 256-observation settings had median central rank 2 for 99.9% weight. The pooled visible-law H error was $6.55\times10^{-6}$ at bond 16 and $3.62\times10^{-8}$ at bond 32. At the same phase, scale attenuation and depth, increasing only $a$ to 0.8 gave median rank 38.5 and bond-32 error 0.00668. These are small conditional studies. Additional truncation bounds for 64 qubits were tight on some four-variable pairs and loose on growing-dimensional binary examples. They leave the cost at $K=m$ open. See IP_RANK.md in the archive.

## 4. A statistical obstruction that does not depend on simulation hardness

Even a complicated unitary on two classical observations gives a quadratic population map $Q(p)$ once a visible histogram is requested. Near the uniform law its first-order response is a matrix $B$ acting on $h=D-1$ orthonormal nonconstant density modes, including the empirical bypass. Take fixed $D$, training size $n$ and local perturbations of order $1/\sqrt n$ whose mode coefficients have mean zero and covariance $\tau^2 I_h$. Suppose $n/S\to\rho$ for independent measurement shots and a fixed weight $\lambda$. Averaging over the perturbations, training data and measurement outcomes yields

$$
\lim 8n\,\mathbb E H^2
=\frac{h\tau^2}{1+\tau^2}
+(1+\tau^2)\left\|B-\frac{\tau^2}{1+\tau^2}I_h\right\|_F^2
+\rho\lambda^2 h.
$$

The first term alone is attainable by mixing the empirical histogram with uniform using empirical weight $\tau^2/(1+\tau^2)$. This assumes a specified local signal scale. Every fixed pair circuit in this experiment has at least that averaged leading squared Hellinger risk. The last term quantifies the extra cost of reporting a measured histogram. The result concerns fixed grids and isotropic local alternatives. It gives no general ordering for mean $H$, other readout schemes or structured densities.

A separate diagnostic held the compact 256-observation controls fixed and sampled 1,024 directions on a 64-cell grid with $\tau=1$. At $n=65{,}536$, the coherent prediction was $8n\,\mathbb E H^2=38.63$ without shot noise and 101.63 at $S=n$. The measured values were 38.51 and 101.36. The actual mean H changed from 0.008535 to 0.013850, reversing its ranking against bit swaps at 0.009378 and 0.009861. The half-uniform estimator reached 0.007721. The [derivation and numerical comparison](IP_RISK.md) explain why this reversal occurs.

## 5. Execution and reproducibility

All timings are single-thread **CPU measurements** on an Intel Core i9-14900HX running Linux, Python 3.12.3 and NumPy 1.26.4. Each fit starts with raw observations, prepares a normalized law and returns 1,024 point queries. Timing excludes development tuning, generating observations, loading native libraries and true-density scoring. We randomized method order, warmed up once and took the median of three repeats for each dataset, then the median over datasets. The main timing subset included 30 datasets, two per family and sample size. The compact subset used 18, one per family and size. No quantum processor was run or timed.

The two-stage simulation took about 176 times as long as direct random bit swaps on the main comparison. On compact grids, precomputing a conditional probability table with $D^3$ entries made sampling fast. At 256 observations the median compact fit from scratch took 72.04 ms for coherent transport, 12.84 ms for full dephasing and 1.67 ms for random crossover. At 65,536 observations the compact fitted weights had gone to zero, so those fits just returned empirical frequencies.

At 12 address bits the selected two-stage programs have 24 qubits, 414 two-qubit gates per shot in the direct OpenQASM decomposition, or 366 after merging coherent even-layer boundaries before routing. The unmerged count is 27,131,904 two-qubit operations for 65,536 shots. To equal the 3.59 ms random-swap median at this shot count, an entire physical system would have to sustain about 18.3 million completed independent pairs per second, even if classical input and query overhead were free. This rate is the break-even requirement. Device performance remains unmeasured. Matching that time would still leave the Hellinger deficit.

Verification includes 86 small OpenQASM examples checked by independent primitive-gate and sector simulators, 15 additional fitted compact programs and three 24-qubit example schedules checked for source and gate counts. The largest small-fixture discrepancy was below $4.89\times10^{-15}$. The streaming sampler agreed on 35,456 joint probabilities from small instances to within $9\times10^{-16}$, including normalization. A separate 24-qubit three-excitation calculation checked 2,024 possible outputs at each of two phases, also to within $9\times10^{-16}$. These are ideal simulations. Device noise, native gate compilation, data transfer, routing, reset and readout latency are unmeasured.

The archive includes a quick verification script, full regeneration commands, all fitted settings, per-dataset scores and timing records, a queryable estimator, the OpenQASM compiler and three technical supplements. The evidence supports a physical interference mechanism and a limited accuracy benefit relative to erasing only the coherence between stages. It does not support a joint speed and accuracy advantage over the strongest tested controls.
