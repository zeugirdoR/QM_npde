# Can higher-order interference improve a Droplet density estimate?

**A controlled interference signal improved the estimate relative to scrambling its signs. The improvement was smaller than the damage caused by the added gates.** A second circuit canceled all first- and second-order amplitude changes. Its fitted output was almost indistinguishable in statistical risk from a classical expansion. Neither experiment demonstrated an advantage in both Hellinger distance and runtime.

The calculations use ideal circuit simulation, independent classical observations and a queryable histogram. No device time is reported. All choices of pulse sequence or randomization are made before measurement. Every measurement counts.

![Effects of the three-sweep interaction relative to three controls](higher_order_droplets.png)

## 1. Deriving an interaction from the loss

The Droplet ignorance used here is

$$
I(f:q)=2\int (\sqrt f-\sqrt{\hat f_q})^2=4H^2(f,\hat f_q).
$$

There are $D=2^m$ equal cells on the unit cube, with height $Dq_i$ on cell $C_i$. Write $w_i=\sqrt D\int_{C_i}\sqrt f$. Then $I=4(1-\sum_i w_i\sqrt{q_i})$. The continuous score includes within-cell error. Mean ignorance and mean Hellinger distance need separate evaluation because the squaring occurs before averaging.

Let $q_e$ be a sign-averaged output and let $d$ be the interference response, half the difference between the positive and negative ensembles. Use the physical mixture $q_\lambda=q_e+\lambda d$, $-1\le\lambda\le1$. Since $q_e\pm d$ are probability laws, this requires no negative event weights. The interference coefficient is set by the loss. For development instances $r$,

$$
\begin{aligned}
\mathcal I'(\lambda)&=-2\,\operatorname{mean}_r\sum_i
 \frac{w_{ri}d_{ri}}{\sqrt{q_{e,ri}+\lambda d_{ri}}},\\
\mathcal I''(\lambda)&=\operatorname{mean}_r\sum_i
 \frac{w_{ri}d_{ri}^2}{(q_{e,ri}+\lambda d_{ri})^{3/2}}\ge0 .
\end{aligned}
$$

Take one-sided limits at endpoints and omit cells with identically zero mass. A nonnegative left-end derivative selects $-1$, a nonpositive right-end derivative selects $+1$, otherwise bisection finds a zero. In a flat direction either endpoint or zero is equivalent. This is a global minimum over the **sign mixture at a fixed magnitude**. The ordering and generator family are design choices. Magnitude is optimized on a finite grid.

True densities are available on the synthetic development problems. The training calculation was performed offline, with fixed settings then used on independent datasets. This does not give a device access to the unknown density, or an autonomous rule for optimizing an unknown population loss on a new dataset.

### Shared launch and readout

I retained the previous Droplet estimator through its address rotation. In each of eight splits, seven blocks give the pilot root $r$ and the remaining block the empirical root $b$. The original signed exchanges move amplitude from $|r,b\rangle$ into tangent directions paired with $r$. Four passes use total time 1.55, spectral tilt .93 and ridge factor .01. The pilot-dependent Haar transform sends $r$ to the first address. The earlier memory uses emission and return angle pairs $(.35,1.2)$ and $(-.075,1.7)$, the graph signs and the address rotation $U(.015)$. Denote the resulting joint amplitude by $x$. The implementation starts at interleaved.Joint in the included code.

For a new unitary $V$, the predicted mass is

$$
q_i(V)=\sum_j |[(F^T\otimes I)Vx]_{ij}|^2 .
$$

Average the eight laws equally. The **off** control uses $V=I$ with the whole launch and readout intact. In particular, off is also the exact expansion of the echo through second order. A is measured and B is summed out. The model can be queried anywhere on the grid.

### The two primitive sweeps

On each matched pair define the real skew generator

$$
A_i=|10\rangle\langle 01|-|01\rangle\langle 10|,\qquad H_i=iA_i.
$$

It rotates the odd-excitation pair while leaving the other two labels fixed. For the shifted sweep let $j=(i+1)\bmod m$ and let $B_i$ be the same generator on $(A_j,B_i)$ multiplied by $X$ on register B's bit $j$. This notation uses $A_i,B_i$ for generators when they appear in operator products. A transfer flips the spectator. Two CNOTs from A bit $j$ to B bit $j$, surrounding the shifted exchange, implement it. Use $m\ge2$.

Write $P(t)=\prod_i e^{tA_i}$ and $S(t)=\prod_i e^{tB_i}$ with gates applied in increasing index order. The aligned generators commute. The shifted ones overlap. Inverting $S$ reverses gate order as well as angle signs.

## 2. Two ways to obtain higher-order response

### A. An echo with no linear or quadratic response

Let $A=\sum_i A_i$, $B=\sum_i B_i$. In ordinary matrix order, with the rightmost operation acting first, set

$$
W=P S P^{-1} S^{-1},\qquad
E=W P W^{-1}P^{-1}.
$$

All factors use the same signed magnitude $t$. The first group commutator gives $W=I+t^2[A,B]+O(t^3)$. Commuting it once more with $P$ gives

$$
\boxed{E(t)=I+t^3 K+t^4 L+O(t^5),\qquad K=[[A,B],A].}
$$

For $D_S=\tfrac12\sum_{j>i}[B_j,B_i]$, the ordered shifted sweep obeys $\log S=tB+t^2D_S+O(t^3)$. The next term is

$$
L=\tfrac12[2A+B,K]+[[A,D_S],A].
$$

The second summand matters because $S$ is ordered. The code independently differentiated every primitive gate through order four. Across 40 randomized joint states the largest discrepancy in the first two coefficients was $1.56\times10^{-15}$, in the cubic coefficient $3.84\times10^{-15}$ and in the quartic coefficient $1.29\times10^{-14}$.

With $T=F^T\otimes I$, the leading probability response is $g_i=2\operatorname{Re}\sum_j (Tx)_{ij}^*(TKx)_{ij}$. On positive cells its contribution to ignorance is $-2t^3\sum_i w_i g_i/\sqrt{q_i(I)}$. The sign determines local descent. The finite-angle calculation above also includes the higher orders. Mixing $E(t)$ and $E(-t)$ equally removes odd powers, including the leading cubic response. A separate inverse mixture averages $E(t)$ and $E(t)^{-1}$.

### B. An exact three-sweep interference contrast

Apply $P(s_1t), S(s_2t), P(s_3t)$ chronologically. For $s_i=\pm1$ choose the signs before the run with

$$
\Pr(s)=\frac{1+\lambda s_1s_2s_3}{8}.
$$

Every single sign and pair of signs has the same marginal distribution at every $\lambda$. Each transfer contributes one sine, so a path receives a sign determined by the parity of the number of transfers in each sweep. If $Y_r$ groups output amplitudes by those three parity bits,

$$
q_e(i)=\sum_{r,j}|Y_r(i,j)|^2,\qquad
d_i=\operatorname{Re}\sum_{r,j}Y_r(i,j)^*Y_{r\oplus111}(i,j).
$$

Only paths of opposite parity in **all three sweeps** enter $d$. This is a third-order response of ordinary pairwise quantum interference under the Born rule. It does not require three-way correlations in the underlying population.

With $\mathcal L_A(\rho)=[A,\rho]$ and $\mathcal M$ the readout map,

$$
d=t^3\mathcal M\mathcal L_A\mathcal L_B\mathcal L_A(\rho)+O(t^5).
$$

The contrast has no lower-order terms or quartic term. The background still has a quadratic term. Thus isolating the contrast in a comparison does not cancel the common quadratic change in the physical estimator. HO_STRUCTURE.md in the archive gives the exact channel, a nonzero analytic witness, a remaining B-parity symmetry and finite-angle error bounds.

## 3. Classical and dephased controls

For the echo the two classical amplitude approximations are the normalized vectors

$$
x_3\propto x+t^3Kx,\qquad
x_4\propto x+t^3Kx+t^4Lx.
$$

Both undergo the identical readout. The cubic operator is local even though the exact echo has ten sweeps. Specifically,

$$
K=\sum_i [[A_i+A_{i+1},B_i],A_i+A_{i+1}].
$$

Generators outside the two touched sites commute with the inner terms. Each summand is a 16 by 16 skew matrix with 20 nonzero entries and norm five. The dense action costs $O(mD^2)$ time. A sparse version keeps the full reference row and excited B columns of Hamming weight at most two. Each term changes one A bit and either zero or two adjacent B bits. After the common seed this requires $O(Dm^3)$ memory and $O(Dm^4)$ work using the supplied implementation.

For omitted input probability $\rho_{\rm miss}$, let $a=\min(1,(1+25m^2t^6)\rho_{\rm miss})$. Skew symmetry gives $\|(I+t^3K)x\|\ge\|x\|$ and $\|I+t^3K\|^2\le1+25m^2t^6$. Projection onto the retained output line bounds normalized Hellinger error by $\sqrt{1-\sqrt{1-a}}$. This bounds compression relative to the dense cubic model only. The mean measured distance between those models on the ordinary main data was $3.05\times10^{-6}$.

For the three-sweep experiment I compared the full prediction with second- and third-degree probability expansions. Negative entries are clipped and the result normalized. A more targeted diagnostic holds the exact background fixed and replaces only $d$ by its cubic term. **This diagnostic still pays for the exact background.** It isolates the fifth and higher odd terms. It is not a claim of efficient end-to-end simulation. No clipping was needed for this diagnostic in either cohort.

Full dephasing removes incoming joint coherences just before the added sequence and after every primitive exchange. It propagates populations with transfer probability $\sin^2t$ and uses the squared entries of the final transform. Its zero-angle version still removes incoming coherence. Uniform-sign averaging is the more selective interference control. I also included full-data classical spectral shrinkage and a quadratic density correction.

## 4. Development and held-out tests

The search used 96 separate ordinary development datasets. At each of 25 magnitudes between zero and .60 radians I evaluated both signs and optimized their continuous mixture. The discrete endpoint search supplied the frozen test settings. The continuous calculation confirmed the same minima. Settings are shared across families, dimensions and sample sizes.

| Development choice | Signed angle | Mean ignorance | Change vs off |
|---|---:|---:|---:|
| Off | 0 | 0.4006759031 | 0 |
| Echo, lowest ignorance | −.09 | 0.4006757770 | −0.0000001261 |
| Echo, largest gain over sign averaging subject to beating or tying off | −.10 | 0.4006757946 | −0.0000001085 |
| Echo, largest gain over sign averaging without that constraint | +.60 | 0.4085489655 | +0.0078730624 |
| Three sweeps, lowest ignorance | 0 | 0.4006759031 | 0 |
| Three sweeps, largest gain over uniform signs | −.18 | 0.4072896777 | +0.0066137746 |

A negative sign for the three sweeps means the product of the three signs is negative. The optimal sign bias was $-1$ for the fitted echo and the nonzero three-sweep diagnostic. The tuned classical cubic used −.07, the fourth-order approximation −.09, the sign-randomized echo magnitude .06 and the fully dephased estimator zero. The three-sweep second- and third-order approximations also chose zero. The active .18-radian setting tests a mechanism and was never the best estimator by development loss.

Two disjoint cohorts each had 384 independent datasets with 24 repetitions per family at each of 4,096 and 65,536 observations. Each cohort had 288 ordinary datasets and 96 higher-order stress tests. The ordinary cases were a two-dimensional curved ridge, four-dimensional chain, beta mixture and bent conditional densities, a six-dimensional joint periodic density and three-dimensional blocks. Their grids used 256, 256, 256, 256, 64 and 512 cells respectively. The stress tests used sign interactions in four or eight dimensions, with 16 or 256 cells. These are familiar synthetic families with fresh seeds. They do not establish a result for all multivariate densities.

All methods use the same rows and resolution within a comparison. Scoring uses analytic or precomputed root integrals. The ordinary main integration standard error of the echo-minus-off difference was about $6.4\times10^{-11}$. Each dataset is a single unit, regardless of the number of folds or shots. Means weight family and sample-size combinations equally. Intervals use paired differences within those combinations and Welch–Satterthwaite degrees of freedom. They are pointwise 95% intervals without multiplicity adjustment. The residual-only comparison was an additional diagnostic after examining the main results.

### Population Hellinger distance

| Estimate | Ordinary main | Ordinary repeat | Stress main | Stress repeat |
|---|---:|---:|---:|---:|
| Off, also echo through second order | 0.246021855 | 0.246004931 | 0.016587189 | 0.016523191 |
| Fitted echo | 0.246021972 | 0.246004982 | 0.016587431 | 0.016523487 |
| Sign-randomized echo at .09 | 0.246021874 | 0.246004913 | 0.016587087 | 0.016523221 |
| Echo mixed with inverse | 0.246021885 | 0.246004941 | 0.016587116 | 0.016523143 |
| Fully dephased echo at .09 | 0.251864558 | 0.251937230 | 0.021032518 | 0.021092651 |
| Fully dephased, separately tuned | 0.246001212 | 0.245995559 | 0.016031910 | 0.016191272 |
| Classical cubic, separately tuned | 0.246021908 | 0.246004965 | 0.016587330 | 0.016523303 |
| Compressed tuned cubic | 0.246021937 | 0.246004988 | 0.016587424 | 0.016523329 |
| Classical quartic | 0.246021977 | 0.246004985 | 0.016587422 | 0.016523488 |
| Classical spectral shrinkage | 0.246406199 | 0.246318979 | 0.015471072 | 0.015946228 |
| Classical quadratic density correction | 0.246380889 | 0.246283684 | 0.017953725 | 0.018147912 |

The fitted echo clearly beats full dephasing at the same nonzero angle. In that control, the gate-by-gate random transfers destroy the cancellations of the echo. The advantage disappears when the dephased procedure chooses its own strength. On ordinary data the echo beats the two full-data classical baselines, but off already beats both by essentially the same margin. Spectral shrinkage is more accurate on the higher-order stress tests.

Here are the ordinary **echo minus control** paired differences, in millionths of H. Negative favors the echo.

| Control | Main | Repeat |
|---|---:|---:|
| Off | +0.117 [−0.174, 0.408] | +0.051 [−0.256, 0.359] |
| Tuned classical cubic | +0.064 [−0.087, 0.216] | +0.017 [−0.148, 0.183] |
| Quartic | −0.005 [−0.017, 0.006] | −0.003 [−0.016, 0.011] |
| Sign-randomized echo | +0.098 [−0.189, 0.385] | +0.069 [−0.215, 0.353] |

The corresponding changes in **mean ignorance versus off** were $-2.57\times10^{-9}$ [−1.47, 1.42] $\times10^{-7}$ and $-9.24\times10^{-8}$ [−2.36, 0.51] $\times10^{-7}$. Neither resolves a gain. Compared with the quartic approximation the fitted echo did reduce ordinary mean ignorance by about $1.94\times10^{-8}$ and $1.59\times10^{-8}$. This small effect did not give a resolved mean Hellinger advantage. The two loss summaries rank some near-ties differently.

### How much did the three-way term contribute?

| Three sweeps at .18 radians | Ordinary main | Ordinary repeat | Stress main | Stress repeat |
|---|---:|---:|---:|---:|
| Exact, negative sign product | 0.25206221 | 0.25213117 | 0.02138175 | 0.02130171 |
| Uniform signs | 0.25208261 | 0.25214682 | 0.02142265 | 0.02134271 |
| Gate-by-gate full dephasing | 0.25298811 | 0.25306996 | 0.02200659 | 0.02205478 |
| Whole probability law through degree two | 0.25640882 | 0.25648899 | 0.02573052 | 0.02560257 |
| Whole probability law through degree three | 0.25631895 | 0.25640590 | 0.02563412 | 0.02550320 |
| Exact even background and cubic contrast | 0.25205445 | 0.25212710 | 0.02136282 | 0.02127916 |

At the strong setting, the full model outperforms both naive Taylor expansions. They approximate the common background poorly. Holding that background fixed gives a different conclusion.

| Full law minus comparison, in millionths of H | Ordinary main | Ordinary repeat | Stress main | Stress repeat |
|---|---:|---:|---:|---:|
| Minus uniform signs | −20.39 | −15.64 | −40.90 | −41.00 |
| Minus same background with cubic contrast | +7.76 | +4.08 | +18.93 | +22.55 |
| Minus off | +6,040 | +6,126 | +4,795 | +4,779 |

For the first row, the ordinary 95% intervals are [−24.21, −16.57] and [−19.11, −12.18]. For the second, they are [4.90, 10.63] and [1.84, 6.31]. No interval in the figure crosses zero. In the ordinary main cohort, the common background increased H by 0.006061 relative to off. Interference recovered just 0.0000204, about **0.34%** of that increase. The same sign choice reduced mean ignorance relative to uniform signs by 0.00001439 and 0.00001281 in the two ordinary cohorts. Both were overshadowed by the overall increase in ignorance relative to off.

The stronger echo exhibits a similar pattern. At .60 radians, it improved ordinary mean H over its sign average by 0.000101 and 0.000113, yet increased H over off by 0.006688 and 0.006791. The development-constrained echo at −.10 showed no resolved H advantage over its sign average.

## 5. Runtime and readout

The reference benchmark fits from raw rows and evaluates 1,024 point queries. It uses one main dataset per family and sample size, a warm-up and three timed randomized-order repetitions with single-threaded numerical libraries. Times are medians of per-dataset medians on a shared CPU. The small differences between similar times should not be interpreted as reliable speedups.

| Implementation | Ordinary ms | Stress ms |
|---|---:|---:|
| Echo, exact CPU simulation | 59.16 | 46.08 |
| Off | 46.59 | 42.80 |
| Sign-randomized echo | 65.34 | 49.54 |
| Fully dephased echo | 59.95 | 46.65 |
| Separately tuned fully dephased | 49.16 | 42.99 |
| Dense cubic | 60.38 | 46.61 |
| Compressed cubic | 52.28 | 45.58 |
| Quartic | 89.09 | 59.74 |
| Three sweeps, negative product | 61.94 | 47.52 |
| Three sweeps, uniform signs | 71.11 | 51.56 |
| Three sweeps, fully dephased | 54.19 | 44.20 |
| Three sweeps, Taylor degree two | 62.91 | 46.71 |
| Three sweeps, Taylor degree three | 68.67 | 49.14 |
| Classical spectral shrinkage | 3.43 | 3.39 |
| Classical quadratic correction | 3.15 | 3.03 |

The signed experiment did beat several direct implementations on both metrics on ordinary data, including the naive cubic expansion at .18. Its CPU simulator enumerates four sign choices versus eight for the uniform control. A physical implementation can choose a sign schedule once per shot for either law. That simulator timing difference gives no evidence for quantum acceleration. The residual-only replacement also needs the exact even background and was used for attribution, not as a fast baseline.

The host alone took 44.95 ms ordinary and 41.63 ms on stress tests to construct the input specifications, count 1,024 placeholder bit strings and answer queries. This excludes compilation, transmission, state preparation on hardware, execution, reset, and actual measurement. These costs are implementation-specific. There is no hardware speed measurement here.

### Finite sampling

Each budget is divided evenly across eight folds. I sampled five independent multinomial histograms per dataset and setting on the main cohort. Choosing the random signs independently before each shot gives exactly the mixture used by the multinomial simulation. These tests include measurement sampling and no device noise.

| Total shots | Echo, ordinary | Off, ordinary | Three sweeps, ordinary | Uniform signs, ordinary | Echo, stress |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.339855 | 0.340053 | 0.342231 | 0.342127 | 0.128751 |
| 16,384 | 0.257778 | 0.257838 | 0.262363 | 0.262471 | 0.033744 |
| 262,144 | 0.247250 | 0.247267 | 0.253063 | 0.253081 | 0.018708 |
| 1,048,576 | 0.246370 | 0.246373 | 0.252338 | 0.252357 | 0.017218 |
| 16,777,216 | 0.246045 | 0.246045 | 0.252082 | 0.252100 | 0.016627 |
| Exact | 0.246022 | 0.246022 | 0.252062 | 0.252083 | 0.016587 |

At the largest budget the three-sweep signal survived, with an ordinary difference from uniform signs of −18.44 [−23.28, −13.59] millionths of H. Off still did much better. The echo's own readout penalty of about 22.8 millionths exceeded the scale of its differences from the calibrated approximations. This result is for an explicit histogram, with no assertion about all possible quantum observables.

### Circuit checks

The full width is $2m+1$ qubits. The literal echo adds six aligned and four shifted sweeps, totaling $48m$ CX and $20m$ single-qubit rotations. The sign experiment adds $14m$ CX and $6m$ rotations. The inherited launch and loading dominate the count. Median literal CX count across all main ordinary folds for the echo was 332,873 per shot, before physical routing.

The separate circuit archive contains **32 OpenQASM programs**. Both seven-qubit demonstrations use 384 three-dimensional observations with two folds. The 14 echo programs include the selected angle −.09 and the 18 three-sweep programs include every sign combination at .18. Each active echo uses 1,535 CX and 1,290 rotations. Each active sign program uses 1,433 CX and 1,248 rotations. Both ideal marginals agreed with the benchmark simulator within $2.14\times10^{-14}$. The demonstration size and split differ from the accuracy evaluation.

## Conclusion

The three-way response is measurable in simulation and selectively beneficial. The most informative test was to preserve its background and change only the interference term. In these experiments the fifth and higher odd orders diminished the gain already provided by the cubic term. Canceling lower-order drift with the echo provided a much better estimate than the strongly driven sequence, but its accuracy was essentially reproduced by inexpensive local interactions in a classical expansion. There is no evidence here for a simultaneous runtime and Hellinger advantage, and no general impossibility result.
