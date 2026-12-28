# Three-sample Droplet phases and repeated butterfly exchanges

**The phase isolates agreement involving all three independent splits. Repeated exchanges produce genuine interference, but no joint speed and accuracy advantage emerged.** On 480 primary tests the 15-mode coherent rule gave mean Hellinger distance .244707 in 22.22 ms of CPU simulation. A deterministic classical average gave .244541 in 13.30 ms. A second experiment made the states much harder to compress across one cut while slightly worsening density estimation.

![Fresh 240-dataset test comparing state rank and paired changes in Hellinger distance](three_sample.png)

## 1. A phase that requires three samples

Divide the observations into three independent groups as evenly as possible. For a fixed nonconstant Walsh character $\chi_i(x)=(-1)^{i\cdot\operatorname{cell}(x)}$, with binary dot product, let
$$
 S_r=\sum_{x\in r}\chi_i(x),\qquad
 u_r=\frac{S_r}{\sqrt{S_r^2+n_r\tau^2}},\qquad
 \nu_r=\mathbb E_0[u_r^2].
$$
The subscript 0 means the balanced null. Its second moment $\nu_r$ is computed from $S_r=2K-n_r$ with $K\sim{\rm Binomial}(n_r,1/2)$ and needs no additional observations. In what follows $(a,b,c)=(u_1,u_2,u_3)$.

Pair agreement $f=(ab+bc+ca)/3$ is a bounded proxy for squared signal. A cubic phase $abc$ changes sign if we negate the Walsh character, even though the strength of that mode is unchanged. Multiplication by $(a+b+c)/3$ solves this problem but leaves pair contributions. Subtract those contributions to obtain
$$
 \boxed{T=\frac{ab(c^2-\nu_3)+bc(a^2-\nu_1)+ca(b^2-\nu_2)}{3}},
 \qquad \phi=\lambda T .
$$
This is the third-order part of $abc(a+b+c)/3$ in its Hoeffding decomposition under the product null. For any two splits, for example, $\mathbb E_0[T\mid a,b]=0$. The third split enters through its centered power or its signed estimate. The score is invariant under simultaneous sign reversal.

**A sensitivity cost.** For equal groups, set $m_1=\mathbb E_\mu u$ and $m_2=\mathbb E_\mu u^2$, where $\mu$ is the true character mean. Independence gives
$$
 \mathbb E_\mu f=m_1^2,\qquad \mathbb E_\mu T=m_1^2(m_2-\nu).
$$
At fixed group sizes $m_1=O(\mu)$ and $m_2-\nu=O(\mu^2)$. Pair agreement can respond at second order, whereas the three-way phase score starts at fourth order or higher. This extends to any jointly sign-invariant score of three split character samples with zero conditional mean given any two under the balanced null. Expand the likelihood ratio $\prod_{r,j}(1+\mu X_{rj})$ of the character signs. Every surviving term must touch all three groups, and odd powers vanish by sign symmetry. The earliest possible term is degree four.

At $n=4096$, $\tau=1$ and $\mu\sqrt{n/3}=.5$, finite-binomial summation gave mean pair agreement .07593 and mean three-way score .002848. At fixed $g=.12$, $\lambda=2.25$ and $\tau=1$, centering reduced the first-edge uniform-data RMS phase current from .02577 to .01782. The pair phase gave .05558. Rescaling a phase also changes these numbers. These statements apply to a **fixed** character or edge. Data-dependent selection, nonlinear readout and the population $f$ lie outside the fourth-order claim. See [the phase derivation and independent tests](TRI_PHASE.md).

## 2. A circuit with conserved evidence and no measurement feedback

The inputs are ordinary classical observations. Compute $f_i,T_i$ before executing any gates. A single qubit per active mode suffices to encode the pair population and three-way phase,
$$
 |\psi_i\rangle=R_z(\lambda T_i)R_y(\arccos f_i)|0\rangle,\qquad
 \langle Z_i\rangle=f_i,\qquad
 w_i=\langle X_i+iY_i\rangle=\sqrt{1-f_i^2}\,e^{i\lambda T_i}.
$$
This design deliberately supplies the same features to the classical controls. The write is a classical data encoding. No quantum acquisition of the three observations is assumed.

At layer $b$ couple addresses $i$ and $i+2^b$ whenever bit $b$ of $i$ is zero and the partner exists. Each sweep visits the address bits in ascending order. The state remains coherent through $R$ complete sweeps without reloading. Use
$$
 U_{ij}=\exp\{-i[g(X_iX_j+Y_iY_j)+dZ_iZ_j]/2\}.
$$
Overlapping edges generally do not commute. Each gate preserves $Z_i+Z_j$, hence all spectral sectors of total evidence $\sum_i(I+Z_i)/2$. The signed population current into $i$ equals
$$
 \Delta z_i=\sin^2g\,(z_j-z_i)
 +\sin g\cos g\,\langle Y_iX_j-X_iY_j\rangle,
 \qquad \Delta z_j=-\Delta z_i .
$$
On the first edge, the coherent term is $\sin g\cos g\,\sqrt{(1-f_i^2)(1-f_j^2)}\sin[\lambda(T_i-T_j)]$. It directs evidence toward the larger three-sample score over the tested phase range. This first-edge relation does not guarantee lower density loss.

Measure all active wires in Z at the end. Average every bit sign across 64 complete shots. There are no intermediate measurements, accepted subsets, adaptive gates, amplitude reconstruction or tomography. The 15-qubit circuit has 28 edges per sweep and 504 CX gates before routing at the selected three sweeps. A real device would also incur reset, routing, measurement, transfer and noise costs. Only CPUs were used.

### How the output becomes a density

The loss is $I(p,q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q)$. Orthonormal Walsh transformation preserves the root-vector error. This motivates shrinking uncertain coefficients. The phase, selection rule and circuit remain engineering choices.

Fit a classical pilot $p_0$ using an internal 75/25 training and validation split with Fourier, cosine, histogram and coarse-grid candidates plus optional root smoothing, then refit on all rows. Write $C=W\sqrt{p_0}$. For $M=4096$ density cells, let $m=M-1$. Set scores $z_i$ to the observed means for circuit sites. Inactive sites retain $f_i$. Project on the fixed gain budget
$$
 h=\arg\min_{0\le h_i\le1,\ \sum h_i=m\rho}\|h-\kappa z\|_2^2,\qquad
 h_i=\operatorname{clip}_{[0,1]}(\kappa z_i+t).
$$
Choose the common multiplier $t$ to satisfy the sum, set the constant gain to 1, then return $q_j=v_j^2/\sum_k v_k^2$ with $v=W^\top(h\odot C)$. The positive constant coefficient ensures normalization. The unit-cube density height is $Mq_j$. The density remains coordinate-dependent and grid size grows exponentially with resolution per dimension.

**Connected test.** Use the 15 nonconstant coefficients with largest $|C_i|$, in descending order. The other 4,080 scores are classical. This is a hybrid estimator.

**All-mode test.** Sort the 4,095 nonconstant modes by dyadic scale, number of active coordinates, then address. Run 511 independent eight-site circuits and one seven-site circuit. Each gets 64 shots, or 32,768 component executions. This covers all modes without connecting the tiles. It cannot establish hardness of a global 4,095-site butterfly.

## 3. Main experiment

There were 60 development datasets, then two disjoint 240-dataset test sets. Each set contained 16 draws per combination of five laws and three sample sizes. Laws were a 4D periodic chain, 4D beta mixture, 6D interaction with uniform proper marginals, 3D block density and 4D curved conditional beta law. Sample sizes were 256, 4,096 and 65,536. Another 48 datasets came from a separate 12D signed law. These are synthetic tests drawn from known families with fresh seeds.

Against continuous truth $p(x)$, compute $D_j=\sqrt M\int_{\text{cell }j}\sqrt{p(x)}\,dx$ and report ordinary $H=\sqrt{1-\sum_jD_j\sqrt{q_j}}$. Integration is exact on the block and signed laws, uses a converged Fourier expansion for the 6D interaction and eight scrambled Sobol quadratures for the remaining laws. Hellinger distance is invariant under a common invertible change of coordinates.

Each method and sample size minimizes development mean $4H^2$. The search used $\tau\in\{.5,1,2.5\}$, $g\in\{.12,.35\}$, $\lambda\in\{1,2.25\}$, $d=.74$, $R\in\{2,3\}$ for repeated circuits, $\rho\in\{.35,.5,.65,.8,.9,.975\}$ and $\kappa\in\{.125,.5,2,8\}$. Across all controls this was 8,568 choices per dataset. Test truth never enters a fit. The connected rule selected $R=3,\lambda=1,\kappa=.5$ for all sizes and $(\tau,g,\rho)=(1,.12,.65),(1,.35,.8),(2.5,.12,.8)$ respectively. The two-sweep candidate is also shown to expose finite calibration uncertainty.

**Controls.** Full dephasing applies random independent Z masks before every exchange layer. The corresponding full-word sampler uses a random swap with probability $\sin^2g$ at each edge. The partial control retains the first coherent sweep and dephases before every later layer. Dephasing only between sweeps is a different operation tested separately in the gate fixtures. Classical mixing computes the exact dephased means by averaging each pair with weights $\cos^2g,\sin^2g$. Applying the nonlinear decoder to means differs from averaging finite-shot fits. A classical local rule directly uses $f+\beta(a^2+b^2+c^2)/3+\eta T$, with $\beta\in\{-.5,.5,1,2\}$ and $\eta\in\{-1,1\}$. Pair-only and individual-feature variants are included.

| Method | Test 1 H | Test 2 H | Pooled H | CPU ms |
|---|---:|---:|---:|---:|
| Three-sample phase, three sweeps | .244231 | .245183 | .244707 | 22.22 |
| Two sweeps | .244220 | .245159 | .244690 | 19.03 |
| One sweep | .244258 | .245186 | .244722 | 15.60 |
| Two-sample-product phase $f$, averaged over pairs | .244324 | .245202 | .244763 | 20.87 |
| Phase set to zero | .244374 | .245391 | .244883 | 21.41 |
| Full dephasing | .244415 | .245156 | .244785 | 13.60 |
| Dephasing after first sweep | .244255 | .245201 | .244728 | 16.75 |
| Classical mixing | **.244094** | **.244987** | **.244541** | **13.30** |
| Classical local rule | .244165 | .245007 | .244586 | 13.29 |
| Pilot alone | .246379 | .247232 | .246806 | 8.11 |
| All modes in tiles, coherent | .244423 | .245355 | .244889 | 28.22 |
| All modes in tiles, fully dephased | .244258 | .245201 | .244730 | 23.30 |
| All modes in tiles, classical mixing | .244207 | .245129 | .244668 | 13.63 |

Timing used 30 balanced datasets. Each method ran a warmup and three timed repetitions in randomized method order. We report the median of dataset medians for fitting from observations plus 1,024 queries, using single-threaded numerical libraries and cached null constants. Training-grid search, synthetic draws, truth scoring, compilation and device access are excluded. These are implementation measurements. They do not estimate a QPU time.

### Paired tests

Differences subtract the comparator's H from the coherent estimator's H. Negative favors the circuit. Intervals are pointwise paired 95% intervals over 15 law-by-size strata using a Satterthwaite approximation. They are conditional on calibration and integration weights, unadjusted for the many exploratory comparisons. They do not support general minimax claims.

| Comparator | Difference | 95% interval |
|---|---:|---:|
| Full dephasing, independently tuned | −.000078 | [−.000243, +.000087] |
| Full dephasing, identical settings | +.000041 | [+.000002, +.000079] |
| One sweep, independently tuned | −.000015 | [−.000053, +.000023] |
| Zero phase, identical settings | −.000017 | [−.000045, +.000012] |
| Pair phase, identical settings | −.000017 | [−.000045, +.000011] |
| Classical local rule | +.000121 | [−.000037, +.000280] |
| Classical mixing | +.000166 | [+.000021, +.000312] |
| Tiled circuit minus tiled full dephasing | +.000160 | [+.000063, +.000256] |

The small average gain over separately tuned dephasing changed sign between test sets. Holding all other settings fixed favored dephasing. Tuning the zero-phase circuit separately also made its disadvantage look larger than at matched settings. In the 12D signed stress test, the connected rule and dephasing both gave .155364. A classical spectral rule gave .147488.

## 4. Is the interference hard to simulate?

A single ascending sweep connects sites from distinct earlier components at every matching. One can propagate each Bloch vector exactly. With $c_g=\cos g,s_g=\sin g$ and independent inputs, the update for site $i$ is
$$
 z'_i=c_g^2z_i+s_g^2z_j+c_gs_g\operatorname{Im}(w_iw_j^*),\qquad
 w'_i=c_gw_i(\cos d+iz_j\sin d)+s_gw_j(\sin d-iz_i\cos d).
$$
The symmetric formula updates $j$. On repeated sweeps this becomes an approximation because it drops correlations already created on the same address bits. It costs $O(Rb\log b)$ for a component of width $b$.

The exact simulation used a full complex state followed by sampling its joint Born law. The cost per component is $O(Rb\log b\,2^b)$ arithmetic and $O(2^b)$ storage, plus $O(2^b+Sb)$ for a cumulative table and $S$ shots. At 15 sites this is 32,768 amplitudes. With fixed width it is an efficient classical implementation of the **whole** estimator. Even width logarithmic in the explicit output size keeps this upper bound polynomial in that size. For arbitrary growing widths and repeated sweeps we have no hardness proof and no general fast exact sampling theorem.

**Direct test of inference accuracy.** At the connected circuit's own settings, decoding the exact means gave H = .24467458. Propagating only one-site states gave .24467537. Their paired mean difference was −.00000079 [−.00000522, +.00000364]. This agreement in average loss does not imply equality of the two output distributions.

For 120 balanced test cases the following diagnostics used the fitted connected inputs and varied the sweep count while keeping all other settings fixed. Rank is the median number of Schmidt terms needed to retain 99.9% squared norm across a balanced cut chosen by minimizing crossing gates with a deterministic tie break. The maximum is 128. Readout errors are mean over cases of RMS across the 15 sites. The 64-shot noise is the theoretical RMS from the exact site means, before decoding.

| Sweeps | Rank | One-site approximation error | 64-shot noise | H from exact means |
|---:|---:|---:|---:|---:|
| 1 | 2 | <.000001 | .04870 | .246402 |
| 2 | 3 | .00334 | .04898 | .246407 |
| 3 | 3 | .00679 | .04918 | .246424 |
| 4 | 3 | .01281 | .04934 | .246444 |

At three sweeps the median rank varied from 38.5 at 256 observations to 2 at 4,096 and 1 at 65,536. In the same order, the measured-mode means changed the density less and less. At 65,536 the single-site calculation and exact means gave identical fitted densities on all 40 cases in this subset. A fresh run using nested prefixes of 1,024 shots gave coherent H of .246478, .246465, .246436 and .246437 at 8, 64, 256 and 1,024 shots respectively. The matched dephased mean decoder scored .246401.

**Noise check.** On these actual selected modes the average RMS change in exact Z caused by switching on the three-way phase, compared with zero phase, was .01059. On matched uniform datasets redoing the entire mode selection it was .01112. The improvement in the fixed-address null calculation did not yield a clean separation on selected sites.

**Stress test.** Three synthetic probes per combination up to 18 sites tested single-, two- and four-site approximations. At width 15, $g=.12,\lambda=2.25$ and two sweeps, median rank was 125 of 128. The four-site approximation still had .299 total variation error on the full word distribution while its Z RMS error was .00289. This difference is central to the inference task. An approximate algorithm may fail to sample correctly and still return accurate density scores. The [classical simulation note](TRI_RANK.md) covers higher sweeps, the Hellinger bound and an explicit example with exponential rank but a trivial output sampler.

## 5. Follow-up on 240 fresh datasets

The first experiment suggested that the largest pilot modes were already near maximum gain. We locked the three-sweep parameters and tested a second input ranking on 240 additional independent datasets with the same law-by-size balance. No follow-up truth entered selection. Given the pre-exchange gain $h^0$ from the split agreement, rank by
$$
 |C_i|\,h_i^0(1-h_i^0)(1-f_i^2).
$$
This gives priority to pilot modes whose gains have room to move and whose qubits have transverse coherence. It is computed once, before the circuit. The same 15 selected sites were used in its matched controls.

| Statistic | Largest pilot modes | Modes with room to move |
|---|---:|---:|
| Initially at maximum gain | 82.8% | 10.9% |
| Median Schmidt terms for 99.9% | 3 | 120 |
| RMS error of single-site calculation | .00648 | .01142 |
| Theoretical RMS noise, 64 shots | .04880 | .11587 |
| Fits unchanged from the direct input within H of $10^{-12}$ | 155/240 | 14/240 |
| Mean H | .247424 | .247562 |
| CPU ms | 19.69 | 20.06 |

The selection change increased H by .000138 [+.000033, +.000242]. The high-rank circuit had H = .247562 versus .247494 with matched full dephasing, .247479 with the single-site calculation and .247355 for the classical local rule. Coherent minus local was +.000207 [+.000033, +.000380]. The latter ran in 12.62 ms. Follow-up timings used 15 balanced datasets with the same fit-and-query protocol. The mean error of the single-site readout was about one tenth of the 64-shot noise. With exact coherent means, H = .247484, only .00000478 above the single-site model, with an interval including zero.

The follow-up changed both the state and the modes being estimated. The experiment shows that high rank was **insufficient** for a useful advantage here. It does not establish that entanglement generally harms estimation.

## 6. Verification and materials

- [Seven-qubit demonstration](three_sample_demo.zip). The OpenQASM 2 circuit uses a 256-row three-dimensional example with seven modes, three sweeps, 162 CX gates and a standard-library counts decoder.
- [Fitted circuits](three_sample_circuits.zip). Three 15-qubit programs come from actual test inputs. All three have 504 CX gates. Their logical-law means were independently checked against the native simulator.
- The primitive verifier passed 56 synthetic circuits. Maximum amplitude discrepancy was below $2.9\times10^{-15}$. Charge-sector differences were below $9\times10^{-15}$. Exhaustive mask checks covered full, partial and sweep-boundary dephasing. The native sampler was also tested on 4.8 million small-circuit draws. Maximum empirical full-word total variation across those tests was .0161. The first-sweep single-site calculation agreed with exact means to within $9.4\times10^{-15}$.
- [Full reproduction bundle](three_sample.zip). Includes scripts, compiler, raw row losses, timing records, seeds, all 60 QASM files, calibration grid and checks. The benchmark, independent diagnostics and fresh follow-up were rerun from their seeds.

**Decision.** The three-sample phase removes predictable lower-order contributions, with a cost in weak-signal sensitivity. Repeated exchange defeats exact one-site propagation but, in these fitted problems, the neglected correlations changed H very little. Future evidence for an advantage would need a measurable gain over deterministic classical mixing and the single-site approximation with the same classical features.
