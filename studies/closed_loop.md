# Closed-loop Droplets for multivariate density estimation

**The circuit preserves every observed coordinate histogram exactly, for every shot.** On 240 held-out datasets its mean Hellinger distance was 0.322352. A separately tuned fully dephased circuit reached 0.320672. A classical spectral estimator constrained to the same histograms reached 0.254867. The classical estimators were also faster than the ideal circuit simulation.

![Hellinger differences by family and CPU runtimes](closed_loop.png)

Two results explain why increasing entanglement is insufficient. At fixed depth an exact classical algorithm can compute the expected density at any requested cell. At any depth the pooling rule can only decrease population total correlation for independent observations. Both restrictions concern the estimated law. Neither gives a general efficient algorithm for sampling the entire joint circuit at growing depth.

## 1. Deriving a closed exchange

Consider $g=2h$ observations with $d$ coordinates. Quantize each coordinate into $K=2^b$ equal-width bins in the half-open unit interval. Preserve the full collection of operators

$$
N_{kv}=\sum_{r=0}^{g-1}|v\rangle\langle v|_{rk},\qquad
k=0,\ldots,d-1,\quad v=0,\ldots,K-1.
$$

A transition between two basis tables can commute with every $N_{kv}$ only if those tables have the same counts for each coordinate and value. The simplest nontrivial transition exchanges **whole coordinate words** between two rows. Swapping individual bits could generate different coordinate values. Within each two-row sector with distinct values $x<y$, choose the Hermitian generator

$$
G_{xy}=i\left(|y,x\rangle\langle x,y|-|x,y\rangle\langle y,x|\right).
$$

It commutes with every $N_{kv}$. Its exponential rotates the two assignments. For a diagonal phase we may use any function of the assigned values and retain the same commutation relation. The choice below creates interference between neighboring coordinates.

### Route, phase, recombine

Pair upper row $i$ with lower row $h+((i+k)\bmod h)$ in coordinate $k$. Each pair has a switch $j=kh+i$. For switch output $s_j=0$ keep the original assignment and for $s_j=1$ reverse it. Ties are disabled. A compact circuit uses $hd$ qubits, one per switch, initialized to zero. Set

$$
t_j=a\exp\!\left[-u\left(\frac{x_j-y_j}{K-1}\right)^2\right]\mathbf 1_{x_j\ne y_j}.
$$

The distance envelope favors local exchanges when $u>0$. For each row let $z_{rk}(s)=1$ if that row receives the strictly larger value in its pair under routing $s$. Both indicators are zero for a tie. Connect consecutive coordinates and close the ring from the last back to the first. For $d=2$ use a single edge. Write

$$
D|s\rangle=e^{i\phi E(s)}|s\rangle,\qquad
E(s)=\sum_r\sum_{(k,k')\in\text{ring}} z_{rk}(s)z_{rk'}(s).
$$

Each term is a product of two known switch literals. A controlled phase, with bit flips as needed, implements it. The phase is nonlinear in the assignments. Quantum evolution remains linear in amplitudes. For rounds $\ell=0,\ldots,L-1$ define

$$
V_\ell=\bigotimes_j R_y(2(-1)^\ell t_j),\qquad
\boxed{U=(V_{L-1}^\dagger D V_{L-1})\cdots(V_0^\dagger D V_0).}
$$

Without the phase each round returns to the original routing. With it, histories recombine with different phases. Alternating signs changes the rotated phase basis, and successive rounds generally fail to commute. Repeating an identical conjugation would only multiply the phase. This construction follows from imposing the conservation law and choosing local noncommuting interactions. The graph, phases and distance profile are design choices. Ignorance minimization does not uniquely imply them.

The switch representation uses the original assignment as the local zero in every pair. In the sorted assignment basis a reversed input changes the sign of a rotation. This sign is removed from all probabilities by conjugation with a local Z, which commutes with the phase. The [statistical supplement](LOOP_RISK.md) gives the complete argument. The physical decoder option appends whole-coordinate controlled swaps on the input registers. The compact option decodes the measured switch string classically. Neither option rejects an outcome or uses measured data to steer gates.

### Exact conservation and measurable interference

For any output switch word, each column of values is a permutation of its input column. Thus the count $N_{kv}$ agrees before and after the circuit **path by path**. With complete balanced passes and equal weighting, the empirical input histogram, pooled output histogram and any fixed convex mixture share exactly the same one-coordinate empirical laws. This is a statement about the quantized observations. It does not establish that those empirical marginals equal the unknown population marginals.

An independent example used packed rows $(0,63,21,42)$, three coordinates, two bits each, $a=.62,u=.7,\phi=\pi/2,L=2$. The total variation distance between coherent and fully dephased pooled outputs was **0.323728**. Dephasing only between rounds changed the pooled law by **0.275903**. Every coordinate histogram remained unchanged. These distances quantify sensitivity to coherence. Estimation error must be measured against the generating law.

## 2. Statistical experiment

Each input has 12 address bits and the estimate has $M=4,096$ cells. Let $p$ be the empirical vector on those cells. Pass over the dataset in independently randomized orders, partition each pass into groups and measure every group. Count all $B=65,536$ recorded rows in $C$. The density estimate on cell $j$ is

$$
q_j=(1-\lambda)p_j+\lambda C_j/B,\qquad \widehat f_j=Mq_j.
$$

The observations within a shot can be correlated. Reusing observations does not increase the underlying sample size. The user-facing estimate is a direct density table with no tomography. The empirical component is computed once from the same inputs. An additional comparison fixes $\lambda=1$.

For $w_j=\sqrt M\int_{\text{cell }j}\sqrt f$, define $\Delta=C/B-p$. The square-root ignorance objective has the form

$$
\mathcal I=4H^2=4\left(1-\sum_j w_j\sqrt{p_j+\lambda\Delta_j}\right),\qquad
\frac{d^2\mathcal I}{d\lambda^2}=\sum_j\frac{w_j\Delta_j^2}{(p_j+\lambda\Delta_j)^{3/2}}\ge0
$$

on positive support. We minimize average development loss by endpoint checks and bisection for each candidate. The selected settings are fixed by sample size before the held-out fits. Scoring uses the generating density including within-cell error. The tables report **mean unsquared Hellinger distance**. This can order close methods differently from the calibration loss.

* Five main families cover a four-dimensional dependence chain, four-dimensional beta mixture, six-dimensional periodic interaction with all proper marginals uniform, three-dimensional block density and four-dimensional curved conditional beta model. At each of 256, 4,096 and 65,536 observations there are four development and sixteen held-out datasets per family. This gives 60 development and 240 test datasets with fresh seeds. A separate 48-dataset, 12-dimensional signed stress test uses pairs for the circuit comparisons.
* The main experiment considered 656 candidate rules per sample size across the methods. Coherent settings use $g=2,4$, $a\in\{.22,.42,.62,\pi/4,1.05\}$, $u\in\{0,3,12\}$, $\phi\in\{\pi/4,\pi/2,\pi\}$ and $L=1,2,3$. Each control has its own calibration. Matched comparisons instead copy the selected coherent angles, depth and weight. The separate depth study takes $L=d$, $g=4$, $\phi=\pi/2$, $a\in\{.35,.55,\pi/4\}$ and the same three decay settings.
* The block and signed integrals are exact. The periodic joint law uses a converged Fourier sum. Other weights use eight randomized low-discrepancy integration runs with fixed seeds. True densities enter only synthetic development and evaluation. The input domain, coordinate order and grid are supplied. Hellinger distance is invariant under a common invertible change of variable, while the chosen quantizer and matching graph depend on the coordinates.
* All intervals are paired, pointwise 95% intervals stratified by family and sample size, with equal stratum weights and Satterthwaite degrees of freedom. They condition on the development choices and scoring weights. The many exploratory comparisons have no multiplicity correction. No minimax or distribution-free speed claim follows from this finite suite.

| Observations | Four-row angle $a$ | Decay $u$ | Phase | Rounds | Circuit weight |
|---:|---:|---:|---:|---:|---:|
| 256 | .62 | 3 | π | 2 | 1.000000 |
| 4,096 | 1.05 | 12 | π | 3 | .788959 |
| 65,536 | .42 | 0 | π/2 | 1 | .019630 |

At the largest sample size, 98.04% of the estimate comes from the empirical histogram. Forcing all weight onto the four-row output and retuning gives H of 0.322870, versus 0.322015 for the fully dephased output under the same restriction.

### Which controls are classical?

Full dephasing acts after each rotation layer. Midpoint dephasing acts just before each diagonal phase. The cut control dephases only between successive closed rounds. All can be implemented by predetermined random Z masks, with every shot counted. The main numerical implementation uses equivalent conditional sampling. For a switch with angle $t$ the first two reduce exactly to independent classical flips with probabilities

$$
p_{\rm full}=\tfrac12[1-\cos^{2L}(2t)],\qquad
p_{\rm mid}=\tfrac12[1-\cos^2(2t)\cos^{L-1}(4t)].
$$

Each dephased rotation multiplies the binary probability contrast by the cosine of twice its angle. In the midpoint control, adjoining same-sign rotations at the boundary of two rounds first combine to double the angle. Both formulas follow by multiplying the contrast factors.

Classical controls include swaps with probability $a\exp(-u\delta^2)$ using the same normalized coordinate separation $\delta$, random whole-column permutations within eight-row groups, a validation-selected pilot and square-root spectral shrinkage. The pilot compares empirical, multiscale and transform estimators. The spectral method uses resampled pilot fits to identify noisy modes. All methods receive the same raw observations.

**A classical control with the same marginals.** For each coordinate in turn, let $v$ be its current marginal and $p_k$ its empirical target. Remove the excess $(v_i-p_{k,i})_+$ proportionally within slice $i$. At every fixed combination of all other coordinates, return precisely that removed mass across the deficient bins in proportion to $(p_{k,i}-v_i)_+$. This attains $p_k$ and leaves the whole joint distribution of the other coordinates unchanged. After one pass all marginals agree. It costs $O(dM)$ and requires no optimization against the true density. The largest numerical marginal discrepancy among all constrained estimates was below $6.5\times10^{-15}$.

## 3. Results

Mean H covers 240 main datasets. CPU time is the median across 30 datasets of the median of three single-thread runs after one warm-up. It covers quantization, grouping, sampling or classical fitting, reconstruction and 1,024 density queries. It excludes offline calibration, truth scoring and OpenQASM generation. These are CPU timings of ideal circuit simulation and classical programs. No hardware was timed.

| Method | Mean H | CPU ms |
|---|---:|---:|
| Four-row coherent loop | 0.322352 | 23.50 |
| Same angles, full dephasing | 0.323472 | 2.65 |
| Same angles, dephase between rounds | 0.333391 | 28.08 |
| Same angles, remove closing edge | 0.321042 | 20.94 |
| Tuned full dephasing | 0.320672 | 2.63 |
| Tuned midpoint dephasing | 0.319427 | 2.61 |
| Tuned dephasing between rounds | 0.322248 | 39.37 |
| Two-row coherent loop | 0.329649 | 9.89 |
| Coherent with one round per dimension | 0.327297 | 46.25 |
| Tuned full dephasing at that depth | 0.319183 | 2.67 |
| Classical distance-dependent swaps, four rows | 0.317149 | 2.61 |
| Classical shuffles, eight rows | 0.323737 | 2.71 |
| Empirical histogram | 0.479286 | 0.06 |
| Classical pilot with empirical marginals | 0.255128 | 2.49 |
| Spectral shrinkage with empirical marginals | **0.254867** | 12.79 |
| Unrestricted classical pilot | 0.247985 | 2.18 |
| Unrestricted spectral shrinkage | **0.246446** | 12.21 |

**Matching and tuning answer different questions.** At identical settings, coherence improves H over full dephasing by 0.001120 [0.000948, 0.001292]. After separate tuning, the sign reverses. The coherent estimate has **0.001680 higher H [0.001524, 0.001836]**, winning only 73 of 240 comparisons. Dephasing between rounds at matched settings increases H by 0.011039. With separate tuning the coherent minus between-round difference is 0.000105 [−0.000119, 0.000328]. Removing the closing edge at matched settings improves mean H by 0.001310. The fact that interference affects the output does not establish a benefit from the closed geometry.

**The statistical gap persists under the same constraints.** The classical pilot with exact empirical marginals beats the four-row circuit by 0.067224 [0.063695, 0.070753]. The constrained spectral estimator beats it by 0.067485 [0.064099, 0.070871]. The unrestricted spectral estimator leads by 0.075906 [0.071895, 0.079917]. It has lower mean error in every main family. Even plain distance-dependent random swaps improve over coherent exchange by 0.005203 [0.005043, 0.005363].

**Where the circuit did help.** On the six-dimensional joint interaction, H is 0.290445 for coherence and 0.297039 for tuned full dephasing, an improvement of 0.006594 [0.006185, 0.007003]. Dephasing between rounds after separate calibration reaches 0.282363 and constrained spectral shrinkage reaches 0.217345. At 4,096 observations across all five families, the coherent circuit beats tuned full dephasing by 0.001085. At 256 observations it loses by 0.006090. On the separate 48 signed datasets the paired coherent rule scores 0.283344 against 0.287314 for paired full dephasing, 0.287333 for classical paired swaps and 0.139153 for constrained spectral shrinkage. These are exploratory subsets.

## 4. Can classical simulation be avoided?

**For the relevant density query, fixed depth admits an exact shortcut.** Fix one output row and a cell. It uses one switch per coordinate. With one round, trace out all other switches before their final local rotations. Every exterior switch is then a shared binary variable on the amplitude and conjugate paths, with weights $\cos^2t,\sin^2t$. Integrating it connects only neighboring target columns at distance at most two along the ring. Each target site has four ket/bra states. Keeping two such sites gives a transfer matrix of order at most 16. This gives linear work in $d$ per selected row after indexing and $O(gd)$ for the pooled conditional probability of one cell.

For $L$ rounds, the backwards support of a row event grows at most one graph hop per phase layer. Including the shifted closing edge, its width in any column is at most $w=\min(h,(2L+1)^2)$. Contracting the corresponding paired histories gives a per-row bound of $d\,2^{O(Lw)}$ up to polynomial factors. It is polynomial in group size and dimension for fixed $L$. Conditional averaging over the quantum output noise cannot increase expected squared Hellinger loss by convexity. It need not lower mean unsquared H or the cost of materializing every cell.

The [simulation supplement](LOOP_SIM.md) verifies the formulas, including a one-row event on **8,192 switches** checked by two contractions. That is a single probability, not a full state simulation. At 200 switches a non-Clifford example required 105,799 Schmidt terms for 99.9% of the state weight across a particular cut, despite the small row contraction. Large entanglement across a cut therefore does not establish that the density is hard to compute. The exact full joint-draw problem, including correlations among different rows, is distinct.

### Depth that grows with dimension

We separately set $L=d$ and calibrated the coherent and fully dephased versions on development data. The coherent H of 0.327297 exceeds the tuned dephased H of 0.319183 by 0.008115 [0.007940, 0.008290]. At matched settings its fully dephased control reaches 0.318210 and the between-round control reaches 0.322833. Greater depth does not rescue the estimator on this suite.

We also tested the compression cost using all-active binary tables whose first half of rows are zeros and second half ones. With $a=.55,u=0,\phi=\pi/2$, the fewest Schmidt terms retaining 99.9% of the squared norm across the middle coordinate cut were as follows. These examples are state diagnostics, separate from the density tests.

| Rows | Dimensions | Switches | One round | Two rounds | $d$ rounds | Maximum |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 8 | 8 | 9 | 9 | 16 |
| 4 | 6 | 12 | 8 | 21 | 24 | 64 |
| 4 | 8 | 16 | 8 | 38 | 73 | 256 |
| 6 | 6 | 18 | 29 | 266 | 449 | 512 |
| 4 | 10 | 20 | 8 | 38 | 216 | 1,024 |

These results obstruct small-bond approximations in that ordering. They give no lower bound on alternative classical samplers or the estimation task when width and depth grow together.

## 5. What the conservation law costs

There is a stronger restriction than unchanged marginals. Conditional on the unordered pair of values at every switch, the orientation transition matrix is the squared modulus of a unitary, hence doubly stochastic. The product of the input coordinate marginals $\mu=\prod_k p_k$ assigns equal probability within each such set of assignments. Let $p$ now denote the generating law of a single quantized observation and $q$ the expected output law of a uniformly chosen row for independent inputs. The product law is fixed, and relative entropy satisfies

$$
\boxed{D(q\Vert\mu)\le D(p\Vert\mu).}
$$

To see this, let $Q$ be the joint law after applying the channel to $p^{\otimes g}$. Data processing gives $D(Q\Vert\mu^{\otimes g})\le gD(p\Vert\mu)$. The left side equals $D(Q\Vert q^{\otimes g})+gD(q\Vert\mu)$ because $q$ averages all the output-row laws. This proves contraction of total correlation. The result need not hold for each realized finite-sample histogram. It also does not rule out lower finite-sample risk through variance reduction.

The [statistical supplement](LOOP_RISK.md) proves an exact reduction for two binary coordinates and paired observations at arbitrary depth. An ordinary Bernoulli crossover reproduces the distribution of the entire pooled histogram. It also gives a classical rule with equal or lower expected squared Hellinger risk for all pure binary parity densities with two-row groups, one unblended pass and every even sample size. Those stronger claims are restricted to the specified cases.

## 6. Circuit and verification record

The four-row fits use 16,384 group shots. Compact programs need 6, 8 or 12 switch qubits across the main families. A reversible data decoder adds 48 qubits. Across the 240 fits the median two-qubit gate count is 402,272 in the compact representation and 3,150,173 with coherent data decoding. Routing, fault tolerance, reset, hardware control and error mitigation would have additional costs. The compact implementation still needs input-dependent classical comparisons, angles and output decoding for each group. There is no free coherent memory assumption.

The independent gate interpreter replayed 89 small OpenQASM 2 programs, including eight full data decoders. Across 142,812 switch words every complete coordinate multiset was preserved. The largest amplitude discrepancy was below $1.27\times10^{-15}$. In separate checks the native simulator agreed with independent logic on 201,216 switch probabilities, with maximum probability or normalization discrepancy below $3.8\times10^{-15}$. Another 1,440,000 sampled groups checked coherent and dephased controls. The package contains 18 additional fitted compact programs verified at gate level and their 18 expanded decoder versions checked by source and gate counts.

**Bottom line.** The closed exchange solves the marginal inconsistency of horizontal bit transport. The full phase sensitivity is measurable, but independent retuning removes the aggregate advantage over dephasing. The constrained classical pilot is the most useful practical comparison here. It preserves the same empirical histograms, gives lower Hellinger error and runs in about one tenth of the time of the four-row coherent simulation.
