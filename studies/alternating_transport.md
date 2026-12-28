# Alternating row and coordinate Droplets for density estimation

**The exchanges produce interference across distant coordinates. The measured density remains classically simulable at the tested widths.** With eight observations the coherent circuit beat independently tuned full dephasing by 0.000632 in mean Hellinger distance. The gain replicated on a second set of observations. The classical spectral estimator beat this circuit by 0.053202 and ran faster than its ideal simulation.

![Paired Hellinger differences and CPU timings](alternating_transport.png)

## 1. The physical operation

Pack each observation in $[0,1)^d$ into $m=db$ bits, using $b$ binary digits per coordinate from an equal-width quantizer. Group $g$ observed rows and prepare their computational basis states. Visit columns in order of increasing bit significance, visiting all coordinates at each level. In little-endian row packing the physical bit of sweep position $k$ is $j(k)=(k\bmod d)b+\lfloor k/d\rfloor$.

For two ordered sites $i,j$, take $n=(I-Z)/2$ and

$$
G_{ij}=i(|10\rangle\langle01|-|01\rangle\langle10|),\qquad
E_{ij}(t)=\exp(-itG_{ij}),\qquad
P_{ij}(\phi)=\exp(i\phi n_i n_j).
$$

Here $G$ is the imaginary off-diagonal exchange generator in the single-excitation space. It fixes the empty and doubly occupied states under exponentiation. In the basis $01,10$ the rotation has rows $(\cos t,-\sin t)$ and $(\sin t,\cos t)$. The diagonal phase is nonlinear in occupation. Evolution is linear on amplitudes. With equal row lengths, each pair in either direction can use the same two-qubit gate. The overlap phase commutes with exchange on the same pair. It generally fails to commute with an exchange sharing just one site, which allows path phases to affect later populations.

Let $V_k(t)$ be vertical exchanges on adjacent rows in column $k$, in the time order $0,1,\ldots,g-2,g-2,\ldots,1,0$, each at $t/2$. Thus $V_k(t)^\dagger=V_k(-t)$. Define $a_k=a2^{-u\lfloor k/d\rfloor}$, $\beta_k=ca_k$, $V=\prod_k V_k(a_k)$ and the link

$$
L_k=V_{k+1}(\beta_k)
\left[\prod_r E_{(r,k),(r,k+1)}(\beta_k)\right]
\exp\!\left(i\phi\sum_r n_{r,k}n_{r,k+1}\right).
$$

The proposed circuit is

$$
\boxed{U=V^\dagger L_{m-2}\cdots L_1 L_0 V.}
$$

The rightmost operator acts first. Each fresh column receives excitations from the preceding coordinate, mixes them among rows, then interacts with the next coordinate. Each exchange preserves total occupation. Individual column counts can change. Setting $c=0$ exactly recovers the previous row-only exchange circuit with the same phases. At $c\ne0$, setting $\phi=0$ leaves real noncommuting exchanges in place.

The overlap cost $\sum_r n_{r,k}n_{r,k+1}$ counts simultaneous occupations on each row. Exponentiating this cost gives the stated local phase. The ordering, range, choice of exchange generator and angle family are **design choices**. Ignorance minimization selects a rule from this family. It does not uniquely determine a physical Hamiltonian.

## 2. Estimate and calibration

Make complete, independently shuffled passes over the observations. Partition each pass into groups of $g$. Every programmed circuit ends with a computational basis measurement of every bit. Pool all rows from all groups, including repetitions. For $B$ terminal row labels, cell counts $C_j$, empirical input frequencies $p_j$ and $M=2^m$, return the piecewise constant density

$$
q_j=(1-\lambda)p_j+\lambda C_j/B,\qquad \widehat f(x)=M q_{j(x)}.
$$

The symbol $j(x)$ here means the packed cell address of $x$. Every shot yields $g$ labels, which can be correlated. There is no favorable branch, discarded row, conditional gate or circuit adjustment using measured outputs. The scalar blend is fixed in advance by sample size. A separate test forces $\lambda=1$.

For $H^2(f,\widehat f)=1-\int\sqrt{f\widehat f}$ define $w_j=\sqrt M\int_{\text{cell }j}\sqrt f$ and $\Delta=C/B-p$. The square-root ignorance loss and its second derivative on positive support are

$$
\mathcal I(\lambda)=4H^2=4\left(1-\sum_j w_j\sqrt{p_j+\lambda\Delta_j}\right),\qquad
\mathcal I''(\lambda)=\sum_j\frac{w_j\Delta_j^2}{(p_j+\lambda\Delta_j)^{3/2}}\ge 0.
$$

This gives a convex one-dimensional calibration for each circuit. We minimize the average loss with endpoint checks and derivative bisection on synthetic development data alone. We compare the resulting settings by development loss and freeze them before use on the test data. We report the **mean of unsquared Hellinger distances**. The two aggregation rules can rank close methods differently.

### Protocol

* The five main distributions are a four-dimensional dependence chain, a four-dimensional beta mixture, a six-dimensional joint interaction with uniform proper marginals, a three-dimensional block density and a four-dimensional curved conditional beta model. The common output grid contains 4,096 cells, with 12 bits per observation. The signed 12-dimensional parity stress tests were held out as a separate family.
* There are 60 development datasets and 240 main test datasets, with four and sixteen seeds per family and sample size respectively. Another 48 tests use the signed family. The sample sizes are 256, 4,096 and 65,536. Every group estimator records 65,536 labels per dataset. Additional passes over the same data never count as new observations.
* The rule search uses $g\in\{2,4\}$, $a\in\{.24,.42,.65,.95,1.30,1.57\}$, $u\in\{0,1,3\}$, $c\in\{.08,.35,1\}$ and $\phi\in\{\pi/2,\pi\}$. The $c=0$ family is independently tuned. Full dephasing uses the same angles without a redundant phase search. The eight-row extension transfers the four-row coherent rule and separately tunes the eight-row dephased rule. This leaves open the optimum of a dedicated eight-row coherent search.
* Full dephasing randomizes phases after every unmerged exchange layer. Each exchange then acts as a classical random swap of probability $\sin^2 t$. Midpoint dephasing acts only after the initial vertical preparation. The link control dephases only the continuing column after its vertical remix and before its next horizontal link. It retains interference inside each link. All masks can be sampled in advance. Matching uses the coherent angles and blend. Independent tuning allows the comparison to adapt to its own dynamics.
* Classical controls include random pair swaps, shuffles or adjacent swap walks within groups of eight, the original histogram, a validation-selected multivariate pilot and spectral shrinkage of a square-root density. The pilot compares empirical, coarser dyadic and transform estimators on a fixed training/validation split, then refits. Classical methods receive the same raw observations. The general classical estimators can use deterministic calculations without an artificial measurement budget.
* Evaluation uses the known generating density, including within-cell error. The block and signed laws have exact integrals. The periodic joint law uses a converged Fourier sum. Other weights use eight deterministic-seed scrambled integration replicates. These weights enter offline development and evaluation only. Hellinger distance is invariant under a common invertible change of variables. The quantizer, bit order and circuit are sensitive to the choice of coordinates.

| Observations | Four-row $a$ | $u$ | $c$ | $\phi$ | Weight $\lambda$ |
|---:|---:|---:|---:|---:|---:|
| 256 | .65 | 1 | .35 | π | 1.000000 |
| 4,096 | .42 | 3 | .35 | π | .884358 |
| 65,536 | .24 | 0 | .08 | π | .018408 |

The largest-sample estimate gives 98.16% of its weight to the input histogram. A small error there is weak evidence for the circuit by itself.

## 3. Results on independent data

![Four-row results by sample size and density family](alt_four.png)

The accuracy column averages 240 datasets. Time is the median across 30 balanced test datasets of the median of three single-thread fits after one warm-up. Each fit starts from the raw observations and includes encoding, grouping, ideal simulation or classical estimation, counting, blending and 1,024 density queries. Offline calibration, code generation, machine setup and truth scoring are excluded. The circuit timings are CPU simulation times. No physical processor was timed.

| Estimator | Mean H | CPU ms |
|---|---:|---:|
| Coherent, four rows | 0.299309 | 30.94 |
| Dephase only between links, matched | 0.299157 | 30.21 |
| Dephase after preparation, matched | 0.299128 | 34.28 |
| Fully dephased, matched | 0.313744 | 17.02 |
| Fully dephased, independently tuned | 0.299241 | 17.65 |
| Remove phases, matched | 0.384630 | 30.65 |
| Row-only exchanges, independently tuned | 0.300623 | 13.44 |
| Coherent, two rows | 0.305174 | 14.50 |
| Random pair swaps | 0.301003 | 4.31 |
| Random eight-row shuffle | 0.299467 | 2.68 |
| Random adjacent walk | 0.301288 | 6.44 |
| Empirical histogram | 0.479240 | 0.061 |
| Classical pilot | 0.245396 | 2.02 |
| Classical spectral shrinkage | **0.244235** | 11.64 |

**What the comparison isolates.** On four rows the phase improves the fixed circuit by 0.085321 in mean H. Alternating exchanges improve over independently tuned row-only exchange by 0.001314, with paired 95% interval [0.001161, 0.001466] for the improvement. They improve over simple pair swaps by 0.001693. Their difference from the random eight-row shuffle is −0.000158 [−0.000375, 0.000059].

Coherent minus fully dephased H is −0.014434 with identical settings. After independent tuning it becomes **+0.000068 [−0.000077, +0.000214]**. At 256 observations the coherent circuit wins by 0.002084, while at 4,096 observations it loses by 0.002298. When both methods select between two and four rows on development data, dephasing wins by 0.000297 [0.000151, 0.000443]. With $\lambda=1$ and separate four-row calibration, coherent and dephased H are 0.302270 and 0.301731. The small advantage of dephasing persists there.

Dephasing just the continuing column improves H by 0.000152 [0.000011, 0.000293]. A diagnostic repeated the experiment with four additional shuffles and shot seeds for each original dataset. Averaging the four losses **within each dataset** gave an improvement of 0.000151 [0.000087, 0.000216] for cutting coherence between links. The corresponding coherent minus tuned dephased gap was 0.000009 [−0.000087, 0.000104]. This separates the value of short-range phase sensitivity from the value of preserving memory across links.

The spectral estimator has lower mean error in all five main families, winning 207 of 240 individual comparisons against the four-row circuit. The overall paired gap is 0.055074 [0.051521, 0.058627] in its favor. On the independent signed family the four-row coherent, row-only, dephased and spectral estimates give 0.246281, 0.233627, 0.237241 and 0.147676.

Intervals are pointwise paired intervals across independent datasets with equal family and sample-size weights, stratified variance and Satterthwaite degrees of freedom. They condition on the calibration and integration weights. They exclude multiple-comparison corrections and between-machine timing variation. The results describe this synthetic suite at finite resolution.

### Eight rows and a check on separate datasets

The eight-row circuit uses 96 qubits. We first applied the four-row settings to four held-out datasets per family and sample size. We then evaluated the other twelve per stratum without changing the rule. The eight-row dephased control has its own calibration on the original 60 development datasets. The improvement column is dephased H minus coherent H, so positive values favor coherence.

| Test set | Datasets | Coherent H | Fully dephased H | Improvement and paired 95% interval |
|---|---:|---:|---:|---:|
| Initial subset | 60 | 0.296950 | 0.297297 | 0.000347 [0.000045, 0.000649] |
| Remaining datasets | 180 | 0.297600 | 0.298328 | 0.000728 [0.000566, 0.000889] |
| Combined | 240 | **0.297438** | 0.298070 | **0.000632 [0.000487, 0.000778]** |

On the 240 datasets the eight-row circuit wins 168 comparisons against tuned full dephasing and 32 against spectral shrinkage. The average improvement over the random group shuffle is 0.002030 [0.001808, 0.002252]. Spectral shrinkage leads by 0.053202 [0.049654, 0.056751]. The eight-row circuit improves on the four-row circuit by 0.001872. These are paired comparisons on the same observations. The eight-row results are a follow-up to the four-row experiment.

**Does the gain require coherence between links?** On the initial 60 eight-row datasets, keeping the fitted gates and dephasing only the continuing column gave H of 0.296748, versus 0.296950 for full coherence. Coherent minus link-dephased H was +0.000201 [−0.000101, +0.000504]. The data do not resolve this difference. The comparison with full dephasing alone therefore cannot attribute the eight-row gain to long-lived quantum memory. This extra control was evaluated on the initial subset only.

A separate timing run used one dataset per family and sample size, a separate warm-up, then one full fit per method per dataset. Its 15-dataset medians were 6,734.94 ms for the eight-row coherent simulation, 25.31 ms for eight-row dephasing, 29.84 ms for the four-row coherent simulation, 2.15 ms for the pilot and 11.40 ms for spectral shrinkage. The figure at the top uses this common timing set. The difference in runtime between the coherent and dephased simulators measures the cost of these classical algorithms. It cannot predict quantum hardware latency.

### A classical implementation that reuses each transition

The link-dephased control provides a particularly informative comparison. After each link the simulator can sample both the retired column and the continuing column. Only a bit mask needs to persist. For each distinct angle pattern, compute a table indexed by the incoming mask and fresh observation column. Its entries are cumulative probabilities of joint outgoing masks. The first link includes the coherent preparation on both sides. Later links start from a definite continuing mask. Every entry still comes from the coherent transition inside the link. This gives an exact finite-state sampler for this control.

There are $4^g$ pairs of input masks, and at most $4^g$ outputs per pair. The implementation stores only the allowed occupation sectors. Building the tables has exponential dependence on group size, so this version is restricted to $g\le 4$. Once built, each transition requires a lookup and a binary search. At the four-row settings, the tables reproduced **all 18,874,368 measured labels** across all 288 ordinary and signed datasets using the original pseudorandom streams.

In another paired timing run on the 30 four-row timing datasets, the median for this table-based control was **9.55 ms**, including construction of the tables for every fit. The same run measured 29.74 ms for coherent simulation, 17.61 ms for fully dephased simulation, 2.04 ms for the pilot and 12.07 ms for spectral shrinkage. The fast link-dephased control retains H of 0.299157. It is a computationally cheaper estimator with slightly lower error than the full four-row simulation. It does not reproduce the coherent circuit.

## 4. What changed in the simulation problem?

### A restriction on the observable

Each fresh column has sharp total occupation before it meets the continuing column. The horizontal exchange current contains a raising or lowering operator on the fresh column. Its expectation vanishes by orthogonality of different number sectors. The vertical sweeps preserve the column sum. Consequently, for *every fixed input*, a link changes the two expected pooled one-bit means by

$$
\binom{p_k'}{p_{k+1}'}=
\begin{pmatrix}1-s_k&s_k\\s_k&1-s_k\end{pmatrix}
\binom{p_k}{p_{k+1}},\qquad s_k=\sin^2\beta_k.
$$

Apply the matrices in sweep order. All phase choices and controls obey this same rule at matched angles. The relation concerns the mean, leaving higher correlations and shot noise free to differ.

There is a statistical cost. If the first two true bit probabilities are $p_0$ and $p_1$, then the expected first bit of the blended estimate has probability $t=p_0+\lambda\sin^2(ca)(p_1-p_0)$. Each input appears equally often, so this formula also holds in expectation over finite samples with frozen parameters. Coarse-graining to that bit increases affinity by Cauchy–Schwarz. Convexity of squared Hellinger loss in the estimate then gives

$$
\boxed{\mathbb E H^2(f,\widehat f)\ge 1-\sqrt{p_0t}-\sqrt{(1-p_0)(1-t)}.}
$$

For $p_0=.1,p_1=.9,a=.65,c=.5,\lambda=1$, the population output has $t=.18156648$ and H at least 0.08370. This also bounds the root mean squared H from below, which is different from the mean H in the table. A necessary condition for vanishing squared risk across laws with unequal first bit means on a fixed grid is $\lambda\sin^2(ca)\to0$. Phase optimization alone cannot correct this bias. This obstruction applies to the stated one-way architecture.

### A genuinely collective signal and an exact sampler

A fixed test with packed rows $(3,5,4,2)$, three one-bit coordinates, $a=.65,u=0,c=.5,\phi=\pi/2$ changes at least one column total with probability .24165. Dephasing between the two links changes one pooled cell probability by .03911. This is a measurable distributional difference.

For a stronger test, form a matrix of the expected pooled final two-bit parity as a function of two input columns on each side of a cut. At $g=5$, $a=8\arctan(1/12)$, $c=.5$, it has certified rank **252** at $\phi=\pi/2$ and **142** at $\phi=\pi$. Both attain the corresponding occupation-block upper bound. A memory containing only five classical bits has dimension at most 32. These examples defeat a small exact linear representation of the statistic. At the nearby $a=.65$, ranks 11 and 15 already achieve 1% relative Frobenius error over all inputs. That error criterion is separate from density estimation risk. The [observable calculations](ALT_TRANSFER.md) also exhibit nonzero coefficients involving arbitrarily many input bits in one output parity. Their magnitudes decay geometrically.

For a full joint draw, append one fresh column at a time. If the active state is $|\psi_k\rangle$ and the fresh input is $V_{k+1}(a_{k+1})|x_{k+1}\rangle$, apply the phase, horizontal exchange, vertical remix and retiring inverse. Form the two-column amplitude array $A_{yz}$. Draw the retired mask $y$ with probability $\sum_z|A_{yz}|^2$ and continue with the normalized vector $A_{y,:}$. Include the final column inverse on the last link. This is the chain rule for terminal Born probabilities. The classical simulator does this conditioning internally. The circuit only measures at the end.

The direct sampler uses $O(mg4^g)$ arithmetic and $O(4^g)$ amplitude storage per group, excluding input and output, with a further reduction by total occupation. For eight rows and 12 columns it needs at most $\binom{16}{8}=12{,}870$ simultaneous amplitudes in a sector, despite the 96-qubit circuit. Static lookup tables and indexing have separate storage costs. A contraction in the other direction is polynomial in $g$ at fixed $m$. When both grow, these upper bounds leave efficient simulation open. Producing all $2^m$ entries of an explicit density also has an output cost, which must be shared by any fair comparison.

[State compression tests](ALT_RANK.md) show how these statements coexist. In an eight-row 12-column stress input the bond dimension retaining 99.9% of the pure-state weight rose from 27 to 253 of 256 when coordinate exchange was enabled. Yet an analytically solvable input can have exactly $g$ ebits across a cut and still admit a polynomial classical sampler. For $g=4$, the strong-interaction setting $a=1.3,c=.5,u=0,\phi=\pi,\lambda=1$ reached H of 0.476431 against 0.476415 when fully dephased. Making the state more difficult to compress did not improve inference.

## 5. Circuit cost and verification

Each exchange uses four CX gates and two single-qubit rotations in this compiler. The coherent schedules combine the adjacent identical rotations at the reversal of each vertical sweep. There are $(3m-1)(2g-3)+g(m-1)$ merged exchanges and $g(m-1)$ controlled phases. At $\phi=\pi$ one CZ suffices per phase. Routing, reset and error correction are excluded.

| Rows | Qubits | Two-qubit gates per group | Group shots per fit | Two-qubit gates per fit |
|---:|---:|---:|---:|---:|
| 2 | 24 | 250 | 32,768 | 8,192,000 |
| 4 | 48 | 920 | 16,384 | 15,073,280 |
| 8 | 96 | 2,260 | 8,192 | 18,513,920 |

To beat the 2.02 ms pilot with one serial four-row processor, the *entire* time per group would need to average below 123.3 ns, even giving all other tasks zero cost. Parallel hardware would change this throughput calculation. This is a break-even target derived from the measured pilot time. A faster processor would still face the observed accuracy gap.

The primitive-gate interpreter replayed 129 small OpenQASM 2 circuits through 12 qubits. Maximum pooled probability disagreement was $5.33\times10^{-15}$. The native simulator separately checked 114,352 joint entries against independent logic, with maximum coherent probability discrepancy $2.23\times10^{-16}$ or smaller. Dephasing masks and stochastic samplers also have independent checks. Nine larger fitted examples have source and resource checks. The full data experiments use the mathematically equivalent streaming implementation. No results here are device measurements.

**Conclusion.** Alternation breaks a previous simplification of the measured correlations. It creates a controllable source of marginal bias at the same time. The decisive comparison for further work is against a control that preserves within-link interference while destroying memory between links, together with a strong classical density estimator. A useful successor would have to show that the correlations lost under that control lower held-out H enough to justify the additional cost.
