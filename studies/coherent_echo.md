# Coherent recombination of entangled Droplet amplitudes

**Result.** A selective inverse of the scattering pulses restores unit linear response to every small perturbation of a uniform density. It leaves a nonlinear interaction that can either attenuate or amplify a weak feature. The improved circuit remains classically simulable in the tested architectures. In a 576-dataset replication, the tiny advantage of the adaptively chosen model with exact probabilities was statistically inconclusive. Finite measurement and end-to-end runtime favored classical estimation.

![Restored linear response and matched Hellinger errors](echo_results.png)

## 1. What the circuit estimates

On the unit cube divide each of $d$ coordinates into $B$ equal bins, with $B$ a power of two. Write $G=(\mathbb Z_B)^d$ and $D=B^d=2^m$. An observation contributes to one cell. A simple initial estimate, called the pilot below, is $p_x=(n_x+1/2)/(N+D/2)$. The stronger experiment starts from an estimate chosen by classical validation. Either way define $s_x=\sqrt{p_x}$ and $v=Fs$, where $F$ is the positive-sign unitary Fourier transform on the grid.

Prepare two registers independently from the same counts. The initial state is $|v\rangle|v\rangle$ with amplitude matrix $vv^T$. Use the previous noncommuting channels. For a permutation $P_j$ satisfying $P_j^2=I$, let

$$
H_j=\tfrac12\Pi_{\ne}(I-P_j\otimes P_j),\qquad
U_j=e^{-i\theta_jH_j},\qquad
\Pi_{\ne}=I-\sum_i|ii\rangle\langle ii|.
$$

On unequal addresses, one pulse leaves amplitude $\alpha_j=(1+e^{-i\theta_j})/2$ on the original pair and sends amplitude $\beta_j=(1-e^{-i\theta_j})/2$ to the permuted pair. Equal addresses are unchanged. The matchings are $A(i)=i+(-1)^i$ and $B_{\rm match}(i)=i-(-1)^i$ modulo $D$. AB applies $A$ with $\pi/2$ followed by the other matching with $-\pi/4$. BA reverses the order. Weak AB divides both angles by three. The multiscale variant first applies simultaneous bit flips $X_1,\ldots,X_{m-2}$ with angle $\pi/2$, using zero-based bit indices, then AB.

After the interaction, optionally use the previous local reflections $R_v=I-2vv^\dagger$ on both registers. Let $M$ be the resulting amplitude matrix. The previous joint readout is retained,

$$
d_s=(s+e_0)/\|s+e_0\|,\qquad J_s=I-2d_sd_s^T,\qquad
T=F^\dagger M(F^\dagger)^T J_s^T.
$$

Here $s$ is nonnegative and $J_ss=-e_0$. Measure both labels $(a,b)$ and assign one count to $x=a+b$ **pointwise modulo $B$**. The exact and finite-shot mass functions are

$$
q_x=\sum_{b\in G}|T_{x-b,b}|^2,\qquad
\hat q_x=L^{-1}\sum_{\ell=1}^L {\bf 1}\{a_\ell+b_\ell=x\}.
$$

The fitted density at $y$ is $D\,\hat q_{\lfloor By\rfloor}$. The projectors for the output cells partition the joint Hilbert space. Every shot enters once, the probabilities sum to one and no ancilla outcome is selected. This is a queryable table. A device used only for sampling would have a different output cost.

## 2. How to recombine the amplitude before detection

At uniform density $v=e_0$. Every first-order change in $vv^T$ has one label equal to zero. An earlier pulse can move this zero label. An inverse that only checks for a current zero would miss part of the signal.

Track **all descendants of zero** under the paths that either hop or stay at each step,

$$
\Omega_0=\{0\},\qquad \Omega_j=\Omega_{j-1}\cup P_j\Omega_{j-1}.
$$

For AB these sets are $\{0,1\}$ and $\{0,1,2,D-1\}$. Define $D_j$ to be the diagonal projector onto labels outside $\Omega_j$, $C_j=D_j\otimes D_j$ and $Q_j=I-C_j$. Because $P_j$ is an involution, $\Omega_j$ is invariant under it, so these projectors commute with the corresponding pulse.

First run the original sequence. In reverse order apply a controlled inverse, with no intermediate measurement,

$$
V_j=C_j+Q_jU_j^\dagger,\qquad
\boxed{E=V_1\cdots V_\ell U_\ell\cdots U_1.}
$$

The control includes a pair whenever **either** address is in the appropriate reachable set. On that sector the inverse coherently adds the scattered amplitudes back together, including their relative phases. Each control can be computed and erased reversibly. If the terminal reflections have already been applied, undo them before the echo and reapply them afterward for the reflected version.

**Proof.** Starting from $|0,k\rangle$ or $|k,0\rangle$, after step $j$ every path has a label in $\Omega_j$. On that entire state $V_j$ acts as $U_j^\dagger$. Induction backward shows that $E$ is exactly the identity on the span of both zero-address axes. Unitarity keeps the complementary subspace invariant as well.

**Shorter circuit.** Let $S_j=Q_j+C_jU_j$. Then

$$
E=S_\ell\cdots S_1.
$$

Indeed $V_jU_j=S_j$. For $k>j$, the change made by $V_j$ is supported on $Q_j$, while the change made by $S_k$ is supported on $C_k$. These subspaces are disjoint because the reachable sets are nested. The factors commute and can be paired successively. The compiled circuit applies each forward scatterer only when both labels are outside the corresponding set. This shows precisely which interaction survives. For example, on a 16-cell grid the two reduced permutation orders send $(4,8)$ to $(6,10)$ and $(2,6)$, respectively. The surviving pulse generators still fail to commute.

The construction uses a restricted inverse. Fully undoing every pulse would return the original pilot at every signal strength. The reduced circuit can change the density and leaves entanglement on general data.

## 3. Linear response in every direction

Write $v=\sqrt{1-\eta^2}\,e_0+w$ with $w_0=0$ and $\|w\|=\eta$. The real positive square-root input gives a real nonnegative zero-frequency coefficient. Before terminal reflections the output is

$$
vv^T+\Delta,\qquad
\Delta=(E-I)(ww^T),\qquad
\|\Delta\|_F\le2\eta^2,\quad
\Delta e_0=\Delta^T e_0=0.
$$

In this notation $E$ acts on a coefficient matrix as a two-register unitary. Define $\xi=\Delta\bar v=\Delta\bar w$. It satisfies $\|\xi\|\le2\eta^3$. The zero column in the measured basis is $-F^\dagger g$ with

$$
g=M\bar v=
\begin{cases}
v+\xi & \text{without terminal reflections},\\
v-\xi+2v(v^\dagger\xi)&\text{with terminal reflections}.
\end{cases}
$$

In both cases $\|g-v\|=\|\xi\|$. The other columns have total probability $\|\Delta\|_F^2-\|\xi\|^2\le4\eta^4$. Bounding the cross term in the zero column by Cauchy–Schwarz and adding every other outcome gives

$$
\boxed{\operatorname{TV}(q,p)\le\|\xi\|+\tfrac12\|\Delta\|_F^2
\le2\eta^3+2\eta^4.}
$$

For any smooth perturbation $p(t)$ of uniformity on a fixed finite grid, $\eta=O(|t|)$. Thus $q(t)=p(t)+O(|t|^3)$ and the derivative of the population map is exactly the identity on the full zero-sum tangent space. The quadratic distortion also vanishes. This statement is local to the uniform density. Demanding derivative $I$ everywhere on the simplex interior would force $q-p$ to be constant there, hence zero if uniformity is fixed.

### The first nonlinear term and its sign

Take $s(t)=(u+th)/\sqrt{1+t^2}$ with $u=\boldsymbol1/\sqrt D$, $h$ real, unit norm and orthogonal to $u$. Let $z=Fh$ and $K=(E-I)(zz^T)$. Then $\Delta=t^2K/(1+t^2)$. Unitarity gives $2\operatorname{Re}\langle zz^T,K\rangle_F=-\|K\|_F^2$. Expanding the zero column and using that the remaining probability is $O(t^4)$ gives

$$
\langle h,q(t)-p(t)\rangle
=\pm\frac{\|K\|_F^2}{\sqrt D}t^3+O(t^4).
$$

The plus sign applies with terminal reflections, the minus sign without them. For a uniform target the corresponding difference in squared Hellinger error is $\pm t^4\|K\|_F^2/2+O(t^5)$. Removing the reflections therefore shrinks the leading radial error near uniformity when $K\ne0$. It can also attenuate genuine structure. Neither result implies a universal risk gain.

The old alternating test feature is a single self-conjugate Fourier mode. Its quadratic pair is diagonal and this echo recovers its whole response exactly. To avoid declaring success on that special case, I also tested a two-feature perturbation on $4\times4$ cells with $z=(e_8+e_{10})/\sqrt2$. Predicted AB cubic coefficients were $\pm0.09911165$ and observed values were $-0.09911121$ and $+0.09911033$. Multiscale coefficients were $\pm0.25$, reproduced within $3.2\times10^{-6}$.

## 4. A direct phase-sensitive circuit experiment

For the single alternating feature use $v=(e_0+te_{D/2})/\sqrt{1+t^2}$ with $t=0.1$ and $D=16$. Between the forward AB pulses and the literal conditional inverses, tag paths with **two nonzero spectral labels** by a phase $e^{i\phi}$. This diagnostic omits the terminal reflections and retains the same final $J_s$. The untagged path weight at first order is $k=|\alpha_A\alpha_B|^2=(2+\sqrt2)/8$. Backward interference gives small-signal slope $k+(1-k)\cos\phi$.

| Gate program | Relative phase | Predicted slope | Ideal probability of an even second coordinate at $t=0.1$ |
|---|---:|---:|---:|
| witness_echo.qasm | 0 | 1.000000 | 0.599010 |
| witness_quarter.qasm | $\pi/2$ | 0.426777 | 0.546302 |
| witness_flip.qasm | $\pi$ | −0.146447 | 0.493595 |

Every program uses 15 wires. Interpret the eight output bits as $a+16b$, with bit zero least significant. The diagnostic outcome is positive when classical bits 2 and 6 agree. Divide the positive count by **all** shots. The quarter and flip programs include the extra phase operation. A hardware difference would test interference and would need noise controls. It would not by itself establish a computational speedup.

The original uncorrected reflected circuit had slope 1.3964466 on this feature. I evaluated 24 entire tangent Jacobians for three grid sizes, four schedules and both reflection choices. The maximum operator-norm discrepancy from identity was $3.70\times10^{-10}$. Separately, 80 small OpenQASM gate replays verified the literal and compiled schedules, flags, complete states and both joint and decoded probability laws. Maximum probability error was $3.00\times10^{-15}$. The included 2,048-observation AB example has Schmidt rank 15 and marginal purity 0.99437. It remains entangled. All these are ideal simulations.

## 5. Does the new readout resist classical simulation?

### An exact classical calculation for the two-pulse circuit

Let $M_j$ be the matrix after the first $j$ original pulses without the selective inverse or the terminal reflections, and $M_0=vv^T$. The recombined pre-reflection matrix satisfies

$$
M_E=M_0+\sum_{j=1}^{\ell}D_j(M_j-M_{j-1})D_j.
$$

To see this, use the shorter circuit in Section 2. Where both labels are outside $\Omega_j$, none of the changes removed at earlier stages affects the unrestricted input to pulse $j$. Its partner under $P_j$ also lies outside. The increment there is exactly the unrestricted increment. On other pairs the compiled pulse does nothing. This identity avoids explicitly reversing an exponentially branched history.

For staggered pulses every permutation word acts as $i\mapsto i+(-1)^i r$ modulo $D$, with at most $2j+1$ distinct shifts in a prefix of length $j$. Ignoring the equal-address restriction temporarily gives a sum of shifted outer products. Since equality is invariant, the original diagonal can be restored at the end. A masked outer product stays an outer product. The two local reflections preserve the low-rank part and change a diagonal by at most two additional vector directions. The prefix implementation uses $O(\ell^2)$ terms, constant for AB.

After transforming to position space the diagonal becomes a function of $a+b$ alone. The right Householder adds one more outer product. Thus for some $r$,

$$
T_{ab}=t(a+b)+\sum_{j=1}^{r} A_j(a) B_j(b).
$$

With circular convolution $*$ on $G$, the full output probability table is

$$
q=D|t|^2+2\operatorname{Re}\left[\bar t\sum_j A_j*B_j\right]
+\sum_{j,k}(A_j\bar A_k)*(B_j\bar B_k).
$$

This costs $O(r^2D\log D)$ arithmetic and $O(rD)$ space by accumulating products in Fourier space. For fixed two-pulse depth the complete density is available in **$O(D\log D)$ time**. The simulator can also draw the same noisy histogram as the ideal device. It needs the observed counts and circuit choices only. The test suite checked 200 convolution laws and the associated amplitudes against the direct calculation, with maximum absolute discrepancy below $5.22\times10^{-15}$.

### Multiscale simulation

A different calculation uses a [matrix product state](https://arxiv.org/abs/quant-ph/0301063) with corresponding bit pairs from the two registers at each site. Simultaneous bit toggles are site-local. The staggered shift at the end needs only a signed carry with three states per arm. Every prefix mask is a binary subcube or a sum of a few such indicators. In the multiscale schedule the lower half is reachable after the bit toggles, and the last staggered shift adds just the two boundary neighbors.

The prefix formula is therefore a sum of a linear number of masked tensor states. The equality constraint is a product of equal-bit tests. Reflections require contraction and outer products with the known input. Grouping bits within a grid coordinate makes the two inverse Fourier transforms local on sites of size $B^2$. The Householder is a rank-one update. For the half-count pilot with $k$ occupied cells, the input is a constant background plus $k$ changes, each of which transforms to a product of bitwise phases. These constructions give polynomial arithmetic per sample in $k,m,B$ for this schedule. The polynomial need not be small. A general dense pilot need not have small bond dimension.

The sampler matched 96 dense amplitude calculations to $1.23\times10^{-14}$. On a synthetic input with two occupied cells, counts 3 and 5, no floor, 40 axes and four bins per axis, it sampled both 80-bit addresses and the final label. The maximum final internal dimension was 105 without the reflections and 141 with them. This was a sparse simulation stress test. Full statistical fits were restricted to the grids below. The tensor code discards singular values below $2\times10^{-13}$ for roundoff and imposes no fixed dimension cap.

## 6. Hellinger comparisons

The study has 792 distinct synthetic observation sets. The first 72 are the same as in the previous joint-state comparison. The next 144 allow adaptive choice of the interaction. A separate replication uses 576 new datasets and the same candidate list. Each group balances a curved bivariate density, a periodic four-dimensional chain, a four-dimensional beta mixture, a six-way cosine interaction with uniform proper marginals, a three-dimensional block density and a nonlinear four-dimensional conditional beta density. Every family has sample sizes 4,096 and 65,536. The curve uses 256 cells and the other families use 4,096.

The criterion is $H(f,\hat f)=\sqrt{1-\int\sqrt{f\hat f}}$ against the underlying continuous density. Integration uses exact block masses, a convergence-checked Fourier series, or eight scrambled Sobol integrations of $2^{19}$ points. Truth is used only for evaluation. H is computed for each fit before averaging. Numerical integration uncertainty is not included in the reported intervals. Although Hellinger distance is invariant under common invertible coordinate transformations, the chosen grid, periodic boundaries and bit ordering are modeling decisions.

The classical selector compares thresholded Fourier, thresholded cosine coefficients of square-root counts, uniform, empirical and coarser dyadic histograms by validation log loss. It trains on the first 75% of independent rows, selects on the last 25% and refits on all observations. The fixed circuit comparison uses the half-count pilot so the incremental effect of the echo can be measured.

### Matched test with no change in observation access

| Model on the 72 inputs | Exact H | H at $16D$ shots | H at $128D$ shots |
|---|---:|---:|---:|
| Classical selector | **0.177167** | — | — |
| Half-count pilot or uncoupled circuit | 0.246242 | 0.267780 | 0.248956 |
| AB before recombination | 0.289490 | 0.307142 | 0.291787 |
| AB with echo and original reflections | 0.256931 | 0.277744 | 0.259573 |
| AB with echo, reflections removed | 0.268694 | 0.287466 | 0.271177 |
| Weak AB with echo, reflections removed | 0.248592 | 0.269723 | 0.251298 |
| Multiscale before recombination | 0.373637 | 0.388233 | 0.375303 |
| Multiscale with echo and original reflections | 0.273815 | 0.293750 | 0.276378 |
| Multiscale with echo, reflections removed | 0.306573 | 0.323171 | 0.308777 |

The six finite-shot readouts per observation set sample the analytically or numerically evaluated ideal measurement law. Using the same terminal reflections and $16D$ budget, the AB echo improved over AB on 63 of 72 cases. Its mean difference was −0.029398, paired 95% interval [−0.038378, −0.020418]. The multiscale echo improved over the earlier multiscale circuit on all 72, mean difference −0.094483 [−0.112890, −0.076076]. Both lost to the classical selector on all 72. The uncoupled circuit also had lower mean error. The locally shrinking version did not give the lowest average error on these structured densities.

### Adaptive test and independent replication

Start from the selected classical pilot. Use the same validation rows to compare five choices on its training fit, then refit on all rows. The choices are no interaction, weak AB, AB and BA without terminal reflections, and AB with the reflections. Every nontrivial choice includes the protected inverse. The finite procedure measures each of the five candidates with $16D$ shots and the final density with another $16D$. The exact version uses the ideal probability laws.

In the initial 144-case test, ideal tuning gave 0.176696 versus 0.176847 for the classical selector. The estimated difference was −0.000151 [−0.000580, +0.000278]. The finite procedure gave 0.210429. I froze the candidate list and repeated the test on 48 new datasets in each of twelve family and sample-size groups. The replication uses six independent complete validation-and-readout repetitions per observation set.

| Replication on 576 new datasets | Mean H | Difference from classical | Approximate 95% interval for difference |
|---|---:|---:|---:|
| Classical selector returned directly | 0.177013 | 0 | — |
| Exact selection and exact final probabilities | 0.176848 | −0.000165 | [−0.000373, +0.000043] |
| Measured selection and exact final probabilities | 0.179478 | +0.002465 | [+0.002204, +0.002727] |
| Measured selection and final readout | 0.210437 | +0.033424 | [+0.033203, +0.033646] |
| Skip final resampling when the uncoupled model wins | 0.203361 | +0.026348 | [+0.025699, +0.026997] |

Intervals in the replication are based on paired dataset means within the twelve fixed groups and use a Welch–Satterthwaite approximation. Earlier intervals use unstratified paired Student comparisons. They describe the tested family mix. Exact selection chose no interaction 252 times and improved the score in 140 cases, tied in 252 and lost in 184. The small gain in the overall exact mean remains inconclusive. The finite circuit lost on all 576 dataset-level averages. Skipping unnecessary resampling gave 18 wins, 39 ties and 519 losses.

The exact version is itself computed by the classical convolution algorithm. Even a larger statistical gain for that rule would require a separate runtime comparison to establish a quantum advantage.

## 7. Runtime and the cost of returning a density

**No physical quantum processor was used.** Timing starts with ordinary observation rows and ends with 1,024 density queries. The compiled programs use [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010), reversible membership tests, a phase on the antisymmetric scattering sector, uncomputation, inverse Fourier transforms and the final Householder. The circuit host prepares the gate descriptions and decodes individual joint words. Raw measurement words drawn in advance from the corresponding ideal two-register states are returned instantly. Simulation, quantum device execution, routing, transfer and queueing are excluded.

| Fixed workflow, 12 matched cases | Median time |
|---|---:|
| Direct half-count pilot | 0.285 ms |
| Classical selection and refit | 0.915 ms |
| Exact CPU convolution for reflected AB echo | 8.639 ms |
| AB echo host, no terminal reflections | 35.964 ms |
| AB echo host, original reflections, compiled | 66.913 ms |
| AB echo host, original reflections, literal | 67.376 ms |
| Multiscale echo host, original reflections, compiled | 67.472 ms |

The fixed experiment takes the median across twelve case medians of five randomized warm repetitions. At the median 65,536 shots, the compiled reflected AB circuit applies 4.42 billion logical gates including all loaders and uncomputation. The unreflected version applies 2.26 billion. Each Toffoli and controlled phase counts once. The counts exclude measurement and native-device decomposition.

| Adaptive workflow, 12 replication cases | Median time |
|---|---:|
| Classical selector only | 0.833 ms |
| Classical convolution for exact adaptive echo | 28.422 ms |
| Adaptive echo host with instantaneous device replies | 200.854 ms |

Adaptive timing uses one input per replication group and three randomized warm repetitions. It includes all five validation programs, the final program, model selection, decoding and queries. The median budget was 393,216 preparations and 12.88 billion logical gate applications. The host was slower than the selector in all twelve cases. Recorded runs used an Intel Core i9-14900HX with numerical-library threads limited to one. The Python compiler spends substantial time emitting OpenQASM. These are implementation timings. They do not determine a hardware lower bound.

For this generic loader there are $\Theta(D)$ gates per preparation and the explicit output table uses $16D$ final shots, hence $\Theta(D^2)$ gate applications at the stated budget. More generally, a plain histogram from $L\le D$ shots has support at most $L$. Against uniformity this implies $H^2\ge1-\sqrt{L/D}$ by Cauchy–Schwarz. This support argument is specific to returning the raw histogram. Other outputs or smoothing rules would need their own analysis.

## 8. Interpretation

The echo fixes the previous first-order distortion without erasing the interaction. Unit response also passes the pilot's small random fluctuations through at first order. The nonlinear correction begins only at cubic order and depends on the particular feature combination. This explains why the exact estimator can improve some datasets yet fail to show a reliable average gain. Measurement adds another source of uncertainty to a pilot already available from the observations. The phase test is a useful check of coherent recombination. The tested inference workflow does not establish an advantage over classical density estimation.
