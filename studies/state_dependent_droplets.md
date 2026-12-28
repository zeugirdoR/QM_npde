# State-dependent Droplet interactions without intermediate measurement

**The answer is negative for the two circuits analyzed here.** One updates the gradient of a polynomial approximation to the original ignorance. A second, less expensive circuit updates a pure-state projector by replaying its own preparation coherently. Both operate without tomography, classical feedback during evolution or postselection. The second escapes the previous rank bound, yet an exact classical algorithm still tracks it with two arrays of length $D$, the number of density cells.

On 576 additional multivariate datasets the tuned circuit with exact probabilities improved on a classical square-root blend by 0.00001839 in mean Hellinger distance. A classical estimator using just the initial gradient was slightly better on average, with an interval that includes a tie. At both finite measurement budgets the circuit was worse than that gradient estimator. There is no demonstrated joint speed and accuracy advantage. All results are simulations or CPU measurements.

![Hellinger comparisons and runtime](state_results.png)

## 1. The exact coupling selected by the loss

Use the normalization in *Spacetime From Ignorance*, particularly the Hellinger–Hilbert identity and the self-dual action. For normalized laws,

$$
I_{1/2}(p:q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q).
$$

On the grid $G=(\mathbb Z_B)^d$, $D=B^d$, prepare two copies of a known pilot root $s$. The position registers are $a,z$. The fixed readout $R$ reflects the second register by $J_s=I-2uu^T$ with $u=(s+e_0)/\|s+e_0\|$ and computes $x=a-z$ coordinatewise modulo $B$. Measuring both addresses and doing the subtraction classically is equivalent. Since $J_ss=-e_0$, the pilot gives $q=s^2$. Every pair of addresses contributes to one output cell.

For this section use decoded coordinates. Set $\Pi_x=|x\rangle\langle x|\otimes I$, $q_x=\mathrm{Tr}(\rho\Pi_x)$ and let $b$ be the normalized target root. Let $\epsilon=10^{-6}$ regularize the slope at zero for the direct-score approach. The true density never enters the learner. Its empirical objective is

$$
L_\epsilon=1-\sum_x b_x\sqrt{(1-\epsilon)q_x+\epsilon/D},
\qquad
D_\rho=\sum_x \frac{(1-\epsilon)b_x}{\sqrt{(1-\epsilon)q_x+\epsilon/D}}\,\Pi_x.
$$

For a skew-Hermitian generator $K$, $\dot\rho=[K,\rho]$ gives $\dot L_\epsilon=-\tfrac12\operatorname{Re}\langle [D_\rho,\rho],K\rangle_F$. Keep the previous sector geometry. For $T_h=S_h\otimes S_h$ a simultaneous shift, $C_h=RT_hR^\dagger$ and

$$
\mathcal M(X)=X-\frac1{2d}\sum_{h=\pm e_j} C_hXC_h^\dagger.
$$

In physical momentum coordinates $\mathcal M$ multiplies each entry by the nonnegative transfer weight $W_{ij}=1-d^{-1}\sum_\alpha\cos(2\pi(P_i-P_j)_\alpha/B)$, where $P_i$ denotes total momentum. Entries with $W_{ij}=0$ are forbidden. Minimizing $\dot L_\epsilon+\tfrac14\sum_{W_{ij}>0}|K_{ij}|^2/W_{ij}$ gives

$$
\boxed{K(\rho)=\mathcal M([D_\rho,\rho]),\qquad
H_{\rm eff}(\rho)=iK(\rho),\qquad
\dot\rho=[K(\rho),\rho].}
$$

In these last two equations $H_{\rm eff}$ is a dimensionless effective Hamiltonian. The dot denotes the direction of the learning flow. For $X=[D_\rho,\rho]$ one has $\dot L_\epsilon=-\langle X,\mathcal M(X)\rangle_F/2\leq0$. This is local descent of the specified empirical objective. The permitted channels, control cost, reference frame, estimator of $b$ and pulse lengths are design choices. The ignorance functional does not fix them.

**Physical issue.** A fixed unitary on one unknown register is linear and cannot directly implement this nonlinear flow. Even a fixed finite number of unknown copies cannot implement the exact derivative universally. In the two-cell example derived in the [count-control supplement](bernstein.md), the required derivative for $\epsilon=0$ is $2\cos\theta\sin^2\theta$ on an open interval. A fixed circuit on finitely many density matrices can only produce trigonometric polynomials in $2\theta$ on that family. A separate algebraic obstruction holds with a positive floor. This argument allows approximation and access to a known preparation circuit and its inverse. It does not rule out other quantum learning protocols.

For comparison, even the exact **ideal** pure-state vector field has a direct classical evaluation. Set $z=D_\rho\psi$ and use $\rho=|\psi\rangle\langle\psi|$. Its action on $\psi$ is a weighted sum of
$C_hz\,\langle C_h\psi,\psi\rangle-C_h\psi\,\langle C_hz,\psi\rangle$ including the identity frame. A dense evaluation uses $O(dD^2)$ arithmetic per derivative with address maps precomputed. This does not bound the number of integration steps needed at a desired tolerance.

## 2. Two implementations and what each approximates

### A. Refresh the decoded probabilities coherently

Use $m$ extra copies as quantum controls, one partner pair and one retained pair. Reversibly count matching cell labels without measuring them. With $f(u)=\sqrt{(1-\epsilon)u+\epsilon/D}$ and $N_x$ the count for label $x$, the diagonal score programmed into the controlled interaction is

$$
g_x(N_x)=2(m+1)b_x
\left[f\left(\frac{N_x+1}{m+1}\right)-f\left(\frac{N_x}{m+1}\right)\right].
$$

The partial swap generated by $[\sum_xg_x(N_x)\Pi_x\otimes I,\mathsf{SWAP}]$, combined with coherent translated branches, realizes the first derivative for the Bernstein polynomial of $f$. The score converges to the original derivative at fixed grid size and positive floor. The global operation stays linear and unitary. The reduced state can become mixed. This use of identical preparations is related to [quantum principal component analysis](https://arxiv.org/abs/1307.0401). The count formula, sector geometry and tests here concern this particular density learner.

There are two distinct errors, from the approximation to $f$ and from finite pulses. In the four-cell constructed example, four steps at $m=63$ gave Hellinger distance 0.002414 from the integrated exact-score flow. This implementation uses $65^4=17,850,625$ initial pairs per retained sample. No runs are rejected. A classical calculation contracts one reduced matrix per level and sums count moments for at most three distinct labels, avoiding the tree of preparations. The supplement derives a conservative polynomial bound and gives direct quantum-state checks.

**Population test.** On an additional 192 independent 2D datasets from four piecewise-constant densities on a $2\times2$ grid, we used 128 and 1,024 observations, 24 seeds per combination, two steps of 0.125, and exact continuous losses. This small benchmark tests the actual count update. The exact-score ODE row is a classical reference.

| Method | Mean H |
|---|---:|
| Classical root blend | 0.03463829 |
| Coherent projector circuit from section B | 0.03469919 |
| Integrated exact-score ODE | 0.03470260 |
| Count controls with 1, 3, 15, 31 extra copies | 0.04391238, 0.03611535, 0.03915412, 0.03619443 |

For $m=3$ the exact circuit-minus-blend difference was +0.001477 [0.000799, 0.002155]. At 131,072 total shots its mean H rose to 0.03630616. At $m=31$ the corresponding sampled mean was 0.03633443. These controls did not beat the blend. The physical time of the count circuit was not measured.

### B. Refresh a projector using the circuit itself

A less costly route uses an upper bound on the original unfloored Hellinger loss. In position coordinates choose the fixed anchor $a=b\otimes s$, $A=|a\rangle\langle a|$. For a pure current state $\psi_t$ put $P_t=|\psi_t\rangle\langle\psi_t|$. After the router $Ra=-b\otimes e_0$. The triangle inequality in each measured block gives

$$
|\langle a,\psi_t\rangle|\le\sum_x b_x\sqrt{q_x},
\quad
H^2(b^2,q)\le 1-\sqrt{\operatorname{Tr}(AP_t)}.
$$

There is equality at the pilot. Maximizing $\operatorname{Tr}(AP_t)$ minimizes this upper bound. Its derivative gives the same descent direction as the unfloored loss at a positive pilot, up to the overlap factor. Indeed $D_{\rho_0}\psi_0$ in decoded coordinates equals $-b\otimes e_0$ at $\epsilon=0$ for strictly positive $s$. Away from the pilot the two objectives can differ. The bound remains valid with zero pilot entries. No division by a zero pilot is used. The projector rule below implements the gradient of half the negative squared overlap. It is an explicitly chosen surrogate for the original score.

Write $\mathcal M_0$ for the position-basis mask, using $T_h$ in place of $C_h$. The same constrained minimization now yields $K_t=\mathcal M_0([A,P_t])$. At each round let $U_t|0\rangle=\psi_t$ and define

$$
V_\sigma=U_t\left[I+(\sigma i-1)|0\rangle\langle0|\right]U_t^\dagger,
\quad
A_\sigma=V_\sigma A V_\sigma^\dagger,\qquad \sigma=\pm1.
$$

Direct multiplication gives $\tfrac i2(A_+-A_-)=[A,P_t]$. Thus the **actual circuit** successively applies

$$
\exp\left(\frac{i\sigma\eta w_h}{2}T_h A_\sigma T_h^\dagger\right),
\quad w_0=1,\quad w_{\pm e_j}=-1/(2d).
$$

Use the center first, then negative and positive shifts on successive axes, and $+$ followed by $-$ at each shift. Each rank-one phase uses a load, a zero-address phase and the inverse load. The input preparation is replayed coherently inside the next round. Its matrix elements never have to be estimated. The product is $I+\eta K_t+O(\eta^2)$, while all statistical tests evaluate the **actual finite gate product**. The comparison called frozen uses $P_0$ in every round and still evolves the state. This construction is related to [double-bracket quantum evolution](https://arxiv.org/abs/2412.04554) and uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010) to load the known roots.

The entire schedule is fixed after the input data have been processed. No measurement result is sent back to set a coupling. At the logical level the circuit is one known unitary containing preparations, inverses and phases. The effective dependence on the state requires the known procedure that made it. It cannot be applied as described to an arbitrary unknown input supplied once.

## 3. Why the growing rank still admits an exact simulator

The previous fixed-direction restriction was a joint matrix rank of at most $2d+2$. In a stress test on an $8\times8$ grid with random positive roots and $\eta=0.42$, the new measured amplitude matrix had ranks 5, 13, 25, 39, 59 and 64 at rounds 1, 2, 3, 4, 6 and 8 respectively, counting singular values above $10^{-10}$. Eight rounds still gave 53 above $10^{-6}$. This is one controlled example and is independent of the density benchmark.

**A different restriction survives.** At every depth the position-basis state belongs to the linear span of all joint translations of just two products,

$$
\boxed{\psi_t=\sum_{h\in G}(\alpha_h S_hs+\beta_h S_hb)\otimes S_hs.}
$$

The pilot is in the span. Each phase adds a scalar multiple of its axis $T_h[a+(\sigma i-1)\psi_t\langle\psi_t,a\rangle]$. This is again in the span because translations compose. Induction proves the formula. After $t$ steps the occupied shifts lie within grid distance $t$ of zero, at most $\min(D,1+2d+2d^2)$ at two steps.

The Gram matrix of these product vectors has four circulant blocks. For $f_j,f_k\in\{s,b\}$ its entry at $h,h'$ is
$\langle S_hf_j,S_{h'}f_k\rangle\langle S_hs,S_{h'}s\rangle$. Only $h-h'$ matters. Four FFT kernels suffice. The code evaluates the Gram action once for the state and once for each signed axis per round. Shifting the axes and their Gram images gives each overlap by a vector dot product. Evolution uses two complex coefficient arrays of length $D$, $O(D)$ scratch at fixed dimension and $O(t D(\log D+d))$ arithmetic under grid shift operations, excluding the final readout and the shared pilots. The update is exact in arithmetic precision and the cost grows linearly with rounds.

For $r$ occupied shifts, fold the factors after the second-arm reflection. If $T_{az}=\sum_i F_i(a)G_i(z)$ with real $G_i$, write $\check y(x)=y(-x)$. Then

$$
q=\sum_{i,j}\operatorname{Re}(F_i\overline F_j)*\check{(G_iG_j)} .
$$

This costs $O(r^2D\log D)$ arithmetic. The **readout.py** alternative streams one row at a time at any depth. Before reflection, row $a$ is the convolution of $s$ with $h\mapsto\alpha_hs(a-h)+\beta_hb(a-h)$. Reflect, square and add to the appropriate cells. This gives the complete law in $O(D^2\log D)$ time and linear space at fixed dimension, even at full rank. Joint outcomes can also be drawn by sampling the row marginal and then its conditional column. No outcomes are rejected. These complexities are relative to the explicit grid and loaders. $D=B^d$ can still be exponential in the number of coordinates.

A further optional approximation uses the dominant real second-register subspace. For discarded squared norm $\delta$, Hellinger error after normalizing the retained vector is at most $\sqrt{1-\sqrt{1-\delta}}$ by the overlap bound. All quoted accuracy results use the untruncated probabilities.

## 4. What was actually tested

### The seven-qubit circuits

Two logical registers of two qubits each encode a $2\times2$ grid, with three work qubits. The fitted example **live_fit.qasm** uses 128 observations from a two-dimensional checkerboard law. Its ideal cell probabilities were $(0.418452,0.062440,0.055142,0.463966)$. A simulated run produced counts $(54{,}970,8{,}108,7{,}330,60{,}664)$, summing to all 131,072 shots. The 26,157-gate program agreed with the compressed simulator to $1.71\times10^{-13}$ per cell.

A higher-contrast diagnostic uses $s\propto(7,2,5,1)$, $b\propto(2,4,1,8)$ and two steps of $\eta=1$. The active and control programs have **the same ordered gate types and qubit locations**, 28,539 logical gates each. The second-round reference preparation in the control uses $s$ as its own anchor. The two signed phases then cancel on every shift and the reference remains the pilot. Both programs still perform the first learning step. The control is padded to match the logical gates, independent of the faster frozen implementation used for timing.

| File | Ideal mean of $c[0]\oplus c[2]$ |
|---|---:|
| refresh_on.qasm | 0.58755356 |
| refresh_off.qasm | 0.52345847 |

Average the bit over every shot. Physical compilation could remove cancelling operations, so compare the actual transpiled schedules before using the pair on hardware. A parity difference tests this change of reference. It cannot certify a computational advantage or entanglement by itself.

### Independent checks

* Direct dense dynamics and the compressed simulator agreed on 100 examples to within $8.89\times10^{-16}$ in cell probability. Twenty central-difference tests of the projector derivative had maximum amplitude error $8.57\times10^{-12}$.
* Twenty-four small serialized circuits were independently simulated including work qubits. All work qubits ended clean. Maximum decoded probability error was below $2.01\times10^{-13}$. The fitted and matched diagnostic programs were checked separately.
* Forty-eight streamed laws agreed with dense and factorized readouts to within $2.89\times10^{-15}$. An additional 144 truncations satisfied their Hellinger bounds. The direct count circuit was checked independently on both pure and mixed states in the supplement.

## 5. Hellinger accuracy from observations

### Inputs and controls

We reused the classical pilot from the previous sector test. It selects thresholded Fourier counts, cosine coefficients of square-root counts or a histogram, and checks dyadic square-root filters on a 75/25 split before refitting on all rows. The four additional fits omit one of four consecutive quarters of the independent sample in turn. Write $b_*$ for their mean root and $b=b_*/\|b_*\|$. The classical host constructs these inputs once. The costs are charged to each estimator using them. This is a hybrid learning experiment with ordinary classical observations.

The normalized square of $(1-\lambda)s+\lambda b_*$ is the classical Hellinger barycenter of the pilot and four subset fits, with combined subset weight $\lambda$. The classical **initial-gradient** control uses the same inputs. With $s_h=S_hs$, $b_h=S_hb$, $c_h=\langle s_h,s\rangle$ and $d_h=\langle b_h,s\rangle$, differentiation of the initially occupied column gives

$$
v=\langle s,b\rangle\sum_h w_h(c_h^3 b_h-d_hc_h^2 s_h),\qquad
q_{\rm grad}=\frac{(s+\gamma v)^2}{\|s+\gamma v\|^2}.
$$

This takes $O(dD)$ arithmetic after fitting. It has no recursive updates and no shot noise. We used $\gamma=0.375$, the total strength selected for the frozen comparator. It was added as a control for the final replication. No per-input access to the true loss was used for any prediction.

The six continuous synthetic families were a curved 2D ridge, periodic 4D chain, 4D beta mixture, 6D joint dependence with uniform proper marginals, 3D block law and nonlinear conditional 4D beta model. The grids use 256 cells for the ridge and 4,096 for each other family. Sample sizes are 4,096 and 65,536. For a fitted histogram the continuous loss is

$$
H(f,\hat f)=\sqrt{1-\sqrt D\sum_x\sqrt{q_x}\int_{\mathrm{cell}\ x}\sqrt{f(z)}\,dz}.
$$

The integrals use exact block masses, Fourier integration with a convergence check for the joint and extra harmonic laws, or eight independently scrambled Sobol rules of $2^{19}$ points each. Common grids and integration rules are used for every method. The score includes discretization error. We average $H$, without squaring it. Finite-shot results average six independent multinomial losses for each dataset and budget before computing paired intervals.

### Starting setting and sensitivity

The starting circuit has two steps of $\eta=0.125$. The root blend uses $\lambda=0.25$. There were 24 datasets per family and size in each of two paired suites, plus 48 separate two-harmonic datasets per suite. One suite reused observations from the previous sector test. The second used new observations.

| Mean H on 288 main cases | Reused | New |
|---|---:|---:|
| Pilot | 0.17565240 | 0.17598867 |
| Previous sector method | 0.17550474 | 0.17582579 |
| Classical blend | 0.17549794 | 0.17578924 |
| Projector fixed at pilot | 0.17548257 | 0.17580844 |
| Projector refreshed | 0.17548986 | 0.17581616 |
| Refreshed at 32,768 shots per cell | 0.17552376 | 0.17584928 |

On all 288 new cases the second step increased the empirical affinity. Mean slack between the affinity and its projector bound after two rounds was $1.53\times10^{-6}$. Population error was higher than the frozen version by 7.72 millionths [4.34, 11.10]. The new two-harmonic cases gave refreshed minus blend +34.01 millionths [−23.60, 91.62]. Improved training fit need not imply improved density estimation.

For an exploratory sweep, total circuit strengths $2\eta$ and blend weights were each chosen from $\{0.125,0.25,0.375,0.5\}$. Using the **reused** suite's true mean losses as development data selected 0.5 for the refreshed circuit, 0.375 for the frozen circuit and 0.25 for the blend. In the initial new suite, the tuned refreshed-minus-blend difference was −29.06 millionths [−59.88, 1.75]. A separate replication followed with those settings held fixed.

### Independent replication on 576 additional datasets

There are 48 independent datasets per family and sample size. Reported 95% intervals are nominal paired intervals using the average of the twelve stratum means, within-stratum variances and Welch–Satterthwaite degrees of freedom. The intervals are conditional on these synthetic families, with no adjustment for model search, multiplicity, numerical integration or hardware noise. Negative differences favor the refreshed circuit.

| Method | Mean H |
|---|---:|
| Root blend | 0.17555613 |
| Classical initial-gradient estimator | 0.17553518 |
| Frozen projector, tuned | 0.17553310 |
| Frozen projector at the refreshed strength | 0.17554181 |
| **Refreshed projector, exact probabilities** | **0.17553774** |
| Refreshed, 32,768 shots per cell | 0.17557065 |
| Refreshed, 131,072 shots per cell | 0.17554675 |

| Refreshed minus comparator | Difference in millionths of H | 95% interval |
|---|---:|---:|
| Exact minus blend | −18.39 | [−35.53, −1.26] |
| Exact minus initial gradient | +2.56 | [−4.69, 9.80] |
| Exact minus tuned frozen | +4.63 | [−2.65, 11.91] |
| Exact minus frozen at same strength | −4.08 | [−8.92, 0.77] |
| 32,768 shots per cell minus initial gradient | +35.47 | [28.17, 42.77] |
| 131,072 shots per cell minus initial gradient | +11.57 | [4.32, 18.83] |

The exact refreshed estimate beat the blend in 356 of 576 cases. The mean advantage is about 0.0105% of the blend's mean H. It varied by family, from a decrease of 190.64 millionths on the mixture to an increase of 100.40 millionths on the nonlinear conditional model. Neither sampled comparison with the blend separated from zero at the nominal 95% level. Against the classical gradient estimator, the sampled method won 168 of 576 cases at the smaller budget and 231 at the larger one. There is no evidence here that the refresh itself accounts for an accuracy advantage over an equally informed classical estimator.

## 6. Runtime and circuit resources

The timed workflow starts with the observation array and ends after 1,024 evaluated density queries. It uses the first replication dataset of each of the twelve strata. Results are medians across the twelve within-case medians, with one warmup and five measured trials in randomized order per method. Python 3.12.3 on an Intel Core i9-14900HX, one thread per numerical library.

| Implementation | Median ms |
|---|---:|
| Original pilot | 1.72 |
| Classical root blend | 8.63 |
| Classical initial gradient | 8.73 |
| Exact CPU evaluation of the frozen circuit | 14.83 |
| Exact CPU evaluation of the refreshed circuit | 63.22 |
| CPU evaluation with $10^{-6}$ Hellinger tolerance | 50.79 |
| Circuit host, compilation entirely free, immediate counts | 8.75 |
| Circuit host building a reusable gate program, immediate counts | 21.92 |

The two host timings both give the device a complete, precomputed histogram instantly. The program-building path includes input fitting, synthesis of the reusable instruction blocks, result normalization and queries. It excludes expansion of the full program, transmission, device time, raw count aggregation, error correction and queueing. These are optimistic software scenarios. They give no bound on the fastest possible hardware implementation.

For the compiled programs let $n=2d+1$. The signed projectors in each shift share phase operations. The compiler merges the middle two and cancels the first inverse of the previous state preparation against that preparation. Excluding the final router, the resulting recursive gate count has the form $L_{t+1}=(6n-1)L_t+4nL_A+5nL_{\rm phase}+2\sum_h L_{T_h}$. The compact program reuses subroutines in memory. Physical execution still invokes them repeatedly.

At 32,768 shots per cell, the replication median was 47 logical wires, 70,047,344 logical gates per preparation and 134,217,728 shots, about $9.40\times10^{15}$ logical gate applications for a fit. This counts the described implementation before native transpilation. Multinomial sampling simulated final histograms without executing that number of gates or making any physical measurements. Resources in the replication and the first timing study are recorded separately.

## 7. Interpretation

There are three distinct results. An exact state-dependent descent law follows once the score and interaction metric are specified. Coherent implementations can use additional copies or replay a preparation circuit, with very different costs. A large Schmidt rank still permits efficient classical prediction when all interaction axes lie in the translations of two known product states.

For this task the initial-gradient estimator captures the observed statistical gain at low cost. A future circuit would have to escape the translated-product representation while keeping the observation loading, repeated preparation and density readout affordable. Neither the numerical evidence nor the algebra here establishes a universal impossibility of quantum density estimation.
