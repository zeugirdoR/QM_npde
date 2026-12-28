# Signed ignorance gradients from two interacting Droplet populations

**The interaction generates a signed update without receiving a signed score. It is exactly classically simulable.** The best exchange circuit on development data beat matched dephasing in the primary test. Three full-data classical estimators had lower mean Hellinger distance on the ordinary densities. One of them also won on the higher-order laws. The two-population fit required more CPU time even when charging the quantum workflow only for the host work in this implementation.

The strongest positive result is a finite-time descent theorem for a simultaneous exchange. The strongest limitation is an exact classical recurrence that survives noncommutation, repeated encounters and a second coupling that increases entanglement. There is no evidence here of a general computational advantage. All circuits were evaluated by ideal simulation. No quantum processor was timed.

![Paired Hellinger differences for coherent and dephased circuits and classical estimators](two_populations.png)

## 1. What follows from ignorance

For the self-dual divergence in Spacetime_From_Ignorance.tex, equations I-delta and hellinger-hilbert, take normalized masses on a common grid,

$$
I(p:q)=2\|\sqrt p-\sqrt q\|^2=4(1-\langle\sqrt p,\sqrt q\rangle)=4H^2(p,q).
$$

The same objective results from one specialization of the escort action in equations two-actions and droplet. Use counting measure on $D$ hypotheses, unit reference, $\nu=\beta=1/2$, and $D_y=I(\delta_y:p)=4(1-\sqrt{p_y})$. On the normalized simplex,

$$
\mathcal A'(q)=\sum_y D_y\sqrt{q_y}+2\sum_y(\sqrt{q_y}-1)^2
=2D-2+I(p:q).
$$

The statistical criterion fixes how to score a variation. The choice of hypotheses, the normalized constraint, the split into independent populations, the tangent dictionary, and the physical realization below are design choices. Ignorance minimization alone leaves multiple Hamiltonians possible.

### Prepare two populations independently

Take independent blocks $A$ and $B$ from the observations. Population A loads a fitted reference $|r\rangle$ with $r=\sqrt{q_0}$. Population B loads $|b\rangle$ with $b=\sqrt{\hat p_B}$ from counts in B. An alternative fits a smooth root on B only. These are two coherent distributions, each on a register of $\log_2 D$ qubits. There is no qubit per observation. Both inputs are prepared from ordinary classical rows.

A alone determines mass tangents $d_e$, each with zero total mass. On the reference support define

$$
v_e=d_e/r,\qquad J_e=\|v_e\|^2,\qquad
u_e=v_e/\sqrt{J_e},\qquad
g_e=-\left.\frac{d}{da}I(b^2:q_0+a d_e)\right|_{0}
=2\sqrt{J_e}\,u_e^\top b .
$$

Products, squares and divisions of cell vectors are componentwise unless a matrix operation is shown. Since $r^\top v_e=0$, every $u_e$ is perpendicular to $r$. Cells outside the support are fixed. The code projects off floating-point roundoff along $r$ and drops $J_e\le10^{-22}$. The score $g_e$ can have either sign. It is a gradient relative to a finite second sample. The expectation of a square root of empirical frequency need not equal the square root of the true probability.

For a local, diagonally regularized surrogate maximize
$\sum_e [g_e a_e-(J_e+\lambda/m_B)a_e^2/2]$, with $m_B$ observations in B. Its solution is $a_e=g_e/(J_e+\lambda/m_B)$. This is a chosen positive preconditioner. It ignores off-diagonal overlaps between directions. Define

$$
w_e=\frac{J_e}{J_e+\lambda/m_B},\quad K=\sum_e w_e u_eu_e^\top\succeq0,\quad h=r^\top b .
$$

The angles use only A, the known sample size of B and frozen calibration parameters. The circuit never receives $h$, $u_e^\top b$, $g_e$ or a classically calculated cross-population sign. The simulator evaluates projections to predict what that circuit does.

### The measured sign

For one edge use two independent two-level rotations. The first transfers a tangent excitation between populations. The second creates or removes a pair of excitations. With $|x,y\rangle=|x\rangle_A|y\rangle_B$ and $\hbar=1$, define

$$
H_e=i w_e\left[
|u_e,r\rangle\langle r,u_e|-|r,u_e\rangle\langle u_e,r|
+\gamma\left(|u_e,u_e\rangle\langle r,r|-|r,r\rangle\langle u_e,u_e|\right)
\right].
$$

Apply $e^{-i(t/L)H_e}$ in lexicographic order for $L$ sweeps, retaining the same B throughout. The rotation angles are $\theta_e=tw_e/L$ and $\phi_e=\gamma\theta_e$. Different directions generally overlap, so the gates need not commute. Measure A in the cell basis and marginalize B. No mid-circuit measurement, feedback, reset of B between pulses, rejection of outcomes or state tomography is used. The hardware output is a histogram. The exact probabilities below serve as an ideal limit.

Starting from $|r,b\rangle$, the derivative of the joint state at zero is $|Kb,r\rangle+\gamma h\sum_e w_e|u_e,u_e\rangle$. Taking the partial trace gives

$$
\dot q_A(0)=2h(1+\gamma)\,r\odot Kb
=h(1+\gamma)\sum_e\frac{g_e}{J_e+\lambda/m_B}\,d_e .
$$

Consequently,

$$
\boxed{\dot I(0)=-4h(1+\gamma)b^\top Kb
=-h(1+\gamma)\sum_e\frac{g_e^2}{J_e+\lambda/m_B}\le0 .}
$$

The sign is produced by amplitudes of the second population projected onto A's directions. An arbitrary reversal of an axis changes both $u_e$ and its projection by a sign and leaves the output unchanged. Reversing a physical pulse does change the output. Strict initial descent requires $h>0$, $\gamma>-1$ and an active projection. All fitted ratios were nonnegative.

**Two-qubit falsifiable prediction.** Take $r=(1,1)/\sqrt2$, $u=(1,-1)/\sqrt2$ and exchange only. Put either counts $(4,1)$ or $(1,4)$ in B. For the same exchange angle $\theta$,

$$
P(A=0)=\tfrac12\ \pm\ 0.3\sin\theta .
$$

The two signs give 0.61480503 and 0.38519497 at $\theta=\pi/8$. Reference dephasing gives 0.5 in both. Only the B loader changes. The two programs each use four CX gates and eight real Y rotations in the supplied construction. This is a direct experiment on the mechanism. A classical two-component calculation also predicts it.

## 2. A finite-time guarantee and its scope

Consider simultaneously applying the sum of exchange generators with $\gamma=0$. This is a separate evolution from the finite ordered product. Let $s=\sin(tK)b$, $x=b^\top s$, $y=\|s\|^2$ and $\tau^2=1-h^2-y$. Propagating the two exchange sectors gives the A marginal

$$
q_i(t)=(h r_i+s_i)^2+\tau^2r_i^2.
$$

The affinity with the second population is a weighted sum of two-dimensional norms. The triangle inequality yields

$$
\begin{aligned}
F&=\sum_i b_i\,\|(h r_i+s_i,\ \tau r_i)\|_2
\ge\|(h^2+x,\ \tau h)\|_2,\\
F^2&\ge h^2+h^2(2x-y)+x^2.
\end{aligned}
$$

For $0\le t\|K\|_{\rm op}\le\pi$, the spectral theorem gives $0\preceq\sin(tK)\preceq I$ and $0\le y\le x$. Therefore $F\ge h$, strictly when $x>0$. If $K=0$ the law is unchanged. The time can be fixed from A alone. This bound guarantees empirical descent for the simultaneous pulse. It neither applies automatically to ordered sweeps nor guarantees better inference about an unknown population.

In the ordinary primary suite, 1,115 out of 1,152 directed fits had active axes. The simultaneous pulse improved its empirical target in all 1,115. It improved the true density in 737 and worsened it in 378. The selected ordered circuit improved its empirical target in all 1,115 active cases and improved the true density in 763. Both positive and negative scores occurred together in 1,027 of the 1,152 fits. Folds share observations, so the paired uncertainty analysis uses datasets as units.

## 3. Why the circuit remains classically tractable

Write the amplitude matrix with rows indexed by A and columns by B as

$$
\Psi=zrr^\top+r v^\top+w r^\top+M,\qquad
M=\sum_{j=1}^E c_j u_j u_j^\top,\qquad v,w\perp r.
$$

Initially $z=h$, $v=b-hr$, $w=0$, $c=0$. Let $U$ have rows $u_j^\top$ and $G=UU^\top$. Each edge produces just two scalar rotations, with $R_\alpha(p,q)=(p\cos\alpha-q\sin\alpha,p\sin\alpha+q\cos\alpha)$.

1. Set $(p,q)=(u_e^\top v,u_e^\top w)$ and $(p',q')=R_{\theta_e}(p,q)$. Add $(p'-p)u_e$ to $v$ and $(q'-q)u_e$ to $w$.
2. Compute $j=u_e^\top M u_e=\sum_k c_kG_{ek}^2$. Set $(z',j')=R_{\phi_e}(z,j)$. Replace $z$ by $z'$ and add $j'-j$ to $c_e$.

The two rotations act on mutually orthogonal sectors. These updates preserve the form of $\Psi$ exactly for arbitrary order, angles and depth. In particular, the complete probability vector is

$$
q_A=(zr+w)^{\odot2}+\|v\|^2r^{\odot2}+2r\odot Mv+\operatorname{diag}(MM^\top).
$$

With $C=\operatorname{diag}(c)$ the last diagonal uses rowwise products of $U^\top C$ and $U^\top CG$. No $D$ by $D$ state is required. With $P$ pulses, dense directions cost $O(DE^2+P(D+E))$ arithmetic and $O(DE+E^2)$ storage after constructing the dictionary. For exchange alone $M=0$, Schmidt rank is at most two, propagation costs $O(PD)$ with $O(D)$ working space beyond the supplied directions, and the resulting density is exact. The simulator has access to precisely the classical arrays used for the two loaders.

For the larger family, the A span lies in $\operatorname{span}(r,u_1,\ldots,u_E)$, so the rank is at most $\min(D,E+1)$. A growing rank does occur. On one fixed 4,096-cell chain development sample with four sweeps, $t=1$, and $\lambda=.01$, the following ranks count singular values above $10^{-10}$.

| Feature sites | Active axes | Exchange only | Pair ratio .05 | Pair ratio .5 |
|---:|---:|---:|---:|---:|
| 4 | 6 | 2 | 7 | 7 |
| 8 | 28 | 2 | 29 | 29 |
| 12 | 66 | 2 | 67 | 67 |
| 16 | 120 | 2 | 121 | 121 |
| 20 | 190 | 2 | 191 | 191 |

At 20 sites and ratio .5 the effective rank $\exp[-\sum_i \sigma_i^2\log(\sigma_i^2)]$ was 37.65 and retaining 99.9% of the norm squared required 79 terms. Feature sites index the dictionary. Each population still used 12 address qubits. The rank illustration tests the mechanism separately from the accuracy benchmark.

The classical cost above is polynomial in the number of explicitly loaded cells and axes. The number of cells itself grows exponentially with dimension at fixed bits per coordinate. The supplied state preparation and full classical density output also scale with that grid. This argument covers this architecture with classical inputs. It supplies no general lower bound for differently encoded quantum data or all quantum inference.

## 4. Experiment design

Use $d$ coordinates and $B_0$ bits per coordinate, giving $D=2^{d B_0}$ equal-volume cells on the unit cube. Split observations in half, fit one directed estimator, swap roles and average the two **mass vectors**. Density heights are $Dq_i$. A second independent study also divided rows into eight blocks. Each pilot then used the other seven blocks, with the remaining block used for B. All runs were fixed before observing circuit outcomes.

**A-only directions.** The pilot uses a classical smoother selected on an internal 75/25 split, root corrections and leave-quarter-out estimates. Decompose the pilot root into orthogonal Walsh bands $r_\emptyset,r_i,r_{ij}$ with $N=d\min(B_0,2)$ feature sites. Nonconstant modes with energy no greater than estimated variance are sorted by their ratio and split among singleton and pair labels. The other modes enter the reference band. The exact selection rules and tiny thresholds are in model.pilot, turns.source and pairamp.encode. For independent signs $s_i=\pm1$ with means $x_i$, form

$$
q_{\rm ind}(x)=\mathbb E_s\left(r_\emptyset+\sum_i s_i r_i+\sum_{i<j}s_i s_j r_{ij}\right)^{\odot2}.
$$

Orthogonality gives a normalized law for every sign vector. Use $q_0=q_{\rm ind}(x,\ldots,x)$ and $d_{ij}=2(1-x^2)\partial_{x_i}\partial_{x_j}q_{\rm ind}$ at equal means. The expectation is evaluated algebraically. Those signs define a dictionary and are distinct from the signs supplied by the second population during interaction.

**Calibration.** Mean Hellinger distance on 96 separate ordinary development samples fixed the primary parameters across both observation sizes. The grid included 1,285 ordered candidates, with the identical grid for dephasing, 365 classical root candidates and 205 simultaneous candidates. The reference tilt values were 0, .60, .80, .93 and .99. Ridge values were .01, .5, 8 and 128. There were empirical and smoothed B loaders, one or four sweeps, and pair ratios 0, .05, .25 and 1 on the single sweep. See tp_tune.py for all combinations, including a zero pulse. Ground truth was used to set benchmark defaults on those development problems. Generalization to new families is an empirical question.

| Method | Tilt | B | Ridge | Time | Pair ratio | Sweeps |
|---|---:|---|---:|---:|---:|---:|
| Selected ordered circuit | .93 | Counts | .01 | 1 | 0 | 4 |
| Independently tuned dephasing | .93 | Smoothed | .01 | 1.55 | 0 | 4 |
| Best nonzero pair coupling | .93 | Counts | .01 | .2 | .05 | 1 |
| Classical root | .93 | Counts | .01 | .5 | 0 | 1 |
| Simultaneous exchange | .93 | Counts | .01 | .3 | 0 | Simultaneous |

The simultaneous time is a fraction of $\pi/\|K\|_{\rm op}$. The classical root normalizes $(r+tKb)^{\odot2}$ by its sum. A separate slope-matched control uses $th$ for exchange. The full-data controls include the original pilot, a second-order quadratic correction across three cuts, a shrinkage estimator using both Walsh and Fourier bands, and a fast validation-selected Fourier, cosine or histogram model. The prior study's pair and signed estimators also appear in the raw tables. They all receive the same total rows and return the same grid resolution.

**Dephasing.** Final reference dephasing on A projects onto $r$ versus its orthogonal complement and forgets the result. This deletes exactly $2r\odot(zw+Mv)$. It is equivalent to choosing a fair global sign for both angles throughout a shot, since conjugating every gate by $2|r\rangle\langle r|-I$ on A flips both angles and leaves the input unchanged. The matched control keeps the coherent settings. The independently tuned control can change settings. A third control pinches after each exchange, equivalent to an independent fair sign at every pulse, and is calculated by second moments. These operations isolate particular coherences. They are not full device noise models.

**Evaluation.** The main test used 48 independent samples per ordinary family and sample size and 32 per higher-order family and sample size. Sample sizes were 4,096 and 65,536. Families were a curved periodic ridge in 2D, a periodic chain and beta mixture in 4D, a joint-only periodic law in 6D, random blocks in 3D, and a bent conditional beta chain in 4D. The other three laws used higher-order binary interactions in 4, 8 and 12 dimensions, with uniform draws inside a cell. The replication used 24 and 16 samples per stratum respectively. All seeds were disjoint between studies and excluded 9,264 prior seeds. These are fresh realizations from previously studied families.

For density $f$, the score is $H=\sqrt{1-\sum_i\sqrt{q_i}\sqrt D\int_{\mathrm{cell}\ i}\sqrt f}$. This includes within-cell approximation error. Integrals were analytic or converged spectral sums for joint, blocks and binary families, with eight scrambled Sobol integrations of $2^{19}$ points for each remaining family. The estimated integration standard error for the primary matched difference was $1.33\times10^{-8}$. Intervals below are paired, stratified Welch intervals with equal weight per family and sample size, conditional on these families and fixed calibration. They are pointwise, without multiplicity correction. The two halves are never counted as independent datasets.

## 5. Accuracy and replication

The table gives mean Hellinger distance for the primary 768 datasets, with exact ideal circuit probabilities. Lower is better. No model receives a family label during fitting.

| Estimator | Ordinary, 576 | Higher-order, 192 |
|---|---:|---:|
| Selected coherent exchange | 0.180740 | 0.032441 |
| Matched final dephasing | 0.180802 | 0.032863 |
| Dephasing after every exchange | 0.180845 | 0.033087 |
| Independently tuned dephasing | 0.180781 | 0.032869 |
| No pulse | 0.180919 | 0.033182 |
| Reversed exchange | 0.181369 | 0.036394 |
| Simultaneous exchange | 0.180763 | 0.032638 |
| Best nonzero pair coupling | 0.180816 | 0.032394 |
| Same pair circuit, dephased | 0.180877 | 0.032818 |
| Strong pair coupling, .25 at original time | 0.275262 | 0.115394 |
| Separately tuned classical root | 0.180758 | 0.032418 |
| Earlier signed classical root | 0.180809 | 0.031712 |
| Full-data pilot | 0.175524 | 0.034040 |
| Full-data quadratic correction | **0.175253** | 0.033170 |
| Full-data Walsh and Fourier shrinkage | 0.175434 | **0.030378** |
| Fast classical model selection | 0.176621 | 0.036990 |

The ordered circuit minus matched final dephasing gave $-0.0000619$ on ordinary densities, 95% interval $[-0.0001010,-0.0000229]$, and $-0.0004219$ on higher-order laws, $[-0.0006031,-0.0002408]$. The corresponding differences against independently calibrated dephasing were $-0.0000409$ and $-0.0004275$. The first of those intervals barely excluded zero. Against separately tuned classical root retraction the ordinary mean improved by $0.0000188$ with 283 wins, 7 ties and 286 losses. At 65,536 rows the root control won that ordinary comparison by $0.0000094$ on average. On higher-order problems the aggregate root difference was inconclusive.

The full-data classical shrinkage rule had a larger and more consistent advantage. Coherent minus shrinkage was $+0.005306$ on ordinary problems, 95% interval $[0.005080,0.005532]$, and $+0.002063$ on higher-order laws, $[0.001533,0.002592]$. This is a single classical comparator across both groups.

### Is the pilot sample fraction responsible?

An independent replication used 384 new datasets and left all calibration settings fixed. Each two-fold estimate and eight-fold estimate below uses the same rows within the replication.

| Estimator | Ordinary, 288 | Higher-order, 96 |
|---|---:|---:|
| Two-fold exchange | 0.180843 | 0.031586 |
| Two-fold matched dephasing | 0.180886 | 0.032099 |
| Eight-fold exchange | 0.175770 | 0.029766 |
| Eight-fold matched dephasing | 0.175814 | 0.029404 |
| Eight-fold dephasing with transferred settings | 0.176008 | 0.027696 |
| Eight-fold no pulse | 0.175891 | 0.029628 |
| Eight-fold classical root | 0.175815 | 0.029615 |
| Full-data quadratic correction | 0.175454 | 0.033330 |
| Full-data Walsh and Fourier shrinkage | 0.175585 | 0.030505 |

With two folds, the ordinary matched difference was $-0.0000430$, 95% interval $[-0.0000978,0.0000118]$. Its sign persisted but the replication alone did not resolve that small effect. The higher-order difference remained negative at $-0.0005134$, $[-0.0007943,-0.0002325]$.

With eight folds, ordinary H fell by $0.005073$ relative to two folds. Most of that improvement also appears with no pulse. The gap to the quadratic classical control was still $+0.000317$, $[0.000117,0.000516]$. On the higher-order suite the eight-fold coherent estimator beat the full-data shrinkage rule but **lost to its own matched dephasing** by $0.000362$, $[0.000174,0.000550]$, and to the classical root by $0.000151$, $[0.000078,0.000224]$. Changing folds also changes B's size, the noise in its root and the ridge weight. This comparison cannot isolate the effect of pilot size alone.

### How many shots?

For each primary dataset, simulate direct measurements of A with half the total budget per direction. Average H over eight independent repetitions of a complete histogram. No shot is discarded or reweighted. These are ideal multinomial draws from the computed circuit laws. No smoothing of the final shot histogram is included.

| Total shots | Ordinary exchange | Ordinary tuned dephased | Higher-order exchange | Higher-order tuned dephased |
|---:|---:|---:|---:|---:|
| 1,024 | 0.563240 | 0.563469 | 0.307908 | 0.307610 |
| 16,384 | 0.256681 | 0.256717 | 0.097994 | 0.097873 |
| 262,144 | 0.188744 | 0.188787 | 0.039843 | 0.040060 |
| 1,048,576 | 0.183248 | 0.183291 | 0.034518 | 0.034904 |
| 16,777,216 | 0.180937 | 0.180978 | 0.032580 | 0.033005 |
| Exact probabilities | 0.180740 | 0.180781 | 0.032441 | 0.032869 |

Even at 16.8 million total shots the ordinary gap to the exact law in mean H exceeded the gain over matched dephasing. The table measures one explicit readout strategy. It is not a lower bound on all possible readouts.

## 6. Runtime and hardware exposure

The following are single-threaded CPU wall times in milliseconds for fitting a complete grid and querying 1,024 points. The primary timing subset used the first two datasets from each family and size, randomized method order, one warm-up and five timed repetitions. Numbers are medians across the medians within each family-size stratum. Replication timings used one dataset per stratum and three timed repetitions. Input generation, reference integration and development tuning were excluded throughout.

| Method | Ordinary ms | Higher-order ms |
|---|---:|---:|
| Exact two-fold exchange simulator | 31.97 | 8.21 |
| Exact matched dephasing simulator | 32.01 | 8.23 |
| Exact independently tuned dephasing simulator | 32.02 | 8.16 |
| Exact nonzero pair simulator | 33.50 | 9.07 |
| Two-fold host work, device cost omitted | 31.42 | 8.16 |
| Two-fold classical root | 31.33 | 8.10 |
| Full-data quadratic correction | 9.00 | 5.13 |
| Full-data Walsh and Fourier shrinkage | 9.83 | 5.30 |
| Fast classical model selection | 0.82 | 0.98 |
| Eight-fold exchange simulator, replication | 131.46 | 41.86 |
| Eight-fold matched dephasing, replication | 130.43 | 41.91 |
| Eight-fold host work, device cost omitted | 129.54 | 42.54 |
| Eight-fold classical root, replication | 128.40 | 42.12 |

The host row builds statistical inputs and a pulse specification, bins 1,024 already available outcomes and queries the density. It omits gate synthesis, upload, state preparation on hardware, device execution, readout latency and transfer. The observed host cost is implementation-specific. It is neither a hardware measurement nor a universal runtime lower bound. Differences at the scale of tenths of a millisecond between matched simulators provide no clear runtime separation.

The explicit compiler uses only real Y rotations and CX gates, with a clean workspace bit for larger registers. The main fitted 3D example uses 384 observations, eight cells, seven qubits, 12 pulses and 1,284 CX gates for each direction. Across all 1,152 ordinary primary directions, the median unoptimized CX count per shot was 5,072,604, including both state loaders. The maximum was 11,945,740. These are construction counts, before routing and optimization. The protocol has no probability-of-success penalty from postselection. The explicit loading, basis changes and repeated sampling are expensive on their own.

## 7. Independent checks and decision

- Two hundred small joint evolutions using dense matrix exponentials agreed with the compressed simulator within $1.45\times10^{-15}$ in A probabilities. One hundred central derivative comparisons had maximum ignorance-slope error $3.84\times10^{-10}$. Fifty independent simultaneous-generator checks agreed within $6.94\times10^{-16}$.
- The compiler was checked on 30 examples with two to 32 cells per population, including general overlapping directions. The 12 fitted 3D programs agreed with the predicted probabilities within $4.97\times10^{-15}$. Exhaustive sign averaging on the small fitted exchange circuits verified the per-pulse pinching recursion.
- The full bundle contains the frozen policies, seed checks, evaluated losses, raw timings, circuit compiler, standalone witnesses, fitted programs and rerun instructions. Fine differences are conditional on these synthetic families, pilots and calibration choices. There is no minimax claim.

**Decision.** The small two-qubit experiment can test whether the other population supplies the sign. It cannot demonstrate computational advantage. A useful next design criterion is to remove the shared, classically enumerable list of tangent directions and the explicit cell table while retaining an independently testable density query. Adding more sweeps or increasing the pair rotation in the present family leaves the exact reduction intact.
