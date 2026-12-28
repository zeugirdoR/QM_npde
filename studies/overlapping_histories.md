# Multiple interacting Droplet excitations with overlapping histories

**The histories interfere, and strong interactions can defeat a small classical tensor network. The tests do not establish a quantum advantage for density estimation.** On five multivariate families with 4,096 cells, the fitted coherent estimator improved on two independently tuned dephased controls. A local classical smoother was more accurate and faster than the cached exact CPU simulation. Adding the circuit to an already good classical estimate gave a small improvement that midpoint dephasing also achieved.

![Paired losses by data family and the CPU time needed to fit and query the estimates](overlapping_histories.png)

## 1. What interferes

Let each of $d$ coordinates have $b$ dyadic bits. Pack a row into an integer $x$, with the low bits of coordinate zero first, so $m=db$ and $D=2^m$. Coordinates are scaled to $[0,1)$. Equip each logical bit with two physical rails. Logical 0 occupies the first rail and logical 1 the second. There is one excitation per pair and $m$ simultaneous excitations. They move between rails within their own pairs and interact with neighboring pairs through occupation-dependent phases. This is a dual-rail implementation. It does not require particles to pass from one pair to another.

In units with $\hbar=1$, use generators and gates

$$
Y_j=i\big(|01\rangle\langle10|-|10\rangle\langle01|\big)_j,\quad
R_j(\theta)=e^{-i\theta Y_j},\quad
C_{j,j+1}=e^{-i\pi n_jn_{j+1}},
$$

where $n_j$ counts the second rail. In the logical basis $R$ has rows $(\cos\theta,-\sin\theta)$ and $(\sin\theta,\cos\theta)$. The collision is a controlled sign. Since $n_j=(I-Z_j)/2$ on the code space, $[Y_j,n_jn_{j+1}]=-iX_j n_{j+1}$. Consecutive layers can therefore change a history's relative phase and then redirect its amplitude.

Each of $L=m$ forward layers rotates every pair. After each layer except the last, collide disjoint adjacent pairs whose left index has the layer's parity. For zero-based indices the exchange angles are

$$
\theta_{\ell j}=a\,2^{-(j\bmod b)}
\left[1+\tfrac14\cos((\ell+1)(j+1))\right](-1)^{\ell+j}.
$$

This fixed inhomogeneous schedule favors changes of low-significance bits. With $V$ the real forward circuit, $N=\sum_j n_j$, apply a common phase kick and reverse the forward circuit,

$$
U=V^T e^{-i\tau N}V,\qquad
K_{yx}=\left|\sum_z V_{zy}V_{zx}e^{-i\tau |z|}\right|^2.
$$

Here $|z|$ counts occupied second rails. The terms $h_z=V_{zy}V_{zx}e^{-i\tau |z|}$ are amplitudes through distinct midpoint configurations. Each already sums many partial histories. The extra probability relative to a completely dephased midpoint is $2\sum_{z<z'}\operatorname{Re}(h_z\overline{h_{z'}})$. At $\tau=0$ all off-diagonal transitions cancel. This is ordinary pairwise interference of path amplitudes under Born's rule. The construction permits many histories, with no claim that the leading beneficial order grows with dimension.

**Gate-level check.** With $m=L=4$, $b=1$, $a=0.55$, $\tau=1.1$ and $x=0$, all 16 midpoint configurations contribute to $y=1$. Interference raises its probability from 0.029942 to 0.086062 and lowers the return probability from 0.533746 to 0.449160. The conditional covariance of output bits 0 and 3 is 0.042584 with collisions and zero to roundoff without them. Their correlation alone would not certify quantum entanglement. Independent physical replay of 56 OpenQASM programs agreed with logical amplitudes and probabilities to within $2.8\times10^{-15}$. The benchmark implementation also agreed with these programs and with additional trials at the fitted angles.

## 2. From a measured row to a density

Draw an observation uniformly, including repeated observations with their multiplicities. With probability $\lambda$ apply the circuit, otherwise return the original label. All choices are made before the shot. Read the second rails and keep every result. The predicted cell masses and density are

$$
p_x=\#\{i:x_i=x\}/n,\qquad
A=(1-\lambda)I+\lambda K,\qquad
q=Ap,\qquad \widehat f(u)=D q_{x(u)} .
$$

No feedback, amplitude reconstruction, coherent data oracle or postselection is used. The circuit contains interference **within a row**. Distinct observations enter as a classical mixture. Because $U$ is symmetric and unitary, $K$ is symmetric and doubly stochastic. Thus for fixed settings the estimator is a linear smoothing operator on the empirical histogram, including when the individual wavefunctions are highly entangled. At $\lambda=1$ every row goes through the interaction. The hybrid tests replace $p$ by an explicitly computed classical pilot and charge its preparation separately.

Use the square-root ignorance objective $\mathcal I=4H^2$ with $H^2(f,\widehat f)=1-\int\sqrt{f\widehat f}$. Set $w_i=\sqrt D\int_{\text{cell }i}\sqrt f$ and $\delta=Kp-p$. Then

$$
\mathcal I(\lambda)=4\left(1-\sum_i w_i\sqrt{p_i+\lambda\delta_i}\right),\quad
\mathcal I'=-2\sum_i\frac{w_i\delta_i}{\sqrt{q_i}},\quad
\mathcal I''=\sum_i\frac{w_i\delta_i^2}{q_i^{3/2}}\ge0 .
$$

Use one-sided limits at zeros. For each candidate circuit, average over the development data and bisect the derivative or take the minimizing endpoint. This gives the mixing weight. A grid search then selects the remaining angles. The ignorance objective selects settings **within** the design. The rails, coupling graph and pulse schedule are engineering choices. Minimizing ignorance to the raw empirical law alone would give the identity. Estimating predictive risk requires a separate source of information.

We used 120 labeled synthetic development datasets, 10 per ordinary family and sample size. The final grid contained 18 exchange scales and 12 kicks. The scale grid was expanded on development data. One policy per sample size was frozen before the main and repeat tests. For the raw estimator the settings were

| Observations | $a$ | $\tau$ | $\lambda$ |
|---:|---:|---:|---:|
| 4,096 | 1.65 | 0.125 | 0.768286 |
| 65,536 | 1.65 | 0.040 | 0.110733 |

These are offline settings calibrated on known simulation families. No test truth enters a fit. The same settings were transferred to a second resolution without retuning. The experiments measure performance on these families and new samples, with no guarantee for arbitrary densities or grids.

## 3. Classical and dephased comparisons

* **Midpoint dephasing** removes every cross term between distinct $z$ and gives $(V\odot V)^T(V\odot V)$, where $\odot$ is entrywise multiplication. Independent random logical Z masks achieve this average with all shots retained. Randomizing the common kick alone preserves interference within each weight sector.
* **Full dephasing** erases phase after every logical exchange. It is exactly independent bit flips with rates $[1-\prod_\ell\cos^2(2\theta_{\ell j})]/2$. With collisions omitted but coherence retained the rates are $\sin^2(\tau/2)\sin^2(2\sum_\ell\theta_{\ell j})$.
* **Local classical model.** Let $\alpha_{\ell j}=\theta_{\ell j}/a$. A one-exchange history has a sign given by earlier collisions touching that bit. If $c_{jk}(\ell)$ counts those on edge $jk$ before layer $\ell$, sum the signed drives as
  $B_j(x)=\sum_\ell\alpha_{\ell j}(-1)^{\sum_{k:\,|j-k|=1}c_{jk}(\ell)x_k}$.
  Moving the collisions to the left in $V$ and expanding the exchange gates gives
  $K_{x\oplus 2^j,x}=4a^2\sin^2(\tau/2)B_j(x)^2+O(a^4)$.
  Probabilities are even in $a$ by conjugation with the product of logical Z operators. A positive continuation uses a neighboring-bit-dependent flip rate $\sin^2(\tau/2)\sin^2(2aB_j(x))$ and averages forward and reverse sweeps. This classical estimator captures signed path cross terms through second order in $a$. We tuned it independently. Its good predictive performance does not imply exact simulation at large $a$.
* **Quadratic approximation in the kick.** Write $G=V^TNV$. Reality of $G$ implies $K=I+\tau^2 F+O(\tau^4)$, where $F_{yx}=G_{yx}^2$ off the diagonal and the diagonal makes each column sum zero. The matched approximation keeps the fitted $\tau,\lambda$. Positivity was verified on every test grid. Constructing $G$ can still be costly. The approximation tests whether higher orders in the kick improve the result.
* **Other classical baselines** include an independently tuned product smoother by bit significance, an empirical histogram, a validation-selected multivariate pilot, and a square-root spectral estimate. The pilot selects among Fourier, cosine, empirical and pooled grids before a root smoothing step. The spectral estimate uses four delete-group fits to identify noise-sensitive Walsh and Fourier modes for shrinkage. Both use the observations alone.

More detailed derivations, including matrix-free randomized evaluation, appear in the classical simulation note (MH_THEORY.md) in the code archive.

## 4. Accuracy on new observations

Two independent cohorts used 24 replicates per family and sample size apiece. Six ordinary families supplied 576 datasets. They comprise a curved ridge, a periodic chain, a beta mixture, a six-variable joint interaction with uniform proper marginals, random blocks and a bent conditional beta chain. Three additional signed interaction distributions in 4, 8 and 12 binary variables supplied 288 stress datasets. These are **864 distinct held-out datasets**. Compact and fine results reuse the same draws where applicable.

The compact grids have 64–512 cells for ordinary families. The fine grids have 4,096 except for the two-dimensional curve, which stays at 256. The equal-size subset in the figure therefore has five families and 480 datasets. On the stress tests the compact suite contains 4 and 8 variables, while the fine suite adds 12. The continuous score includes within-cell discretization loss. Integrals use exact weights when available, Fourier integration for the six-way law, and eight scrambled Sobol estimates for the remaining smooth laws. The signed laws are evaluated exactly. Scores are means of $H$, so lower is better.

| Estimator | Compact ordinary | Fine ordinary | Fine signed |
|---|---:|---:|---:|
| Empirical histogram | 0.261684 | 0.281756 | 0.107537 |
| **Coherent echo** | **0.259811** | **0.263745** | **0.096609** |
| Midpoint dephased, separately fitted | 0.259903 | 0.267391 | 0.098606 |
| Fully dephased, separately fitted | 0.259941 | 0.268018 | 0.099030 |
| Collision-free, separately fitted | 0.259395 | 0.263989 | 0.095722 |
| Matched quadratic kick | 0.259805 | 0.263601 | 0.096524 |
| Local classical | 0.259057 | 0.258364 | 0.094847 |
| Classical pilot | 0.246724 | 0.175657 | 0.037654 |
| Classical spectral | 0.246321 | 0.175402 | 0.030744 |
| Strong interaction, $L=2m$ | 0.359723 | 0.317353 | 0.283817 |

For compact ordinary data, simply dephasing the fitted circuit without retuning gave 0.315831 at the midpoint and 0.324253 under full dephasing. That comparison overstates the statistical benefit of coherence because dephasing destroys the near-identity cancellation on the return pass. The separately fitted controls above are more informative.

On the 4,096-cell subset, the coherent result minus the midpoint control was $-0.004418$ with a pointwise paired 95% interval $[-0.004433,-0.004404]$. The difference against the local classical model was $+0.006262$ $[0.006212,0.006313]$. The echo beat that local model on the bent chain and lost on the other four families. The intervals use within-family and sample-size paired variances and a Satterthwaite adjustment. They condition on the chosen families, policy and numerical integration, with no multiple-comparison adjustment. The two independent cohorts reproduced the main ordering.

**Sensitivity to bypass.** Forcing $\lambda=1$ and independently selecting settings gave 0.298927 for coherent versus 0.288658 for fully dephased on those same 480 cases. The gap was $+0.010269$ $[0.010227,0.010310]$. On compact ordinary data the analogous pair was 0.259715 versus 0.259601. The search minimized development ignorance on compact grids. It need not minimize mean $H$ on a new resolution. Coherence did not win robustly across these choices.

**Sensitivity to depth.** With $a=0.55,\tau=1.1,\lambda=1,L=2m$ the mean was 0.358768 on the 4,096-cell subset. At 4,096 observations this regime helped relative to the histogram (0.365292 versus 0.427562), but at 65,536 it oversmoothed (0.352245 versus 0.217992). The classical pilot scored 0.211478 and 0.188995 respectively.

**Hybrid initialization.** On the equal-size subset, adding a separately fitted echo to the pilot moved mean $H$ from 0.200237 to 0.199915, beating spectral shrinkage at 0.200134. Midpoint dephasing of the hybrid, independently fitted, reached 0.199913. The tiny $0.000002$ difference favors dephasing. On all six fine ordinary families, pilot plus echo scored 0.175386 against 0.175402 for spectral shrinkage. The paired difference interval $[-0.000074,0.000041]$ includes zero. On compact ordinary and fine signed data the hybrid lost to spectral shrinkage. These results give no robust gain unique to the coherent hybrid.

## 5. Can the circuit resist classical simulation?

The physical code subspace has dimension $D=2^m$, not $2^{2m}$. One can generate one exact conditional output law by state-vector propagation in $O(mLD)$ time and $O(D)$ space. By symmetry one can also evaluate any single $q_y$ by propagating input $y$ and averaging the probabilities against $p$. Streaming occupied inputs costs $O(s\,mLD)$ for $s$ occupied cells. A reusable dense kernel requires $O(mLD^2)$ work to build, $O(D^2)$ storage and $O(D^2)$ per matrix-vector product. These costs are exponential in address bits. The local classical alternative costs $O(mD)$ for a complete grid or $O(m)$ per draw after the small neighbor tables have been built.

### The amplitude state and the density readout behave differently

I tested a matrix product state (MPS) simulator that truncates after each two-site gate. The central rank below is the number of Schmidt coefficients required to retain 99.9% of the squared norm at the central cut. The errors in this table measure **distance to the exact circuit prediction**, separate from estimation error against the true density.

| Circuit regime | Test inputs | Median central rank at output | H to exact prediction |
|---|---|---:|---:|
| Fitted 4,096 policy, 12 sites, 3 bits per variable | 32 chain rows | 9 of 64 | 0.0000752 at bond 32 |
| Fitted 65,536 policy, same 12 sites | Same rows | 2 of 64 | 0.00000977 at bond 32 |
| Fitted 4,096 policy, 18 binary sites | 5 addresses | 7 of 512 | 0.001322 at bond 32 |
| Fitted 65,536 policy, same 18 sites | Same addresses | 2 of 512 | 0.000185 at bond 32 |
| Strong, 18 binary sites, 36 layers | 5 addresses | 456 of 512 | 0.346637 at bond 16 |
| Strong, 20 binary sites, 40 layers | 1 address | 901 of 1,024 | 0.549769 at bond 16 |

These small input pools use the indicated settings. They are separate from the full training datasets. Ranks describe the active pure branch, whereas pooled distances incorporate any known bypass. For the strong 20-site example the midpoint itself needed 765 terms and the final entropy was 9.174 bits. This rules out a high-fidelity pure-state representation with very small central bond for that instance. It gives no comparable lower bound for sampling measurement outcomes. On the five strong 18-site inputs, even a fixed uniform-shrinkage rule gave 0.159741 error, less than the truncated tensor simulation. The supplementary tensor-network checks (MH_RANK.md in the code archive) give the inputs, model dependence and small-kick bounds.

On the 480 ordinary 4,096-cell tests, the simple quadratic kick differed from the complete coherent prediction by mean $H=0.000417$ and attained slightly **better** mean loss to truth (0.301250 versus 0.301421). The leading term already contains the entire forward interaction through $G$. This is evidence against a benefit from higher orders of the kick in this test, not a proof that every interacting trajectory is easy to compute.

### A restriction for general inference

For any fixed one-row stochastic estimator $A$, average over a uniform simultaneous permutation of the $D$ input and output labels. By symmetry all diagonal entries of the result coincide, as do all off-diagonal entries. Trace and column sums give the entire operator,

$$
\overline A=\mathbb E_\Pi[\Pi^T A\Pi],\quad
r=\frac{\operatorname{tr}A}{D},\qquad
(\overline A p)_i=r p_i+(1-r)\frac{1-p_i}{D-1}.
$$

Because $H^2(f,q)$ is convex in $q$, Jensen's inequality gives, for a discrete true law $f$ and histogram $p$,

$$
H^2(f,\overline A p)\le
\mathbb E_\Pi H^2(\Pi f,A\Pi p).
$$

Consequently, on a permutation-invariant distribution of problems, the average squared Hellinger risk of this classical rule cannot exceed the circuit's. Over a permutation-closed class its worst-case expected squared risk cannot exceed the circuit's worst case either. The same statement holds for ignorance. It concerns $H^2$, without asserting pointwise domination for mean $H$ or domination on a geometry-dependent class. Once the scalar $r$ is supplied, the rule costs $O(D)$ for the full table. Obtaining $r$ exactly can be costly. For the best-in-class comparison the classical family simply contains every $r\in[0,1]$.

As a check, we independently permuted an eight-variable signed law and a heterogeneous 256-cell law 256 times each at each sample size, drawing fresh histograms. At 4,096 observations the mean $H$ values for the circuit and symmetrized rule were 0.088758 versus 0.088416 and 0.084693 versus 0.083720. At 65,536 observations the signed difference in mean ignorance was within one standard error of zero. This auxiliary test uses exact return rates from the simulated kernel. It is separate from the 864 test datasets.

## 6. Time and readout

### CPU measurements

A single-threaded CPU implementation started from observations, constructed a normalized density and answered 1,024 queries. The following table uses the same five 4,096-cell families for both columns. Accuracy uses 480 datasets. Time is the median of per-dataset medians on 30 datasets, three per family and sample size, with one warmup and seven timed repetitions in randomized method order. The host was an Intel Core i9-14900HX running Linux, Python 3.12.3 and NumPy 1.26.4. Data generation, synthetic calibration and kernel preparation are excluded from these warm timings.

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Histogram | 0.322777 | 0.201 |
| Coherent echo, cached exact simulation | 0.301421 | 4.522 |
| Midpoint dephased, cached | 0.305839 | 4.464 |
| Fully dephased | 0.306585 | 0.330 |
| Collision-free | 0.301680 | 0.341 |
| Product smoother by significance | 0.297627 | 0.337 |
| Local classical | 0.295159 | 0.624 |
| Classical pilot | 0.200237 | 1.773 |
| Classical spectral | 0.200134 | 9.856 |

The local model took about one seventh the time of the cached coherent simulation. The pilot took about two fifths. Spectral shrinkage was more accurate but slower. On compact grids the cached simulation took 0.210 ms, the local model 0.309 ms and the pilot 0.582 ms. The timing ranking changes with grid size.

For a representative 12-bit grid with three bits per coordinate, the coherent kernel alone took 1.156 seconds to build and occupied 128 MiB in double precision, excluding scratch arrays. One streamed column took 0.495 ms and one local full-grid update 0.415 ms. These CPU numbers do not measure a physical quantum processor.

### Shot costs and two readout strategies

The supplied dual-rail compiler uses $2m$ qubits, $8mL$ CX, $4mL$ single-qubit Y rotations, twice the number of forward CZ collisions, $m$ preparations by X and $m$ phase gates on each active shot. At $m=L=12$ this amounts to 24 qubits, 1,152 CX, 122 CZ and 576 Y rotations before routing or hardware optimization. Primitive gates can briefly leave the code space. Completed exchanges preserve it. Hardware noise, transport, resets and routing are unmeasured. The qubit encoding is one implementation of this logical model.

The direct density readout bins all $S$ outputs. A less noisy procedure uses the known bypass exactly, obtaining
$\widehat q=(1-\lambda)p+\lambda C/S$ for $C\sim\operatorname{Multinomial}(S,Kp)$.
This allocates every shot to the active branch and uses every outcome. For any linear statistic with observable values $v_y$, direct sampling has variance
$[(1-\lambda)\mathrm{Var}_p v+\lambda\mathrm{Var}_{Kp}v+\lambda(1-\lambda)(E_pv-E_{Kp}v)^2]/S$.
The active-branch estimate has variance $\lambda^2\mathrm{Var}_{Kp}v/S$. This reduction is classical and applies equally to the controls.

Each entry below averages five independent simulated all-outcome readouts per dataset across the first 240 ordinary 4,096-cell cases. The ideal row uses the same cohort. The pilot is computed from the training observations once. No simulated readout changes later gates.

| Shots | Direct echo | Active echo | Active midpoint | Pilot + active echo | Pilot + active midpoint |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 0.637667 | 0.374372 | 0.316413 | 0.200604 | 0.200121 |
| 16,384 | 0.363124 | 0.322105 | 0.306689 | 0.199937 | 0.199884 |
| 262,144 | 0.307974 | 0.304461 | 0.305927 | 0.199878 | 0.199866 |
| 1,048,576 | 0.303036 | 0.302095 | 0.305895 | 0.199871 | 0.199865 |
| Ideal law | 0.301469 | 0.301469 | 0.305886 | 0.199867 | 0.199865 |

The local classical estimate had 0.295206 on this cohort. For the raw coherent branch, even the ideal law lost to it. The hybrid benefits from the already computed pilot and very small active weight. Its slight improvement over the pilot persists with 16,384 active shots, but the dephased hybrid benefits too. At this budget the compiled active implementation calls for 20,873,216 two-qubit gates in aggregate before hardware optimization. Any runtime claim needs actual loading, execution and readout timings at matched predictive accuracy. A fast draw alone does not supply a queryable density.

## 7. Implication for the next design

The useful distinction is between interacting **address bits of one observation** and interacting **statistics from different observations**. In this experiment the latter never occurs within the quantum circuit. Increasing depth can raise the state entanglement while leaving the dependence on the histogram exactly linear.

A sharper future test would let two independently sampled rows interact before either is read, producing a kernel $T(y\mid x,x')$ and a quadratic map of the empirical law. A fair control must include classical random-pair estimators, since pairs can be sampled without enumerating $n^2$ combinations. The criterion for a positive result remains a lower Hellinger error at lower end-to-end time with identical data access and all results retained. The current experiments demonstrate interference and a limited advantage over dephasing, while leaving that joint criterion unmet.
