# A Droplet interaction whose first beneficial order grows with dimension

**The first improvement in expected ignorance can be forced to occur at order $r=\lceil 2d/3\rceil$ on a specified density family.** This gives a provable advantage in Hellinger distance over normalized densities missing the corresponding interaction. A classical parity calculation reproduces the circuit exactly. On the broader multivariate tests the result was essentially tied with the starting pilot on ordinary data and worse than spectral shrinkage. There is no demonstrated quantum advantage in runtime and accuracy.

![The ideal interaction and its classical equivalent on strong signals, and the loss of support recovery as weak signals become harder to find](growing_order_droplets.png)

## 1. Make the signal pass through every interaction

The previous three-sweep estimator had an even-order background that could overwhelm its beneficial cubic contrast. Here the new readout uses coherence between the vacuum and one transferred excitation. Population that stops along the way contributes equally to the two readout outcomes. This removes the lower-order background from that observable.

Let $x$ be a training row and let $z_i(x)\in\{-1,1\}$ be a local binary feature on each of $r$ selected coordinates. Write $\chi_S(x)=\prod_{i=1}^r z_i(x)$. In the binary-grid experiment $z_i(x)=(-1)^{\lfloor 2x_i\rfloor}$. On a finer grid a local feature can be the parity of any nonempty subset of that coordinate's dyadic address bits. The mask $S$ specifies the chosen features.

Use $r+1$ two-level Droplets in a line and start in $(|\mathrm{vac}\rangle+|e_0\rangle)/\sqrt2$, where $|e_i\rangle$ denotes one excitation at site $i$. For each consecutive pair use the signed exchange Hamiltonian, in units with $\hbar=1$,

$$
H_i(x)= i z_i(x)(|01\rangle\langle10|-|10\rangle\langle01|),\qquad
U_i=e^{-it_iH_i(x)}.
$$

Apply gates in the order $1$ through $r$. Neighboring generators fail to commute. The vacuum is invariant. After the last exchange,

$$
|\psi_x\rangle=\frac{1}{\sqrt2}\left(|\mathrm{vac}\rangle+
\sum_{j=0}^{r-1}\cos t_{j+1}\prod_{i=1}^j(z_i\sin t_i)|e_j\rangle+
\chi_S(x)\prod_{i=1}^r\sin t_i\,|e_r\rangle\right).
$$

Pauli $X_r$ connects the vacuum and terminal excitation. Acting on any other single excitation, it produces a two-excitation state orthogonal to this state. Thus

$$
\boxed{\langle X_r\rangle_x=\chi_S(x)\prod_i\sin t_i.}
$$

No trajectory is selected for reaching the end. A stopped excitation contributes zero mean and still yields an outcome. A fair random $Z$ at launch destroys vacuum-excitation coherence, giving zero mean with the same transfers. Fully dephasing that coherence at launch gives the identical diagnostic. All row choices, circuit angles and random phase flags are fixed before measurement.

Draw a training row uniformly with replacement before each shot. On $n$ estimation rows the endpoint mean becomes $b=g\bar Z$, with $g=\prod_i\sin t_i$ and $\bar Z=n^{-1}\sum_x\chi_S(x)$. With equal angles,

$$
g=\sin^r t=t^r-\frac r6t^{r+2}+O(t^{r+4}).
$$

Zeroing any transfer kills the entire signal. The first nonzero mixed derivative needs all $r$ controls. This is an ordinary two-amplitude Born interference effect of order $r$ in local controls. Its dependence on the product $g$ itself is linear. The construction and the schedule $r=\max(2,\lceil 2d/3\rceil)$ are design choices.

## 2. When does the first term actually help?

For $d$ binary coordinates let $D=2^d$. The test density has cell probabilities

$$
p_{a,S}(y)=D^{-1}[1+a\chi_S(y)],\qquad 0<|a|<1.
$$

This is also a piecewise constant continuous density on the unit cube with heights $Dp_{a,S}$. Every marginal involving fewer than $r$ selected coordinates is uniform. Only the order is supplied to the feature search. For each dataset the support is drawn uniformly among all $r$-subsets and the sign of $a$ is randomized. The physical readout defines $q_{b,S}=D^{-1}(1+b\chi_S)$. A cell sample can be produced by drawing a uniform label of the observed parity. A compact query needs only the mask and $b$.

For correct support the squared Hellinger distance is

$$
h^2(a,b)=1-\tfrac12\left[\sqrt{(1+a)(1+b)}+\sqrt{(1-a)(1-b)}\right].
$$

For the empirical parity law, $h^2(\bar Z,b)$ is minimized by $b=\bar Z$, achieved by taking $t_i=\pi/2$. This minimizes empirical ignorance in this one-parameter family. Finite-sample population risk can favor shrinkage.

The estimator uses the first half of the observations to select the mask maximizing the magnitude of its empirical Walsh coefficient at order $r$. The other half supplies the independent row phases. Let $\pi$ be the probability that the search finds the right mask, and let $h_0=h(a,0)$. If the mask is wrong its character is orthogonal to both the constant and the true character. Since $\sqrt{p_{a,S}}$ is a linear combination of those two, a wrong mask contributes no first derivative of affinity at zero. For a correct mask $E\bar Z=a$ by independence. Consequently,

$$
\boxed{
E H^2=h_0^2-
\pi\frac{a(\sqrt{1+a}-\sqrt{1-a})}{4}\,t^r
+O(t^{r+2}+t^{2r}).
}
$$

The coefficient is strictly negative for $\pi>0$. The same conclusion holds for expected ignorance $4EH^2$ and for $EH$, with leading coefficient divided by $2h_0$ in the latter case. This is a population statement near zero. It does not guarantee improvement for each fitted dataset or at a large angle. At 15 dimensions with weak signals and 256 observations, the full-strength mean error was slightly above the dephased mean.

### A lower bound for fixed-degree density estimators

For **any** nonnegative normalized $q$ with $\sum_y q(y)\chi_S(y)=0$, both parity classes have mass one half. Cauchy–Schwarz within each class gives

$$
H(p_{a,S},q)\ge
\sqrt{1-\frac{\sqrt{1+a}+\sqrt{1-a}}{2}}=h_0.
$$

Uniform attains equality. The bound holds after any data-dependent fitting when the final density is a Walsh polynomial of degree $k<r$. It also applies to continuous densities with the same zero coefficient by integrating over the parity classes. At $|a|=.8$ the bound is 0.324920. At $|a|=.2$ it is 0.071161.

This restriction is on the final density. Nonlinear normalization of a root or log density, a latent-variable model, or a sequence of classical two-input products may generate an order-$r$ component. None of these is excluded by being a classical computation.

### Finite samples

For correct support and $g=1$, rationalizing the square-root differences yields $H^2\le(a-b)^2/[2(1-a^2)]$. With $n$ independent estimation rows and $L$ shots, retaining all results and reporting $\hat b=2N_0/L-1$ gives

$$
EH^2\le\tfrac12\left[1/n+(1-1/n)/L\right].
$$

With unknown support the bound becomes $1-\pi$ plus $\pi$ times the expression above. A sufficient bound for $M$ candidate masks and $n_s$ discovery rows is $1-\pi\le\min(1,2M e^{-n_s a^2/8})$. If every empirical coefficient differs from its mean by less than $|a|/2$, the true mask wins. Apply Hoeffding's inequality to each signed mean and sum the error probabilities. This sufficient bound can be loose.

With known support, $n=64$, $|a|=.8$, exact binomial summation gives mean H 0.036544 with ideal probabilities and 0.052934 with 64 shots. DG_BOUND.md and dg_bound.py give a separate derivation and 448 finite-sample checks.

## 3. Held-out experiments

All 1,888 test seeds were distinct and disjoint from 16,584 previous seeds. Two independent cohorts each contained 512 planted and 432 broader multivariate datasets. There was no development search on the new test scores. I used unit transfer, one discovered feature, and equal data halves. Data-dependent masking is a classical preprocessing step. It uses no measured circuit outcomes.

Each planted cell below summarizes 64 fits across the two cohorts. Every dataset has 256 observations, with 128 used for discovery. Lower H is better.

| Dimensions | First order | Candidate masks | Ideal chain, strong | Degree ≤3, strong | Strong, 98% visibility per step | Weak masks found | Ideal chain, weak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 4 | 15 | 0.02283 | 0.32633 | 0.03312 | 34/64 | 0.04723 |
| 9 | 6 | 84 | 0.02486 | 0.32653 | 0.04779 | 20/64 | 0.06093 |
| 12 | 8 | 495 | 0.02616 | 0.32621 | 0.06564 | 11/64 | 0.07009 |
| 15 | 10 | 3,003 | 0.02427 | 0.32616 | 0.07743 | 4/64 | 0.07328 |

“Strong” means $|a|=.8$ and “weak” means $|a|=.2$. The degree-three comparator fits the strongest nonconstant character of degree at most three on the first half and estimates it on the second. An expansion through degree three of the circuit in transfer amplitudes predicts the dephased law on all four rows. The lower bound above covers all fixed-degree density estimators that miss the character. The degree-five comparator can express the order-four case.

| Signal | Observations | Selected correctly | Chain and exact classical copy | Dephased | Best character up to degree 3 | Classical all-order refit |
|---|---:|---:|---:|---:|---:|---:|
| .8 | 256 | 256/256 | 0.024531 | 0.324920 | 0.326308 | 0.017208 |
| .8 | 4,096 | 256/256 | 0.006354 | 0.324920 | 0.324988 | 0.004281 |
| .2 | 256 | 69/256 | 0.062883 | 0.071161 | 0.077643 | 0.075998 |
| .2 | 4,096 | 256/256 | 0.006457 | 0.071161 | 0.071528 | 0.004647 |

The classical all-order refit searches every nonconstant mask and estimates its coefficient on all rows. This is a stronger comparator at high signal. It can overfit under weak signal. Searching all orders with the original two data halves gives exactly the chain scores in the three settings with perfect support recovery.

At signal .8 and 256 observations, the paired chain-minus-dephased mean H difference was −0.300389 with a 95% interval [−0.302568, −0.298210]. The difference against the all-order refit was +0.007322 [0.005154, 0.009490]. At signal .2, 256 rows and 15 dimensions, the difference against dephasing was +0.002121 [−0.001786, 0.006028]. The two cohorts showed the same pattern. Intervals are pointwise, using within-stratum paired sample variances and Welch–Satterthwaite degrees of freedom. Each dataset counts once.

### What if the phase circuit has to operate without the feature search?

I also selected an order-$r$ mask uniformly before each run, independently of the data. With $M$ available masks the pooled density is

$$
q(y)=D^{-1}\left[1+\frac{g}{M}\sum_{|S|=r}\bar Z_S\chi_S(y)\right].
$$

This uses all observations with no selected feature. The expected true coefficient shrinks to $ga/M$. At .8 signal and 256 rows the mean H values for 6, 9, 12 and 15 dimensions were 0.306525, 0.321652, 0.324368 and 0.324829. At 15 dimensions the benefit over the uniform 0.324920 baseline is only 0.000091. Random pooling does not replace discovery. This is one particular pooling protocol, not a lower bound on all discovery algorithms.

## 4. General multivariate extension

A single uniformly distributed parity class only describes one feature. To use a nonuniform pilot $p$, keep its conditional law within each of the two sign classes. The new prediction is

$$
q_b(y)=p(y\mid\chi_S(y))\frac{1+b\chi_S(y)}{2}.
$$

The estimator falls back to a uniform conditional on a stratum of negligible pilot mass. It retains all other pilot structure only insofar as that structure is encoded in the two conditional laws. For physical sampling, before each run draw a candidate label from each conditional. Use the endpoint qubit in the X basis to coherently select the corresponding candidate, then measure the label. The conditional circuit folder implements the same map with an equivalent GHZ parity source. For queryable densities the program can instead retain the classical pilot and estimate the class masses from all endpoint counts. No measured outcome changes a later gate.

For continuous truth $f$, the density height on equal cell $C_i$ is $Dq_i$. Define $w_i=\sqrt D\int_{C_i}\sqrt f$ and $W_s=\sum_{i:\chi_S(i)=s} w_i\sqrt{p(i\mid s)}$. Then the affinity is

$$
W_+\sqrt{(1+b)/2}+W_-\sqrt{(1-b)/2},\qquad
b_*=\frac{W_+^2-W_-^2}{W_+^2+W_-^2}.
$$

This optimum follows by aligning two unit-vector directions. It equals the true parity mean when both conditional shapes are correct. With misspecified conditionals, the empirical parity need not point down the ignorance gradient. The population optimum here was used only for analysis. The estimator used the observed parity, without truth weights.

### Tests outside the planted family

The 576 ordinary datasets cover a curved ridge in two dimensions, a four-dimensional chain, beta mixture and bent conditional density, a six-dimensional joint periodic density, and three-dimensional blocks. An additional 288 stress datasets use the earlier nonseparable sign interactions in 4, 8 and 12 dimensions. Each family uses 24 realizations per cohort at each of 4,096 and 65,536 rows. The ordinary ridge uses 256 cells and the other ordinary cases 4,096 cells. The stress grids have 16, 256 and 4,096 cells. The truth weights include unresolved within-cell error, using exact or previously integrated root weights.

The classical pilot uses the earlier validation-selected grid smoother and square-root spectral filters. It uses all rows. The chain separately splits observations equally for feature selection and phase estimation. The spectral comparator is the earlier full-data Walsh/Fourier shrinkage estimator. The fraction of the model supplied by the classical pilot is substantial.

| Mean Hellinger distance | Ordinary | Sign stress |
|---|---:|---:|
| Conditional chain | 0.175744 | 0.037660 |
| Matched classical parity | 0.175744 | 0.037660 |
| Dephased, forced equal stratum masses | 0.221395 | 0.102968 |
| Keep transfer terms through degree three | 0.175731 | 0.058019 |
| Restrict selected feature to at most three variables | 0.175806 | 0.037655 |
| Original pilot, no change | 0.175748 | 0.037478 |
| Spectral shrinkage | **0.175436** | **0.030632** |

Dephasing discards the original class imbalance. Beating it can simply mean restoring information that the pilot already had. Against the unchanged pilot, the ordinary paired difference was −0.00000369 with 95% interval [−0.00003685, 0.00002948]. Against spectral shrinkage, the chain was worse by 0.000308 [0.000235, 0.000382] on ordinary data and 0.007028 [0.006665, 0.007392] on stress data.

The response truncation keeps the product if $r\le3$ and drops it otherwise, exactly in the transfer amplitudes $u_i=\sin t_i$. The feature-restricted baseline searches for a different mask of support at most three. A conditional pilot may itself contain interactions of any order, so the planted-family lower bound does not cover that entire conditional fit. The strong planted test used uniform within-class probabilities. Using the general pilot there instead raised mean H from 0.024531 to 0.078826 at 256 rows. This quantifies the benefit of supplying the correct model family.

## 5. Simulation, readout and runtime

### Why the circuit is easy to simulate

The only nonzero amplitudes occupy the vacuum and $r+1$ single-excitation states. Across any cut this state has Schmidt rank at most two. Propagating just the terminal amplitude takes $O(r)$ work per row. At full transfer the endpoint is simply the product of the local signs. A classical accumulator can start at one and repeatedly update $c\leftarrow c z_i$. Every update is bilinear. In binary labels the same operation is XOR.

Thus a **fixed-arity classical processor** reproduces the exact order-$r$ response. This does not contradict the fixed-degree density bound. The final density contains the high-degree character. An exact classical implementation can also draw one training row and one binary outcome per shot, with the same sampling noise. The maximum observed difference in ideal H scores between the analytic circuit and matched classical parity was zero across all 1,888 fits.

The implemented discovery procedure uses a full fast Walsh–Hadamard transform of the first-half histogram. Its cost is $O(nd+D\log D)$ time and $O(D)$ storage for the binary grid. Here $D=2^d$. It is not an efficient solution to high-dimensional feature discovery. If the support is given, one can compute the coefficient in $O(nr)$ time and query a binary density in $O(r)$, without the full histogram. An explicit pilot costs additional computation and storage.

### CPU timings

The benchmark used a shared CPU, single-threaded numerical libraries, one warm-up and seven timed repetitions in randomized order. A timing includes selection, a fit from raw observations and 1,024 density queries. Medians are taken over per-dataset medians for 48 planted, 36 ordinary and 18 sign-stress datasets, three from each main-cohort stratum. The circuit column is an exact reduced classical simulation. There was no access to a timed quantum processor. Hardware preparation, routing, repetitions and readout are excluded.

| Implementation, ms | Planted | Ordinary | Sign stress |
|---|---:|---:|---:|
| Simulate signed transfers | 0.211 | 2.174 | 2.756 |
| Matched classical parity | 0.160 | 2.105 | 2.406 |
| Dephased, same search | 0.153 | 2.093 | 2.341 |
| Feature support at most three | 0.168 | 2.121 | 2.404 |
| All-order classical refit | 0.161 | 2.108 | 2.517 |
| Unchanged pilot | 1.964 | 1.812 | 1.376 |
| Uniform, skipping search | 0.025 | — | — |
| Spectral shrinkage | — | 10.498 | 6.455 |

For 15-dimensional binary data the signed-transfer simulator took 0.977 ms and matched parity 0.871 ms. Small timing gaps depend on implementation. The decisive result is the exact reduction, independent of the timing ratio.

### Readout and attenuation

The compact readout uses every terminal outcome to estimate one scalar. I simulated 32 independent binomial estimates per main dataset and budget. The comparison histogram uses all cell labels, with four multinomial replications. On 15-dimensional strong-signal data with 256 observations, the main mean H was 0.024920 ideally, 0.044415 with 64 terminal shots and 0.026541 with 1,024. Reconstructing all 32,768 cell probabilities empirically from 1,024 labels produced H 0.884341. The compact result depends on the known conditional structure. The histogram does not use that information.

For a common local visibility $v$, the endpoint coefficient becomes $v^r g\bar Z$. At 98% visibility and ten transfers the amplitude retains about 81.7% of its ideal value. With 256 strong-signal observations at 15 dimensions, mean H rose from 0.024271 to 0.077434. A fixed angle $\pi/3$ with otherwise perfect visibility raised it to 0.259272. These are sensitivity calculations, not device specifications. Correcting attenuation by dividing the estimated mean by $v^r$ amplifies variance by $v^{-2r}$. Fixed imperfect visibility is therefore a serious scaling issue.

### Physical and numerical checks

A chain of length $r$ uses $r+1$ qubits, $4r$ nearest-neighbor CX gates, $2r$ single-qubit rotations and two Hadamards, plus an optional phase flip for the dephasing control. At order ten the chain requires 11 qubits and 40 CX gates per shot. This counts the endpoint observable alone. A physical output-label register is extra.

The accompanying archive contains 112 OpenQASM 2 examples. Independent ideal replays verified 64 exchange-chain programs through order ten, 32 GHZ alternatives with and without local markers, and 16 nonuniform conditional maps. The full conditional test also generates 256 positive-pilot programs in memory. The new-data compiler passed 126 additional checks with maximum absolute probability or amplitude error $1.12\times10^{-15}$ or less. Formal Taylor propagation confirmed first powers 4, 6, 8, 10, 16, 32 and 64. Higher symbolic orders were not hardware runs.

## Interpretation

The experiment separates three questions. Higher response order can be enforced by local transport. On a family with a high-order missing coefficient it can be statistically necessary. Neither property makes the calculation difficult for a classical computer. For general density estimation a claim of advantage would need to beat the unchanged pilot, efficient parity accumulation and adaptive classical estimators while charging the cost of feature discovery and readout. This construction fails that test.
