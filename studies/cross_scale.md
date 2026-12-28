# Cross-scale interactions between nonzero Droplet modes

**Result.** The self-dual ignorance of the measured density determines the steepest infinitesimal interaction once the allowed channels and a norm on their couplings are specified. It transfers a pair of opposite nonzero frequencies to a different frequency band. This breaks the previous rank-two restriction. A classical algorithm still computes the exact output using a small matrix and a few Fourier transforms.

On a fresh set of 288 datasets the one-pulse estimator achieved mean continuous Hellinger distance **0.175870** with exact probabilities. The classical square-root filter used to initialize it achieved **0.175934**. At 32,768 simulated shots per cell the mean was **0.175906**, an improvement of about 0.015% over that starting filter. This required an average of 113.25 million measurements per fit. The classical calculation of the entire interacting law took a median 2.65 ms. No physical quantum processor was used.

![Measured Hellinger gaps and CPU timing](cross_scale_results.png)

## 1. What the ignorance principle determines

Use the normalization in *Spacetime From Ignorance*, equations labelled I-delta, hellinger-hilbert, two-actions and droplet. For two normalized laws,

$$
I_{1/2}(r:q)=2\|\sqrt r-\sqrt q\|^2=4H^2(r,q),
\qquad H^2=1-\sum_x\sqrt{r_xq_x}.
$$

The same objective follows from the escort action with unit reference, $\nu=\beta=1/2$, and point-model discrepancies $D_x=I_{1/2}(\delta_x:r)=4(1-\sqrt{r_x})$. For a grid of $D$ cells and $\sum_xq_x=1$,

$$
\mathcal A'(q)=\sum_x D_x\sqrt{q_x}+2\sum_x(\sqrt{q_x}-1)^2
=2D-2+4H^2(r,q).
$$

The objective fixes the statistical loss. It leaves the Fourier basis, the interaction graph, the choice of unitary motion, the norm of a physical pulse and the readout open. For instance, arbitrary phases on position amplitudes leave the position law unchanged. No loss depending only on that law can distinguish those phases without additional structure. Here we choose a momentum-conserving two-species channel, then derive the optimal local direction **from the final density loss**. A classical host estimates the couplings from ordinary observations. This is a hybrid learner.

### Frequencies and allowed transitions

Let $G=(\mathbb Z_B)^d$, $B=2^b$, $D=B^d$. Bins have equal volume on the unit cube. Use the positive-sign unitary Fourier transform $F$. Write $s=\sqrt{p_{\rm pilot}}\ge0$, $\|s\|=1$ and $v=Fs$. Let $j(k)$ be the dyadic band containing $k$, with boundaries at radii $1,2,4,\ldots,B/2$ using $\rho(k)=\max_i\min(k_i,B-k_i)$. Zero has its own label.

Prepare two copies of the known pilot root. Transform the first by $F$ and the second by $\bar F$. Equal encoded addresses therefore represent physical pairs $|P_k\rangle=|k,-k\rangle$. The initial pair matrix is $vv^\dagger$, and the amplitude on $P_k$ is $a_k=|v_k|^2$. This is an amplitude on the two-register diagonal. Its probability is $a_k^2$.

Let $\mathcal E$ contain the unordered pairs $k<l$ with $k,l\ne0$ and $j(k)\ne j(l)$. The order is just a convention for signs. For real $K_{kl}=-K_{lk}$ supported on those edges, take

$$
\widehat H=i\sum_{(k,l)\in\mathcal E}K_{kl}
\left(A_k^\dagger B_{-k}^\dagger B_{-l}A_l
      - A_l^\dagger B_{-l}^\dagger B_{-k}A_k\right).
$$

In the sector with one excitation of each species the first product is $|P_k\rangle\langle P_l|$. Each elementary channel conserves particle number in each bank and total grid momentum. All pairs with a zero-frequency address remain unchanged. The Hamiltonian is Hermitian. Its unitary for pulse area $\tau$, in units with $\hbar=1$, acts as $e^{\tau K}$ in the paired subspace and as identity elsewhere. Individual edge generators sharing a mode fail to commute. In particular, for $L_{kl}=|P_k\rangle\langle P_l|-|P_l\rangle\langle P_k|$, one has $[L_{kl},L_{ln}]=L_{kn}$ for distinct indices. We implement the exponential of their sum, so the individual noncommuting channels do not entail independent free gate parameters.

Define the amplitude change $\delta=(e^{\tau K}-I)a$. Then $\delta_0=0$ and the complete joint matrix is

$$M'=vv^\dagger+\operatorname{diag}\delta.$$

The Hamiltonian has only cross-band elements. At finite pulse area the matrix exponential can also produce within-band transfers through intermediate bands.

## 2. Readout and exact derivation of the couplings

Undo the two transforms. Apply the previous routing reflection $J_s=I-2dd^T$ to the second arm, where $d=(s+e_0)/\|s+e_0\|$ and $J_ss=-e_0$. The symbol $d$ in formulas with this vector denotes the router. Form

$$T=F^\dagger M' F J_s^T,\qquad q_x=\sum_{b\in G}|T_{x+b,b}|^2.$$

Read both addresses and subtract the second from the first, coordinate by coordinate modulo $B$. This is a change from the earlier sum decoder, motivated by the opposite-frequency channel. Equivalently, invert the sign of the second measured address before addition. Every shot is used exactly once. $\sum_xq_x=\|T\|_F^2=1$. There is no successful branch to select. At $\tau=0$ the law is $s^2$.

Let $r$ be the held-out histogram. The validation loss is the normalized action after dropping its constant and dividing by four,

$$
L(\tau)=1-\sum_x\sqrt{r_x\,[(1-\epsilon)q_x(\tau)+\epsilon/D]},
\qquad \epsilon=10^{-6}.
$$

The small common floor makes the derivative well defined in empty cells. It is applied only for choosing the interaction. The fitted density and the reported continuous Hellinger losses use the unfloored law.

At zero pulse only the second-register zero column is occupied. For any infinitesimal diagonal change $\dot\delta=Ka$, the zero column changes by $-F^\dagger(v\odot Ka)$. This follows from $J_se_0=-s$. All the other columns contribute only at second order in the pulse. Consequently

$$
\dot q=2s\odot\operatorname{Re}F^\dagger(v\odot Ka).
$$

Define

$$
w_x=(1-\epsilon)s_x\sqrt{\frac{r_x}{(1-\epsilon)s_x^2+\epsilon/D}},
\qquad z_k=\operatorname{Re}[\overline{(Fw)_k}\,v_k].
$$

Differentiating the final validation loss gives

$$
\dot L(0)=-z^TKa
=-\sum_{(k,l)\in\mathcal E}K_{kl}\underbrace{(z_k a_l-a_k z_l)}_{C_{kl}}.
$$

The right-hand side is linear in the allowed couplings. Fix $\sum_{k<l}K_{kl}^2\le1$ to set the scale of a pulse. The Cauchy–Schwarz inequality gives the optimal direction and its predicted improvement,

$$
\boxed{
K_{kl}^\star=
\frac{\mathbf 1_{\mathcal E}(k,l)(z_k a_l-a_k z_l)}
{\sqrt{\sum_{(i,j)\in\mathcal E}(z_i a_j-a_i z_j)^2}}
\quad(k<l),\qquad \dot L(0)=-\|C\|_{\rm edges}.
}
$$

Use antisymmetry to complete $K$. A zero denominator gives no first-order preference. We use the identity then. For positive $a_k,a_l$, the direction depends on the difference $z_k/a_k-z_l/a_l$. Transfer is driven by the relative alignment of the two modes with the held-out density. The calculation requires no true density, physical phase oracle or access to unknown quantum amplitudes.

This is a constrained steepest-descent result. It does not imply a global optimum over all Hamiltonians, nor does a negative training derivative guarantee an out-of-sample improvement. In the adaptive experiment we minimize the finite validation score over $\tau\in\{0,1/64,1/16,1/4,1,2\}$. We retain the learned direction and pulse strength when refitting the pilot on all observations. The one-pulse experiment fixes $\tau=1/4$ and still learns the direction. The quarter pulse was selected for further testing after the first comparisons and evaluated on fresh datasets.

### How much signal can move?

Only the nonzero opposite-momentum sector changes. Its mass is

$$
\mu=\sum_{k\ne0}|v_k|^4.
$$

Taking block norms to form $\sqrt q$ is a contraction. Unitarity therefore gives

$$
H(q,p_{\rm pilot})\le\|\delta\|_2/\sqrt2\le\sqrt{2\mu}.
$$

If nonzero spectral power $u$ is split equally over $s_{\rm eff}$ active modes, $\mu=u^2/s_{\rm eff}$. The response is intrinsically weak near a uniform model. In fact, for a pilot displacement of order $\gamma$ from the uniform root, the nonzero $v_k$ are $O(\gamma)$, the pair amplitudes and $\delta$ are $O(\gamma^2)$, and the interfering zero-column correction is $O(\gamma^3)$. The remaining column probabilities are $O(\gamma^4)$. This construction retains unit linear response to the pilot and adds a nonlinear correction. It cannot supply strong linear smoothing of weak noise on its own.

## 3. The new classical simulation

### Full matrix rank can coexist with a small generator

The change $\operatorname{diag}\delta$ can have rank $D-1$. The experiments attained rank 4,095 on a 4,096-cell grid using a singular-value threshold of $10^{-13}$. This breaks the old bound of two on the matrix change. It also leaves two useful properties.

First, write $z_j,a_j$ for the vectors restricted to band $j$ and zero elsewhere. Every block from band $l$ to a distinct band $j$ is proportional to $z_j a_l^T-a_j z_l^T$. The image of $K$ lies in the span of the $2b$ vectors $\{z_j,a_j\}$. Thus $\operatorname{rank}K\le 2b$. The two ranks here refer to different objects. Orthogonalizing within each band followed by a real Schur reduction gives at most $b$ orthogonal rotation planes. Each plane needs only two vector inner products and an update. The implementation uses $O(Db^2+b^3)$ preprocessing and $O(Db)$ storage. It never materializes $K$ as a dense $D\times D$ matrix in production.

Second, even a general rotation of the paired sector changes only the two-register diagonal. Let $t=F^\dagger\delta/\sqrt D$, let $*$ denote circular convolution and put $r'=t*d$. In the measured basis,

$$
T_{ab}=-s_a\mathbf 1_{\{b=0\}}+t(a-b)-2r'_a d_b.
$$

For $x=a-b$, the middle term depends only on $x$. Expanding the square and using $\check f(x)=f(-x)$ gives

$$
\begin{aligned}
q_x={}&s_x^2+D|t_x|^2+
 2s_x\operatorname{Re}(2d_0r'_x-t_x)\\
 &+4(|r'|^2 * \check{d^2})_x
 -4\operatorname{Re}\{\overline{t_x}(r'*\check d)_x\}.
\end{aligned}
$$

This is an exact classical formula for all $D$ probabilities. Given $\delta$, the cost is $O(D\log D)$ time and $O(D)$ space. The total interaction cost including learning is $O(Db^2+b^3+D\log D)$ for a fixed number of candidate pulses, in addition to the shared pilot. Full tables scale exponentially with dimension at fixed grid resolution. A blanket assertion that this simulator is polynomial in the number of address bits would be incorrect.

### Sampling both raw addresses efficiently

A classical processor can reproduce the complete joint measurement before any decoding. This handles the original sum decoder as well. Draw the $b=0$ column directly from $|t-2d_0r'-s|^2$ with its correct total probability. For $b\ne0$, sample a mixture proportional to $|t(a-b)|^2+4|r'_a d_b|^2$. The first component uses a uniform nonzero $b$ and a displacement sampled from $|t|^2$. The second uses independent samples from $|r'|^2$ and the nonzero portion of $d^2$. The desired joint probability is bounded by twice this envelope, giving an ordinary classical rejection sampler.

For nonnegative normalized $s$ and nonzero $k$, $|v_k|^2\le\min(|v_0|^2,1-|v_0|^2)\le1/2$. The total probability of $b\ne0$ equals $\sum_k|\delta_k|^2(1-|v_k|^2)\ge\|\delta\|^2/2$. The unnormalized mixture weighs at most $3\|\delta\|^2$ since $\|r'\|\le\|\delta\|$ and $d_0^2\ge1/2$. Thus at most 12 proposals are needed in expectation per nonzero-column draw. The zero correction is handled directly. Alias tables give expected work $O(D\log D+Ld)$ for $L$ unconditional words after the interaction is known, with $d$ here the number of coordinates. The auxiliary random proposals belong entirely to the classical simulator. The physical circuit retains every shot.

The sampler generated 65,536 raw pairs for a 262,144-cell test with probability 0.375 outside the zero column. That stress test used a sparse, deliberately strong transfer. Its time was about 0.21 s including table setup. It does not establish high-dimensional estimation accuracy.

## 4. Gate implementation and checks

Each canonical plane $(p,q)$ implements $\exp[\theta(pq^T-qp^T)]$. XOR the first register into the second, so equal encoded pairs have a zero second address. Two signed Householder reflections map the real plane to the first two basis addresses. A controlled $R_y$ rotates the plane only when the second register and the higher bits of the first are zero. Undo the basis map and the XOR. Unequal pairs emerge unchanged. The real loaders use [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). Gate counts include the two pilot preparations, basis changes, Fourier transforms, reflection and clean scratch operations. A quartic mode Hamiltonian need not compile into four physical qubit gates.

| Independent check | Observed result |
|---|---:|
| Compressed skew generator versus direct formula | Maximum error $5.97\times10^{-19}$ |
| Rotation planes versus a dense matrix exponential | Maximum error $4.52\times10^{-17}$ |
| Analytic loss derivative versus central differences | Maximum error $7.15\times10^{-12}$ |
| 100 FFT density laws versus direct two-register evolution | Maximum cell error $2.09\times10^{-16}$ |
| 84 serialized OpenQASM simulations | Maximum probability error $2.78\times10^{-15}$ |
| 60 reused angle templates versus recompilation | Identical OpenQASM |
| 48 independent joint sampling-law checks | Maximum error $1.45\times10^{-15}$ |

All work bits returned to zero in the gate tests. The large density comparisons used the equivalent ideal laws. Finite-shot errors were simulated by multinomial draws of the decoded law. These are distributionally equivalent to binning every independent ideal measurement.

### A small, measurable witness

The archive includes a constructed $4\times4$ example, with both count vectors in **witness.json**. Compare **cross_selected.qasm** and **cross_reversed.qasm**. Both require 14 logical wires, eight measured bits and 473 logical gate instructions before decomposition. For each integer word $z=a+16b$, set $x_2=(\lfloor a/4\rfloor-\lfloor b/4\rfloor)\bmod4$. Average $(-1)^{x_2}$ over the complete sample.

| Pulse | Expected high-frequency contrast | Probability of $b\ne0$ | Validation score |
|---|---:|---:|---:|
| Identity | 0.960000 | 0 | 0.144401 |
| Quarter pulse | 0.943076 | 0.004938 | 0.130780 |
| Selected direction at strength 2 | 0.585259 | 0.190468 | 0.029275 |
| Reversed direction at strength 2 | 0.724574 | 0.219561 | 0.121334 |

The two equal-cost signed circuits differ by about 0.1393 in contrast. This tests the sign and strength of an actual transfer. The count vectors were chosen to make the effect visible. They are separate from the population benchmarks.

A separate program, **cross_density.qasm**, is the learned one-pulse fit for 2,048 simulated bivariate mixture observations. It uses two independent rotation planes, 14 wires and 831 logical gates. Its complete output probabilities matched the classical law within $9.16\times10^{-16}$. The archive includes all 16 probabilities and a simulated measurement histogram.

## 5. Paired comparisons on continuous densities

The first two studies reuse the previous scale-recombination benchmark inputs for direct comparison. Each has 288 distinct datasets. A third study has 288 new seeds for the fixed-strength follow-up. Another 48 inputs target a two-scale dependence explicitly. In total there are 912 distinct observation sets.

Each main group covers a curved two-dimensional density, a periodic four-dimensional chain, a four-dimensional beta mixture, a six-variable cosine interaction with uniform proper marginals, a three-dimensional block density and a nonlinear conditional four-dimensional beta density. There are 24 independent samples for each family at each of $N=4{,}096$ and $65{,}536$. The curve uses 256 cells and all others use 4,096. The continuous targets, seeds, grids and score integrals are in the archive. These are synthetic tests with ordinary classical access to rows.

### What every method receives

The first 75% of each sample supplies the training counts. The last 25% is used to choose an estimator and to learn the new coupling. A validation selector compares thresholded Fourier counts, thresholded cosine coefficients of square-root counts, the empirical histogram, and uniform and dyadic histograms. The classical root filter adds the previous choice among monotone band gains in $\{1,1/2,0\}$, a plug-in estimate of the signal fraction and the option to keep the selector. It multiplies Fourier coefficients of the root by those gains, transforms back, squares and normalizes. Both stages refit the chosen pilot on the full sample.

All methods compared with the root filter start with its same training and refitted laws unless explicitly identified as alternative starts. The learned direction uses the training pilot and held-out histogram. Its pulse acts on the refitted pilot. The held-out quarter is reused for several training decisions, so its optimized score is not a measure of generalization. Final losses use the known continuous law only for independent evaluation.

The classical real-amplitude control applies the same change $\delta$ and returns the normalized square of $s+\operatorname{Re}F^\dagger(v\odot\delta)$. This has the same first-order signal. It omits contributions of the other columns. A further control mixes the classical starting density with a uniform law, choosing the mixing fraction by validation from $0,10^{-5},10^{-4},10^{-3},10^{-2},0.1$. A classical computer can also run the full interacting estimator via Section 3. This last comparator exactly matches the ideal circuit.

### Evaluation

For true continuous density $f$ and a fitted cell table $q$ we use

$$
H(f,\hat f)=\sqrt{1-\sum_x\sqrt{q_x}\sqrt{D}\int_{C_x}\sqrt{f(y)}\,dy}.
$$

The integrals use exact block masses, a convergence-checked Fourier series for the cosine laws, or eight scrambled Sobol integrations with $2^{19}$ points each. H is evaluated for each fit before averaging. Continuous Hellinger distance is invariant under a shared invertible coordinate change. The chosen grid, bands and periodic geometry remain coordinate dependent.

All intervals below use paired differences, equal weights on the twelve family and sample-size strata, within-stratum variances and Welch–Satterthwaite degrees of freedom. For sampled laws, six independent runs are first averaged per dataset. These are nominal 95% intervals on the fixed test suite. They omit model-search multiplicity, physical hardware noise and integration uncertainty. The integration replicates on the fresh study gave a standard error of about $4.1\times10^{-9}$ for the quarter-pulse minus root difference. The reported improvements are small. None of these tests establishes a distribution-free or minimax advantage.

### Adaptive cross-scale interaction

| Method | Mean H, first 288 | Mean H, second 288 |
|---|---:|---:|
| Half-count histogram | 0.246335 | 0.246390 |
| Interaction starting from half counts | 0.246347 | 0.246403 |
| Classical selector | 0.176827 | 0.177293 |
| Previous scale-dependent AB interaction | 0.176051 | 0.176451 |
| Classical root filter | 0.175740 | 0.176228 |
| Classical real-amplitude control | 0.175734 | 0.176219 |
| Adaptive cross-scale interaction, exact | **0.175691** | **0.176187** |
| Adaptive, 16 shots per cell per job | 0.176485 | 0.177109 |
| Adaptive, 8,192 shots per cell per job | 0.175810 | 0.176288 |

The exact adaptive change relative to the root filter was −0.0000489 [−0.0000677, −0.0000301] and −0.0000414 [−0.0000516, −0.0000313]. Comparing the first set with the second gave 195 and 183 wins, 19 and 23 ties, and 74 and 82 losses. The average nonzero paired mass was about 0.0042. The lower-quality half-count starting point slightly worsened in both studies. The improvement depends on the starting model.

For the reported finite adaptive learner the unmodified pilot is already known exactly. All five nonzero candidates are sampled if the derivative is nonzero. If the pilot wins it is returned directly. Otherwise the selected circuit is run again for the refitted output. This is model selection on complete measurement sets. At 16 shots per cell only 71 of 1,728 repetitions on the first set selected a nonzero pulse. Scoring the pilot from shots too and always sampling the output raised the first mean H to 0.208665. Returning the exact table for an unchanged pilot matters substantially.

### A single pulse on new observations

After the adaptive study we kept the learned direction and tested the same strength $\tau=1/4$ on 288 new datasets. This eliminates quantum angle search. The interaction is learned on the host, then a single circuit is sampled for the refitted estimate. In the 17 cases with a numerically zero direction the unitary is the identity. We still sampled the returned density in those cases.

| Output | Mean H | Mean H minus classical root filter |
|---|---:|---:|
| Classical root filter | 0.175933540 | 0 |
| Classical validation-selected uniform mixture | 0.175926165 | −0.000007375 |
| Classical real-amplitude update | 0.175924327 | −0.000009213 |
| Adaptive interaction, exact | 0.175888224 | −0.000045316 |
| Fixed quarter pulse, exact CPU or ideal law | **0.175869708** | **−0.000063833** |
| Fixed pulse, 16 shots per cell | 0.208883039 | +0.032949499 |
| Fixed pulse, 8,192 shots per cell | 0.176002377 | +0.000068836 |
| Fixed pulse, 32,768 shots per cell | 0.175906328 | −0.000027212 |
| Fixed pulse, 131,072 shots per cell | 0.175879121 | −0.000054420 |

The fixed exact improvement has interval [0.0000546, 0.0000730]. There were 166 wins, 17 ties and 105 losses relative to the starting filter. At 32,768 shots per cell the improvement interval was [0.0000185, 0.0000360]. At this budget the mean improved while only 127 of the 288 per-dataset averages won. The magnitudes of the gains outweighed the more frequent losses. This is the first tested shot budget with a mean improvement in this sweep. It is not a precise threshold.

The signed direction matters less than the total change. Reversing the pulse gave H of 0.175883. An equal mixture of the two output laws gave H of 0.175875. The learned sign improved on that mixture by 0.00000516 [0.00000278, 0.00000755]. Much of the gain survives sign averaging. This weakens an interpretation based solely on following the first derivative.

### Where the effect fails

For the fresh quarter-pulse test the biggest mean reductions came from the beta mixture and the block density, about 0.000147 each. The six-variable pure interaction instead worsened slightly, by 0.00000143. The previous small advantage on that family does not carry over to this new construction.

The extra test uses 48 datasets from a four-dimensional density with uniform proper marginals and two harmonics,

$$
f(x)=1+0.52\cos(2\pi u)+0.40\cos(4\pi u),
\qquad u=x_4-x_1-x_2-x_3.
$$

The matched filter scored 0.09193774 and the exact quarter pulse 0.09193698. The paired difference was −0.00000077 [−0.00000408, +0.00000255]. The evidence is inconclusive. At 32,768 shots per cell the measured result was worse by 0.0000198. The existence of cross-scale signal alone did not guarantee a benefit.

## 6. Runtime and resource accounting

Times begin with observations in memory and end after 1,024 density lookups. They include binning, choosing and refitting the starting model, estimating the pulse where applicable and constructing the output table. Population integration and data generation are excluded. Measurements used Python 3.12.3 on an Intel Core i9-14900HX host with one numerical-library thread. We used the first dataset per family and sample size, twelve cases in each timing study, a warm-up and randomized execution order. Values are medians of within-case medians.

| One pulse, 32,768 shots per cell | Median time |
|---|---:|
| Classical root filter | 1.808 ms |
| Classical real-amplitude control | 2.314 ms |
| Exact classical calculation of the interacting law | 2.646 ms |
| Circuit host including OpenQASM synthesis | 245.837 ms |
| Optimistic host with free synthesis and immediate counts | 2.112 ms |

The fixed-pulse host received complete precomputed count tables instantly, already aggregated by output cell. It was charged no device time, network transfer, physical compilation, reset, raw address handling or external measurement time. This makes the timing optimistic about device access. Serializing a full gate program on every fit can be optimized. The free-synthesis row also omits serialization. These are software measurements and give no universal physical lower bound. The exact CPU routine has the advantage of returning the noiseless law.

The mean number of shots at the first successful tested budget was 113,246,208 across the fresh datasets. The 4,096-cell grids required 134,217,728 shots each. The median among twelve compiled test cases was 230,353 logical instructions per shot and approximately $3.09\times10^{13}$ instruction applications per fit, before decomposition or error correction. We simulated histogram counts directly with multinomial draws. We did not execute this many physical or state-vector circuits.

The separate adaptive benchmark used 16 shots per cell per candidate, one shared training circuit template and a new program if a nonzero step was selected. It included decoding every raw pair supplied by the sampler. The median times were 1.71 ms for the initial filter, 4.32 ms for the exact classical adaptive interaction, 281.54 ms for the circuit host with immediate raw words and 5.69 ms with synthesis also free. The median was 327,680 shots across all candidate jobs. One case had zero direction and ran no jobs.

## 7. Interpretation

The interaction gives a small, reproducible improvement to a specific classical starting estimator on these six synthetic families. A useful statistical finding is that the probability contributed by the nonzero second-arm outcomes improves on a direct first-order real-amplitude correction. The exact classical algorithm retains that contribution and all interference terms. It also supports efficient joint sampling, so changing the final classical decoder alone cannot establish a sampling separation for this circuit.

The central obstacle is the restriction to a single total-momentum sector together with the low-dimensional form of the learned generator. Any sequence confined to this sector still changes just the encoded diagonal. To test a different mechanism, allow several overlapping total-momentum sectors to exchange amplitude, then check whether the accessible state, measurement and estimated risk still admit fast classical updates. An advantage claim would require both stronger statistical evidence and a favorable end-to-end comparison with the fastest equivalent classical implementation.
