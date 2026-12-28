# Coherent learning of joint correlations by interacting Droplets

## What the experiment establishes

With ordinary observations as inputs, reversible interactions can learn complex joint moments while the candidate frequencies are in superposition. The strongest test had four simultaneous 10-variable interactions. All lower-dimensional marginals were uniform. A four-stage circuit returned all four marked directions with probability **0.993562** and produced a reusable model with mean Hellinger distance **0.008262**. A classical Walsh transform using the same data and the same density rule achieved **0.007881**. A single search tuned to one direction gave **0.108930**.

A separate experiment on six general populations gave **0.20736** for the ideal all-frequency circuit and **0.17667** for a classical validation-based selector. Both circuits have exact classical algorithms for the measured output. Their costs still grow exponentially with dimension in the worst case. The search circuit offers an interesting dependence on the size of a restricted dictionary, with substantial arithmetic costs. There is no demonstrated quantum advantage in elapsed time or Hellinger distance.

All reported quantum results are ideal calculations. Thirteen small OpenQASM programs were replayed gate by gate. Large instances use the derived output laws. The four-stage refinement was developed after observing the single-search failure and was assessed on those same search datasets. The recovery probability is also available analytically, independent of the numerical fit.

![Statistical results for general densities and simultaneous joint effects](coherent_results.png)

## 1. What the observations do inside the circuit

Quantize a row into $x_i\in G=(\mathbb Z_B)^d$ with $B=2^b$ and $M=B^d$. The learned cell law $q$ represents a density $M q_x$ on each cell of the unit cube. Write

$$
\chi_k(x)=\exp(2\pi i k\cdot x/B),\qquad
\widehat\mu_k=\frac1N\sum_{i=1}^N \chi_k(x_i).
$$

The number of nonzero coordinates of $k$ is the interaction order tested by this feature. A moment may contain contributions explained by lower-order structure. It is not in general a connected cumulant. The planted tests below remove that ambiguity by making every proper marginal uniform.

Take one excitation in each of two distinguishable Droplets. In the total-momentum encoding let

$$
\Pi_k=\sum_\ell a^\dagger_{k-\ell} b^\dagger_\ell b_\ell a_{k-\ell}.
$$

Within this sector it projects on the total momentum $k$. For each real or imaginary counter choose a generator $P$ satisfying $e^{-iP}|c\rangle=|c+1\bmod 2^w\rangle$. The row interaction, in units of one pulse and $\hbar=1$, is

$$
H_{\rm obs}=\sum_{k,x}\Pi_k\otimes |x\rangle\langle x|\otimes
\big[\Re\chi_k(x)P_C+\Im\chi_k(x)P_S\big].
$$

For four bins the coefficients are exactly $0,\pm1$. A row may be a basis register or an ordinary classical constant in a reversible gate sequence. The program uses the latter and charges each scan. With $w=\lceil\log_2(2N+1)\rceil$ the signed counts cannot overflow. The product of the observation pulses implements

$$
L|k,0,0\rangle=|k,C_k,S_k\rangle,
\qquad C_k+iS_k=N\widehat\mu_k .
$$

This works on every superposition of $k$. The input program contains the observation rows. The circuit computes their moments during execution. Its reversible truth table uses only $N$, the chosen threshold and integer counts. The circuit evaluates a decision, couples it to a reference or a phase, and runs $L^\dagger$ whenever the counters must be erased. The row additions commute. The subsequent scattering or candidate mixing generally does not commute with the learned diagonal oracle. The model assumes a digital encoding and controllable gates. The ignorance functional alone does not specify these pulses.

For larger $B$ a reversible lookup of rounded sine and cosine values at $k\cdot x\bmod B$ and a wider accumulator suffice. Rounding each component at $f$ fractional bits perturbs the mean magnitude by at most $2^{-f}/\sqrt{2}$. The minimum observed distance to the all-frequency threshold was $7.15\times10^{-8}$, so 32 fractional bits leave ample margin for these fits if the threshold comparison is computed to comparable precision. The actual compiled gate examples all use $B=4$. No robust margin is assumed for future data.

## 2. A four-stage circuit producing a compact density

### Encoding the search as pair scattering

Use four bins per axis. Candidates are $h_b=(1,1-2b_1,\ldots,1-2b_{d-1})$ for $b\in\{0,1\}^{d-1}$, giving $D=2^{d-1}$ directions. The leading sign chooses a single representative of each conjugate pair. The letter $b$ now denotes a bit string. For this design the logical state $|b\rangle$ is the relative pair $|-h_b,h_b\rangle$ at fixed total momentum zero. In the row Hamiltonian substitute the projector on this pair and use $\chi_{h_b}$. The two designs use different momentum encodings.

Prepare $|u\rangle=D^{-1/2}\sum_b|b\rangle$. A direction is marked if

$$
C_b^2+S_b^2\ge 4N\log(4D/\alpha),\qquad \alpha=0.01.
$$

The equivalent threshold on $|\widehat\mu|$ is $\tau=2\sqrt{\log(4D/\alpha)/N}$. For each of the two components of a bounded complex observation, Hoeffding's inequality bounds the two-sided error. A union bound gives $\Pr(\max_b|\widehat\mu_b-\mu_b|\ge\tau)\le4D\exp(-N\tau^2/4)=\alpha$. This controls spurious detections at true zeros. It does not guarantee detection of weak signals. The general grid experiment uses a different, less conservative threshold.

Write $P_A$ for the projector onto marked directions excluding previously returned valid labels $A$. A step is

$$
G_A=(2|u\rangle\langle u|-I)(I-2P_A).
$$

The mark is implemented by computing the counts, comparing and applying a phase, then reversing the arithmetic. Up to a global phase the diffusion pulse is generated by the two-particle scattering Hamiltonian

$$
H_{\rm mix}=\frac{\pi}{D}\sum_{b,c}
a^\dagger_{-h_b} b^\dagger_{h_b} b_{h_c} a_{-h_c}.
$$

In the encoded subspace this is $\pi|u\rangle\langle u|$. The symbol $b_p$ here is the annihilation operator for the second species. This pulse couples different pairs, and $[P_A,|u\rangle\langle u|]\ne0$ for a nonempty proper marked subset. The qubit implementation uses Hadamards and a phase at zero. It requires a reflection across the candidate register. Physical locality of that collective pulse is not assumed.

### Why one search failed and how the memory works

For $r$ remaining marked directions, after $t$ iterations the total marked probability is

$$
W(r,t)=\sin^2\!\left[(2t+1)\arcsin\sqrt{r/D}\right].
$$

This follows by resolving $|u\rangle$ into the uniform marked and unmarked vectors. The product of reflections rotates their plane by twice the initial angle. Each marked label is equiprobable given a hit. At $r=0$ the circuit returns an empty contribution. This is standard [amplitude amplification](https://arxiv.org/abs/quant-ph/0005055).

For $D=512$, $t=17$ is appropriate for one direction. Four marked directions instead give $W(4,17)=0.00193107$. The circuit overshoots almost to the unmarked subspace. The solution used here allocates **four registers**, a chosen model capacity independent of the actual support. For $j=4,3,2,1$ in that order, start a fresh uniform register and use

$$
t_j=\left\lfloor\frac{\pi}{4\arcsin\sqrt{j/D}}\right\rfloor .
$$

Store the candidate, its validity bit and its two counts coherently. Later marks compare against all earlier valid labels. No intermediate measurement, classical choice of the next iteration count, repeat-until-success step or discarded run is needed. The output model uses all four validity bits. A miss contributes zero and a complete miss returns the uniform distribution.

If $s$ directions are marked, let $p_a(k)$ be the probability of having $k$ distinct hits after stage $a$, starting at $p_0(0)=1$. At each stage the transitions out of $k$ have probabilities $W(s-k,t_j)$ to $k+1$ and $1-W(s-k,t_j)$ to $k$. Given $k$, the subset is uniform among the $\binom{s}{k}$ possibilities. This recursion is exact because distinct histories remain orthogonal and serve only as controls. **Dephasing the stored history between stages would give the same measured statistics.** Coherence inside each search matters. Persistent coherence of completed stages gives no additional statistical benefit here.

If $s\le4$, a lower bound for recovering every marked direction is $1-s(s+1)/(2D)$. At the stage with budget $j$, if fewer than $j$ marks remain, even a miss leaves enough stages. If exactly $j$ remain, rounding the ideal iteration count gives angular error at most $\arcsin\sqrt{j/D}$ and miss probability at most $j/D$. A union bound over $j\le s$ gives the result. For four marks in 512 directions the exact probability is $0.9935621486$. More than four marks cannot all be represented by this circuit.

### Turning one readout into a normalized density

For the distinct valid labels $A$ from one run, return the coefficients $z_b=(C_b+iS_b)/N$. Use the fixed prediction rule

$$
q_A(x)=\frac{1}{4^d}\left[1+
\frac{2\Re\sum_{b\in A}z_b\overline{\chi_{h_b}(x)}}
{\max(1,2\sum_{b\in A}|z_b|)}\right].
$$

The triangle inequality gives nonnegativity and the nonconstant characters sum to zero. No normalization integral or amplitude estimation is needed. The arithmetic to evaluate this formula is classical once the small model is read out. Each query needs $O(|A|d)$ work. All failed branches enter the reported expectation $\mathbb E_A H(P,q_A)$. This differs from $H(P,\mathbb E_A q_A)$, which describes a different job that reruns the learner for every draw.

For a useful statistical bound assume the true distribution uses $s\le4$ of these first harmonics, $P_x\ge\epsilon/4^d$, every nonzero $|\mu_b|>2\tau$, and $2\sum |\mu_b|+2s\tau\le1$. On the uniform concentration event all marks are correct and the radial normalization is inactive. For full recovery, character orthogonality gives $4^d\sum_x(q_A-P)^2=2\sum_b|z_b-\mu_b|^2$. Since $H^2\le\sum_x (q_A(x)-P_x)^2/(2P_x)$ and each mean has variance at most $1/N$,

$$
\mathbb E H^2(P,q_A)\le \frac{s}{N\epsilon}+\alpha+\frac{s(s+1)}{2D}.
$$

This sufficient-condition bound concerns a sparse family. The four-mode test below is evaluated directly and does not rely on those sufficient margins. The classical rule using every mark has the same bound without the search failure term.

## 3. An exact classical calculation for the measured search output

Let $u_i=(x_{i,2},\ldots,x_{i,d})\bmod2$ and $v_i=i_{\rm unit}^{\,\sum_j x_{i,j}}$, where $i_{\rm unit}=\sqrt{-1}$. Then

$$
N\widehat\mu_{h_b}=\sum_u(-1)^{b\cdot u}
\underbrace{\sum_{i:u_i=u}v_i}_{a_u}.
$$

Binning the rows once and taking a Walsh–Hadamard transform computes **every complex score** in $O(Nd+D\log D)$ time and $O(D)$ working memory. It avoids the $4^d$ density table. The transition rule above then simulates the output distribution. To sample the full record, draw a marked or unmarked label uniformly from the appropriate set at every stage and copy its known counters. Taking all marks directly eliminates the probability of a search miss. There are many fewer classical variables than amplitudes in a dense simulation of the history registers.

This simulation is exponential in $d$. It establishes a concrete shortcut, with no proof of polynomial time in dimension. The quantum circuit makes $O(\sqrt D)$ score computations for fixed capacity. Each includes a scan of $N$ observations and reversible arithmetic. A comparison with an unstructured black-box search ignores the shared structure of the scores. A regime with very large $D$ and modest $N$ may favor coherent search over this particular transform in operation scaling. There is no lower bound here against all classical estimators and no measured quantum speedup.

## 4. Search tests and resources

The single-direction population is $P(x)=4^{-d}[1+0.8\cos(\pi h\cdot x/2)]$, with a random signed direction. The four-direction test uses $4^{-10}[1+0.2\sum_{b\in\{0,1,2,4\}}\cos(\pi h_b\cdot x/2)]$. Uniform jitter in each cell turns these into continuous densities with the same Hellinger loss. Every proper marginal is uniform because summing any single coordinate kills every planted character.

All 96 single-direction datasets yielded the correct marked set. This statement concerns the empirical score threshold. The circuit can still miss a marked item. The tables average over that probability without conditioning on detection. Each single-direction setting uses 24 datasets with 1,024 observations. The four-direction setting uses 32 datasets with 16,384 observations.

| Variables | True modes | Candidates | One search H | Four stages H | Walsh H | Walsh CPU ms | Four-stage row updates |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 1 | 32 | 0.017149 | 0.016978 | 0.016975 | 0.139 | 26,624 |
| 12 | 1 | 2,048 | 0.014182 | 0.014182 | 0.014182 | 0.243 | 202,752 |
| 18 | 1 | 131,072 | 0.018294 | 0.018294 | 0.018294 | 7.025 | 1,624,064 |
| 20 | 1 | 524,288 | 0.016799 | 0.016799 | 0.016799 | 27.987 | 3,244,032 |
| 10 | 4 | 512 | 0.108930 | 0.008262 | 0.007881 | 0.852 | 1,605,632 |

The Walsh method uses the same threshold and first-harmonic prediction formula for every marked label. The classical method had slightly lower expected H on all 128 datasets, including numerical near-ties. A separately tested classical forest had H around 0.23 on the single-direction laws. The forest cannot use the same joint feature. Comparing only with that control would have obscured the much stronger classical result.

### Independent check with unknown support size

The four-stage schedule was then frozen. A fresh 144 datasets used 10 variables, 16,384 rows and 24 repetitions at each support size. Directions were drawn without replacement and each nonzero coefficient had magnitude $0.4/s$ and independent random phase. The null law was uniform. The exact risk sums over the $4\cdot 2^9$ possible phase and parity patterns and over the distribution of returned subsets. All empirical marked sets matched the planted sets. All runs, including incomplete models, enter the table.

| Planted directions | Probability of returning all | One search H | Four stages H | Walsh H |
|---:|---:|---:|---:|---:|
| 0 | 1 | 0 | 0 | 0 |
| 1 | 0.999979 | 0.004565 | 0.004450 | 0.004445 |
| 2 | 0.999936 | 0.122655 | 0.005658 | 0.005652 |
| 3 | 0.999722 | 0.117020 | 0.007184 | 0.007165 |
| 4 | 0.993562 | 0.103874 | 0.008144 | 0.007785 |
| 5 | 0 | 0.091331 | 0.052450 | 0.008643 |

The sharp loss at five signals is a capacity effect. There are four output slots. Increasing capacity requires further row scans, coherent work and readout. The sparse model also excludes frequencies outside the signed dictionary.

### Cost of getting a model

The four-stage circuit uses $\sum_{j=1}^4(2t_j+1)$ row scans. Each phase oracle computes and reverses its statistic. A last scan stores the candidate counts and validity. Programming raw observation constants still requires reading and quantizing the data. No free quantum memory oracle is assumed.

For the 10-variable test the schedule is $(8,10,12,17)$ with 98 scans. In the supplied ripple implementation a controlled increment of a $w$-bit counter with two controls costs $\sum_{j=0}^{w-1}(2j+1)=w^2$ Toffolis. Each signed search row needs two such updates because its phase parity is known from that row. With $w=16$ the counter updates alone account for **822,083,584 logical Toffolis** per four-stage model. At 20 variables and 1,024 rows this becomes **934,281,216**. These extrapolations exclude dot products, threshold arithmetic, duplicate checks, diffusion, routing and error correction. They describe this compilation, with no claim of a lower bound for every implementation. All four records together contain $4[(d-1)+1+2w]$ measured bits, or 168 bits in the 10-variable example. The CPU times include fitting and 1,024 queries. Gate counts cannot be converted into a processor runtime without hardware specifications and a mapped circuit.

## 5. A second circuit for general multivariate densities

The search dictionary above places a strong prior on the population. For a general grid use every frequency and the total-momentum encoding of Section 1. Let $p_x=n_x/N$ denote empirical mass. The earlier self-dual ignorance action in the root variable had the form $2\|y-\sqrt p\|_2^2+\text{constant}$. Its minimizer supplies the initial root. We choose the filtering rule separately.

Initialize $\sum_x\sqrt{p_x}|x,x\rangle$. In coordinates $(x,r=y-x)$ this is $|\sqrt p\rangle|0\rangle$. The implemented loader bins the observations classically and uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010) for the root. It does not fit the joint moments. The search design above avoids this dense loader.

Let $F_{kx}=M^{-1/2}\overline{\chi_k(x)}$ and $c=F\sqrt p$. Apply $L$ on the total momentum in superposition. Define a Boolean response

$$
g_k={\bf1}\{k=0\text{ or } C_k^2+S_k^2\ge N\log M\}.
$$

On the relative reference, apply bitwise XOR by $k$ if $g_k=0$, then undo all count arithmetic. Orthogonal labels $|k\rangle$ identify the suppressed frequencies. Retained frequencies share $|0\rangle$. This reference permutation is a unitary within each total-momentum block. In the species basis the generator of a relative pulse $A_k$ is $\sum_{k,\ell,j}(F A_k F^\dagger)_{\ell j}a^\dagger_{k-\ell} b^\dagger_\ell b_j a_{k-j}$. The extra control by the counters is understood. A rejected momentum gets a distinct reference label, with no experimental outcome discarded.

Before inverse Fourier readout the joint state is

$$
\sum_k g_k c_k |k,0\rangle+\sum_{k:g_k=0}c_k|k,k\rangle .
$$

Tracing the relative label after undoing the center Fourier transform gives exactly

$$
\boxed{\displaystyle q_x=\big|(F^\dagger z)_x\big|^2+
\frac{1-\|z\|_2^2}{M},\qquad z_k=g_k c_k.}
$$

Every tagged branch contributes $|c_k|^2/M$. Parseval proves normalization. There is no conditional division by the retained mass. This yields a classical algorithm costing $O(Nd+M\log M)$ work and $O(M)$ grid storage. Take one Fourier transform of the empirical probabilities, one of their square roots and one inverse transform of the masked root. In exact arithmetic this produces the identical law for every input. Thus an ideal sampler cannot improve Hellinger distance over its matching classical evaluator. The dense loader in the compiled design already scales with the number of cells. For $B=4$ the explicit four-way conditional increments and their inverse use $8Nw^2$ logical Toffolis for the counter updates alone per sample. At $N=65{,}536$ this is 169,869,312 per sample, before state preparation, marking and readout. More efficient arithmetic is possible.

### Verification against the population

Use $H(P,Q)=[1-\int\sqrt{f g}]^{1/2}$, with the analogous sum on cells. The metric uses a common dominating measure and is invariant under common invertible changes of coordinates. The fixed grid itself is coordinate dependent. The continuous score integrates $\sqrt f$ within cells, avoiding an artificial advantage from comparing only binned truths.

There were 32 independent repeats of each population and sample size, with $N=4{,}096$ and $65{,}536$. The populations were a two-variable curved periodic ridge, a four-variable periodic chain, a four-variable beta mixture, a six-variable joint cosine, a three-variable block density and a four-variable conditional beta density. The grids have 256 or 4,096 cells. No fitting function sees the population label. The grid selector compares Fourier, root-cosine, unsmoothed, uniform and coarser dyadic estimates by held-out log loss on a fixed 75/25 split, then refits. General continuous affinities use eight scrambled integration replicates, analytic cell weights for the block law and a converged Fourier integral for the joint law. The largest estimated integration standard error in H was $3.96\times10^{-5}$.

| Method | Mean H | Mean squared H | Median CPU ms |
|---|---:|---:|---:|
| Raw empirical histogram | 0.28168 | 0.10267 | 0.171 |
| Probability Fourier thresholding | 0.21875 | 0.06636 | 0.297 |
| Same circuit limited to single and pair features | 0.28451 | 0.11275 | 0.359 |
| All orders, ideal marginal evaluated classically | **0.20736** | 0.05861 | 0.352 |
| All orders, histogram of 65,536 simulated draws | 0.22353 | 0.06438 | 0.717 |
| Prior classically fitted momentum scattering | 0.21408 | 0.06346 | 4.475 |
| Validation-selected classical grid | **0.17667** | 0.04952 | 0.811 |
| Validation-selected classical forest | 0.23593 | 0.06872 | 0.467 |

Each timing covers binning, fitting, any model selection and 1,024 density queries. Times are medians over datasets of three within-dataset timings with randomized execution order and one numerical thread. The draws use CPU multinomial simulation. They illustrate the cost in accuracy of this simple readout. There is no claim that every quantum estimator requires this readout. Hardware time was not measured.

The paired mean H increase over the classical selector was **0.03069** with an approximate 95% interval of **[0.03024, 0.03114]**, using within-population and sample-size differences and a Welch approximation for their equal-weight mean. In 42 of 384 datasets the all-order law scored better. The interval concerns these populations and sample sizes, without inference to a randomly drawn collection of other populations. The block law favored the selector especially strongly.

The six-variable law is $f(x)=1+0.85\cos[2\pi(x_6-\sum_{j=1}^5 x_j)]$. Its signed real binned coefficient is $-0.425\,\mathrm{sinc}(1/4)^6=-0.226339$, with $\mathrm{sinc}(v)=\sin(\pi v)/(\pi v)$. The circuit marked that frequency in all 64 datasets. Its output coefficient averaged $-0.210615$ at the smaller sample size and $-0.229723$ at the larger. Restricting the decision to singles and pairs gave zero. The unrestricted mean H was 0.20373 against 0.23908 for pairs and 0.20339 for classical selection. Even the best piecewise-constant estimator on this grid has continuous H at least 0.20222 for this population.

## 6. Two failure mechanisms for the general circuit

**Root and probability spectra differ.** Take $P=(0.45,0.25,0.05,0.25)$. Its alternating probability moment is zero, but its alternating root coefficient is nonzero. Suppressing that mode gives $q=(0.4868034,0.225,0.0631966,0.225)$ with $H=0.0374952$, even after arbitrarily many exact replications of the counts. For independent observations, the alternating feature is a fair sign. By the central limit theorem the probability of suppressing it tends to $2\Phi(\sqrt{\log4})-1=0.76097$. The other nonconstant moments are fixed and survive with probability tending to one. The estimator is therefore inconsistent even on this fixed grid. This conclusion belongs to the particular thresholding rule.

**Sparse grids dilute signal.** For a planted cosine with at most three nonzero population Fourier coefficients including the constant, and cell probabilities bounded by $C/M$, let $s=\|z\|^2$. For distinct observations, $|c_k|^2=N|\widehat\mu_k|^2/M$. A zero population moment has $\Pr(|\widehat\mu_k|^2>u)\le4e^{-Nu/4}$. Integrate this tail above $\log M/N$, add the three signal contributions bounded by $3N/M$ and allow for any duplicate by a union bound. This yields

$$
\mathbb E s\le 3N/M +4(\log M+4)M^{-1/4}+CN(N-1)/(2M).
$$

The uniform residual implies $\operatorname{TV}(q,U)\le s$ and $H^2(q,U)\le s$. For a fixed four-bin cosine contrast and $N$ polynomial in $d$, the output becomes close to uniform in mean even though the true law stays separated from uniform. The restricted search bypasses this dilution by returning explicit coefficients.

## 7. Circuit checks and limits of the evidence

Thirteen gate programs cover the full filter, its failure to uncompute, single searches and four-stage memory with zero, one, two or four marked directions. The independent sparse state-vector execution of serialized gates gave a maximum output-probability discrepancy of $2.34\times10^{-15}$ or less. Full two-species matrices were also checked against the all-frequency marginal. Omitting the inverse row sweep in the three-axis example changed total variation by 0.572265625. The memory examples use 62 logical wires but occupy a small sparse subspace. Wire count alone is poor evidence of simulation hardness.

The present experiments support coherent learning of high-order correlations. They also locate the remaining challenge precisely. The candidate search has a square-root dependence on dictionary size per fixed number of retained modes, while a classical transform obtains all the shared scores together. A decisive runtime claim would require a mapped hardware execution, equal classical input and output obligations, and competition against methods exploiting that shared score structure. For the same measured law a classical simulator has identical ideal Hellinger error. A separate statistical gain would have to come from an estimator that the competing classical algorithms cannot afford to evaluate within the runtime budget.
