# A queryable Droplet density learned from observations

## Result

A memory qubit can accumulate a conditional probability by interacting with individual observation bits. Independent local measurements give a normalized, reusable density. A second circuit can instead accumulate an integer in Fourier phases and read it once. Both admit an exact classical statistical implementation. With ordinary classical rows, the quantum interaction contributes no exclusive statistical information.

On 256 fresh paired data sets, the finite-shot method had lower mean Hellinger distance than a compact tree estimator. The same model fitted by counting was both faster and more accurate on average. A classical full-grid method won on mean accuracy at the small tested resolutions. No physical QPU was used.

## 1. What the circuit learns

Let $X$ be a row in $[0,1)^d$. Convert each coordinate to a symbol $Z_j=\lfloor B X_j\rfloor$ with $B=2^b$. For each coordinate choose a context $C_j$ and a shift $s_j$, functions only of earlier symbols. Put $Y_j=(Z_j-s_j)\bmod B$. The model is

$$
\widehat f(x)=B^d\prod_{j=1}^d T_j\big(Y_j\mid C_j\big).
$$

Each row of $T_j$ is normalized. For every fixed prefix, the shift is a permutation, so summing over the last coordinate eliminates that factor. Inductively the full cell law sums to one. Multiplication by $B^d$ converts cell mass to density. The code also supports log densities and independent generation followed by uniform jitter in the selected cells.

**Chosen model class.** Each coordinate may be uniform, have its own histogram, depend on one earlier variable, depend on the high bits of the last $\min(b,j-1)$ variables, or use a shared histogram of its modular difference from the previous symbol or from the sum of all preceding symbols. For a nonzero shift the context is constant. This dictionary accommodates some high-order correlations while remaining small. The order of variables matters.

The fitted object stores at most $B+(d-1)B^2$ floating-point entries and one rule per coordinate. A query takes $d$ local lookups and a running modular sum, plus up to $b$ bit operations per multivariate context. At fixed resolution the storage and query cost grow linearly in $d$. In two dimensions a single conditional table can already be as large as the grid. The expanded search examines $O(d^2)$ candidate factors. The logical observation cost of one trial of all splits is $O(Nbd^2)$, before repeating measurements. Binning and routing are classical. The packaged routine stores the rows, and the hardware adapter groups the relevant bits into ordered streams. The deployment model no longer needs those rows.

**Connection to the ignorance criterion.** The research convention is $I_{1/2}(p:q)=4(1-\sum_x\sqrt{p_xq_x})=4H^2(p,q)$. For a single normalized local predictive model $p$, minimizing its divergence to the reported conditional gives $q=p$. The same pair minimizes the one-model escort action $2(z-1)^2+8\beta z(1-\langle\sqrt p,\sqrt q\rangle)$ at $z=1$ for $\beta>0$. Here the specified local predictive target is a histogram with half a count per outcome. This is a design decision, as are the contexts, held-out selection and collision law. The original functional alone does not select them. In particular, minimizing the sum of Hellinger losses to individual point masses would give a different estimator. The previous global amplitude optimization has been replaced by local predictive updates.

## 2. A two-qubit learner

Factor a $B$-outcome conditional into a binary tree, from most significant bit to least. At level $k=0,\ldots,b-1$, a split has prior mass $w=B/2^{k+1}$ because its descendant leaves each have mass $1/2$. Each incoming symbol addresses one split per level. The past bits route the observation and the next bit $z_t$ is its data qubit $D$. The index $t$ counts visits to this split, starting at one. The host needs this visit number and no precomputed success count.

Initialize memory $M$ in $|+\rangle$. At visit $t$ use

$$
H_t=\frac{\hbar\theta_t}{2\tau_t}(Y_M X_D-X_M Y_D),
\qquad \sin^2\theta_t=\frac{1}{t+w}.
$$

In the order $M,D$ the propagator leaves $|00\rangle,|11\rangle$ alone and sends

$$
|01\rangle\mapsto\cos\theta_t|01\rangle+\sin\theta_t|10\rangle,
\qquad
|10\rangle\mapsto-\sin\theta_t|01\rangle+\cos\theta_t|10\rangle.
$$

Reset $D$ unconditionally after the interaction. With $D$ a basis bit, cross terms of the incoming memory do not enter its outgoing population. Writing $p_t=\Pr(M=1)$ gives

$$
p_t=p_{t-1}+\frac{z_t-p_{t-1}}{t+w},
\qquad
\boxed{p_n=\frac{w/2+\sum_{t=1}^n z_t}{w+n}}.
$$

The closed form follows by multiplying the recursion by $t+w$ and telescoping. No amplitude or phase is inferred to choose the next interaction. The physical memory may become entangled during a visit. Every unobserved ancilla is traced out without selection. The circuit implements the exchange in the odd-parity sector with four CNOTs and two $R_y$ rotations. This uses a collision model related to [quantum homogenization](https://arxiv.org/abs/quant-ph/0110164), with a visit-dependent mixing angle.

**A decisive classical check.** Along one path, the numerator of each probability is the denominator of the next split. Thus the exact tree product is

$$
T_j(y\mid c)=\frac{n_{jcy}+1/2}{n_{jc}+B/2}.
$$

Direct counts implement exactly the same conditional. A classical reservoir bit can also reproduce a single memory measurement by replacing its value by $z_t$ with probability $1/(t+w)$ at each visit. For repeated measurements, one binomial draw per occupied split suffices. Thus the distribution of the entire training transcript, including model selection, has an efficient classical simulator. Even a perfect implementation cannot have an intrinsic Hellinger advantage over this matched statistical estimator with the same data. This identity does not prove a universal physical runtime lower bound.

## 3. Readout, queries and the single-shot alternative

**Finite measurements.** Each occupied split uses $S$ fresh preparations of its whole stream. Cache $K/S$ and $1-K/S$, where $K$ is the number of final ones. Empty splits retain probability $1/2$. After one such readout the factor tables are fixed and internally normalized, including when $K$ is zero or $S$. Independent random remeasurement at each point would lose that guarantee. No training observation is rejected on the basis of a quantum result. Each of the $S$ shots for an addressed split contributes, and candidate comparisons use a separate validation set.

For a fixed architecture and fixed data, let $q$ be its ideal law and $\widetilde q$ the model with independent raw split frequencies. Products on any one path use independent estimates, giving $E\widetilde q(x)=q(x)$. For any fixed truth $f$, concavity of the square root then gives

$$
E H^2(f,\widetilde q)\ge H^2(f,q).
$$

This result applies to a fixed refit and squared loss. Measurement noise can also change the architecture selected by validation. The benchmark includes both effects. An upper bound follows from $E H^2(\mathrm{Ber}(p),\mathrm{Ber}(K/S))\le 1/(2S)$ by rationalizing each square-root difference and using binomial variance. Deterministic endpoints have zero error. Applying the one-step affinity bound successively over $bd$ bits gives $E H^2(q,\widetilde q)\le 1-(1-1/(2S))^{bd}\le bd/(2S)$. These bounds do not apply to general collective measurement protocols.

**Direct query.** Once learned, a host can return the product of stored factors. The supplied binary-grid OpenQASM lookup also supports basis inputs. It computes each context or parity, writes the selected integer numerator into a work register using controlled bit flips, uncomputes the parity, reads the register and reuses it. The host multiplies the $d$ factors $2K_j/S$. This circuit returns the selected local data even for very small joint probabilities. It never waits for the whole queried string to appear. The main benchmark uses the faster host lookup for every method. The reusable model is classical. There is no assumption of a persistent unknown quantum state that can be copied.

**One ideal shot per occupied split.** For a stream of length $n$, let $L=\lceil\log_2(n+1)\rceil$ and $D=2^L$. Initialize a uniform Fourier register with known phase $\pi nk/D$ on frequency $k$. Each bit contributes $(2z_t-1)\pi k/D$. The result is

$$
D^{-1/2}\sum_{k=0}^{D-1}\exp(2\pi i k\textstyle\sum_t z_t/D)|k\rangle.
$$

An inverse Fourier transform deterministically returns the integer count in ideal arithmetic. This is a streaming version of [Fourier-basis addition](https://arxiv.org/abs/quant-ph/0008033). It reads a basis label, without tomography. The implementation uses $L(n+1)$ single-qubit phases, $2L$ Hadamards and $L(L-1)/2$ controlled phases per split. The host then forms the same smoothed conditional. The angles and required precision are additional physical costs. Because all incoming data are classical, these phases can be combined by counting. This explains why one-shot readout does not imply quantum speedup.

## 4. Paired benchmark

The first experiment used 256 samples and restricted the possible parents to the previous coordinate, alongside marginal and modular summaries. The mixture family exposed a large error. I then added all earlier single parents and a coarse multivariate context. The expanded model was evaluated on **256 new independent samples** from the same families, so conclusions are conditional on the selected populations. The first experiment is archived separately. Its mean ideal and finite-shot Hellinger distances were 0.20359 and 0.20429.

For the fresh comparison, four laws, two sample sizes and 32 repetitions per combination use the same rows, grid and queries across methods. The laws are a sinusoidal ridge, a periodic chain, a two-component beta mixture and a six-way periodic interaction with uniform proper marginals. Grid sizes are $16^2,8^4,8^4,4^6$. The first 75% of the rows fit candidate factors, and the remainder select each factor by conditional log likelihood with a 0.001 uniform floor for scoring. A final refit uses all rows. The floor is absent from the returned density. The finite-shot version measures every candidate as well as the selected refits. The law label and true density are unavailable during fitting.

The matched comparator counts the local outcomes. The compact tree comparator estimates pairwise mutual information, builds a [Chow–Liu tree](https://doi.org/10.1109/TIT.1968.1054142), and validates edge count and smoothing. The full-grid comparator selects thresholded Fourier masses, cosine square roots, dyadic histograms, a uniform law or empirical frequencies by held-out likelihood. Its output size is exponential in $bd$.

For scoring only, the evaluator integrates the continuous truth over each small cell. For $M=B^d$ cells with learned masses $q_z$,

$$
H(f,\widehat f)=\sqrt{1-\sum_z\sqrt{q_z}\int_{C_z}\sqrt{M f(u)}\,du}.
$$

Eight scrambled Sobol rules of $2^{19}$ points per law, or a checked Fourier integral for the six-way example, include within-cell error. Maximum estimated integration standard error was $3.25\times 10^{-6}$ or less. Only the small-grid evaluator and the explicit full-grid baseline enumerate the joint grid. The 32D experiment below never forms one.

| Method | Mean H | Median fit ms | Median 1,024 queries ms | Median combined ms | Median entries |
|---|---:|---:|---:|---:|---:|
| Same factor model, direct counts | .15715 | .912 | .044 | .949 | 144 |
| Ideal collision simulation | .15715 | 2.128 | .046 | 2.170 | 144 |
| Simulation with 4,096 shots per split | .15793 | 2.724 | .046 | 2.761 | 172 |
| Classical tree estimator | .17019 | .410 | .024 | .434 | 200 |
| Full-grid classical estimator | .14873 | .768 | .023 | .792 | 4,096 |

Medians of separate phases need not sum to the median total. Each sample uses three interleaved timing repetitions in randomized order after warm-up. Training includes routing, selection and refitting. Each timed batch evaluates the same 1,024 uniform query points. Time to simulate readout uses a binomial draw per occupied split from the analytic population recursion. Neither simulator executes billions of physical operations. CPU wall times exclude data generation, truth evaluation, QASM compilation, hardware submission and device operation. The controller and estimators use a single numerical thread. The host CPU was an Intel Core i9-14900HX. These results cannot measure physical quantum wall time.

The maximum absolute cell mass difference between direct counts and the ideal collision circuit was $2.10\times10^{-16}$ or less. Under a shared random tape, the count-based simulator reproduced every finite-shot model exactly, including all selected rules. A tiny rounding correction in the simulation ensures rationally equal Bernoulli parameters use the same binomial generator branch. No such correction is applied to actual returned hardware counts.

| Population | N | Ideal / counts | Finite shots | Tree | Full grid |
|---|---:|---:|---:|---:|---:|
| Ridge | 4,096 | .09611 | .09654 | .09508 | .06231 |
| Ridge | 65,536 | .05099 | .05208 | .05134 | .04755 |
| Chain | 4,096 | .12430 | .12531 | .14077 | .13542 |
| Chain | 65,536 | .12103 | .12224 | .12213 | .12142 |
| Mixture | 4,096 | .23387 | .23457 | .24275 | .22220 |
| Mixture | 65,536 | .22308 | .22384 | .23101 | .19439 |
| Six-way | 4,096 | .20489 | .20563 | .23941 | .20377 |
| Six-way | 65,536 | .20289 | .20320 | .23907 | .20280 |

The finite-shot model beat the tree on H in 184 cases, the full grid in 40 and matched counts in 33. It won none of the runtime comparisons against these methods, so it never won both comparisons on the same pair. Relative to the full grid the paired mean excess H was $+0.00919$ with nominal 95% interval $[0.00856,0.00983]$. Relative to the tree it was $-0.01227$ with interval $[-0.01248,-0.01206]$. Relative to matched counts it was $+0.00078$ with interval $[0.00069,0.00086]$. Intervals use fixed, equally weighted strata, within-stratum paired variances and a Satterthwaite approximation. They are descriptive. Each independently generated data set contributes one paired observation.

## 5. Device cost and gate verification

In the fresh 256 fits, the median collision workload was 525 occupied split programs with 4,096 shots each. The median number of observations processed across splits before repetitions was 653,312. Including repetitions this is 2,675,965,952 collisions, or 10,703,863,808 logical CNOT executions using the supplied synthesis. These figures count refits and selection. They exclude resets, native gate conversion and input handling. Multiple memories could operate in parallel. The counts estimate this implementation’s workload and give no hardware timing bound.

The digital count alternative on the ideal selected routes needed 525 single-shot programs at the median. The analytical medians were approximately 8.17 million single-qubit phase gates and 21,334 controlled phases per complete fit. Peak width per fit ranged from 12 to 17 qubits when reusing one counter at a time. Those estimates use circuit lengths derived from real training routes. The full 256 digital workloads were not executed gate by gate.

Every eighth case in each stratum formed a 32-case sensitivity subset. Both validation and refitting were repeated at each budget. The ideal model averaged 0.15713 and the full-grid comparator averaged 0.14828.

| Shots per occupied split | Mean H | Median logical CNOT executions per fit |
|---:|---:|---:|
| 64 | .19784 | 163 million |
| 256 | .16960 | 661 million |
| 1,024 | .16021 | 2.66 billion |
| 4,096 | .15789 | 10.70 billion |
| 16,384 | .15735 | 42.55 billion |
| 65,536 | .15719 | 170.19 billion |

Independent interpreters read the serialized OpenQASM. Tests checked 1,025 two-qubit programs through 4,096 interactions with maximum probability error below $2.11\times10^{-15}$, and 311 Fourier counters through 513 inputs with maximum mass on wrong outcomes below $10^{-27}$. These figures measure numerical agreement in the ideal simulator. Noise, latency, gate fidelity and feasibility on a particular device remain open.

A separate end-to-end example used 64 ordinary four-dimensional observations with one bit per coordinate. The controller generated and interpreted 30 training programs for the collision model, using all 122,880 simulated outcomes. A second run through 30 single-shot integer programs matched direct counting. The collision model selected a uniform first bit, dependencies on the first bit for the next two, and a parity of the preceding bits for the final shift. All 16 binary query programs reproduced the compact lookup. The sample query $(1,1,1,1)$ refers to four upper bins. It returned local numerators $(2048,4029,3899,4063)$ with denominator 4096 and density 7.430319. A density can exceed one. The cell mass here is that value divided by 16.

## 6. A 32-dimensional test and a counterexample

With 4 bins per coordinate, the joint table would have $4^{32}=2^{64}$ cells. I used eight training sets of 4,096 observations per population, two independent groups of 32,768 samples for scoring each fit, and no joint table. Every law is uniform inside its occupied cells. In the first population the root is uniform. Coordinate $j>0$ in zero-based indexing equals coordinate $\lfloor(j-1)/2\rfloor$ plus independent noise modulo four. The noise probabilities are $(.68,.16,.10,.06)$.

In the second population the first 31 symbols are independent uniform. The final one equals the sum of symbols 0 and 4 plus the same noise modulo four. Every individual predictor, recent coarse context and tested residual is uniform for the final conditional or independent of its target as appropriate. In the limit the ideal fit is uniform. Its true distance is $\sqrt{1-\sum_a\sqrt{p_{\rm noise}(a)/4}}=0.32726$. Two well-chosen parents would resolve this particular obstruction.

For evaluation, the bounded identity

$$
H^2(f,g)=E_{X\sim(f+g)/2}\frac{(\sqrt{f(X)}-\sqrt{g(X)})^2}{f(X)+g(X)}
$$

uses equal numbers of draws from each density. The largest estimated standard error for H across these fits was below 0.0005. Monte Carlo error is distinct from variation between training samples. The fit plus query timing for this diagnostic uses one run per case.

| 32D population | Mean H, matched / ideal | Mean H, finite shots | Mean H, tree | Median entries, finite shots |
|---|---:|---:|---:|---:|
| Dependent tree | .10491 | .11374 | .10572 | 486 |
| Two distant parents | .34384 | .34547 | .32770 | 352 |

For the tree population the median times for matched counts, ideal simulation, sampled simulation and classical tree were 12.34, 28.43, 43.20 and 4.23 ms respectively. The 32D test establishes practical compactness under a structure assumption. The second population shows why it cannot establish a universal multivariate estimator at fixed context size. Allowing all prefixes would recover all discretized distributions at the cost of exponential storage.

## Conclusion

The construction removes the requirement to reconstruct a joint amplitude vector or read out exponentially many cells. It leaves classical routing by address, a validation step, and a compact measured model. Its measured update closes on a scalar probability for each split. The exact classical simulation, retained after adaptive selection, is the main obstacle to a quantum advantage. For a subsequent design, the first check should be whether the measured learning rule can still be replaced by a small set of classical sufficient statistics. A speed claim would additionally require an end-to-end device run against the fastest such replacement at matched accuracy.
