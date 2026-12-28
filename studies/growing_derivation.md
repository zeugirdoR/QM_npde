# Droplet circuits whose interaction depth grows with dimension

## What changed

The travelling memory now makes one round trip per data dimension. The resulting circuit family can require exponentially large bonds in **every bit ordering** of a matrix product state, even for approximate output probabilities. The examples proving that theorem have simple independent classical sampling algorithms. This distinction is important for assessing a proposed quantum computer.

In the fitted benchmark, a classical matrix product simulation with bond cap 32 reproduced every one of 256 primary outputs within 0.026 Hellinger distance. In a separate structured experiment some fitted outputs required larger bonds in the given ordering. The deeper estimator slightly improved mean statistical accuracy relative to the previous one-trip circuit. It never simultaneously beat the compact classical estimator on Hellinger distance and CPU time.

## 1. Hamiltonian and statistical criterion

Let $d$ be data dimension, $b$ the number of address bits per coordinate, $m=bd\ge2$ signal qubits, and $M=2^m$ equal-volume cells on the unit cube. One qubit $E$ carries quantum information throughout the experiment. Initialize $|+\rangle^{\otimes m}|0\rangle_E$. For $w=m-1$ define a triangular sequence of visits

$$
j(t)=w-|w-(t\bmod 2w)|,\quad 0\le t\le 2Rw,\qquad
R=d,\quad G=2d(bd-1)+1.
$$

One round trip was the earlier architecture. This prescription is a design choice. It gives $\Theta(bd^2)$ sequential signal–memory encounters at fixed gate synthesis cost. The memory is shared, so these encounters cannot generally run in parallel. Increasing training iterations only changes the pulse areas and does not increase $G$.

A visit uses a learned $G_t\in SO(4)$ in local basis index $2s+e$. A Gray-ordered QR factors it into six real plane rotations. Each plane uses, up to bit orientation, the local Hamiltonian

$$
\boxed{ H_{t\ell}=\frac{\hbar\,\theta_{t\ell}}{\tau_{t\ell}}\,
\frac{I+(-1)^{a_{t\ell}}Z_u}{2}\otimes Y_v ,\qquad
(u,v)\in\{(S_{j(t)},E),(E,S_{j(t)})\}.}
$$

The index $a_{t\ell}$ selects the control value. Integrate each pulse for $\tau_{t\ell}$, in the order prescribed by the factorization. This realizes rotations on one qubit conditioned on the other. These generators generally do not commute. Between visits the memory moves along a line using nearest-neighbor SWAPs, realizable by pulse area $\pi(I-\mathrm{SWAP})/2$ in units of $\hbar$. There are $G-1$ routing SWAPs. The deployed circuit uses no measurement or reset of $E$ and no reflection about the data.

After the last visit the density estimate is

$$
q_x=\sum_{e=0}^1|\Psi_{xe}|^2,\qquad \widehat f(y)=M q_x\quad(y\in C_x).
$$

Every measurement contributes one cell. In particular, no flag or memory result is used to accept a shot. The finite-sample study estimates all $M$ probabilities.

### Deriving the couplings conditionally on this architecture

I retained the joint variation of the self-dual escort action from the research notes TOI-droplet/exploration/NOTES.md, section 1, with the discrepancy convention in Spacetime_From_Ignorance.tex, lines 98–105 and 137–145. For $F=[\sqrt{p_1},\ldots,\sqrt{p_4}]$, unnormalized escort roots $z_i=\sqrt{\eta_i}$, and $r_x=\|\Psi_{x,:}\|$, use

$$
\mathcal A=2\|z-\mathbf1\|^2+
8\beta\sum_i z_i(1-F_i^Tr),\qquad
z_i=[1-2\beta(1-F_i^Tr)]_+.
$$

The four models are smoothed histograms each omitting a different quarter of the available rows. Each retained cell count receives 0.01 before normalization. With $\beta=0.49$ every weight remains positive. These correlated training models, the qubit ordering, the schedule and the choice of $\beta$ are supplied to the objective. The action by itself supplies neither the hardware nor a time scale. The subscript $i$ on $F_i$ denotes a column. The implementation stores roots as rows.

For $w'=Fz$ set $T_{x,:}=w'_x\Psi_{x,:}/r_x$ on a nonzero row and use an arbitrary unit direction scaled by $w'_x$ on a zero row. Cauchy–Schwarz gives $\mathrm{Re}\langle T,\Psi'\rangle\le (w')^Tr'$ with equality at the current state. Freeze this bound over a reverse sweep. If $B$ is the pre-visit amplitude matrix and $C$ is the target propagated backwards through the updated suffix, with four rows for the two active bits, form

$$
U\Sigma V^T=CB^T+10^{-10}G_{\rm old},\qquad
G_{\rm new}=U\,\mathrm{diag}(1,1,1,\det(UV^T))\,V^T .
$$

This maximizes a stabilized linear bound in that gate. The old gate maximizes its own tie-breaking term and remains feasible. Thus each gate update cannot decrease the original frozen alignment bound. Recomputing the exact weights after the sweep cannot increase the action. This argument guarantees descent. It leaves global optimization and statistical improvement open. The controller is classical and uses actual amplitudes, including all outcomes of the memory, to compute these updates.

## 2. What growing depth does to tensor networks

In the logical order, at most two two-dimensional memory indices cross a given cut per round trip. Consequently

$$
\chi_{\rm cut}\le \min\!\big(4^R,\,2^{\lfloor(m+1)/2\rfloor}\big).
$$

The earlier architecture had the constant bound four. A growing upper bound alone says nothing about the minimum required. The following measured-output lower bounds address this gap. They apply to single open-boundary matrix product states (MPS) with local readout, and tensor trains representing nonnegative probability tables directly. Bond dimension is the number of intermediate states carried by a link of the tensor network. A small maximum bond permits efficient sequential contraction and sampling.

### A lower bound insensitive to phases

Partition the measured bit string in two. Suppose deterministic local grouping on the two sides of the target $p$ yields two identical uniform labels on $K$ values. For a simulated law $q$ let $Q_{ij}$ be its grouped probabilities. Hellinger affinity can only increase upon grouping. For a normalized Born amplitude of Schmidt rank $\chi$, the sum of Frobenius norms of its diagonal blocks is bounded by the sum of its Schmidt coefficients, which is at most $\sqrt\chi$. Thus

$$
1-H^2(p,q)\le \frac1{\sqrt K}\sum_i\sqrt{Q_{ii}}\le\sqrt{\chi/K}.
$$

For a direct probability tensor train the same bound follows by normalizing the columns and bounding the resulting trace by the rank. The full proof, including zero columns and discarded local indices, is in the appendix.

### An example that works in every output ordering

Take $b=2$ and program the gates so $X$ is a uniform $d$-bit string and $Y=AX$ over binary arithmetic, with a fixed binary matrix $A$. On the outward trip for row $i$, controlled rotations compute its parity into $E$ up to harmless phases. A destination gate transfers the answer into a fresh output bit and returns the memory coherently to zero. This is a predetermined unitary, without branch selection.

For a split of the $2d$ bits, each side can recover the same two cross contributions. They are independent and uniform over images of total binary rank $r$. With a random choice of $A$, a rank counting argument gives, simultaneously over all splits and except with probability at most $16(t+1)2^{2d-t^2/2}$,

$$
r\ge\min(|L|,|R|)-t+1.
$$

Every bit ordering has a balanced cut. A degree-three tensor tree with output bits on the leaves also has a cut with at least one third of the leaves on each side. Taking $t=O(\sqrt d)$ with a sufficiently large constant yields exponential lower bounds for both. For example, $d=32$, $t=13$, $H\le0.05$ requires at least **1,043,340** bond states along some link in every MPS ordering and at least **1,019** for a degree-three leaf tree, except with probability below 0.000152 over $A$. These are analytical values. Numerical enumeration through $d=9$ checked all 48,620 balanced left subsets in the largest case and found at least four shared uniform bits there.

This is a deliberately programmed example in the allowed gate family. It is separate from the learned estimators. The entire output can also be sampled by drawing $X$ and computing $AX$ in $O(d^2)$ elementary bit operations. The obstruction is to a representation of the whole law with small bonds. It does not establish a lower bound for general networks with loops, adaptive simulation, or classical sampling. Related background includes [Schön et al. on sequential state generation](https://arxiv.org/abs/quant-ph/0501096), [Vidal on low-entanglement simulation](https://arxiv.org/abs/quant-ph/0301063) and [Markov and Shi on tensor contraction](https://arxiv.org/abs/quant-ph/0511069).

## 3. Testing the learned circuits directly

I replayed all 320 fitted circuits using a classical MPS simulator. It applies a singular value decomposition at each encounter, fusing the routing permutation with the local interaction. It never uses the exact eventual output to choose what to retain. This is a stronger test than fitting a tensor train to the finished table. The untruncated simulator matched the direct calculation within $8.18\times10^{-16}$ per cell. All 13-qubit cases required at most 64 bond states for this exact calculation. The tested problem size alone imposes that upper limit.

Two distances answer distinct questions. $H(q_\chi,q)$ measures whether the compressed simulation reproduces the circuit. $H(\widehat f_\chi,f)$ measures how well it estimates the population. The following table uses the 256 primary data sets.

| Bond cap | Median H to circuit | Worst H to circuit | Cases within 0.05 | Mean H to truth | Median forward ms |
|---:|---:|---:|---:|---:|---:|
| 2 | .25700 | .63483 | 37 | .33962 | 1.35 |
| 4 | .13073 | .38718 | 100 | .23839 | 1.51 |
| 8 | .02795 | .17078 | 149 | .17598 | 1.99 |
| 16 | .01101 | .09065 | 216 | .17610 | 3.05 |
| 32 | .00151 | .02590 | 256 | .17714 | 5.06 |
| Uncapped | below $3\times10^{-14}$ | below $3\times10^{-14}$ | 256 | .17724 | 6.42 |

A cap of eight even improved mean risk against the population by about 0.00126. This retrospective observation illustrates that numerical truncation can regularize the fit. It does not establish that this cap is optimal. The table excludes training. The separate direct dense forward pass took a median 2.08 ms.

The cost of the MPS forward pass is $O(G\chi^3)$ with $O(m\chi^2)$ tensor storage. Drawing one bit string costs $O(m\chi^2)$ from the prepared canonical form. With one extra memory qubit a direct state vector also has only $2M$ amplitudes. For this architecture each gate takes $O(M)$ operations and the entire table can be computed in $O(GM)$ after learning. An explicit output already costs $\Omega(M)$. This limits the possible asymptotic benefit of replacing just the final calculation, even if MPS simulation becomes expensive. It leaves open tasks with compressed inputs or different outputs.

## 4. A certificate on actual fitted distributions

The previous tests vary the data family and grid with dimension. To isolate a fixed-resolution case I added four independent samples at each $d=2,4,6,8$, always with two signal bits per coordinate and 4,096 observations. These are 16 extra data sets. For the first $d$ bits draw independent fair bits $X$. The last $d$ bits are copies $Y$ with independent 10% flip probability. Draw points uniformly within each resulting cell, giving a continuous sampling space with a piecewise constant density. The original order separates the correlated partners across the center of the bit chain.

The target is a noisy equality distribution. To certify the **learned** law $p$, allow its measured table to be arbitrary. Let $K=2^d$ and let $u$ be the ideal distribution on identical halves. Its affinity with $p$ is $A=K^{-1/2}\sum_i\sqrt{p_{ii}}$. If a simulator returns $q$ with $H(p,q)\le\epsilon$, the triangle inequality for the spherical angle between probability roots implies

$$
\boxed{\chi\ge K\left[
A(1-\epsilon^2)-\sqrt{(1-A^2)(2\epsilon^2-\epsilon^4)}
\right]_+^2.}
$$

Indeed, the bracket is a lower bound on the affinity of $q$ with $u$, which in turn cannot exceed $\sqrt{\chi/K}$. This proof uses no phases and does not assume the fitted model exactly learned the noisy equality law. Bounds below were calculated from the double-precision fitted tables, rounding up to an integer after a small numerical tolerance. The results concern the specified split and conventional single MPS or direct tensor train outputs.

| Dimension | Encounters | Necessary central bonds for H at most 0.05, four fits | Mean H to truth, one trip | Mean H to truth, d trips | Classical paired-bit model |
|---:|---:|---|---:|---:|---:|
| 2 | 13 | 3, 3, 4, 4 | .02572 | .02585 | .01697 |
| 4 | 57 | 10, 10, 10, 10 | .42668 | .08029 | .02078 |
| 6 | 133 | 32, 33, 32, 29 | .58512 | .13873 | .02569 |
| 8 | 241 | 93, 101, 100, 103 | .70727 | .29559 | .02555 |

For the four 8D fits, capping the in-circuit simulation at 32 gave mean Hellinger error **0.45108 relative to the exact circuit**. The maximum uncapped bond was 256. Direct root tensor-train compression of the exact final table needed cap 256 among the tested caps to reach 0.05 in the original order, and cap 128 sufficed after pairing the bits. This is a representation test performed after constructing the full table. The lower bound alone makes no claim about the cheapest contraction order or algorithm.

Two independent controls help interpret these results. First, reordering the input bits using absolute empirical correlations from the training subset and **refitting** the circuit yielded 8D mean $H=0.25913$. Second, a classical estimator matched bits greedily by empirical correlation, estimated a four-outcome table for each pair with a half-count per combination, and multiplied the tables. It received no true pairing or flip rate. It recovered all 32 pairs in the four 8D samples. This control exploits a pairwise model class and is especially well suited to this law. The general compact classical estimator also beat the naturally ordered deep circuit on mean accuracy here, at 0.24832. Four cases per dimension allow a diagnostic comparison. They cannot establish a general rate.

## 5. Statistical accuracy and runtime

The main experiment comprises 32 new paired samples for each of four laws at two sample sizes. It uses $16^2$ cells for the 2D ridge, $8^4$ cells for each 4D density and $4^6$ cells for the six-way interaction, which has uniform proper marginals. There are another 64 trials on the 3D block and bent 4D conditional Beta laws. The 16 fixed-resolution paired-bit samples in section 4 are separate. No truth information enters training.

Each fit sees ordinary rows. The first 75% train a model, the last 25% select its tuning by held-out log loss with a 0.001 uniform mixture, then all rows refit it. The local models compete at 1, 2, 4, 8, 16, 32 and 64 training sweeps. The compact classical method validates thresholded Fourier mass, thresholded cosine roots, empirical mass and dyadic histograms. A separate tensor estimator uses truncated tensor-train SVD on the unrestricted ignorance solution with candidate ranks 1, 2, 3, 4, 8, 16, 32 and 64 up to the grid maximum, then squares and normalizes. The broader classical search includes spectral shrinkage and Gaussian smoothing. The previous transient formula was also tested.

The continuous distance includes within-cell error,

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(y)}\,dy}.
$$

Integration uses eight scrambled Sobol rules of $2^{19}$ points per continuous law, a checked Fourier integral for the six-way interaction, or exact block integrals. The largest estimated integration standard error for primary $H$ was $3.86\times10^{-6}$. The observed differences depend on the grid, model classes and synthetic populations.

| Method | Mean H | Median CPU time per fit |
|---|---:|---:|
| Compact classical | .14871 | 0.81 ms |
| Earlier transient formula | .14896 | 2.14 ms |
| Broader spectral and Gaussian search | .15119 | 5.06 ms |
| Classical tensor estimator | .15811 | 6.13 ms |
| Growing circuit, exact law | .17724 | 163.10 ms |
| One round trip, exact law | .17889 | 44.84 ms |
| Growing circuit, finite-shot emulator | .19349 | 168.71 ms |
| Empirical counts | .25358 | — |

The difference between the growing circuit and the compact estimator was +0.02853, nominal 95% paired interval [+0.02774,+0.02932]. It had lower Hellinger loss on 7 of 256 cases, ran faster on zero and won jointly on zero. Against the classical tensor estimator the mean difference was +0.01913, interval [+0.01834,+0.01992], with zero joint wins. With sampled probabilities the growing circuit beat the compact method on neither measure in any of the 256 pairs.

Against the one-trip control the mean difference was −0.00165, interval [−0.00269,−0.00061]. Only 99 of 256 fits improved, so the mean benefit was concentrated. The 4D chain with many rows accounted for much of it. Crucially, the small-sample 4D mixture performance deteriorated. The intervals weight the eight fixed strata equally and use within-stratum paired variances and a Satterthwaite approximation. They are descriptive with no multiplicity correction.

| Population | N | One trip | d trips | Compact | d trips, shots |
|---|---:|---:|---:|---:|---:|
| 2D ridge | 4,096 | .07143 | .08123 | .06255 | .08450 |
| 2D ridge | 65,536 | .05407 | .05070 | .04769 | .05529 |
| 4D chain | 4,096 | .21737 | .21851 | .13523 | .24168 |
| 4D chain | 65,536 | .19540 | .15037 | .12133 | .17877 |
| 4D mixture | 4,096 | .21375 | .23550 | .22200 | .25564 |
| 4D mixture | 65,536 | .19691 | .19730 | .19437 | .21651 |
| Six-way interaction | 4,096 | .24286 | .24525 | .20369 | .26115 |
| Six-way interaction | 65,536 | .23931 | .23906 | .20281 | .25433 |

Across the 64 stress trials the growing circuit improved over one trip on every pair. The corresponding mean distances were 0.27254 and 0.34921. The compact estimator averaged 0.23292. The larger training budget was a follow-up because 127 primary fits reached 64 sweeps. On a subset consisting of every eighth trial in each condition, adding 128 and 256 sweep checkpoints improved the mean from 0.17632 to 0.17104 while the compact estimator reached 0.14912. The larger search took a median 614 ms and selected the new maximum 12 times out of 32. Global optimization was not demonstrated.

### Measurement protocol and physical cost

The main CPU timings start with data rows and include binning, validation, learning, refitting and returning the cell table. Per-input medians used three randomized interleaved repetitions after warm-up, with single-threaded numerical libraries and a compiled local fitting kernel. The finite-shot emulation used a single separate timed run per input. Some numerical diagnostics ran concurrently on other CPU cores, so these are workload-specific wall times. Generating observations, truth integration and verification are excluded.

Finite sampling used 65,536 shots on each of seven validation programs and one refit. The validation histograms use half a count per bin for scoring. The raw final frequency table contains all 65,536 final outcomes. With sampled selection and exact final probabilities, mean $H$ was 0.17721. Sampling only the final table gave 0.19350. Most loss came from reading the table. No detector or memory outcome was discarded.

A separate zero-device-latency timing pass on the 32-case subset generated all OpenQASM programs and replayed cached counts instantly. Its host took 220.38 ms versus 0.93 ms for the compact CPU estimator, losing on all 32 pairs. Median width was 13 qubits. Every learned encounter uses 12 CNOTs in this compilation, plus three CNOTs per SWAP if decomposed, yielding $15G-3$ per shot. Median logical count was 1,332 per shot and 698,351,616 per fit before hardware routing and optimization. Neither this estimate nor the controller time is a hardware lower bound.

An independent interpreter checked 18 circuits, including both one trip and twice the proposed number of trips. Maximum probability error was $1.67\times10^{-15}$. The complete small validation and refit replay reproduced all eight count vectors at a common sampling seed. The examples are exported in OpenQASM 2. No physical quantum processor was available.

## Decision

Growing depth can force large bonds in specified tensor representations, and the controlled experiment shows that this issue can arise in fitted distributions. It does not by itself supply a computational advantage. The main learned distributions were reproducible by direct classical simulation and by MPS contraction. Greater statistical accuracy on one structured family would still need to survive comparison to classical models of that structure and the time to learn and read out the distribution.

# Appendix — When a growing-depth circuit requires large tensor bonds

## Scope

These are deliberately programmed stress tests in the allowed gate family. Neither distribution was obtained by training a density estimator. The first shows how much ordering can matter. The second obstructs small bonds for **every ordering** of the measured bits. Both have direct classical samplers using independent fair bits. Consequently neither witness establishes classical computational hardness, an advantage over statistical estimators, or a lower bound on general tensor-network execution.

The circuit has $m=bd$ binary signal sites initialized to $|+\rangle$, plus one memory initialized to $|0\rangle$. Label signal sites by $0,\ldots,m-1$. For $w=m-1$, the visited site at time $u$ is $w-|w-(u\bmod 2w)|$, including $u=0$ through $u=2dw$. There are $2d(m-1)+1$ two-qubit gate slots. Adjacent paths share a turning site. Some slots in these constructions are identities. Wire routing SWAPs, if present, only move the logical memory qubit.

## 1. A lower bound directly on measured probabilities

Across a chosen split of the signal sites, suppose independent deterministic processing on each side of a target distribution $p$ yields two identical labels uniform on $K$ values. The maps need no communication. They can ignore unused bits. Write $q$ for a candidate approximation and $Q$ for its processed joint label table. With the convention $H^2=1-\sum_z\sqrt{p_z q_z}$, Cauchy–Schwarz within each group gives

$$
1-H^2(p,q)\le\frac{1}{\sqrt K}\sum_x \sqrt{Q_{xx}}.
$$

This inequality also applies to densities that are constant on equal-volume cells. For general continuous approximations one can first group into the same cells.

**Born representation.** Let a normalized candidate joint amplitude have Schmidt rank $\chi$ across this split, including any local discarded indices on their respective sides. Group its coefficient matrix $B$ by the two labels. Then $Q_{xy}=\|B_{xy}\|_F^2$. For a Schmidt decomposition $B=\sum_{j=1}^{\chi}\sigma_j u_j v_j^\dagger$ and local group projectors $P_x,R_x$, the triangle and Cauchy–Schwarz inequalities give

$$
\sum_x\sqrt{Q_{xx}}
\le\sum_j\sigma_j\sum_x\|P_xu_j\|\,\|R_xv_j\|
\le\sum_j\sigma_j\le\sqrt{\chi}.
$$

This applies even if the candidate uses different phases or local purifying indices. The proof involves probabilities of all outcomes and does not require state-vector fidelity to the particular preparation used here.

**Direct probability tensor train.** Suppose a tensor train or tree represents a nonnegative normalized probability table with matrix rank at most $\chi$ across the split. Grouping rows and columns cannot increase rank. Let $c_y=\sum_x Q_{xy}$, and divide column $y$ of $Q$ by $c_y$ to form $P$, leaving zero columns zero. Since $P$ is column substochastic its eigenvalues have modulus at most one, so $\mathrm{tr}(P)\le\mathrm{rank}(P)\le\chi$. Thus

$$
\left(\sum_x\sqrt{Q_{xx}}\right)^2
=\left(\sum_x\sqrt{c_xP_{xx}}\right)^2\le\mathrm{tr}(P)\le\chi.
$$

This includes factorizations with signed internal tensors producing valid probabilities. Zeroing negative entries of a signed output after contraction can change the rank, so this argument does not cover arbitrary nonlinear postprocessing.

**Consequences.** Either representation obeys

$$
\boxed{\chi\ge K(1-H^2(p,q))^2,\qquad
       \chi\ge K(1-\mathrm{TV}(p,q))^2.}
$$

The second follows since $\sum_z\min(p_z,q_z)\le\sum_z\sqrt{p_zq_z}$. The Hellinger bound is sharp for a target consisting solely of uniform identical labels, by taking the candidate uniform on $\chi$ matching pairs. A single fixed-order MPS has matrix rank bounded by its cut bond. A general graph could cut many edges, so a comparable bound would constrain their product, rather than each edge separately.

## 2. Two allowed real gates

Order the pair basis by $2s+e$ for signal bit $s$ and memory bit $e$. Use

$$
G_{\rm source}=\mathrm{diag}\!\left(I_2,
\begin{pmatrix}0&-1\\1&0\end{pmatrix}\right),\qquad
G_{\rm dest}=\mathrm{SWAP}\,\mathrm{diag}(1,1,1,-1)
\left(R_y(-\pi/2)\otimes I\right).
$$

Here $R_y(\theta)=\exp(-i\theta Y/2)$. Both gates are real orthogonal with determinant $+1$. The sign in the second gate cancels the determinant of the exchange. On a computational-basis signal the first gate implements $e\mapsto e\oplus s$ up to the phase $(-1)^{se}$. The second sends $|+\rangle_s|e\rangle_E$ to $|e\rangle_s|0\rangle_E$. The latter holds coherently, even when the memory is entangled with other registers. No observation, reset operation or branch selection is performed. The memory is exactly clean after each destination.

## 3. Sharp obstruction in a fixed order

Write $r=\min(2d,\lfloor m/2\rfloor)$. Use one distinct pair per one-way traversal $i=0,\ldots,r-1$ with endpoints $i$ and $m-r+i$. On an outward pass apply the source at the left endpoint and destination at the right. On an inward pass reverse these roles. The slots are $iw+j$ on an outward visit to $j$ and $iw+(w-j)$ on an inward one. Distinct endpoints prevent collisions at the turns. Apply identities elsewhere. The state after tracing the clean memory consists of $r$ independent Bell pairs and untouched $|+\rangle$ sites.

The two halves share a uniform $r$-bit string, giving $K=2^r$. The Schmidt rank is exactly $K$ in the natural middle cut, reaching $4^d$ when $b\ge4$. With $d=8,b=4$ an approximation having $H\le0.05$ requires at least 65,209 of 65,536 bond states in that order. Placing partners next to each other reduces the exact maximum bond to two. The direct sampler generates one independent fair bit per pair, copies it to the partner and draws fresh bits for the remaining sites.

Run `python3 witness/equality.py` from the archive root. The stored equality.txt covers ten cases through 16 signal qubits, checking both output probabilities and Schmidt ranks. The largest measured probability error was $2.23\times10^{-16}$ or less. The rank inequalities were also checked numerically on 160 random Born representations and 160 random direct factorizations. The large-$d$ rows are analytic extrapolations.

## 4. A simultaneous obstruction in every bit order

Assume $m\ge 2d$. Name the first $d$ bits $X$ and the last $d$ bits $Y$. Any extra bits remain untouched. Pick a binary $d\times d$ matrix $A$. The circuit generates the uniform law on

$$
X\in\{0,1\}^d,\qquad Y=AX\pmod 2.
$$

On outward pass $i=0,\ldots,d-1$, visit $X_j$ at time $2iw+j$ and apply the source whenever $A_{ij}=1$. After these visits the memory holds the parity of the selected inputs, up to branch signs. Apply the destination at $2iw+(m-d+i)$ on fresh $Y_i$. All inward slots are idle. The shared left turn at $2iw$ starts the new outward pass, the right turn can serve as the last destination, and the very last visit is idle. The transient signs cannot change the final law because each $X$ remains a distinguishable computational label. No entropy is discarded on cleaning the memory. A direct classical sampler draws $X$ and evaluates $A X$ in $O(d^2)$ bit operations.

### Local common information across a cut

Partition the active $2d$ sites into $L$ and $R$ in any way, writing the corresponding subsets $X_L,X_R,Y_L,Y_R$. Both parties can compute the same ordered pair

$$
Z=(A_{Y_R,X_L}X_L,\ A_{Y_L,X_R}X_R).
$$

The left side evaluates the first component directly and subtracts $A_{Y_L,X_L}X_L$ from $Y_L$ for the second. The right side evaluates the second directly and subtracts its own contribution from $Y_R$ for the first. All arithmetic is binary. The two components are independent and uniform on their respective images, since they use independent uniform inputs. Hence $Z$ is uniform on $2^r$ values with

$$
r=\mathrm{rank}_2(A_{Y_R,X_L})+\mathrm{rank}_2(A_{Y_L,X_R}).
$$

The formulas for the two label maps are defined on arbitrary candidate outputs. For an invalid residual lying outside a target image one may use additional labels of zero target mass, or map it to any fixed valid label. Either convention preserves the affinity bound.

### Finite simultaneous probability bound

For an independent fair binary $n$ by $k$ block with $n\ge k$, a rank shortfall of at least $s$ implies that its kernel contains an $s$-dimensional subspace. Counting ordered bases and dividing by the number per subspace bounds the number of such subspaces by

$$
\prod_{j=0}^{s-1}\frac{2^k-2^j}{2^s-2^j}
\le 4\,2^{s(k-s)}.
$$

The denominator product after powers of two are extracted is at least $1/4$, since $\prod_{j=2}^s(1-2^{-j})\ge1-\sum_{j=2}^s2^{-j}\ge1/2$. The probability a fixed subspace lies in the kernel is $2^{-ns}$. A union bound gives shortfall probability at most $4\,2^{-s^2}$, valid also for wide blocks by transposition.

For each split, the two off-diagonal blocks use disjoint sets of independent entries. The sum of their maximum possible ranks is $\min(|L|,|R|)$, counting only active sites. The chance of total shortfall at least $t$ is at most

$$
16\sum_{u=0}^t 2^{-u^2-(t-u)^2}
\le 16(t+1)2^{-t^2/2}.
$$

Taking the union over at most $2^{2d}$ splits proves that, with failure probability at most

$$
\boxed{16(t+1)2^{2d-t^2/2}},
$$

every split obeys $r\ge\min(|L|,|R|)-t+1$. This gives existence and a high-probability statement for random $A$. Particular matrices can fail. For example, $t=\lceil\sqrt{8d}\rceil$ gives failure probability at most $16(t+1)2^{-2d}$.

Any open-boundary MPS bit ordering has a cut with exactly $d$ active sites on each side. Any tensor tree of degree at most three with individual bits on its leaves has an edge with at least $\lceil 2d/3\rceil$ active leaves on each side. For the latter, follow a neighboring component with more than half the active leaves until no such component remains. At that node the largest attached component has at least a third and at most a half of the total active weight. Splitting off that component gives the desired edge. Unused sites and an unobserved memory can be assigned weight zero. Both statements refer to conventional open trees of local outputs, including direct probability representations and Born amplitudes with local discarded indices.

At $d=32,t=13$ the failure bound is $224\cdot2^{-20.5}<0.000152$. With the complementary probability an MPS in any ordering requires bond at least $2^{20}(1-\epsilon^2)^2$ for $H\le\epsilon$. Any subcubic leaf tree requires at least $2^{10}(1-\epsilon^2)^2$. In general each lower bound is exponential in $d$ at constant accuracy. Re-encoding the output by a global transformation, allowing a mixture of many low-bond states, or sampling via the parity computation falls outside the single-tree representation bound. The examples do not imply that general tensor networks, arbitrary orderings of internal contraction indices, or classical computers face an unavoidable exponential cost for the task.

### Numerical checks

Run `python3 witness/parity.py` from the archive root. The stored parity.txt records gate simulation through 18 signal qubits plus one memory and a separate verification of both local label maps on 160 random splits. The $d=9$ example had minimum $r=4$ over the 48,620 possible left subsets of size 9 and minimum $r=3$ over 236,912 subsets with 6 through 12 active leaves. The worst measured law error among the $m=2d$ gate tests was $1.12\times10^{-16}$ or less. The test also checks idle extra sites and clean memory after every destination. The $d=32$ figures are proven bounds and do not involve a 65-qubit state-vector calculation.
