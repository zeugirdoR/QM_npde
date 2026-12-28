# Noncommuting interactions between stored Droplet correlations

## Main result

Two interacting quantum memories can convert relative phases into measurable changes in the fitted density. Changing the order of two entangling pulses changes the address distribution even when both initial mode magnitudes are identical. In a fresh 240-dataset comparison, the phase-first order produced a small improvement in mean Hellinger distance over the uncoupled circuit at the standard shot budget. The improvement became statistically inconclusive when phase readout was increased eightfold.

The pair-transfer circuit admits an exact classical representation with two vectors in addition to the input spectrum, even after arbitrarily many repetitions. Its per-layer cost is linear in the number of modes. The strongest general-purpose classical estimator tested had lower Hellinger error. A one-pass acquisition and unconditional readout were maintained. There is no demonstrated quantum runtime advantage.

![Pulse order and density estimation results](mixing_results.png)

## 1. A noncommuting pair of physical couplings

Let $z_i$ be empirical complex correlations, $S=\sum_i|z_i|^2$, and $v_i=z_i/\sqrt S$. Prepare two independently loaded memories $|v\rangle_A|v\rangle_B$. A single excitation in each of two distinguishable mode banks realizes

$$
|i,j\rangle=a_i^\dagger b_j^\dagger|0\rangle .
$$

The qubit programs binary-encode these two mode labels. For each neighboring pair $e=2k,\ o=2k+1$, write $|E_k\rangle=|e,e\rangle$ and $|O_k\rangle=|o,o\rangle$. Adjacency in this indexing is a chosen statistical grouping. It is not a statement of physical locality.

In units with $\hbar=1$ the integrated pulse generators are

$$
H_Z=\frac{\pi}{2}\sum_k n^A_e n^B_e,\qquad
H_T=\frac{i\pi}{4}\sum_k
\left(a_e^\dagger b_e^\dagger b_o a_o-
a_o^\dagger b_o^\dagger b_e a_e\right).
$$

The first applies a phase when both memories have the same even address. The second transfers both excitations together between matching address pairs. It preserves the particle number in each bank. They reduce on each matched two-dimensional block to $(\pi/2)|E\rangle\langle E|$ and $-(\pi/4)\sigma_y$. Therefore

$$
[H_Z,H_T]=\frac{i\pi^2}{8}\sum_k
\left(|E_k\rangle\langle O_k|+|O_k\rangle\langle E_k|\right)\ne0.
$$

The two unitary blocks, with identity elsewhere, are

$$
Z=\begin{pmatrix}-i&0\\0&1\end{pmatrix},\qquad
T=\frac{1}{\sqrt2}\begin{pmatrix}1&1\\-1&1\end{pmatrix}.
$$

After the pulses apply $R_v=I-2|v\rangle\langle v|$ to each memory. The two tested orders are $U_{ZT}=(R_v\otimes R_v)TZ$ and $U_{TZ}=(R_v\otimes R_v)ZT$. Subscripts give chronological order. The reflection couples distinct stored addresses through the matrix elements $-2v_i\bar v_j$. It can be made by undoing the preparation, phasing the all-zero label and reapplying the preparation, a standard [reflection construction](https://arxiv.org/abs/quant-ph/0005055). It costs gates on each use. The pulse strengths, grouping and readout are explicit design choices.

### A small, falsifiable phase test

Take $|v_\phi\rangle=(|0\rangle+e^{i\phi}|1\rangle)/\sqrt2$. The matched amplitudes entering the transfer are proportional to $1,e^{2i\phi}$. The reflection swaps the two first-register populations for these equal-strength inputs. Direct multiplication gives

$$
\Pr(0\mid Z\text{ first})=\frac12+\frac14\sin(2\phi),
\quad
\Pr(0\mid T\text{ first})=\frac12-\frac14\cos(2\phi).
$$

At $\phi=0$ the predictions are **0.50 versus 0.25**. At $\phi=\pi/2$ they are **0.50 versus 0.75**. These are unconditional frequencies of the left address, irrespective of the right address. A separate two-qubit control omits $Z$ and reverses $T$ with respect to the reflections. At zero phase this changes $\Pr(0)$ from 0.25 to 0.75. The phase sweep in the figure uses the first, two-interaction test.

The entanglement is real. For instance, at zero input phase, phase-first leaves a coefficient matrix with nonzero determinant, so the pure state cannot factor into two memories. This test would establish pulse-order sensitivity on a device. It cannot certify a computational advantage.

## 2. Input and output

### Single-pass memories

In the sparse test, rows are quantized to four bins per coordinate. For $m=d-1$ and $D=2^m$, accumulate $A_u\leftarrow A_u+i^{\sum_j x_j}$ at the tail parity address $u=x_{2:d}\bmod2$. The signed joint feature $h_b=(1,1-2b_1,\ldots,1-2b_m)$ has

$$
z_b=N^{-1}\sum_x n_x i^{h_b\cdot x}
=N^{-1}\sum_u(-1)^{b\cdot u}A_u,\quad
S=D\|A\|^2/N^2 .
$$

Prepare $A/\|A\|$ with [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010) and relative phases, followed by Hadamards. There is no need to compute the observed spectrum to generate the gates. The classical simulator uses that spectrum to calculate the Born probabilities.

For unrestricted multivariate histograms use $D=B^d$ and empirical masses $p_x=n_x/N$. The input amplitude is proportional to $p_x-1/D$, followed by the positive-sign unitary Fourier transform on each coordinate. This suppresses the known constant mode so that the interaction is spent on variation. Thus $z_0=0$, $z_j=\sum_xp_x\exp(2\pi i j\cdot x/B)$ for $j\ne0$, and $S=D\sum_xp_x^2-1$. Conjugate pairs are represented once in the fit. Uniform output handles $S=0$.

Both encodings can be accumulated in one pass over the original observations. Two copies are prepared by running known loaders twice. All subsequent preparations and inverse preparations operate on the stored summary. Reusing loader gates still costs time. There is no cloning operation or assumption of unit-cost random access.

### Measuring the actual interacting estimator

Let $M_{ij}$ be the two-memory amplitude after the selected sequence, with $\sum_{ij}|M_{ij}|^2=1$. The useful quantities are

$$
q_i=\sum_j|M_{ij}|^2,\qquad g_i=\sum_j M_{ij}\bar v_j,\qquad y_i=\sqrt S\,g_i .
$$

The circuit changes both discovery and the fitted complex coefficients. The uncoupled case has $q_i=|v_i|^2$ and $y_i=z_i$. In general $|y_i|^2\le S q_i$ by Cauchy–Schwarz.

Use $L_*=\min(D,\lfloor S/\tau^2\rfloor)$. If $L_*=0$ return uniform. Otherwise draw $T_*=\lceil8S\tau^{-2}\log(L_*/0.01)\rceil$ left addresses. Put allowed labels seen at least $\lceil T_*\tau^2/(2S)\rceil$ times in $C$. A binomial lower-tail bound ensures a conditional probability at most 0.01 of missing any allowed $|y_i|\ge\tau$ in this first screen. It does not guarantee recovery of the underlying population.

If $a=|C|>0$, put the interacting branch in superposition with $r_\theta\otimes v$, where $r_{\theta,i}=e^{i\theta}\mathbf1_{i\in C}/\sqrt a$. A Hadamard on the branch bit yields

$$
P_\theta(i,t)=\frac14\left[q_i+|r_{\theta,i}|^2+
2(-1)^t\Re(g_i\bar r_{\theta,i})\right].
$$

The right memory is traced out. Even though $g_i$ resembles an overlap, no projection onto a successful right-memory outcome is needed. With $R=\lceil2NS\rceil$ shots at each of $\theta=0,\pi/2$, the signed count differences $D_{\theta,i}=n_{\theta,i,0}-n_{\theta,i,1}$ give

$$
\widetilde y_i=\sqrt{aS}\,(D_{0,i}+iD_{\pi/2,i})/R.
$$

Before thresholding, $\mathbb E[\widetilde y_i\mid C]=y_i$ and $\mathbb E|\widetilde y_i-y_i|^2=S(aq_i+1-|g_i|^2)/R$. All outcomes count toward the denominator. An empty screen returns uniform. The phase jobs use classical feed-forward from the first histogram. The program never repeats until success. The long-run classical comparator uses exact $y_i$ and selects $|y_i|\ge\tau$.

For sparse signed features use $\tau=\sqrt{2\log D/N}$, retain $|\widetilde y_i|\ge\tau$, and form
$$
\widehat f(x)=1+\frac{2\Re\sum_i \widetilde y_i\overline{\chi_i(x)}}
{\max(1,2\sum_i|\widetilde y_i|)} .
$$
For the general grid use $\tau=\sqrt{\log D/N}$, restore conjugate partners, make self-conjugate coefficients real and set $h(x)=\sum_{k\ne0}w_k\exp(-2\pi i k\cdot x/B)$ with the retained coefficients $w$. The density is $(1+h/2)^2/(1+\sum_i|w_i|^2/4)$. Orthogonality gives normalization. Positivity is automatic in each construction. No fitted density is conditioned on a favorable measurement.

## 3. Why the amplitudes remain classically tractable

### Exact transfer recurrence

For the two entangling pulses and the transfer-only controls, every state admits the representation

$$
\boxed{M=xv^\mathsf{T}+vx^\mathsf{T}+\operatorname{diag}(h)}
$$

with $x=v/2$, $h=0$ initially. The transpose does not conjugate. A product of two known pure states uses $v_i v_j$. Let the current matched amplitudes be $d=2x\odot v+h$. Either pulse order acts as a direct sum of the two-by-two matrices above on $d$. If that sum is $B$, update $h\leftarrow h+Bd-d$. All other entries stay unchanged.

For the subsequent reflections use $M\leftarrow R_vM R_v^\mathsf{T}$. Expanding and collecting outer products gives, with $u=h\odot\bar v$,
$$
x\leftarrow -x+2v(v^\dagger x)-2u+2v(v^\dagger u).
$$
The diagonal residual $h$ stays fixed during the reflections. This proves closure by induction, including arbitrary numbers of repetitions and varying pulse angles. The output follows without constructing the joint state,

$$
g=x+v(v^\dagger x)+h\odot\bar v ,
$$

$$
q_i=|x_i|^2+|v_i|^2\|x\|^2+
2\Re[x_i\bar v_i(x^\dagger v)]+|h_i|^2+
4\Re[\overline{x_iv_i}h_i].
$$

For $\ell$ layers the work after the input transform is **$O(\ell D)$**, with **$O(D)$** storage. This statement allows the total matrix to have full Schmidt rank. The low-cost representation is a diagonal plus two outer products. The same argument works for any unitary confined to the matched-address subspace whose multiplication is efficient.

### Large dictionaries and sparse inputs

There is also an approximate shortcut that avoids an exponentially large array in the sparse regime. In the signed case $k$ nonzero input buckets imply $\max_i|v_i|^2\le k/D$ by Cauchy–Schwarz. The squared norm of the initial product on matching addresses is $\sum_i|v_i|^4\le k/D$. Replacing a block of matched-address unitaries by identity changes the product state in norm by at most $2\sqrt{k/D}$. After that replacement the pair reflections leave the product unchanged. A telescoping comparison of $\ell$ blocks bounds the total change by $2\ell\sqrt{k/D}$. The same bound applies to measurement total variation, including the branch-controlled readout.

For a target error $\epsilon$ per shot, omit the interaction if $D>4\ell^2 k/\epsilon^2$. Otherwise the exact recurrence is already polynomial in $k,\ell,1/\epsilon$. The uncoupled Walsh measurement can be sampled by summing and differencing matching suffixes of the sparse input at each bit, sampling by the two resulting squared norms. Its phase readout uses an equal mixture of that law and the reference address distribution followed by the conditional branch coin. The classical cost per draw is polynomial in $k,d$ and the candidate count. The previous sparse sampler is included in adaptive.py. For the centered full grid, the bound becomes $k/(D-k)$ when $k<D$, with $k$ occupied original cells. The known zero-frequency contribution can be removed in each prefix probability. A fixed-size Fourier transform per axis replaces the Walsh pair operation.

A complete sequence of at most $J$ shots can allocate error $\epsilon/J$ to each conditional draw. This is a polynomial simulation in the **requested shot count**, which itself may grow exponentially. It does not establish polynomial-time estimation for arbitrary densities in dimension alone.

### Dense alternative with high entanglement

To test whether the matched subspace was too restrictive, two other controls replace pair transfer by a diagonal phase $K_{ij}$. One flips equal labels. The second touches all pairs via
$$
K_{ij}=\exp\{i\pi[\operatorname{wt}(i\oplus j)/m-1/2]\},\qquad D=2^m .
$$
After each phase the same two reflections are applied. With an initially uniform state the second kernel has Schmidt rank $D$ after one layer for $m\ge2$, since its matrix is a tensor product of full-rank two-by-two matrices up to phase. For $D=512$ the computed rank was 512. Its address marginal was still uniform.

Write $M_{ij}=v_iv_jF_{ij}$ and $p_i=|v_i|^2$. Starting at $F=1$, the phase multiplies $F$ elementwise by $K$, and the left reflection subtracts twice the $p$-weighted column mean. The right one subtracts twice the row mean. Consequently
$$
F_{ij}=\sum_{t=0}^{\ell} K_{ij}^t[a_t(i)+b_t(j)] .
$$
Multiplication increments the powers, and subtracting a weighted mean only changes the zeroth term. Each mean is a sum of XOR convolutions evaluated by Walsh transforms. If the column mean just before the left reflection is $c_j$, update the left marginal by adding $4p_i[\sum_jp_j|c_j|^2-\Re\sum_jp_jF_{ij}\bar c_j]$. Neither the diagonal phase nor the right reflection changes that marginal. The overall work is $O(\ell^2D\log D)$ and storage is $O(\ell D)$.

These diagonal controls have a useful limitation. Their discovery probabilities depend only on $|v_i|^2$. The matched pair transfer also depends on $v_i^2$, so it distinguishes inputs of equal strength and different relative phases.

### Approximate sampler for general diagonal pair phases

A more general check avoids even the XOR structure of the Hamming interaction. Suppose each phase is efficient to evaluate on a given pair of addresses. Draw independent pools of $n$ labels from $p$ for the left and right sides. Treat their empirical probabilities as the two measures in the weighted reflections of $F$. The resulting $n\times n$ calculation is unitary in the empirical product norm and includes duplicate labels. After the quantum-inspired arithmetic, draw an address from its measured probabilities. Each shot uses fresh pools.

Here is a bound on the law after averaging over those pools. Restrict the exact function $F$ at each time to the sampled labels. The empirical and exact phase steps coincide pointwise. At a left reflection, the additional local error at column $j$ is twice the difference between the empirical average of $F(X,j)$ and its true left average. For the exact function at that time, independence of the right pool and $\sum_{ij}p_ip_j|F_{ij}|^2=1$ bound the expected squared empirical norm of this discrepancy by $4/n$. The right step has the same bound. Previous errors do not grow under an empirical unitary. The triangle inequality in mean square gives root mean squared error at most $2r/\sqrt n$ after $r$ individual reflections. The squared amplitudes of the restricted exact function, averaged with empirical weights over independent pools, reproduce the exact probability measure. Cauchy–Schwarz on the difference of squared moduli therefore bounds the total variation of the averaged sampler by $2r/\sqrt n$.

For phase readout, keep exact probability weights on the known candidate labels in the left pool and sample only its residual mass. The restricted reference then retains norm one and all its nonzero entries. The mixture of exact weights and a conditional empirical average is unbiased with no larger variance bound. The same argument applies to the two branches followed by the control Hadamard. The residual can be sampled by subtracting the specified labels' Fourier energies from each bitwise prefix probability.

The bound may be loose. In a 16-label test with two interaction layers, averaging 2,000 independently sampled laws at pool size 512 gave TV about 0.00156 for discovery and 0.00083 for phase readout. Those are Monte Carlo checks, not worst-case guarantees. Individual sparse draws were also checked at 48 and 80 variables. No large-dimensional density fit is inferred from those individual draws.

## 4. Numerical tests

The loss is $H(f,g)=\sqrt{1-\int\sqrt{fg}}$. Every comparison evaluates the density produced by each fit against the population before averaging. Gate verification, finite-shot sampling and hardware timing are separate tasks. The numerical tests were run on CPUs with no physical quantum processor. The larger data experiments generated all measurement outcomes by multinomial sampling of the exact derived laws. During phase readout, all labels outside the candidate set were grouped into their common zero contribution. Their counts still enter the denominator.

### Sparse joint effects, 224 datasets

There were seven conditions, each with 32 independent datasets, 16,384 rows, 10 variables and eight repetitions of the finite readout per method. The conditions were uniform, one, five, eight and sixteen randomly situated signed modes, plus two tests on eight adjacent pairs. Nonzero magnitudes were $0.4/s$ for $s$ true modes, with random phases. In the aligned case every second coefficient equalled $i$ times its partner. The control randomized the two phases independently at the same type of addresses. All proper marginals are uniform. The Hellinger calculation sums the exact population weights over the 2,048 distinct phase and parity classes.

| Method | Mean H, exact coefficients | Mean H, finite shots |
|---|---:|---:|
| Uncoupled | 0.02158 | 0.02299 |
| Pair transfer and reflections | 0.02736 | 0.02837 |
| Phase then transfer and reflections | 0.03451 | 0.03546 |
| Transfer then phase and reflections | 0.03452 | 0.03559 |
| Equal-address phase and reflections | 0.05682 | 0.05671 |
| Hamming phase and reflections | 0.05110 | 0.05148 |

A single-memory basis rotation gave the largest targeted statistical improvement. The preset rotation $(u,v)\mapsto (u-iv,u+iv)/\sqrt2$ pools a pair $(a,ia)$ into one coefficient. The estimator performs the inverse rotation after thresholding. On aligned signals it lowered finite-shot H from 0.04274 to 0.02169. The classical version applying that very rotation directly achieved 0.01740. Adding an equal-address phase interaction gave 0.02199. A correct structural assumption mattered more than entangling the memories.

### General multivariate tests and confirmation

The six distributions were a two-dimensional curved periodic ridge, a four-dimensional periodic chain, a four-dimensional beta mixture, a six-dimensional joint cosine, a three-dimensional block law and a four-dimensional conditional beta density. Each study used 20 independent repetitions per distribution and sample size at 4,096 and 65,536 observations, for 240 datasets per study. Each grid contained 256 or 4,096 cells. The classical selector used held-out log loss on a 75/25 split to choose a Fourier, root-cosine, dyadic, raw or uniform estimate, then refit on all data. The split histograms can also be accumulated in one pass. Continuous affinities use within-cell square-root integrals with analytic weights, a converged Fourier sum or eight scrambled quadrature replicates, depending on the law.

In the first 240 datasets the uncoupled model scored 0.23042, one transfer scored 0.23047 and the phase-first two-pulse sequence scored 0.22981. Equal-address and Hamming phase controls scored 0.23301 and 0.24278. Three Hamming layers raised H to 0.36499. This was an exploratory search across several designs. A fresh study then fixed both two-pulse orders and the no-interaction benchmark.

| Fresh study, 240 datasets | Exact transformed coefficients | Standard readout | 8× phase shots |
|---|---:|---:|---:|
| Uncoupled | 0.225944 | 0.230355 | 0.226355 |
| Phase first | 0.225935 | **0.229954** | 0.226393 |
| Transfer first | 0.226386 | 0.230348 | 0.226797 |
| Classical validation-based selection | **0.177041** | — | — |

The fresh study used six readouts per dataset. The same discovery records were used for the two precision settings within a method. With the standard budget the paired difference in H, phase-first minus uncoupled, was −0.000401 with an approximate 95% interval [−0.000735, −0.000066]. With eight times the phase shots it was +0.000038 [−0.000235, +0.000312]. For exact coefficients it was −0.000008 [−0.000278, +0.000261]. These paired Student intervals use one average per independent dataset. They describe the stated benchmark mixture, with no general guarantee over other densities.

The finite-shot result is compatible with a small regularization effect that depends on readout noise. It is insufficient to claim that the interaction improves the ideal estimation rule. Classical simulation also reproduces the finite-shot effect. The exact classical counterpart has no phase-shot noise. The broader classical selector was substantially better.

### Runtime and hardware requirements

A frozen five-mode dataset was processed under three paths. Each starts from the rows and finishes with 1,024 density queries. The reported medians use eleven timed repetitions after two warm-ups. One numerical thread was used. In the circuit path the measured-address histograms were supplied instantaneously from a stored simulation to isolate input processing, compilation, feed-forward and decoding.

| Path | Median CPU time |
|---|---:|
| Direct Walsh thresholding | 0.883 ms |
| Exact phase-first classical recurrence, including Walsh transform | 0.961 ms |
| Phase-first OpenQASM generation and decoding with zero device latency | 44.784 ms |

The circuit required 5,967 discovery shots and 2,066 per quadrature, for 10,099 state preparations of the two-register circuit. The three programs use 27, 29 and 29 logical wires respectively, including work registers. Their shot-weighted inventory is 66,239,028 CNOTs and 699,590 Toffolis before native decomposition, routing and error correction. All five planted labels were recovered in this example. The measured CPU time for the exporter is specific to this implementation and is not a universal quantum lower bound. No actual QPU runtime was measured.

## 5. Checks, scope and research implication

- Sixty-three small OpenQASM programs were independently simulated gate by gate. The largest absolute probability discrepancy was below $3.5\times10^{-15}$. The two-pulse figure additionally replays both orders at 17 input phases. The full-sized timing programs were exported and checked against recorded data, not executed on a physical device.
- The compressed diagonal-phase recurrence was compared with full joint matrices in 240 tests. The largest discrepancy, including the unweighted $F$ entries, was below $4.1\times10^{-13}$. Other tests compare the transfer recurrence with explicit matrices, including zeros in the input vector and both pulse orders.
- All 704 benchmark datasets had different seeds. Archived risks were regenerated from the observations. The source archive includes the generator, all circuits, count records for the timing example and verification scripts.
- Substantial entanglement and nonzero commutators do not settle the complexity of the measured output. For these pulses, the diagonal plus two-outer-product identity explains the main failure. A materially different candidate would need to mix off-diagonal address pairs as well as matched pairs and defeat the weighted-mean simulation while preserving a useful, low-variance measurement. That is a design test, not a claim that a harder circuit would improve inference.
