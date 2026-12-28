# Growing memory Droplets for multivariate density estimation

**Entanglement and order sensitivity survived. Joint superiority in Hellinger distance and runtime did not.** In the design that grows from two to six overlapping pair memories, mean Hellinger distance was 0.24322407, versus 0.24322108 after independently tuning the dephased circuit and 0.24321782 with classical shrinkage. An exact classical calculation also returned the coherent distribution in less time than our CPU spent preparing the device workload. Device execution was assigned zero time in that comparison.

![Paired Hellinger differences, histogram readout error and processor time](population_results.png)

There are two experiments. The **variable register** uses one memory per variable, so its size grows with dimension. The **pair register** stores overlapping correlation channels, so it can grow on the same statistical problem as more data arrive. Both use ordinary classical observations. Every observation-dependent choice is made before the first gate. All measured addresses count. The tests use ideal simulation and measured CPU time. No processor was accessed.

## 1. What the memories store

Divide each axis of the unit cube into $B=2^b$ cells. There are $D=B^d$ cells altogether. A probability vector $q$ specifies density $Dq_x$ on cell $x$. Under the self-dual convention in this series, ignorance is $I_{1/2}(p,q)=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$. The square root is therefore a natural amplitude. It does not uniquely fix the memory architecture or the interaction Hamiltonian.

Use the previous classical starting law $p$. A validation split selects among a Fourier histogram smoother, a cosine root smoother, empirical counts and coarse dyadic grids, followed by a choice of spectral gains on the root. Refit on all observations. The starting estimator additionally takes the preceding translation-based tangent step of size 0.375 toward a target derived from four leave-one-quarter-out pilots. The files model.py, turns.py and study.py give the exact preprocessing. All competing memory methods start from the same $p$.

For normalized Walsh transform $W$ let $s=\sqrt p$, $c=Ws$. A mode $k=(k_1,\ldots,k_d)$ indexes a product of binary contrasts. Its coefficient is a signed correlation of the **root**. The ordinary moments of the density would instead use $Wp$. The circuit preserves the signed $c_k$ in the joint superposition. The memory qubits tag the channels to which each term belongs. They do not contain separate numerical copies of the coefficients.

Let $c^{(-j)}$ denote Walsh coefficients of the four omitted-group pilot roots. Define
$$
V_k=\tfrac34\sum_{j=1}^4 |c_k^{(-j)}-\bar c_k|^2,
\qquad \bar c_k=\tfrac14\sum_{j=1}^4 c_k^{(-j)}.
$$
For the penalized approximation $\|c-z\|^2+\sum_{k:z_k\ne0}V_k$, retaining $c_k$ costs $V_k$ and setting it to zero costs $|c_k|^2$. This leads to the flag $f_k=\mathbf1\{|c_k|^2\le V_k,\ V_k>10^{-22},\ k\ne0\}$. The scatter is an instability proxy from overlapping fits. The penalty and masking convention are modeling choices. The circuit **keeps every coefficient**.

Write $S(k)=\{j:k_j\ne0\}$. A memory for a subset $L_i$ records
$$r_i(k)=f_k\mathbf1\{L_i\subseteq S(k)\}.$$

- **Variable register.** Use $M=d$ and $L_i=\{i\}$.
- **Pair register.** Rank the $\binom d2$ pairs by decreasing $\sum_k c_k^2 f_k\mathbf1\{L_i\subseteq S(k)\}$, breaking ties by coordinate order. Use the first $M$. This ranks the total flagged root energy touching each pair, including higher-order modes. In the growth test use $M=\min(6,2+\lfloor\log_2(n/4096)\rfloor)$ on the two tested sizes, with $d\ge4$. The ceiling of six is an experimental cap. One can continue adding pairs up to the dictionary size. We also held observations fixed and tested every size from two to six.

A four-variable mode can activate all six pair memories. The memory flags are correlated even before the interaction. These are quantum memories within a single circuit execution. A new shot prepares a fresh register. There is no persistent quantum training state across data arrivals.

## 2. Derive the circuit and the control

Prepare $s$ on the address qubits, apply a Hadamard on each, and write the labels coherently with
$$
V_r=\bigotimes_i R_y(2ar_i),\qquad
|\Psi_{\rm write}\rangle=\sum_k c_k|k\rangle V_{r(k)}|0^M\rangle .
$$
There is a necessary read operation. A unitary acting solely on memory leaves the reduced address state unchanged. Applying the inverse controlled write after the interaction allows different memory paths to rejoin. With no interaction the coherent circuit returns $p$ exactly.

Choose two real-amplitude Pauli rotations on every directed ring edge, $j=(i+1)\bmod M$,
$$
A_i=e^{-itY_i X_j},\qquad B_i=e^{-itY_i Z_j}.
$$
The two generators have commutator $[Y_i X_j,Y_i Z_j]=-2iY_j$. In each sweep apply edges in increasing $i$, so $A=A_{M-1}\cdots A_0$ and likewise for $B$. The normal order is $A$ then $B$. The order control swaps whole sweeps. These are two-body interactions between stored tags, with no control by observed measurement outcomes.

After the inverse write, each label leaves memory state
$$
\chi_r=V_r^\dagger B A V_r|0^M\rangle .
$$
Apply the inverse Walsh transform, measure the address, and ignore the memories. Define
$$
F_{rx}=\sum_{k:r(k)=r}W_{xk}c_k,\quad K_{rs}=\langle\chi_r|\chi_s\rangle,
\qquad \boxed{q_x=F_{\cdot x}^{T}K F_{\cdot x}} .
$$
The entries are real here. The formula follows by taking the norm squared of $\sum_r F_{rx}\chi_r$. The Gram matrix is positive semidefinite with unit diagonal. Orthogonality of disjoint groups gives $\sum_x q_x=1$.

For midpoint dephasing, copy each memory to a fresh unused qubit between sweeps. The branch indexed by copied word $u$ is
$$
\chi^{\rm D}_{r,u}= V_r^\dagger B |u\rangle\langle u| A V_r|0^M\rangle,
\qquad K^{\rm D}_{rs}=\sum_u\langle\chi^{\rm D}_{r,u}|\chi^{\rm D}_{s,u}\rangle.
$$
This is one specified dephasing basis and time. The address still interferes. At $t=0$ the coherent kernel consists entirely of ones, while $K^{\rm D}_{rs}=(\cos^2a)^{d_H(r,s)}$ with $d_H$ the Hamming distance. Even switching off the interactions can therefore leave a useful dephased filter. We compare both the matched circuit and an independently tuned dephased estimator.

### Why the first noise-suppression effect is easy to imitate

For $M\ge3$, set $C_j=\cos(2ar_j)$ and $S_j=\sin(2ar_j)$. Differentiating the memory state at $t=0$ gives
$$
\chi'_r(0)=\sum_{i,\ j=i+1\bmod M}\big[(C_j+S_j)|i\rangle+(C_j-S_j)|ij\rangle\big],
$$
where the kets denote one and two flipped bits. All these labels are distinct for $M\ge3$. A different bit contributes $8\sin^2 a$ to $\|\chi_r'(0)-\chi_s'(0)\|^2$. For normalized real vectors $1-K_{rs}=\tfrac12\|\chi_r-\chi_s\|^2$, hence
$$
K_{rs}=1-4t^2\sin^2(a)d_H(r,s)+O_M(t^3).
$$
Both sweep orders agree to this order. Independent attenuation with kernel $\lambda^{d_H(r,s)}$ and $\lambda=\exp[-4t^2\sin^2(a)]$ agrees as well. The two-memory case has a repeated pair flip and is evaluated exactly. The numerical weak-angle check is in checks.txt. The tested finite angles use the full unitary.

For a finite-angle interpretation, project every memory vector onto $\chi_0$. Write $\gamma_r=K_{0r}$. Then
$$
q_x=\left[\sum_r\gamma_r F_{rx}\right]^2+e_x,\quad e_x\ge0,\qquad
\sum_x e_x=\sum_k c_k^2(1-\gamma_{r(k)}^2)=\tau .
$$
Thus coherent attenuation is accompanied by redistribution of mass. If the first term is normalized to give a classical shrinkage law $\tilde q$ and $\tau<1$, then $H^2(q,\tilde q)\le1-\sqrt{1-\tau}$. The mean $\tau$ for the variable register was 0.000406. Entanglement of the memory alone puts no lower bound on the useful density change.

## 3. Paired experiments

All comparisons use ordinary continuous Hellinger distance
$$
H(f,q)=\sqrt{1-\sum_x\sqrt{q_x}\sqrt D\int_{\mathrm{cell}\ x}\sqrt{f(u)}\,du}.
$$
This includes grid approximation error. The six-way sinusoid and block density use analytic cell calculations up to numerical precision. Other cases use eight scrambled Sobol integrations of $2^{19}$ points each. Intervals are paired nominal 95% intervals stratified by family and sample size with equal stratum weights and a Welch approximation. They quantify fresh observation draws within these families. They exclude systematic quadrature error, family selection and hyperparameter search uncertainty. The secondary comparisons have no multiplicity adjustment.

There are 48 fresh independent datasets per family and sample size, with $n=4,096$ or $65,536$. The curved ridge has 256 cells in two dimensions. The four-dimensional chain, beta mixture and bent conditional chain, three-dimensional blocks, and six-dimensional sinusoid each have 4,096 cells. The sinusoid has uniform proper marginals. We used the same families on earlier draws for calibration. This is a test on fresh samples from known families, with no claim of out-of-family generalization.

### Growing memory for overlapping correlations

This test uses the four families with at least four variables, **384 of the 576 datasets**. For each size, tune both circuits separately on 96 older draws, selecting their lowest mean H over 15 write angles by 24 interaction angles. The clocking and angle grids are in tune.py. Pair ranking alone uses the new observations. No test truth enters fitting. The size-specific analysis was added as a robustness check after the fixed-angle comparison. It uses the same test draws.

| Pair memories | Coherent H | Retuned dephased H | Independent memories H | Coherent minus dephased, 95% interval in millionths |
|---|---:|---:|---:|---:|
| 2 | 0.24322441 | 0.24322202 | 0.24322660 | +2.39 [0.07, 4.72] |
| 3 | 0.24322488 | 0.24322137 | 0.24322246 | +3.51 [0.38, 6.64] |
| 4 | 0.24322115 | 0.24322127 | 0.24322456 | −0.12 [−2.34, 2.11] |
| 5 | 0.24322615 | 0.24322435 | 0.24322113 | +1.80 [−1.76, 5.37] |
| 6 | 0.24322088 | 0.24322338 | 0.24322008 | −2.50 [−4.35, −0.64] |
| **2 → 6 with sample size** | **0.24322407** | **0.24322108** | **0.24322589** | **+2.99 [0.67, 5.31]** |

Six memories beat their own dephased control on average. The six-minus-two coherent difference on identical data was −3.53 millionths [−9.88, 2.81]. Keeping all pulse angles fixed across sizes gave −0.72 [−8.66, 7.21]. Neither comparison establishes that adding memories improves the density. The growing rule lost to matched dephasing by 3.34 [0.61, 6.07] millionths. It also lost to retuned dephasing by mean distance despite winning on 201 individual datasets, tying on 3 and losing on 180. Average magnitude and win count answer different questions.

The growing coherent law was 6.25 millionths worse than classical two-basis shrinkage [−15.91, 28.42]. At the larger sample size alone the disadvantage was 15.64 [11.14, 20.14]. Independent memories use the optimally selected product kernel from the same finite calibration grid of 17 attenuation levels. Their difference from growing coherence was inconclusive.

The selected growing settings $(a,t)$ were $(0.30,\pi-0.95)$ at two and $(0.30,0.55)$ at six. The corresponding dephased settings were $(0.30,0.75)$ and $(0.30,\pi-0.40)$. Swapping the coherent sweeps changed 381 of 384 distributions by more than $10^{-10}$ in H. Median change was 0.00197. Immediately before the inverse write, trace out the address and partially transpose the first memory qubit. The sum of absolute negative eigenvalues ranged from 0.4142 to 0.4208. This certifies entanglement across that cut on all 384 fits, including fits for which the address output was unaffected.

### One memory per variable

Here both estimators use global settings learned on 144 old draws. Coherence selected $(0.60,\pi-1.15)$ and dephasing selected $(0.45,\pi-0.75)$. Direct propagation and the grouped classical evaluator agreed to within $8.7\times10^{-18}$ per cell on the 576 fresh fits.

| Method | Mean H | Coherent minus method, 95% interval in millionths |
|---|---:|---:|
| Coherent register | 0.17561659 | 0 |
| Matched dephasing | 0.17571020 | −93.61 [−113.72, −73.50] |
| Retuned dephasing | 0.17564138 | −24.80 [−31.88, −17.71] |
| Independent memories | 0.17564894 | −32.35 [−42.23, −22.48] |
| One shared marker | 0.17563326 | −16.67 [−26.40, −6.94] |
| Starting gradient estimator | 0.17572941 | −112.82 [−142.30, −83.34] |
| Classical two-basis shrinkage | 0.17563777 | −21.18 [−36.90, −5.46] |
| Earlier two-subspace law computed classically | 0.17562773 | −11.14 [−23.07, 0.78] |
| Normalized classical first term from $\gamma$ | 0.17562174 | −5.15 [−10.44, 0.14] |

The coherent reduction against retuned dephasing was about **0.014%**. Dropping the bent chain reduced the difference to −4.86 millionths [−13.17, 3.44]. On the bent chain coherence beat dephasing but worsened the starting law on all 96 fits. The six-way interaction favored dephasing by 5.14 millionths [2.29, 7.99]. The dispersion across integration replicates gave a standard error of about $5.3\times10^{-9}$ for the global coherent–dephased difference.

Allowing calibration by dimension improved coherent H to 0.17555121, dephased H to 0.17556493 and independent-memory H to 0.17555641. The coherent difference versus independent memories was −5.19 millionths [−13.20, 2.81]. Where a dimension has a single family this calibration can specialize to that family.

The primary measure is mean H. Mean **squared** H moved from 0.04927658 at the start to 0.04930917 with the variable register. Across the 48 fits per stratum, the empirical root variance contribution fell from 0.00172369 to 0.00162849, while the squared discrepancy of the mean estimated root from the projected truth increased from 0.00787047 to 0.00799825. Grid error stayed at 0.03968242. These sum to mean squared H by the bias–variance identity for square roots. The filter traded variability for bias.

For reproducibility, the independent kernel is $\lambda^{d_H}$, a shared marker assigns one common state to all nonzero tags, and the two-basis classical baseline forms $y=(I-0.20Q)(I-0.30P)s$ and returns $y^2/\|y\|^2$. Here $P$ is the flagged Walsh projection and $Q$ its Fourier counterpart. The earlier two-subspace law is evaluated by estimator.py. The additional raw results include the starting pilot, protected shifts and reverse order.

## 4. A classical simulation whose memory cost stays small

The exact evaluator groups signed Walsh amplitudes by the label $r$ before transforming them back. Only $R$ distinct labels ever used by nonzero coefficients matter. In the growing-pair benchmark even counting all input indices, the median label count was four and the maximum was sixteen. Computing all cell masses costs $O(RD\log D+R^2D)$ once $K$ is available. The compact and full evaluations differed by at most $1.1\times10^{-19}$ per cell on those 384 fits.

**The memory overlap itself has a fixed-size calculation.** Expand each ring gate as $\cos(t)I-i\sin(t)P_iP_{i+1}$. The ring edge has two binary choices, one for each sweep. Bundle them into a four-valued index $e_i=(u_i,v_i)$. For a specified discarded outcome $y$, contract the physical qubit at site $i$ with incoming choice $e_{i-1}$ and outgoing choice $e_i$.

For the forward circuit define $L_i(N,h,k)=Y^k N^h$ except at the wrap site $i=0$, where $L_0(N,h,k)=N^h Y^k$. The reversed local order there follows from executing edge $M-1$ last. Set $R_i=R_y(2ar_i)$, $w_0=\cos t$ and $w_1=-i\sin t$. Each local object is a $4\times4$ matrix
$$
T_i^{r,y_i}[e_{i-1},e_i]=w_{u_i}w_{v_i}
\langle y_i|R_i^\dagger L_i(Z,v_{i-1},v_i)
L_i(X,u_{i-1},u_i)R_i|0\rangle .
$$
For dephasing insert $|z_i\rangle\langle z_i|$ between the two $L$ factors and include $z_i$ in the local outcome. For reverse order interchange $X$ and $Z$. Summing over all paths gives
$$
\chi_r(y)=\operatorname{tr}\prod_i T_i^{r,y_i},
\qquad
K_{rs}=\operatorname{tr}\prod_i\left[\sum_{y_i}\overline{T_i^{r,y_i}}\otimes T_i^{s,y_i}\right].
$$
The overlap uses $16\times16$ matrices. **One overlap takes linear time in $M$** for these two sweeps. All required entries cost $O(MR^2)$ with a fixed constant. The small benchmarks cache the Gram matrices by angle and memory size, since their contents are data-independent. The implementation in transfer.py agreed with the dense calculation in 320 checks up to $8.9\times10^{-16}$. Normalization, one-bit overlaps and discarded-output sampling were also tested at 12, 24, 48, 96 and 192 memories. Those were memory-only checks, not large density fits.

### Even a sampling-only output has an exact classical route

1. Draw an auxiliary $k$ from $|c_k|^2$ and draw $y$ from $|\chi_{r(k)}(y)|^2$ using the transfer matrices. Discard $k$.
2. For every occupied label compute the single amplitude $\chi_r(y)$. Form $u_k=c_k\chi_{r(k)}(y)$.
3. Draw the final address with probabilities $|(Wu)_x|^2/\|u\|^2$. Every sampled $y$ is used.

Orthogonality gives $\Pr(y)=\sum_k |c_k|^2|\chi_{r(k)}(y)|^2=\|u\|^2$. Multiplying by the conditional address law proves exactness. Suffix matrix products give all conditional draws of $y$ in $O(M)$ operations. In the arithmetic model with precomputed label IDs, a sample costs $O(D\log D+MR)$ after fitting. Explicit input and grid costs remain exponential in dimension at fixed resolution.

The factorization relies on one frozen address label, the ring and a fixed number of sweeps. It need not survive many sweeps, nonlocal interaction graphs or changes of address basis between writes. Increasing $M$ by itself leaves this factorization intact. For background on bounded-entanglement simulation see [Vidal, Efficient classical simulation of slightly entangled quantum computations](https://arxiv.org/abs/quant-ph/0301063). The transfer calculation above is specific to these memory gates.

## 5. Measured CPU time and circuit readout

Each workload begins with the observation array and ends with 1,024 density queries. Use one preselected draw per family and sample size. Randomize method order, discard one warm-up, take seven repetitions, then report the median of the workload medians. Eight workloads cover the pair experiment and twelve cover the variable experiment. The numerical libraries used one thread. Data generation, calibration, evaluation against truth and cached kernel construction are outside the timing loop.

| Path | Growing pairs, ms | Variable register, ms |
|---|---:|---:|
| Classical two-basis shrinkage | 11.07 | 9.91 |
| Exact classical law using occupied labels | **11.73** | **10.46** |
| Exact coherent law using all labels | 14.59 | 10.54 |
| Exact retuned dephased law using all labels | 14.67 | 10.56 |
| Coherent circuit host | **14.97** | **13.76** |
| Dephased circuit host | 15.02 | 13.65 |

The circuit host path includes fitting, constructing elementary gate tuples, normalizing an already available histogram and answering the queries. We charged **zero** for serialization, native mapping, communication, physical shots and device readout. The compact exact classical path beat this host in all eight pair workloads and all twelve variable workloads. The small difference between coherent and dephased host medians establishes no hardware ranking. Reusing precompiled templates could reduce host time. These are implementation measurements, not a universal bound. All gate files here are ideal OpenQASM 2 programs.

### Finite-shot cost of a queryable histogram

The growing-pair circuits used every one of $L$ simulated outcomes. For each fit and budget, six independent multinomial histograms were scored separately and their distances averaged. No additional smoothing was applied to the readout.

| Total shots per fit | Coherent H | Retuned dephased H | Added coherent H in millionths |
|---:|---:|---:|---:|
| 1,048,576 | 0.24443766 | 0.24443305 | 1,213.59 |
| 16,777,216 | 0.24330144 | 0.24329987 | 77.37 |
| 67,108,864 | 0.24324309 | 0.24324069 | 19.01 |
| 268,435,456 | 0.24322880 | 0.24322595 | 4.72 |
| Exact probabilities | 0.24322407 | 0.24322108 | 0 |

For comparison the variable register had H of 0.17568651 at 16,384 shots per cell and 0.17563543 at 65,536 per cell. At the latter budget its advantage over classical two-basis shrinkage was inconclusive. A different readout or regularized histogram could change those numbers. These budgets concern a density that supports arbitrary cell queries. A particular hypothesis test can need far fewer shots.

### Gate synthesis

Use a common reversible flag for $f_k$ and make each local write conditional on that flag and one or two nonzero coordinate blocks. After the inverse writes, erase the common flag. A controlled Pauli pair $e^{-it Y_iZ_j}$ uses CNOT from $j$ to $i$, $R_y(2t)$ on $i$, then the same CNOT. Two Hadamards on $j$ convert the partner axis to $X$. The preparation and multiplexed rotations use a Gray-code sequence, following [Möttönen et al., Transformation of quantum states using uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010).

For $l=1$ or $2$ variables per memory, our logical CNOT count is $3D-2+4MB^l+4M$ plus $M$ for dephasing. For $m=\log_2 D$ the coherent circuit uses $m+M+1$ qubits and dephasing adds $M$. These counts include state preparation and reversible data masks. They exclude routing, error correction and native pulse decompositions. The median growing-pair program in the timing sample used 25,513 elementary gates per shot. Repeating that workload 67,108,864 times represents about $1.71\times10^{12}$ elementary gate applications.

## 6. Small experimental witness

The circuit archive contains eight fully specified programs for one four-variable, two-bin-per-variable example. All eight serialized circuits were independently simulated and compared with the Gram evaluator and a separate compiler without the shared flag. The largest observed discrepancy across the checked cell probabilities and amplitude comparisons was below $1.1\times10^{-15}$.

For a direct test, use **pair_forward_coherent.qasm** and **pair_forward_dephased.qasm**. These use three pair memories, four address qubits, a clean flag and, for dephasing, three environment bits. They require 8 and 11 qubits, respectively, with 106 and 109 logical CNOT gates. Match the pulse angles $a=0.6$ and $t=\pi-1.15$. Use the low four measured bits as an integer, with qubit zero least significant. Estimate the fraction in the event $\{0,4,6,9,11\}$ using the **total** number of shots in the denominator.

| Predicted observable | Coherent | Control | Difference |
|---|---:|---:|---:|
| Event above, midpoint dephasing | 0.635837 | 0.564228 | 0.071608 |
| Event $\{2,3,4,6,9,11,12,13\}$, reverse coherent order | 0.784812 | 0.763883 | 0.020929 |

The example and events were selected for visible contrast using ideal predictions. They were excluded from accuracy comparisons. Fix the events before collecting hardware counts. At 4,096 shots per arm the ideal standard error of the first difference is about 0.0108 from binomial sampling alone. Interleave the programs to reduce drift and report the other outcomes as well. An experimental contrast would test the interference mechanism. It would not establish superior inference. Extra CNOT noise in the dephased arm is a hardware confound.

**Design implication.** A further architecture should first make the grouped overlap calculation fail at an affordable circuit depth. One diagnostic is to interleave data-dependent changes of address basis with fresh writes and measure the cost of the best classical contraction alongside the surviving Hellinger signal. Even a hard contraction would still leave state loading and density readout to solve.
