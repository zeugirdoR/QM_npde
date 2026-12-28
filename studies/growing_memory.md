# Growing quantum memory across Droplet histories

**The circuit stores a growing history and produces genuine interference. It did not demonstrate a quantum advantage.** An exact classical sampler follows a single path in the output tree, even when the history is maximally entangled. With the calibrated angles, retaining only two components at the middle history cut barely changed predictive accuracy.

The most useful statistical result was the eight-fold fit. In two independent tests of higher-order multivariate densities it beat a full-data classical spectral estimator in Hellinger distance. Dephasing or removing the memory links retained the gain within statistical uncertainty. The spectral estimator ran much faster. The tests used 1,536 fresh synthetic datasets and ideal circuit simulation. No physical quantum processor was timed.

![History compression and paired Hellinger differences](growing_memory.png)

## 1. What is derived and what is designed

Use the self-dual ignorance on normalized cell masses,

$$
I(p:q)=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q).
$$

We use two disjoint groups of independent classical observations, a uniform dyadic grid with $D=2^m$ cells and a real amplitude circuit. A gives a pilot root $r$ and zero-sum variations $d_e$. B gives the root $b$ of empirical frequencies. For a projected variation, form

$$
J_e=\|d_e/r\|^2,\qquad u_e=(d_e/r)/\sqrt{J_e},\qquad
\omega_e=\frac{J_e}{J_e+.01/n_B},\qquad
K=\sum_e\omega_e u_eu_e^T .
$$

Divide on the pilot support and remove numerical components parallel to $r$. The negative derivative of $I(b^2:q)$ along $d_e$ at $q=r^2$ is $2\sqrt{J_e}\,u_e^Tb$. Exchange the two Droplets using

$$
H_e=i\omega_e\left(|u_e,r\rangle\langle r,u_e|-|r,u_e\rangle\langle u_e,r|\right).
$$

Each pulse rotates the two scalar components along $u_e$. Starting at $|r,b\rangle$, four ordered sweeps of $\exp[-i(t/4)H_e]$ leave exactly $|r,v\rangle+|s,r\rangle$ with $r^Ts=0$, $r^Tv=r^Tb=h$ and $\|v\|^2+\|s\|^2=1$. The quantum schedule needs no measured signed projection of B. It uses classically computed A directions and separate loaders.

The real weighted Haar transform $F$ satisfies $Fr=e_0$. At each scale rotate the leading addresses of adjacent blocks with cosine and sine proportional to their pilot norms, using identity for two empty blocks. Transform both populations to get $|0,a\rangle+|w,0\rangle$, with $a=Fv$, $w=Fs$, $a_0=h$ and $w_0=0$.

### How history becomes memory

Write the B history in increasing emission order as $y=(x,z)$ with $n=\lfloor m/2\rfloor$ early bits $x$ and $m-n$ late bits $z$. Choose a fixed full-row-rank binary matrix $C$ of size $n\times(m-n)$. The graph is generated independently of the data and the test laws in hm_graph.py. During unit time in units with $\hbar=1$, use

$$
H_{\rm mem}=\pi\sum_{i,j}C_{ij}N_iN_{n+j},\quad
N_i=(I-Z_i)/2,\qquad
P_y=\exp(-i\pi x^TCz)=(-1)^{x^TCz}.
$$

This implements the phase with one controlled Z per edge, on **both** branches. It can be scheduled as each late bit is emitted, since subsequent emissions leave previously written bits unchanged. Distinct early strings give distinct future phase functions because $C^Tx$ is injective over the binary field. This uses the live B qubits themselves to store a growing number of coherent controls. The phase gates commute with one another. They generally fail to commute with the rotations that mix the histories at return.

For $V(\beta,\delta)$ apply $\exp[-i(\beta+\delta N_{i-1})Y_i]$ in increasing order with $N_{-1}=0$. Put $V_1=V(\beta,\delta)$, $V_2=V(\gamma,\eta)$ and $D_k|y\rangle=(-1)^{k\cdot y}|y\rangle$. For nonzero A label $k$ apply $D_k V_2^T P D_k V_1$ on B, reading operators from right to left. At $k=0$ apply just $P$. Then invert $F$ on A and measure A. With $\xi=V_1e_0$, $u=Pa$ and $\chi_k(j)=(-1)^{k\cdot j}$, this yields

$$
Z_{kj}=\chi_k(j)\sum_y\chi_k(y)P_y\xi_y(V_2)_{yj},\qquad
q_i=\sum_j\left|r_i u_j+\sum_{k>0}F_{ki}w_k Z_{kj}\right|^2 .
$$

$Z$ denotes the return matrix here, distinct from a Pauli operator. The sum over histories occurs before squaring. All B outcomes are included. Dephasing just after $P$ removes all terms with unequal histories. Every surviving phase factor is $P_y^2=1$, so dephasing makes the graph exactly invisible. In experiments the same channel can be implemented with independent random Z masks chosen before a run, averaging every shot. Turning the graph off keeps all other gates fixed.

**Local guarantee.** Ramp $t$ to $\tau$ and the two initial angles to $\tau\beta/t,\tau\gamma/t$, keeping $\delta,\eta$ fixed. At zero the emitter and return keep the zero input fixed, $P_0=1$, and $\dot s(0)=Kb$. Hence

$$
\dot q(0)=2h\,r\odot Kb,\qquad
\left.\frac{d}{d\tau}I(b^2:q)\right|_0=-4h\,b^TKb\leq0.
$$

The descent is local to this ramp and empirical objective. The graph, regularization, finite angles and pilot are design choices. Ignorance minimization does not uniquely determine them or guarantee population improvement. With 80 random small systems, the largest finite-difference slope error was $2.61\times10^{-10}$.

## 2. How much memory is real?

For a fixed nonzero address, the signed history is $D_kP\xi$. The address signs are local. Across the middle cut the phase matrix has orthogonal rows, since summing two different binary characters gives zero. A balanced emitter with $\beta=\pi/4,\delta=0$ therefore has $2^n$ equal squared Schmidt coefficients $2^{-n}$. This is an exact entanglement statement for this conditional history. No branch selection is made during inference.

For the selected positive transition amplitudes, the same exact rank survives. Apart from nonzero row and column scalings there is a single factor across the cut depending on the boundary bits. Divide out its row-zero values. Write $L$ for the phase matrix normalized to $LL^T=I$, $E_0,E_1$ for the last-early-bit projectors and $B$ for positive diagonal ratios of the two boundary rows. The new matrix is $E_0L+E_1LB$. Right multiplication by $L^T$ gives $E_0+E_1LBL^T$, block triangular with an identity block and a positive definite principal block. Thus rank is full. Without memory links, there is only one binary boundary control and the rank is at most two.

| History bits | Exact rank with links | Components for 99.9% of squared norm, selected emitter | Broader emitter | Balanced emitter |
|---:|---:|---:|---:|---:|
| 4 | 4 | 2 | 4 | 4 |
| 8 | 16 | 2 | 16 | 16 |
| 12 | 64 | 3 | 64 | 64 |
| 16 | 256 | 6 | 254 | 256 |
| 20 | 1,024 | 9 | 1,013 | 1,023 |

These are single-cut counts for $P\xi$, before weighting by learned $w_k$. The broader emitter uses $(\pi/4,.17)$. In the balanced case the minimum rank over all 92,378 inequivalent balanced partitions at 20 bits was 32. The order of the bits matters. The chronological full rank also holds for the unweighted return kernel grouped into pairs $(k_i,j_i)$. Summing over right-side output bits multiplies the history Gram entries between different boundary bits by $\cos\eta$, a convex mixture of that Gram and its sign conjugate. See hm_rank.py for proofs, including fixed-error bounds, and hm_rank.txt for spectra. None of these bounds is a lower bound for estimating the final marginal.

### Why the observable remains accessible

**Exact sampling.** At the root keep the coarse B vector $u$. At a node with detail label $k$ compute only $z=w_kZ_{k,:}$ by signing the history vector, applying the inverse chain, then signing again. If $c,d$ are the Haar cosine and sine, the child coarse vectors are $cu-dz$ and $du+cz$. Each child probability mass is the squared norm of its coarse vector plus $\sum_{l\ \mathrm{below\ child}}|w_l|^2$. This follows by norm preservation of every later Haar rotation within that child and $\|Z_{l,:}\|=1$. Choose a branch with probability given by its fraction of the two masses, and repeat with that child's vector. No rejection occurs. A single leaf probability follows by forcing a path and multiplying the fractions. A uniform choice of fold samples the averaged law.

The algorithm takes $O(Dm^2)$ time per draw and $O(D)$ working storage after the seed. All 5,100 forced probabilities on 80 small systems agreed with dense simulation within $2.23\times10^{-16}$. The same method works for an arbitrary diagonal history phase available as a vector. Only $m$ rows of $Z$ are ever visited on a draw.

**Entire density.** The cross term needs $Zu$. The squared term only needs overlaps of detail rows whose Haar supports overlap, so only ancestor pairs matter. Fixing alternate bits of the reference history makes the signed overlap a sum of at most $2^{\lfloor m/2\rfloor}$ XOR convolutions. For each ancestor split, the high history bits of a paired trajectory can disagree only in an initial run, since after the two controls agree the next summed rotation product is the identity. Applying the same convolution on the low bits gives an exact $O(mD^{3/2})$ algorithm using $O(D)$ workspace when streamed. HM_FAST.md gives the derivation. The independent hm_fast.py implementation matched dense marginals to $2.23\times10^{-16}$ across 40 checks, including arbitrary signed histories.

**Maximal entanglement admits a faster calculation.** For even $m$ with both rotations balanced and independent, put $f=W P/\sqrt D$ for the unnormalized Walsh matrix $W$. The full-rank bilinear phase gives $f(k)=(-1)^{k_R^T C^{-1} k_L}$. Expanding $f(k\oplus j)$ gives

$$
Z_{kj}=D^{-1/2} f(k)\,\chi_{\pi(k)}(j)\,f(j)(-1)^{|j|},\qquad
\pi(k)=k\oplus(C^{-T}k_R,C^{-1}k_L).
$$

Thus a single Walsh transform and a gather give $Zu$, even if $\pi$ has collisions. Two rows have inner product $f(k)f(l)$ when their labels $\pi(k),\pi(l)$ coincide and zero otherwise. This gives $O(mD)$ exact readout with stored ancestor tables. The direct return amplitude satisfies $|Z_{k0}|=1/\sqrt D$ for every mode. Large history entanglement can coincide with a suppressed direct signal. The shortcut in hm_flat.py agreed with dense checks to $1.12\times10^{-16}$.

All costs here are relative to the explicit $D$-cell representation. They remain exponential in the address width $m$. These results rule out the need to simulate the complete two-register state for this readout. They do not prove a universal lower bound for quantum density estimation.

## 3. Does the part that is hard to represent affect the estimate?

For a direct test replace **only** the signed emitted history $P\xi$ by its normalized best rank-$\chi$ approximation across the middle cut. Keep $Pa$ and every other operation exact. If the discarded squared norm is $\epsilon$ and the excited-branch mass is $M=\|w\|^2$, the pre-return state overlap is $1-M+M\sqrt{1-\epsilon}$. A fixed unitary preserves it. Grouping outcomes into A cells can only increase the classical root affinity relative to that overlap, by Cauchy–Schwarz. Thus

$$
H(q,q_\chi)\le\sqrt{M(1-\sqrt{1-\epsilon})}.
$$

For the fold average, average the squared bounds first. Joint convexity of squared Hellinger distance justifies this step. On the main data the excited sector carried only 0.0667% of probability on average for ordinary laws and 0.1331% for higher-order laws. The phase can still interfere with the dominant reference, so we measured the effect directly.

| Middle-cut approximation | Ordinary mean $H(q,q_\chi)$ | Higher-order mean $H(q,q_\chi)$ |
|---|---:|---:|
| Rank 2 | 0.000004665 | 0.000005993 |
| Rank 4 | 0.000002496 | 0.000003177 |
| Rank 8 | 0.000000769 | 0.000000801 |

Rank two changed mean Hellinger loss against truth by $-7.48\times10^{-9}$ and $-5.02\times10^{-8}$ respectively. Both paired intervals include zero. The bound held on all 768 datasets. This is a compression experiment at one cut. It does not certify a bond-two simulation of the entire circuit. The exact algorithms above need no rank truncation.

## 4. Statistical test

**Inputs and calibration.** Each row is an independent draw in the unit cube. A uses the earlier classical root pilot, including internal 75/25 validation. It decomposes the pilot into disjoint Walsh bands for a reference, individual sites and pairs. Coefficients with nonzero estimated variance and energy at most variance are assigned to the latter bands. For independent auxiliary signs $S_i$ with means $x_i$ define

$$
q_{\rm ind}(x)=\mathbb E\left(r_\emptyset+\sum_iS_ir_i+\sum_{i<j}S_iS_jr_{ij}\right)^2.
$$

Use $r=\sqrt{q_{\rm ind}}$ and $d_{ij}=2(1-.93^2)\partial_i\partial_jq_{\rm ind}$ at equal means .93. The implementation is in model.py, turns.py, pairamp.py, signed.py and twopop.py. This explicit classical preprocessing is part of the proposed implementation.

On 96 separate ordinary development datasets we fixed the previous emission angles and used the same 1,431 settings for the memory, memory-off and dephased estimators. Ten nonzero exchange durations, eleven initial return angles and thirteen return increments, plus zero exchange, form the grid. The graph was fixed independently of the data. Coherent and memory-off optimization both selected $(t,\beta,\delta,\gamma,\eta)=(1.55,.35,1.2,-.075,1.7)$. Separately calibrated dephasing chose $(1.55,.35,1.2,0,-2.8)$. Matched dephasing uses exactly the coherent controls. Parameter selection is offline. No prediction circuit uses measurement-conditioned gates, output-dependent retraining or discarded shots.

**Test design.** There are 1,536 new datasets with mutually distinct seeds excluding 12,720 previous seeds. We reused the synthetic families. Six ordinary laws span a 2D periodic ridge, 4D periodic chain, 4D beta mixture, 6D joint periodic interaction, 3D block density and 4D bent conditional chain. Three higher-order laws use signed binary interactions in 4, 8 and 12 dimensions with uniform draws within each cell. The two sample sizes are 4,096 and 65,536. The main study has 48 draws per ordinary family and size, 32 per higher-order family and size. Both follow-ups have 24 and 16 respectively. In two folds A and B swap halves. In eight folds A uses seven blocks and B uses the remaining block. In either case we average **probability vectors**.

**Loss.** Each estimated cell density is $Dq_i$. Relative to the continuous truth $f$ the exact functional is

$$
H(f,\widehat f)=\sqrt{1-\sqrt D\sum_i\sqrt{q_i}\int_{C_i}\sqrt{f(x)}\,dx}.
$$

This includes error within cells. The evaluation fixtures use analytic weights, a converged spectral calculation or eight scrambled Sobol integrations with $2^{19}$ points each. The estimated integration standard error of the ordinary matched-dephasing difference was $6.77\times10^{-10}$. Each dataset contributes one paired loss. Means give equal weight to family and sample size. Intervals use the variance of within-stratum paired differences with Welch–Satterthwaite degrees of freedom. They are pointwise 95% intervals conditional on these families and calibration, without a multiple-testing adjustment. The score is invariant under a common change of coordinates of the two densities. The fitted grid itself need not be invariant.

### Main study of 768 datasets

| Method | Ordinary, 576 | Higher-order, 192 |
|---|---:|---:|
| Coherent growing memory | 0.18082392 | 0.03247724 |
| Memory links removed | 0.18082504 | 0.03248264 |
| Matched dephasing | 0.18082054 | 0.03246404 |
| Separately calibrated dephasing | 0.18082010 | 0.03247165 |
| Broader history and return | 0.18090956 | 0.03291529 |
| Maximally entangled balanced history | 0.18090955 | 0.03292285 |
| Split classical damping | 0.18082150 | 0.03238493 |
| Classical root tangent | 0.18088086 | 0.03256569 |
| Full-data pilot | 0.17582113 | 0.03442258 |
| Full-data quadratic correction | **0.17554765** | 0.03349022 |
| Full-data Walsh and Fourier shrinkage | 0.17569842 | **0.03074940** |

The broader setting uses $(1.55,\pi/4,.17,\pi/4,-.23)$ and the balanced one uses $(1.55,\pi/4,0,\pi/4,0)$. They test wider history distributions without retuning. Neither showed a reliable benefit over its own memory-off or dephased control. The split classical damping comparator uses $\|v\|^2r^2+s^2+2h\cos^3(.55)r\odot s$, with the same pilot and exchange seed and no history network. The full-data spectral comparator shrinks the root along Walsh and Fourier directions with energy below estimated noise, then squares and normalizes.

Coherent minus comparator, in **millionths of Hellinger distance**. Negative favors the circuit.

| Comparator | Ordinary mean and 95% interval | Higher-order mean and 95% interval |
|---|---:|---:|
| Memory off | −1.12 [−3.58, +1.35] | −5.40 [−14.56, +3.77] |
| Matched dephasing | +3.38 [+0.29, +6.47] | +13.20 [+5.61, +20.79] |
| Separately calibrated dephasing | +3.82 [+0.62, +7.03] | +5.59 [−2.85, +14.03] |
| Full-data spectral shrinkage | +5,126 [+4,918, +5,333] | +1,728 [+1,103, +2,353] |

The circuit improved on the split starting pilot and the root tangent in both groups. The change from the graph itself was small. Across directed fits it moved on average 0.073% of ordinary probability mass and 0.124% of higher-order mass in total variation. The matched-dephasing difference on ordinary laws did not replicate consistently.

### Two follow-ups

The first independent replication of 384 datasets compared the same fit under both splits. Eight folds reduced mean Hellinger distance by 0.004821 on ordinary data and 0.003064 on higher-order data relative to two. A second 384-dataset test checked the eight-fold result after seeing that improvement, with frozen settings.

| Estimator | Ordinary replication | Higher-order replication | Ordinary fresh check | Higher-order fresh check |
|---|---:|---:|---:|---:|
| Two-fold coherent | 0.18044227 | 0.03259232 | — | — |
| Eight-fold coherent | 0.17562096 | 0.02952847 | 0.17564074 | 0.02996384 |
| Eight-fold matched dephasing | 0.17562123 | 0.02952900 | 0.17563987 | 0.02995921 |
| Eight-fold memory off | 0.17561977 | 0.02953524 | 0.17563992 | 0.02995987 |
| Eight-fold classical damping | 0.17561481 | 0.02952634 | 0.17563431 | 0.02997478 |
| Full-data spectral shrinkage | 0.17565130 | 0.03006448 | 0.17549999 | 0.03046606 |

On higher-order laws the eight-fold coherent fit beat spectral shrinkage in both tests. Paired differences were −0.000536 [−0.000926, −0.000146] and −0.000502 [−0.000895, −0.000109]. Against matched dephasing the same two differences were −0.00000053 [−0.00000950, +0.00000844] and +0.00000463 [−0.00000322, +0.00001247]. The memory-off controls also matched it within uncertainty. The benefit is reproducible in estimators that share the richer pilot split and have no coherent history memory. The design does not isolate the contribution of training fraction from averaging or other shared steps.

## 5. Runtime, finite shots and gate checks

All times below are CPU milliseconds for fitting plus 1,024 density queries. The two-fold benchmark took the first two datasets per family and size, one warm-up and five randomized repetitions. The eight-fold benchmark took the first dataset per stratum in the new follow-up, one warm-up and three randomized repetitions. Reported values are medians of stratum medians using single-threaded numerical libraries on a shared machine. Close timing differences can be noise. Generating test data, calculating truth and offline calibration were excluded throughout.

| Implementation | Two-fold ordinary | Two-fold higher-order | Eight-fold ordinary | Eight-fold higher-order |
|---|---:|---:|---:|---:|
| Exact coherent CPU simulator | 46.49 | 17.90 | 251.25 | 80.16 |
| Matched dephased CPU calculation | 36.23 | 17.85 | 210.26 | 80.41 |
| Memory-off CPU calculation | 36.73 | 17.94 | 204.53 | 75.78 |
| Full-data spectral shrinkage | 10.47 | 12.67 | 10.61 | 7.31 |
| Circuit host work alone | 35.26 | 17.14 | 201.44 | 69.35 |

The last row constructs the pilot, pulse inputs, and histograms from 1,024 supplied strings, then answers queries. The eight-fold timing uses placeholder strings of the same length. It excludes elementary gate synthesis, device loading, execution, transfers and queueing. It is an optimistic partial cost for this implementation. **No QPU wall time was measured.** Hardware timing cannot be inferred from simulator timing. The higher-order eight-fold classical damping fit took 77.69 ms. It performed similarly to the coherent fit in accuracy.

The timed exact simulator reuses a data-independent dense $Z$ map and a sparse ancestor table. For many fits this is convenient on the CPU. Building the map costs $O(mD^2)$ work and $O(D^2)$ space. A warm fit takes $O(D^2+mD)$ readout work plus the seed and pilot. Rebuilding the operator at $D=4096$ took a median 251 ms and the matrix alone uses 128 MiB. The faster asymptotic algorithm in HM_FAST.md was checked separately. The streaming sampler with a synthetic prepared seed needed 0.44 ms per draw at 4,096 cells, 7.95 ms at 65,536 and 265 ms at 1,048,576. These are single draws after setup, not complete fits.

**Finite shots.** For eight independent histogram repetitions at each dataset and budget, allocate half the shots to each fold and use every outcome. The exact-law scores above give the ideal infinite-shot comparison. The following are mean Hellinger distances for direct histogram readout, simulated with multinomials.

| Total shots | Ordinary coherent | Ordinary matched dephasing | Higher-order coherent | Higher-order matched dephasing |
|---:|---:|---:|---:|---:|
| 1,024 | 0.563202 | 0.563267 | 0.307866 | 0.308110 |
| 16,384 | 0.256769 | 0.256807 | 0.097732 | 0.097713 |
| 262,144 | 0.188816 | 0.188809 | 0.039838 | 0.039817 |
| 1,048,576 | 0.183330 | 0.183327 | 0.034575 | 0.034563 |
| 16,777,216 | 0.181023 | 0.181019 | 0.032617 | 0.032610 |

The sampling penalty persisted even at the largest budget. This tests direct explicit density readout. Other measurement and smoothing strategies would need their own comparisons, including an equally smoothed classical output.

**Gate checks.** The circuit uses $2m+1$ qubits including an uncomputed flag. Each graph edge adds one CX and two real Y rotations in this compiler. At $m=12$ there are 20 links. The ordinary main-study median was 5,154,694 CX gates per shot before optimization and routing. The higher-order median was 330,569. Most of the cost comes from explicit loaders and exchange construction. A physically smaller 3D illustration with 384 observations uses seven qubits, 1,371 CX and 1,210 real Y rotations per unmasked circuit. Both folds and all dephasing masks are included.

In a separate four-cell witness the links move cell 3 from 0.275321 to 0.252002. Across 96 random gate programs the largest measured probability discrepancy against full-amplitude prediction was $2.36\times10^{-14}$. Across eight ensembles the dephased link-on and link-off probabilities agreed within $1.67\times10^{-16}$. The 22 fitted 3D programs agreed with the formula and the path sampler within $3.5\times10^{-15}$. These are ideal simulations. They establish a testable interference signal, with no feedback, tomography or postselection.

## 6. What would change the conclusion?

The clearest next target is a change in the observable. In this construction one A cell sees just one Haar path and B is traced out. Increasing B entanglement alone leaves that shortcut intact. A stronger candidate would need a readout whose predictive signal depends on many overlapping details and survives the split-data noise. Test it first against the eight-fold dephased and damping controls, including host work and finite readout. A measurable change in probabilities or a high intermediate rank alone cannot establish a computational advantage.
