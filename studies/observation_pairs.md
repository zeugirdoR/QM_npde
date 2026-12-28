# Coherent interactions between two observed Droplets

**The circuit really does make the fitted density quadratic in the observations. Its best calibrated controlled-Z version has an exact polynomial-time classical sampler.** Replacing the sign by a quarter-turn phase defeats that particular simulation method, but an independent decomposition still handles typical pairs efficiently. On five multivariate families with 4,096 cells, full dephasing and a simple classical randomized crossover both beat the selected coherent circuit in Hellinger distance and CPU runtime.

![Paired loss gaps across shot counts and the CPU cost of building a queryable density](observation_pairs.png)

## 1. An interaction that changes the statistical map

Take two observations independently with replacement from the training set. The uniform draw is over row indices, so duplicates retain their multiplicities. Quantize each of $d$ coordinates into $2^b$ equal bins on $[0,1)$. Let $x,x'$ be the resulting $m=db$ bit addresses and $D=2^m$. Pack low-index coordinates into the least significant bits, with adjacent bits of a coordinate consecutive. Prepare $|x\rangle_A|x'\rangle_B$ on $2m$ qubits. No coherent data-loading oracle is required.

For each pair of corresponding bits, exchange a single excitation between the observations with

$$
H_j=i(|10\rangle\langle01|-|01\rangle\langle10|)_{A_jB_j},
\qquad R_\ell=\prod_j e^{-i\theta_{\ell j}H_j}.
$$

On the ordered basis $(|01\rangle,|10\rangle)$ the rotation has rows $(\cos\theta,-\sin\theta)$ and $(\sin\theta,\cos\theta)$. Equal bits are fixed. Between the exchange and its reversal, give neighboring occupations in row A a phase,

$$
P_\phi=\exp\!\left(i\phi\sum_{j=0}^{m-2}n_{A_j}n_{A_{j+1}}\right),\quad
U_\ell=R_\ell^\dagger P_\phi R_\ell,\quad
U=U_{L-1}\cdots U_0.
$$

Here $n=|1\rangle\langle1|$. Exchanges change the occupation on which the collision depends. This makes the excitation histories interfere when they recombine. The graph is an open chain. With zero-based indices we used

$$
\theta_{\ell j}=a\,2^{-u(j\bmod b)}
   [1+0.35\sin(\ell(j+1))].
$$

The angles vary between sweeps because identical controlled-Z sweeps would cancel in pairs. We tested both $\phi=\pi$ (CZ) and $\phi=\pi/2$ (controlled S). These gates and this schedule are design choices. Ignorance minimization calibrates the design.

Let $\Delta=x\oplus x'$. Each exchange conserves $n_{A_j}+n_{B_j}$. If the final A address is $y$, the B address must be $y\oplus\Delta$. For one sweep let $V$ be its product of rotations on the differing sites, with identities elsewhere. Then the active transition probability is

$$
T(y\mid x,x')=
\left|\sum_z V_{zy}V_{zx}\,
 e^{i\phi\sum_j z_jz_{j+1}}\right|^2.
$$

For several sweeps, use $|\langle y,y\oplus\Delta|U|x,x'\rangle|^2$. Reading A alone gives the same law. For the empirical histogram $p$, the active law, mixed prediction, and queryable density are

$$
Q_y(p)=\sum_{x,x'}p_xp_{x'}T(y\mid x,x'),\qquad
q=(1-\lambda)p+\lambda Q(p),\qquad
\widehat f(v)=Dq_{x(v)}.
$$

This is a two-sample V-statistic. Different exchanges within a selected pair interfere. Different draws of the pair contribute incoherently. There is no evolving quantum memory across shots.

**Direct nonlinearity check.** Every point mass is fixed. For $p=(\delta_0+\delta_{15})/2$, $m=4$, $b=1$, $a=0.55$, $L=1$, $\phi=\pi$, the exact active distribution moved 0.356029 in total variation from $p$ and 0.153984 from the dephased law. A linear map fixing the two point masses could not do this. Conditional on the ordered inputs $(0,15)$, interference changed the return probability from 0.132102 to 0.480267. A single A readout can change the bit means. Averaging the two complementary outputs preserves the empirical means exactly in expectation and needs no extra quantum shot.

## 2. Training and fair controls

The outcome rule is fixed before sampling. We obtain the known term $(1-\lambda)p$ exactly and spend all $S$ shots on $Q$. If $C_y$ counts the measured labels, return $(1-\lambda)p+\lambda C/S$. Every shot enters the estimate, including equal observations and unchanged outputs. All random choices of inputs and dephasing masks can be made in advance. There is no decision based on earlier measurement results, postselection or amplitude tomography.

The objective was square-root ignorance $\mathcal I=4H^2$, with $H^2=1-\int\sqrt{f\widehat f}$. Writing $w_i=\sqrt D\int_{\mathrm{cell}\ i}\sqrt f$ and $\delta=Q-p$ gives

$$
\mathcal I(\lambda)=4\left[1-\sum_i w_i\sqrt{p_i+\lambda\delta_i}\right],
\qquad
\mathcal I''(\lambda)=\sum_i\frac{w_i\delta_i^2}{(p_i+\lambda\delta_i)^{3/2}}\ge0.
$$

For each setting, we minimized the development mean by bisection in $\lambda\in[0,1]$ with endpoint checks. We searched exchange scales, resolution exponents and depths $1,3,m$ on 144 separate synthetic development datasets with known truths. The settings depend on sample size. Test truth is used only for scoring. These policies rely on a synthetic training distribution and are not claimed to be optimal for arbitrary densities.

| Training observations | Selected phase | $a$ | $u$ | $L$ | $\lambda$ |
|---:|---:|---:|---:|---:|---:|
| 256 | $\pi$ | 1.05 | 0 | 1 | 0.437161 |
| 4,096 | $\pi$ | 1.42 | 0 | 3 | 0.015321 |
| 65,536 | $\pi$ | 1.42 | 1 | $m$ | 0.000085 |

The separately selected quarter-turn version used $a=1.42,u=0,L=m$. Its three weights were 0.517743, 0.017153 and 0.000059. At the largest sample size both optimizations largely turned the interaction off.

**Dephased controls.** A uniform random Z mask on A at each midpoint removes off-diagonal terms without discarding any results. With independent additional masks between sweeps the full control swaps differing bit $j$ with probability

$$
r_j^{\rm full}=\tfrac12\left[1-\prod_{\ell=0}^{L-1}\cos^2(2\theta_{\ell j})\right].
$$

With masks only at the midpoints, adjacent real rotations combine. The product replacing the one above is $\cos(2\theta_{0j})\cos(2\theta_{L-1,j})\prod_{\ell=1}^{L-1}\cos(2(\theta_{\ell j}-\theta_{\ell-1,j}))$. Thus these dephased circuits are themselves exact classical randomized pair estimators. We tested independently fitted settings and a version retaining the coherent settings.

**Other controls.** Random bit crossover takes bit $j$ from the second row with probability $a2^{-u(j\bmod b)}$. Coordinate crossover takes all bits of each coordinate together. A third classical control matches the coherent one-sweep single-bit marginals conditional on the input pair but draws them independently. Additional baselines are the raw histogram, a validated multivariate pilot using Fourier, cosine and pooled grids, and a root-density shrinkage estimator using four delete-group fits to identify noisy Walsh and Fourier coefficients. No test score controls the circuit or its inputs.

## 3. Which results survive the comparisons?

Two cohorts of 16 replications per family and sample size yielded 576 ordinary and 288 signed-interaction datasets, **864 distinct held-out datasets**. The ordinary families were a two-dimensional curved ridge, a four-dimensional periodic chain, a beta mixture, a six-way interaction with uniform proper marginals, random blocks and a bent conditional beta chain. Binary signed interactions had 4, 8 and 12 variables. The two resolutions reuse the same draws where applicable.

Compact ordinary grids contain 64 or 256 cells. On these grids the ideal results sum every possible pair exactly. Compact signed grids have 16 or 256 cells. The larger study uses the five ordinary families with 4,096 cells and the 12-variable signed law, sampling actual ordered pairs. The two-dimensional curve stays at 256 cells and is excluded from the large-grid figures. Test sizes were 256, 4,096 and 65,536 observations. Pair budgets were 1,024, 4,096, 16,384 and 65,536. Within a dataset the methods saw identical ordered input pairs. A larger pair budget reuses observations, so it cannot create new training information.

Scores are mean Hellinger distances to the generating densities. They include discretization loss inside cells. We used exact integration for cellwise laws, Fourier integration for the six-way model and eight scrambled Sobol integrations for other smooth laws. Differences use equal-weight family and sample-size strata, paired within datasets, with pointwise Satterthwaite 95% intervals. These condition on the chosen families, calibration and numerical integration. No multiple-comparison adjustment was made.

| Method | Compact ordinary, exact | Compact signed, exact | Large ordinary, 65,536 pairs | Large signed, 65,536 pairs |
|---|---:|---:|---:|---:|
| Histogram | 0.308678 | 0.107202 | 0.478980 | 0.445171 |
| **Selected coherent** | **0.283930** | **0.089308** | **0.380603** | **0.327106** |
| Midpoint dephasing | 0.283171 | 0.091386 | 0.379553 | 0.342925 |
| Full dephasing | 0.282610 | 0.086961 | 0.364825 | 0.312374 |
| Random bit crossover | 0.283215 | 0.091041 | 0.375430 | 0.330864 |
| Classical spectral | 0.269237 | 0.057643 | 0.243576 | 0.147471 |

On the 480 large ordinary datasets, the mean coherent excess over full dephasing was $0.015778$ with interval $[0.015676,0.015880]$. Its excess over random bit swaps was $0.005172$ $[0.005060,0.005285]$. All five family means favored both controls. The two cohorts agreed on the ordering. The quarter-turn interaction improved over CZ to 0.376652 and still lost to both controls. Even with the coherent angles and mixing weight held fixed, full dephasing reached 0.379633.

**Where coherence helped.** On the compact six-way interaction it beat full dephasing by 0.000929 but was statistically tied with random bit swaps. On the 12-variable signed law it beat bit swaps by 0.003758 but lost to full dephasing by 0.014732. On compact ordinary data it beat random whole-coordinate swaps (0.284801) and the separately calibrated independent-marginal model (0.283994). These are limited effects.

**Removing the empirical bypass.** Recalibrating with $\lambda=1$ gave 0.285408 for the coherent circuit, 0.283790 for full dephasing and 0.284025 for bit crossover in the exact compact ordinary comparison. On the larger ordinary grids at 65,536 pairs, the respective scores were 0.399587, 0.402422 and 0.383520. The ordering against dephasing changed, and bit crossover remained better.

### The apparent low-shot win

With settings optimized for ideal laws, less weight on the active branch can look like a benefit of interference when shots are scarce. The conditional variance of each measured mass is $\lambda^2 Q_y(1-Q_y)/S$. To test this explanation we repeated the calibration for 1,024 shots, using four multinomial replicates per development dataset and candidate setting. We reevaluated both policies with the same fresh shot schedules on the existing test datasets. This is a follow-up sensitivity analysis, not a third independent test cohort.

| Ordinary family group, 1,024 pairs | Coherent | Fully dephased | Random bit crossover |
|---|---:|---:|---:|
| Compact, original settings | 0.288071 | 0.291569 | 0.292027 |
| Compact, calibrated for 1,024 | 0.287834 | 0.287492 | 0.287496 |
| Large, original settings | 0.445398 | 0.451131 | 0.452173 |
| Large, calibrated for 1,024 | 0.446299 | 0.445962 | 0.445962 |
| Large, recalibrated and averaging both rows | 0.431300 | 0.430657 | 0.430657 |

The separately calibrated controls removed the apparent small-budget advantage. On the large grids the recalibrated coherent excess over bit crossover was 0.000337, with interval $[0.000098,0.000576]$. Averaging both rows lowered the losses further while preserving the ordering.

## 4. Classical simulation

### An exact reduction for every depth at phase $\pi$

For a fixed input pair, work in the A register and set rotation angles to zero on agreed bits. A fixed diagonal basis change converts Y rotations into X rotations while preserving all input and output probabilities. Introduce $m+1$ domain-wall bits, using one-based site indices here,

$$
w_0=z_1,\qquad w_j=z_j\oplus z_{j+1},\qquad w_m=z_m .
$$

These strings have even parity. Flipping $z_j$ flips two adjacent walls. Thus X rotations turn into nearest-neighbor $XX$ rotations. Meanwhile

$$
(-1)^{\sum_{j<m}z_jz_{j+1}}=
i^{z_1+z_m}(-1)^{\sum_{j=2}^{m-1}z_j}
\prod_{j=1}^{m-1}(-i)^{w_j}.
$$

The endpoints are single wall bits, and $(-1)^{z_j}=\prod_{k<j}(-1)^{w_k}$. The entire CZ layer is therefore a product of individual wall phases. Under the Jordan–Wigner transformation these phases and adjacent $XX$ rotations are generated by quadratic fermion operators.

The resulting covariance matrix evolves in polynomial time. A sample or specified conditional probability costs $O(Lm^2+m^3)$ arithmetic and $O(m^2)$ storage. This covers arbitrary input pairs, even complete disagreement. We verified the covariance method on 81 small cases to within $3.22\times10^{-15}$ in probability. A separate one-sweep transfer calculation runs in $O(m)$ at either phase. These bounds concern conditional draws or individual probabilities. Listing a full $2^m$-cell density still has an exponential output cost for every method.

### What changes at a quarter turn?

At $\phi=\pi/2$ a four-wall Gaussian amplitude identity fails on the accessible input $(000,111)$ at three sweeps with $a=0.55$. The absolute residual is 0.231088, compared with $1.27\times10^{-16}$ at $\pi$. This rules out the specific pure-state Gaussian description above. It gives no general classical hardness result.

A second, independent shortcut applies to both phases. Any agreed bit stays fixed, so an edge touching it becomes a one-site phase or a constant. Maximal consecutive runs of differing bits evolve independently. For lengths $r_1,r_2,\ldots$ the exact per-pair work is

$$
O\!\left(m+L\sum_j r_j 2^{r_j}\right),\qquad
\chi\le\min(2^L,2^{\lfloor r_{\max}/2\rfloor})
$$

where $\chi$ is a sufficient exact matrix product state bond dimension when each vertical pair is a site. For independent rows with maximum cell probability at most $B/2^m$, a specified length-$r$ interval differs everywhere with probability at most $B2^{-r}$. Summing over all intervals bounds expected work by $O(m+LBm^3)$. This guarantee weakens if $B$ grows rapidly. For an empirical sample it applies after averaging over independent training draws and index draws, with no guarantee for a particular adversarial dataset.

**Empirical check.** Of 163,840 independent pairs on five ordinary 12-bit families, 163,380 (99.719%) required a maximum run length of nine or less. Bond 16 suffices exactly for those inputs at every depth. For each fitted policy, bond 16 reproduced the conditional output distributions on 32 additional chain and 32 uniform 20-bit test pairs to within $1.6\times10^{-14}$ in Hellinger distance.

The physical entanglement can be strikingly misleading. On the complementary 20-bit pair $(1001133,47442)$ with 40 sweeps, $a=0.70,u=0,\phi=\pi/2$, retaining 99.9% squared norm required **915,786 Schmidt terms** across the two observations. The cut between the first and last ten vertical pairs needed only **10**. This is one central-cut diagnostic. The bond-16 conditional error was 0.0128 on that input. The row partition is large because $|\Psi\rangle=\sum_y \psi_y|y\rangle|y\oplus\Delta\rangle$ already displays a Schmidt expansion up to phases. A broad output distribution automatically creates a large row rank here.

### A statistical limitation independent of simulation

If the bit distribution factors, $p(x)p(x')$ depends only on the conserved sums $x_j+x'_j$. In each sector the input mixture is proportional to the identity. Every unitary preserving these sums therefore fixes every product-of-bits law. In particular the circuit cannot smooth noisy independent bit marginals of a perfectly factorized input. Correlated inputs can move, as the nonlinearity example demonstrates. A general benefit needs a reason why the interaction selectively suppresses sampling noise while preserving statistical dependence.

## 5. Time, gate counts and verification

CPU timing begins with raw observations and includes address encoding, the empirical term, pair draws, simulation or classical crossover, normalized counts and 1,024 density queries. The main comparison starts with an empty conditional cache. A second timing reuses run probabilities after a warmup. These are medians of five trials after one warmup on 30 datasets at 4,096 cells. Method order was randomized. The host was a single-threaded Intel Core i9-14900HX under Linux with Python 3.12.3, NumPy 1.26.4 and a C++17 sampling kernel. Data generation, numerical integration, offline calibration and process startup are excluded.

| Estimator on large ordinary grids | Mean H | Fresh CPU ms | Reused CPU ms |
|---|---:|---:|---:|
| Coherent CZ, 65,536 pairs | 0.380603 | 13.697 | 5.842 |
| Coherent quarter turn, 65,536 pairs | 0.376652 | 44.787 | 5.926 |
| Midpoint dephased, 65,536 pairs | 0.379553 | 1.550 | 1.533 |
| Fully dephased, 65,536 pairs | 0.364825 | 1.548 | 1.534 |
| Random bit swaps, 65,536 pairs | 0.375430 | 1.533 | 1.520 |
| Classical pilot | 0.244932 | 1.700 | — |
| Classical spectral | 0.243576 | 9.762 | — |

The CPU circuit implementation uses the exact run decomposition with a cache of cumulative probabilities. It samples the same ideal conditional law as the quantum program. The timing of this implementation says nothing definitive about the speed of a future device. The inference result is stronger evidence here because faster execution alone would still leave the Hellinger gap.

Each active sweep in the supplied compiler uses $8m$ CX and $4m$ Y rotations for vertical exchanges plus $m-1$ CZ gates. At $\pi/2$ the latter become $2(m-1)$ CX and $3(m-1)$ phase gates. At $m=12$ the gate-level CZ circuit uses 24 qubits and 107 two-qubit gates per sweep, or 1,284 per shot at $L=12$, before routing or optimization. No hardware timing, device noise or fault-tolerance estimate is included. To match 1.533 ms at 65,536 pairs would require an aggregate throughput above 42 million completed pairs per second including overhead under this readout protocol. That arithmetic is a benchmark target, not a hardware prediction.

The independent gate interpreter checked 68 OpenQASM programs including both phases, reversal, frozen and complementary inputs and all 16 midpoint masks on a four-bit pair. Maximum discrepancy was below $1.8\times10^{-15}$. Another 18 calibrated programs and the stored fixtures were checked against the statistical simulator or an independent dense reference. The maximum discrepancy was $2.0\times10^{-15}$. All outcomes were counted. The archive contains the data generators, independent verifiers, raw losses, timings, and detailed proofs in PAIR_GAUSSIAN.md and PAIR_RANK.md.

**Conclusion.** This design removes the one-observation linearity obstruction. The controlled sign remains efficiently simulable at arbitrary depth, and the quarter-turn circuit retains a short-run decomposition on ordinary data. A more promising test of simulation resistance would deliberately move excitations across different bit positions between sweeps, breaking the per-position conservation law. Any such change would also need a new statistical argument for preserving useful correlations. More entanglement across observations alone is an unreliable design criterion.
