# Two Droplet populations writing to persistent quantum memory

**The memory carries a real interference signal. The tested estimator did not establish a quantum advantage.** The first experiment favored coherence over dephasing. That difference replicated with the original settings, then became much smaller when readout noise was removed. A broader calibration on new data eliminated the detectable advantage over dephasing. A matched classical calculation was faster and slightly more accurate. A constructive classical algorithm also samples the coherent output itself.

![Shot sensitivity and independent comparison of density accuracy and CPU cost](twin_memory.png)

## What the memory learns

Let $p$ be a vector of probabilities on $M$ equal-volume cells. In the square-root formulation the ignorance loss is
$$
I(p,q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q),\qquad
H^2(p,q)=1-\sum_i\sqrt{p_iq_i}.
$$
Any orthonormal Walsh transform $W$ preserves the squared norm. This suggests estimating which signed coefficients of $\sqrt p$ can be trusted. For an illustrative unbiased scalar estimate $C$ of a true coefficient $u$ with variance $\sigma^2$, the pre-normalization loss of $gC$ is $(1-g)^2u^2+g^2\sigma^2$. Its minimizer is $u^2/(u^2+\sigma^2)$. Two independent estimates let us probe $u^2$ through agreement. In the real experiment, root pilots can be biased, signs can change on reconstruction and normalization couples modes. The scalar calculation motivates the design. It does not derive a unique Hamiltonian or an optimal final filter.

Split the independent observations into halves A and B. Construct separate classical pilot densities $p_A,p_B$ from each half, and a pooled pilot $p_0$ from all observations. Each uses a 75/25 internal split to select smoothing, then refits on its own data. Candidates include Fourier, cosine, empirical and coarsened estimates, followed by optional smoothing of square-root coefficients. Form
$$
a=W\sqrt{p_A},\quad b=W\sqrt{p_B},\quad c=W\sqrt{p_0}.
$$
Then $\mathbb E[a_j b_j]=\mathbb E[a_j]\mathbb E[b_j]$. This removes a same-sample variance contribution but leaves pilot bias. The pooled coefficient $c_j$ is used only in the final reconstruction.

Each population independently supplies signed write angles to a common quantum memory. For $j\ne0$ let
$$
x_j=\arctan(2\sqrt{n_A}a_j/\tau),\qquad
y_j=\arctan(2\sqrt{n_B}b_j/\tau).
$$
Set the two input DC angles to zero. Group consecutive modes in packets of $w$ sites. The main test uses $w=4$. Each site has a memory qubit. Two clean ports implement the A and B writes. The ports are reusable because a complete write returns each port to zero. The memory keeps its state across **every write and round of that packet and arm**. Other packets, opposite signs and repetitions start fresh. The two populations are independent data streams with classically compiled controls. There is no assumption of quantum random access to the observations or of two global quantum copies of the data.

## Circuit and derived response

The mixer $E$ acts on even bonds then odd bonds of an open chain. The pair gate fixes $|00\rangle$, phases $|11\rangle$ by $e^{i\gamma}$ and acts on the ordered $|01\rangle,|10\rangle$ subspace by
$$
\begin{pmatrix}\cos\gamma&-\sin\gamma\\ \sin\gamma&\cos\gamma\end{pmatrix}.
$$
Write $R$ for its full sweep restricted to one excitation. Rotate B's drive by $\tilde y=Ry$ using only B's data. Define
$$
A=\tfrac12\sum_j x_jY_j,\qquad B=\tfrac12\sum_j\tilde y_jY_j,\qquad
U_s=\left[E^\dagger e^{-isB/L} E e^{-iA/L}\right]^L,\qquad s=\pm1.
$$
The generators $A$ and $E^\dagger B E$ generally fail to commute. The two fixed signs use separate runs. Each run starts in $|0^w\rangle$ and ends with all memory bits and ports measured. The port implementation applies $(SH)^\dagger$ to the target, copies its computational basis label into the appropriate clean port with CX, applies $R_z(\theta)$ on that port, undoes the CX and applies $SH$ to the target. Since $(SH)Z(SH)^\dagger=Y$, this is exactly $R_y(\theta)$ on the memory. Direct rotations give a smaller equivalent circuit.

Let $P_{s,j}$ denote the final excitation probability at site $j$. Scale both drives by $\epsilon$. The first-order single-excitation amplitude vector is $\epsilon(x+sR^\top\tilde y)/2$, since the unperturbed sweeps cancel and the $L$ contributions add. The compensation gives $R^\top\tilde y=y$. A simultaneous sign flip of all pulses is a parity conjugation, so bit probabilities contain only even orders. Hence
$$
P_{s,j}=\tfrac{\epsilon^2}{4}(x_j+s y_j)^2+O(\epsilon^4),\qquad
P_{+,j}-P_{-,j}=\epsilon^2 x_jy_j+O(\epsilon^4).
$$
**The leading agreement term is independent of the interaction strength and depth.** At $\gamma=0$ the entire contrast is already available as $\sin x_j\sin y_j$, with $P_{s,j}=\sin^2[(x_j+s y_j)/2]$. The first possible extra contribution from coupling occurs at fourth order. See [the risk derivation](TWIN_RISK.md) for leakage between modes, an exact small-sample calculation and bounds on readout error.

From the terminal frequencies compute
$$
g_j=\operatorname{clip}_{[0,1]}\{\kappa(\hat P_{+,j}-\lambda\hat P_{-,j})\},\quad
g_0=1,\quad v=W^\top(g\odot c),\quad q_i=v_i^2/\|v\|^2 .
$$
The positive DC component guarantees a nonzero denominator. Report density $M q_i$ on cell $i$. A separately tested blend uses $(1-\alpha)p_0+\alpha q$. Clipping and normalization are classical operations performed after all shots. There are no intermediate outcome-dependent gates, adaptive measurement choices, discarded shots or tomography. Offline calibration uses separate synthetic data and known truths. This is a hybrid estimator with fixed controls at inference time.

At $\lambda=1$ the decoder uses only the signed difference. In general its leading input before clipping is proportional to
$$
(1-\lambda)(x_j^2+y_j^2)+2(1+\lambda)x_j y_j .
$$
The choice $\lambda=-1$ pools the arms and cancels the signed cross term. In fact the pooled probability is even in either input vector separately. Higher-order interactions can remain.

## How the comparison was run

Each main study used 60 calibration datasets and 240 disjoint test datasets. For each of five laws and each of $n=256,4096,65536$ there were four calibration datasets and 16 test datasets. The laws were a four-dimensional periodic chain, a four-dimensional beta mixture, a six-dimensional periodic interaction with uniform proper marginals, a three-dimensional block law and a four-dimensional curved conditional beta law. A further 48 independent 12-dimensional signed examples were held out from calibration. There were 648 distinct dataset seeds overall.

All fits used 4,096 cells. For a continuous truth $f$ and cell-mass estimate $q$, score against the continuous truth using $d_i=\sqrt M\int_{\text{cell }i}\sqrt f$ and $H=\sqrt{1-\sum_i d_i\sqrt{q_i}}$. The block and signed laws are integrated exactly. The periodic joint law uses a converged Fourier series. The other laws use eight fixed scrambled Sobol integrations. The same integration weights apply to all estimators. These tests assess a specific finite grid, which costs exponentially many cells at fixed resolution per coordinate. The Hellinger criterion is invariant under common invertible reparameterization. The chosen grid and Walsh basis are coordinate dependent.

We chose settings separately by method and sample size on average calibration $4H^2$, froze them, and report mean **unsquared** $H$. Intervals are pointwise 95% paired intervals for differences, with equal weights across law and size strata and a Satterthwaite approximation. They condition on the chosen calibration and integration weights. They do not account for multiple comparisons or variation across hypothetical new families of laws.

* **Across-round dephasing** removes phase information between complete rounds while preserving populations.
* **Between-write dephasing** acts after each forward $E$, just before B. It can retain some paths from one round to the next.
* **Full dephasing** acts at each gap among the logical A, $E$, B and $E^\dagger$ layers, including between rounds. It removes all dependence on the B sign. Random Z masks can be fixed in advance, independently per shot and gap.
* **Classical baselines** include the pooled pilot, spectral shrinkage, the uncoupled trigonometric formula and, in the second study, exact dephased means. The last two use the same input pilots and decoder families. A raw histogram, a quadratic approximation, direct writes without alignment, one round, larger packets and fixed per-round angles are also in the saved results.

### First study and frozen replication

The initial menu used $\gamma\in\{\pi/8,\pi/4\}$, $L\in\{2,4\}$, $\tau\in\{.35,1.25,4\}$, $\kappa\in\{1,2,4,8\}$ and $\lambda\in\{.25,.625,1\}$. Blending used $\alpha\in\{0,.125,.25,.5,1\}$. The coherent standalone settings chose the smallest scale, largest gain and smallest penalty for all three sample sizes. All finite-shot comparisons here used 32 shots per packet and sign.

| Estimator | First 240, mean H | Fresh 240, frozen rules, mean H | First study CPU ms |
|---|---:|---:|---:|
| Coherent memory | .255375 | .252617 | 7.81 |
| Across-round dephasing | .256983 | .254055 | 7.85 |
| Between-write dephasing | .257744 | .255149 | 8.80 |
| Full dephasing | .268457 | .266309 | 9.56 |
| Classical uncoupled formula | .255227 | .252459 | 6.52 |
| Pooled pilot | .251456 | .243934 | 1.99 |
| Spectral shrinkage | .249988 | .242426 | 11.62 |
| Coherent blend | .250245 | .241759 | 7.81 |
| Classical uncoupled blend | .250212 | .241801 | 6.44 |

The coherent estimator beat full dephasing on 212 of 240 original datasets. The average improvement was .013082 [.011457, .014707] and replicated at .013693 [.011946, .015439]. The initial improvement over dephasing only between rounds was .001608 [.000931, .002285]. With identical coherent parameters imposed on that control, it was .001648 [.000971, .002325]. The one-round estimator scored .255327. Doubling the width to eight gave .255377 at 13.12 ms, with half as many total shots because each shot reads twice as many modes. Pure signed contrast gave .263602.

The frozen coherent blend on the fresh test set was promising against spectral shrinkage. The classical uncoupled blend was within .000041 of it, with a paired interval for coherent minus classical of [−.000141, .000058]. Thus even this stronger result does not isolate a benefit from entanglement.

### Separating readout noise from the physical response

We held all original choices fixed and averaged five independent multinomial readout replicates within each of the original 240 datasets. These draws use the complete packet distribution, preserving correlations among measured bits.

| Shots per packet and sign | Coherent H | Fully dephased H | Dephased minus coherent |
|---:|---:|---:|---:|
| 8 | .257152 | .308382 | .051229 |
| 32 | .255440 | .267856 | .012415 |
| 128 | .255182 | .257039 | .001857 |
| 512 | .255158 | .255893 | .000735 |
| Exact probabilities | .255151 | .255742 | .000591 |

The gap shrank by about 95% from 32 shots to ideal probabilities. With the original rules there is still a small ideal advantage over dephasing. Clipping and normalization make the density evaluated at exact probabilities different from the average finite-shot density. The first table used a single readout run per dataset, which explains the small differences from this sweep.

### Broader calibration on new data

The original choices hit several grid boundaries. We used 60 new calibration datasets and evaluated the expanded alternatives on the same fresh 240 datasets used for the frozen replication. This follow-up was motivated by the initial results. We tested $\tau\in\{.035,.1,.35,1.25,4\}$, $\kappa\in\{1,4,8,16,32,64\}$ and $\lambda\in\{-1,.25,1\}$, with the same two mixer angles, two depths and blend menu. Both standalone coherent and dephased estimators chose $\lambda=-1$ for every sample size. Forcing a positive penalty also gave an inconclusive difference of −.000352 [−.001128, .000425].

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Coherent memory | .251342 | 8.14 |
| Across-round dephasing | .251386 | 8.55 |
| Between-write dephasing | .251494 | 9.41 |
| Full dephasing, sampled | .251202 | 10.10 |
| Classical dephased means | .250983 | 6.48 |
| Classical uncoupled formula | .251004 | 6.25 |
| Pooled pilot | .243934 | 1.96 |
| Spectral shrinkage | .242426 | 11.21 |
| Coherent blend | .242200 | 7.87 |
| Full dephasing, sampled blend | .242179 | 9.36 |
| Classical dephased blend | .242059 | 6.54 |

For coherent minus fully dephased the paired difference was +.000140 [−.000139, .000420]. For coherent minus across-round dephasing it was −.000044 [−.000234, .000146]. Neither resolves a benefit. The matched classical mean calculation was better by .000360 [.000193, .000526] standalone and .000141 [.000077, .000205] blended. The coherent blend was competitive with spectral shrinkage, with a difference of −.000226 [−.000862, .000410].

On the separate 12-dimensional stress test the original coherent rule scored .147199, full dephasing .158906, across-round dephasing .146514, the uncoupled classical formula .146898 and spectral shrinkage .147703. These figures apply to a specific signed family on binary cells.

## Why a classical computer can reproduce the output

**Full dephasing.** Propagate $z_j=1-2P_j$, initially one. A rotation by $\theta$ multiplies it by $\cos\theta$. A pair exchange replaces $(z_i,z_j)$ by $((1-r)z_i+r z_j,r z_i+(1-r)z_j)$ with $r=\sin^2\gamma$. Each open-chain edge is used only once per sweep. Given input and output basis occupations, the change of total occupation on one side of an edge uniquely fixes the transfer across that edge. No two sweep histories can interfere at fixed endpoints. Thus the update gives the exact means in $O(ML)$ work, with no readout sampling. It does not reproduce the nonlinear finite-shot risk by substituting means.

**Coherent memory.** At width four there are just 16 complex amplitudes per packet and arm. Even a single longer open chain admits a stronger simulation. Group adjacent sites into two-qubit cells. The terms of $E^\dagger B E$ commute with one another and each touches at most two neighboring cells. An observable spreads by at most one cell per round. Correcting the bonds cut between blocks with disjoint windows gives an exact sampler for the **joint bit string** in $O(wL2^{6L})$ arithmetic at fixed depth. For normalized writes, radius $r$ gives a total variation bound of $b(2J)^{r+1}/(r+1)!$ for $b$ cuts and $J\le\pi$. A radius logarithmic in width divided by tolerance suffices for polynomial approximate sampling even as $L$ grows. [The simulation proof and tests](TWIN_SIM.md) give the construction, resource limits and numerical checks.

The sampler produced complete classical draws on 4,096 sites at one round, 1,024 at two and 128 at three. A separate 65,536-site test computed only one marginal. These are circuit stress tests. The density benchmark itself has independent four-site packets. Holding pulse angles fixed per round can grow entanglement and bypass the bounded-angle estimate. That variant scored .257316 against .254300 for its separately tuned fully dephased counterpart. No hardness claim follows for that regime.

## Checks, execution costs and limitations

* The 85 diagnostic and 30 fitted OpenQASM programs agreed with an independent gate interpreter within $9.22\times10^{-15}$ in amplitude. No residual port occupation was detected in the diagnostic programs. Exhaustive small controls tested 848 phase-mask histories. Independently, 8,496 joint probability entries agreed to $6.67\times10^{-16}$. The sampler diagnostics included 960,000 packet shots.
* For a four-site pure-state witness, the reduced purity of the first pair was .957660. Reversing the A and conjugated B writes changed the output law by .071062 in total variation. This verifies entanglement and order dependence for that example. It does not attribute the statistical improvement to either property.
* The explicit implementation needs six qubits, 1,024 packets, two signs and 32 shots per sign, for 65,536 shots per density. Across the original coherent fits the median total CX count was 6,815,488, ranging from 4,718,592 to 13,630,976 before hardware routing. Direct rotations remove port overhead. No hardware jobs were submitted.
* Times are medians over 30 balanced held-out datasets per study. Each uses a warmup and the median of three single-threaded runs in randomized method order. They cover classical preprocessing, simulation or analytical evaluation, decoding and 1,024 queries. Offline calibration, generating source, routing, hardware communication and evaluation against truth are excluded. The coherent CPU sampler reuses a computed packet distribution. The sampled dephased CPU implementation simulates stochastic trajectories. Their relative timings are implementation dependent.
* The nonlinear decoder does not guarantee preservation of coordinate marginals. For a product law supported on the lower-left cell of a binary two-coordinate grid and 16 observations, one allowed parameter choice gives $q=(.730788,.082474,.116089,.070649)$ and spurious total correlation .037345 nats. This is a counterexample to universal preservation, separate from performance tuning.

**Conclusion.** The useful statistic is agreement between independent estimates of a density mode. Its leading term has a direct classical formula. The measured higher-order effects supplied no reliable simultaneous improvement in Hellinger distance and runtime. The simulation argument applies to this local circuit and normalized total drive. Other memory geometries and drives require their own analysis.
