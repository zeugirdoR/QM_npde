# A direct density estimator from two entangled Droplets

**Answer.** A single joint measurement can assign every shot to a multivariate cell. No phase tomography, accepted branch or postselection is needed. For the two-pulse circuit I found a classical convolution algorithm for the complete output law. For the multiscale circuit I implemented a tensor sampler that also includes the new readout. The direct estimator lost to the classical selector in the matched accuracy and host-runtime experiments. These results concern the specified encodings, gates and observations. They do not rule out other quantum density estimators.

![Response to weak patterns and matched Hellinger comparison](joint_density.png)

## 1. What can be inferred from the original joint state?

Let $G=(\mathbb Z_B)^d$, $D=B^d=2^m$ and $B$ be a power of two. One register labels a complete grid cell. The previous input was the normalized Fourier transform of the centered empirical frequencies. Let $F$ denote the unitary positive-sign Fourier transform on $G$. Write $s=(p-\boldsymbol{1}/D)/\|p-\boldsymbol{1}/D\|_2$, $v=Fs$ and start the two registers in $|v\rangle|v\rangle$.

**An ambiguity appears before the measurement.** For feasible cell laws $p_\pm=\boldsymbol{1}/D\pm\delta$, the two normalized vectors are opposites. The joint input, the centering norm and the reflection $R_v=I-2vv^\dagger$ are identical. Consequently the output joint states are identical. No fixed measurement of those states, even on multiple copies, can identify the sign. For any common possibly randomized estimate $Q$, the triangle inequality implies

$$
\max_{\pm}\mathbb E H(Q,p_\pm)\ge\tfrac12 H(p_+,p_-).
$$

For balanced alternating counts 9 and 1, then 1 and 9, $N=5D$ and the bound is $0.316228$. The supplied test produces exactly identical amplitude matrices. This is a conditional identifiability counterexample for two possible observed count tables. It does not claim that two entire random-sampling experiments have identical distributions. An additional single-copy phase reference, or a decoder given information outside that state, changes the problem.

I therefore test the original state separately and also use a positive input with a nonzero constant mode. The main pilot uses half a pseudocount per cell,

$$
p_x=\frac{n_x+1/2}{N+D/2},\qquad s_x=\sqrt{p_x},\qquad v=Fs.
$$

It satisfies $\|s\|_2=1$. Hellinger distance between two grid densities is the Euclidean distance between their square-root vectors divided by $\sqrt2$. This makes the unperturbed input directly interpretable. The pilot already estimates the density, so the circuit must improve on it to justify the interaction. A stronger test uses a validation-selected classical pilot instead.

## 2. The interaction and the joint measurement

Retain the previous overlapping channels. For a fixed-point-free involution $P$ on the addresses and $\Pi_{\ne}=I-\sum_i|ii\rangle\langle ii|$, use

$$
H_P=\tfrac12\Pi_{\ne}(I-P\otimes P),\qquad
U_P(\theta)=e^{-i\theta H_P}.
$$

Equal labels are unchanged. An unequal pair scatters into its initial and simultaneously permuted configurations with coefficients $\alpha_\theta=(1+e^{-i\theta})/2$ and $\beta_\theta=(1-e^{-i\theta})/2$. The staggered matchings are $A(i)=i+(-1)^i$ and $B_{\rm match}(i)=i-(-1)^i$ modulo $D$. AB applies $A$ at $\pi/2$, then the second matching at $-\pi/4$. BA reverses the order. Weak AB divides the angles by three. The multiscale version first toggles each bit $1,\ldots,m-2$ simultaneously on the two labels at angle $\pi/2$. Bit 0 is the least significant bit.

Start with amplitude matrix $vv^T$. After scattering and one terminal reflection per register, let $M=R_vM_{\rm pre}R_v^T$. The transpose is required for pure-state coefficients. The two memories are prepared separately from the same observed counts.

### Recover the old signal and every other sector

Transform both memories back to position space. On the second memory apply a Householder reflection that sends the input to address zero up to sign. For real $s$ define $\sigma=1$ if $s_0\ge0$ and $-1$ otherwise,

$$
u=\frac{s+\sigma e_0}{\|s+\sigma e_0\|},\qquad
J_s=I-2uu^T,\qquad
W=F^\dagger M(F^\dagger)^T,\qquad T=WJ_s^T.
$$

Measure **both** addresses $(a,b)$, and output $x=a+b$ modulo $B$ separately along each coordinate. This is a deterministic relabeling of a joint Born measurement. The probability mass and cellwise density on the unit cube are

$$
\boxed{\quad q_x=\sum_{b\in G}|T_{x-b,b}|^2,\qquad
\widehat f(y)=D\,q_{\lfloor By\rfloor}.\quad}
$$

Equivalently the measurement uses orthogonal projectors $E_x=\sum_b |x-b,b\rangle\langle x-b,b|$. They sum to the identity. Hence $\sum_xq_x=\|T\|_F^2=1$. For $L$ shots replace $q_x$ by the count of all outputs assigned to $x$ divided by $L$. Every outcome contributes once. No register value is a success flag.

This construction has three useful checks.

1. With no scattering $M=vv^T$ and $T=-\sigma s e_0^T$. The result is exactly the input pilot.
2. Since $J_s e_0=-\sigma s$, the zero column is $T_{:,0}=-\sigma F^\dagger M\bar v$. This contains precisely the previous amplitude contraction in the position basis. All other columns contribute the remaining $1-\|M\bar v\|^2$ probability.
3. The fixed measurement on the original state uses $T=W$ and the same modular sum. This version needs no extra input-dependent rotation. The improved version uses knowledge of the prepared $s$ for the Householder gate. That information and gate cost are explicit.

This construction belongs to the broad family of [quantum circuit Born machines](https://arxiv.org/abs/1804.04168). The entangling schedule, address pairing, pseudocount, second-register basis and modular sum are statistical design choices. They are not implied uniquely by the ignorance functional. The modular sum treats opposite grid faces as neighbors and the bit order can matter.

## 3. A bias that survives perfect measurements

We can test the estimator analytically on a weak known feature. Take $D\ge8$, $K=D/2$, and the real Fourier character $\chi(x)=(-1)^{x_d}$ corresponding to label $K$ under the code's least-significant-coordinate indexing. Choose

$$
s_t(x)=\frac{1+t\chi(x)}{\sqrt{D(1+t^2)}},\qquad
v_t=\frac{e_0+t e_K}{\sqrt{1+t^2}},\qquad |t|<1.
$$

The target contrast is $\sum_x\chi(x)s_t(x)^2=2t/(1+t^2)$. In the pre-reflection state the amplitude at $(0,0)$ is $1+O(t^2)$. To first order the two off-diagonal entries $(0,K),(K,0)$ each have amplitude $t$ before scattering. Among the four AB paths, only the no-hop path can leave either address at zero. Its coefficient is $c=\alpha_{\pi/2}\alpha_{-\pi/4}$.

Let $w=M_{\rm pre}\bar v_t=e_0+ct\,e_K+O(t^2)$. The reflections give the exact identity $M\bar v_t=2v_t(v_t^\dagger w)-w$. Thus

$$
M\bar v_t=e_0+(2-c)t\,e_K+O(t^2).
$$

At $t=0$ all probability is in the zero column. Every other column has amplitude $O(t)$ and therefore contributes only $O(t^2)$ probability. As a result,

$$
\frac{d\,\mathbb E_q\chi}{d\,\mathbb E_p\chi}\bigg|_{0}
=2-\operatorname{Re}c
=2-\frac{1+\sqrt2}{4}
=\mathbf{1.3964466}.
$$

**Any change confined to relabeling the nonzero columns leaves this slope unchanged.** This conclusion requires keeping the zero-column mapping fixed and adding the other sectors as probabilities. Coherently mixing them before detection could change the linear term. A decoder can also correct the output explicitly.

Numerical central differences on four grids agreed with the derivative within $5\times10^{-10}$. Weak AB gives 1.050531. At $t=0.1$ a $4\times4$ grid gave $H=0.029824$ for AB with the exact population input and no measurement noise. The fixed interaction can therefore bias a perfectly known density.

A first-order correction mixes the result with uniform mass, $q'=\rho q+(1-\rho)\boldsymbol{1}/D$, $\rho=1/1.3964466$. This uses every shot. On 72 further datasets the root-pilot AB error rose from 0.307125 to 0.321738 at the standard budget. Calibrating a single feature did not give a universal correction.

### A consistency condition

Let the sum of absolute pulse angles be $a_N$. By telescoping the unitaries and using the projector form of the generators, the state change in norm is at most $\sum_j 2|\sin(\theta_j/2)|\le a_N$. The reverse triangle inequality in each measured sector then gives $H(q,p)\le a_N/\sqrt2$. For a shot histogram with $K_q$ positive-probability cells,

$$
\mathbb E H^2(\hat q,q)\le (K_q-1)/(2L).
$$

This follows from $(\sqrt{\hat q_i}-\sqrt{q_i})^2\le(\hat q_i-q_i)^2/q_i$ on the support and multinomial variance. Thus a consistent histogram pilot, $a_N\to0$ and $D/L\to0$ suffice for consistency. With regular refining grids, $B\to\infty$ and $D/N\to0$ also send the total pseudocount weight to zero. This sufficient construction lets the interaction vanish. It supplies no quantum speedup.

## 4. Classical simulation

### Staggered pulses give an exact convolution algorithm

Every product of the two staggered permutations maps $i$ to $i+(-1)^i r$ for an integer $r$. At depth $\ell$ there are at most $2\ell+1$ possible shifts. Equality is preserved, so one may first evolve the unrestricted permutations and restore the input diagonal once. The terminal reflections add a constant number of vector directions. Hence $M$ is a diagonal plus $O(\ell)$ outer products.

Under the two inverse Fourier transforms the diagonal term becomes $t(a+b)$, where $t=F^\dagger h/\sqrt D$ for diagonal $h$. Multiplication by $J_s$ adds one outer product. For $r=O(\ell+1)$ this gives

$$
T_{ab}=t(a+b)+\sum_{j=1}^r A_j(a)B_j(b).
$$

Expanding the joint probability, with $*$ denoting circular convolution on $G$,

$$
q=D|t|^2+2\operatorname{Re}\!\left[\bar t\sum_j A_j*B_j\right]
+\sum_{j,k}(A_j\bar A_k)*(B_j\bar B_k).
$$

The entire table costs $O(r^2D\log D)$ arithmetic and $O(rD)$ storage. At fixed pulse depth this is $O(D\log D)$. The implementation matched 200 dense joint-law evaluations to within $1.80\times10^{-14}$. Sampling the table reproduces the same distribution of finite-shot estimates. Classical computation can also return the probabilities directly.

### The multiscale circuit admits a tensor sampler

Order sites as corresponding address bits $(A_j,B_j)$. Simultaneous bit toggles are on-site operations, and the last staggered permutation needs at most three signed carry states per arm. Restore the equal-address sector by local masks. The two terminal reflections are low-rank updates. If $v$ has bond dimension $r$, the pre-reflection bond is $O(r^2)$ and the two reflections give $O(r^4)$ by contracting and reinserting $v$. This bound concerns the specified schedule with a single terminal pair of reflections.

Fuse the address bits within each coordinate. Each pair of inverse transforms now acts at a single site of size $B^2$. If $u$ has bond $r_u$, forming $W-2(Wu)u^T$ increases the bond by at most a factor $1+r_u^2$. Sequential sampling from the resulting matrix product state handles both measured addresses. The last modular addition is classical. This is an application of [tensor-network simulation](https://arxiv.org/abs/quant-ph/0301063).

For $k$ occupied cells, the half-count root pilot is a constant background plus $k$ corrections. Its Fourier transform is a sum of at most $k+1$ product states. This gives polynomial arithmetic in $k,d,B$ per shot for these inputs, though the polynomial can be expensive. Arbitrary learned dense pilots can have larger bonds. The implementation matched 72 dense amplitude calculations to $1.33\times10^{-14}$. It also sampled a state prepared from two occupied cells on a 40-coordinate grid with $B=4$ and **80 address bits per register**. The largest final bond was 75. The sparse stress test omitted the pseudocount floor and checked individual samples only. The numerical code removes singular values below $2\times10^{-13}$ and imposes no fixed bond limit.

## 5. Hellinger distance on ordinary multivariate observations

I generated **288 distinct synthetic datasets**. The first 72 reuse the earlier multiscale study's observations. The next 144 test validation-based selection, and a final 72 test the response correction. Every group is balanced across six families and two sample sizes, 4,096 and 65,536 observations. The families are a curved bivariate density, a four-dimensional periodic chain, a four-dimensional beta mixture, a six-way cosine interaction, a three-dimensional block density and a nonlinear four-dimensional conditional beta model. The grid has 256 cells for the curve and 4,096 for each other family.

The score is $H(f,\hat f)=\sqrt{1-\int\sqrt{f\hat f}}$ against the true continuous density, computed separately for each fit. Integration uses exact block weights, a checked Fourier expansion, or eight scrambled Sobol integrations of $2^{19}$ points. Hellinger distance is invariant under a common invertible coordinate change. The finite grid and the estimator still depend on the coordinate system. The results are benchmark averages with no distribution-free optimality claim.

The classical selector chooses by validation log loss among a thresholded Fourier estimator, thresholded cosine transform of root counts, the empirical histogram, uniform and coarser histograms. It trains on the first 75% of independent rows and refits on all rows. No estimator sees the true density. Circuit results use either exact Born probabilities or six finite-shot histograms per fixed dataset and model. Multinomial sampling from the decoded law has exactly the distribution obtained by measuring both addresses and adding them on every shot.

### Matched test of the new observable

| Model on 72 matched datasets | Exact H | H with $16D$ shots | H with $128D$ shots |
|---|---:|---:|---:|
| Classical validation and refit | **0.177167** | — | — |
| Half-count pilot, also the unscattered law | 0.246242 | 0.267780 | 0.248956 |
| Unsmoothed empirical histogram | 0.282097 | — | — |
| Original centered input, multiscale, fixed joint sum | 0.477614 | 0.487405 | 0.478776 |
| Original centered input, multiscale, Householder and sum | 0.475707 | 0.485267 | 0.476880 |
| Root pilot, weak AB, Householder and sum | 0.251097 | 0.272018 | 0.253792 |
| Root pilot, AB, Householder and sum | 0.289490 | 0.307142 | 0.291787 |
| Root pilot, multiscale, Householder and sum | 0.373637 | 0.388233 | 0.375303 |
| Root pilot, multiscale, first address alone | 0.330881 | 0.346545 | 0.332805 |

The former phase-readout multiscale result was 0.433943 with its own adaptive shot budget. Keeping the original encoding and using the new joint readout worsened H on all 72 inputs. Changing to the root pilot brought it down to 0.388233. The improvement over 0.433943 cannot be attributed to the measurement alone, since the encoding and shot allocation both changed.

**The controlled comparison is more revealing.** With the same root state and multiscale gates, the first address alone achieved 0.346545. Adding the second address increased mean H by 0.041689, with an approximate paired 95% interval [0.031523, 0.051855]. The joint output lost in 57 of 72 comparisons against the marginal, and in all 72 against the classical selector. The mean excess over classical selection was 0.211066 [0.186768, 0.235364]. Even with perfect readout the multiscale joint distribution lost to its own input pilot on every matched dataset.

The average mass outside column zero was 98.78% for the centered input and 51.90% for the root pilot. All of this probability reaches the fitted density. The result shows why retaining probability and retaining information about where that probability belongs are different tests.

### Can validation rescue the result?

On **144 additional datasets**, both sides start with the stronger classical selector. Use the selected pilot on the training portion and compare no scattering, weak AB, AB and BA using the same validation rows. Refit the selected rule on all observations. The finite version spends $16D$ shots for each of four candidates and $16D$ for the final fit. It uses one validation draw per candidate and six final readout replicates for scoring. The version using exact probabilities is a favorable diagnostic that avoids all measurement error.

| Procedure | Mean H |
|---|---:|
| Classical selector returned directly | **0.176545** |
| Exact selection and exact joint probabilities | 0.177228 |
| Finite-shot selection, exact final probabilities | 0.180826 |
| Finite selection, return pilot directly when uncoupled | 0.199973 |
| Finite selection and final measurement | 0.211155 |

Exact validation chose no scattering in 107 cases, weak AB in 33, BA in three and AB in one. The exact tuned estimator improved in 16 cases, tied in 107 and lost in 21. Its mean difference from the selector was +0.000683 [0.000106, 0.001260]. Finite selection and readout lost on 144 of 144 at the stated budget. Even the favorable policy of skipping a redundant final measurement whenever no interaction was selected yielded 67 ties and 77 losses.

The intervals are descriptive paired Student intervals across dataset means, without adjustments for the many variants, integration uncertainty or repeated family structure. The small difference between exact selection rules merits caution. The main finding is the lack of a reproducible joint advantage.

## 6. Gate verification and runtime

The compiled circuit uses two real amplitude loaders, per-axis Fourier transforms, the scattering pulses, the terminal reflections and the second-register Householder. Each reflection can be implemented by undoing a known loader, phasing zero and reloading. The implementation uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). Adjacent inverse transforms cancel where possible.

An independent interpreter replayed 40 small OpenQASM 2 programs, including the original signed inputs, nonnegative inputs, zero entries, alternative pulse schedules and both measurement bases. It checked amplitudes up to a global phase, clean scratch bits and full joint and decoded probabilities. Maximum probability error was $4.78\times10^{-15}$ or less. The two included 12-wire example programs use 435 and 453 logical gates. Both final joint states have Schmidt rank 16. The purities of one memory are 0.8691 and 0.7957, respectively. The test inputs therefore give genuine entanglement in the ideal circuits.

**No quantum processor was used.** The larger accuracy runs used the ideal circuit laws, including finite measurement noise. The timing experiment used one matched dataset in each of the twelve family and sample-size groups. For each implementation I timed raw rows through 1,024 pointwise density queries. The numbers are medians across cases of five warm, shuffled timings on an Intel Core i9-14900HX with numerical-library threads restricted to one.

| Implementation | Median elapsed time |
|---|---:|
| Half-count pilot | 0.292 ms |
| Classical validation and refit | 0.958 ms |
| Exact classical convolution for the joint AB density | 5.335 ms |
| AB circuit host workflow with zero device latency | 68.910 ms |
| Multiscale circuit host workflow with zero device latency | 69.061 ms |

The host timings include counting rows, generating OpenQASM in memory, decoding every measured pair, constructing the returned density table and answering the queries. Precomputed raw joint outcomes were supplied instantly. Simulation time, device execution, communication, queueing and routing were excluded. The CPU-only cost of decoding and querying after receiving the outcomes was 0.718 ms at the median. The string-generating Python compiler dominates these host measurements. A different compiler can change the ratio. These implementation timings leave any hardware lower bound undetermined. They cover the fixed schedules without the extra validation search.

At the median $65{,}536$ preparations, AB used 4.376 billion logical gate applications and multiscale 4.382 billion. Each controlled phase or Toffoli counts as one instruction before native decomposition. The generic loader emits $\Theta(D)$ gates per preparation. At $L=16D$ shots that costs $\Theta(D^2)$ instructions. More generally an unsmoothed histogram of $L$ outcomes has support at most $L$, so against a uniform target $H^2\ge1-\sqrt{L/D}$ for $L\le D$. This support bound concerns this explicit output convention. Other compressed outputs or smoothing rules can evade it. A sampler for one observation is a different computational deliverable from a normalized, queryable table.

## 7. What the experiment establishes

Recovering every branch solves the discarded-probability problem. It leaves three obstacles. The original pair loses the sign of a centered feature. The root input repairs this, but fixed interactions can amplify weak patterns even with exact measurements. Finally, the complete measured density or a sampler for it has an explicit classical implementation.

A useful next criterion is whether a **coherent change of measurement basis before detection** can give unit linear response to known perturbations while improving Hellinger distance on held-out densities with exact probabilities. Relabeling residual outcomes alone cannot satisfy the first condition in the example above. Any proposed improvement must also be compared to the classical implementation of the same observable.
