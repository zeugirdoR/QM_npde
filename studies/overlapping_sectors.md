# Droplet couplings across overlapping total-momentum sectors

**Conclusion.** The self-dual ignorance score gives an explicit matrix of couplings after the allowed channels, their costs and the data-derived target have been specified. The new interaction can move amplitude between every pair of distinct total-momentum sectors. A 14-wire circuit moves 15.59% of the probability into an initially empty class in an ideal test. Reversing the interaction returns it to zero. All outcomes are counted.

The new estimator improves on the previous single-sector model across two test suites. A simple classical blend using the same information is competitive in Hellinger distance and faster in the measured implementations. The entire quantum output law, including raw joint samples, admits an efficient classical calculation in the grid size. No physical quantum processor was used.

![Accuracy and timing on new observations](sector_results.png)

## 1. What is being learned

For normalized laws, the manuscript *Spacetime From Ignorance* gives $I_{1/2}(p:q)=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$. The same ranking follows from its escort action at $\nu=\beta=1/2$, unit reference and point-model discrepancy $D_x=4(1-\sqrt{p_x})$. For $D$ cells,

$$
\mathcal A'(q)=\sum_x D_x\sqrt{q_x}+2\sum_x(\sqrt{q_x}-1)^2
=(2D-2)+4H^2(p,q).
$$

The derivation below minimizes the first variation of this action plus a penalty for the size of the pulse. The ignorance principle alone does not select the modes, interaction metric, time step, physical reference or target estimator. These are explicit design choices. In particular, the classical host learns the couplings from ordinary independent rows. The quantum registers are prepared from known real amplitudes.

### The pilot and a stable empirical target

The unit cube is divided into $B=2^b$ bins on each of $d$ axes. Set $G=(\mathbb Z_B)^d$, $D=B^d$. The original pilot is the classical square-root Fourier estimator from the previous cross-scale study. It selects among thresholded Fourier counts, thresholded cosine coefficients of square-root counts and histograms, then tests monotone dyadic frequency filters and a noise-fraction rule. It uses a 75/25 split for these decisions and refits on the full sample. Write its normalized root as $s$.

Directly moving toward a noisy held-out histogram performed poorly. We therefore also investigate a target made by omitting each of four disjoint blocks in turn, fitting the **same** pilot on each remaining 75% and averaging the four roots. The blocks are consecutive in the supplied row order, suitable for the independent simulated observations. This is an estimator design choice. For dependent or time-ordered data the splitting strategy needs separate justification.

For the four fitted laws $p_i$, put $b_*=\tfrac14\sum_i\sqrt{p_i}$. The mean self-dual loss, divided by four, is

$$
L(q)=1-\langle b_*,\sqrt{q_\epsilon}\rangle,\qquad
q_\epsilon=(1-\epsilon)q+\epsilon/D,\quad\epsilon=10^{-6}.
$$

The floor is used for differentiation and scoring only. The target uses the same sample as the pilot and is a regularizer, not an independent performance estimate. Population losses below are evaluated on the underlying continuous densities.

A crucial classical competitor follows directly from this objective. With zero floor, including the pilot with weight $1-\lambda$ and the four estimates with total weight $\lambda$ gives, for $0\le\lambda\le1$, the exact Hellinger barycenter

$$
p_{\rm blend}(x)=\frac{[(1-\lambda)s_x+\lambda b_{*,x}]^2}
{\|(1-\lambda)s+\lambda b_*\|^2}.
$$

Cauchy–Schwarz proves this by maximizing the inner product over normalized nonnegative roots. The main comparison gives the circuit and the blend the same five starting fits. The primary pulse strength and blend weight are both $1/4$.

## 2. Derivation of the overlapping couplings

Let $F$ be the unitary Fourier transform with positive exponent. The second register uses the conjugate transform, so encoded pair $i=(k,l)$ represents physical momenta $(k,-l)$ and total momentum $P_i=k-l$ modulo $B$. Each pair has a unique total momentum. The **coupling channels overlap** because a sector can participate in many incoming and outgoing transitions. The sector subspaces themselves are orthogonal.

The zero-pulse pair matrix is $M=vv^\dagger$, $v=Fs$. Two known copies of the pilot are prepared. For a changed pair matrix $Y$, return to positions and apply the second-arm reflection

$$
d_s=\frac{s+e_0}{\|s+e_0\|},\qquad J_s=I-2d_sd_s^T,
\qquad T=F^\dagger Y FJ_s^T.
$$

Record both addresses and use $x=a-b$ coordinatewise modulo $B$. Then

$$
q_x=\sum_b|T_{x+b,b}|^2,\qquad \sum_xq_x=\|T\|_F^2=1.
$$

The zero-pulse matrix is $-s e_0^T$. Therefore only the zero column contributes to the derivative at the origin, even though every column contributes to the finite-pulse result. For a small perturbation $\dot Y$, this column changes by $-F^\dagger\dot Yv$. Define

$$
w_x=\frac{(1-\epsilon)s_x b_{*,x}}{\sqrt{(1-\epsilon)s_x^2+\epsilon/D}},
\quad u=Fw,\quad Z=uv^\dagger.
$$

Differentiating the actual decoded loss gives $\dot L=-\operatorname{Re}\langle Z,\dot Y\rangle_F$. Regard $M,Z$ as vectors in the $D^2$-dimensional pair space. For a skew-Hermitian generator $K$, $\dot Y=KM$. Its descent score is the real Frobenius pairing of $K$ with

$$
G_0=|Z\rangle\langle M|-|M\rangle\langle Z|,\qquad
(G_0)_{(k,l),(i,j)}=(u_k\bar v_i-v_k\bar u_i)\bar v_l v_j,
$$

divided by two. The sign convention is $U(\tau)=e^{\tau K}=e^{-i\tau H}$.

### A weighted optimization with no same-sector term

Choose the symmetric transfer weights

$$
W_{ij}=1-\frac1d\sum_{\alpha=1}^d
\cos\!\left(\frac{2\pi(P_i-P_j)_\alpha}{B}\right).
$$

They vanish exactly for equal total momenta. Every distinct sector pair is eligible. A particular matrix element may vanish because of the data. The weights are the Fourier symbol of a normalized discrete Laplacian and favor larger transfers for a fixed gradient. The implementation below explains the computational reason for this particular metric.

Minimize the linearized loss plus a quadratic control cost,

$$
-\operatorname{Re}\langle Z,KM\rangle
+\frac14\sum_{i,j:W_{ij}>0}\frac{|K_{ij}|^2}{W_{ij}}
$$

over $K^\dagger=-K$ with all forbidden entries fixed at zero. Completing the square entrywise gives

$$
\boxed{K^\star=W\odot G_0,\qquad
\dot L(0)=-\frac12\sum_{ij}W_{ij}|(G_0)_{ij}|^2\le0.}
$$

Equivalently, the same direction maximizes the decrease under a fixed weighted norm, up to normalization. Here the unnormalized version lets a small residual produce a weak pulse. This is a local optimization result. It does not give a global finite-time optimum or a guarantee of improved population risk.

With one excitation in each of two distinguishable Droplet registers, the physical-mode expression is

$$
\boxed{\widehat H=i\sum_{k,l,i,j}
K^\star_{(k,l),(i,j)} A^\dagger_k B^\dagger_{-l} B_{-j} A_i.}
$$

The full index sum already includes the Hermitian reverse transitions. Number in each bank is conserved. The pair can exchange momentum with a programmed spatial reference. A strictly translation-invariant isolated pair would commute with every total-momentum projector and could not realize the requested transfers. The external reference is implicit in the data-dependent gates. We do not derive its microscopic dynamics from ignorance.

An optional variant projects both registers onto nonzero individual frequencies before evaluating the coupling. In the position basis this means subtracting the uniform component of $s$ and $w$ in the generator, keeping their original norms in the generator strength. The prepared pilot and readout are unchanged. The main experiment permits individual zero modes. The distinction matters empirically.

## 3. An implementable gate sequence

Let $S_h$ translate the position address by $h$ and let $\mathcal T_h=S_h\otimes S_h$. In the frequency basis this applies a phase determined by the total momentum. Consequently the projected generator in the position basis is exactly

$$
K^\star_{\rm pos}=L_0-\frac1{2d}
\sum_{\alpha=1}^d\sum_{\sigma=\pm1}
\mathcal T_{\sigma e_\alpha}L_0\mathcal T_{\sigma e_\alpha}^\dagger,
\quad
L_0=(ws^T-sw^T)\otimes ss^T .
$$

This identity enforces the zero same-sector blocks at the generator level. Two successive transfers can return to the original sector, so the finite unitary need not have zero within-sector amplitudes.

Center $w$ by subtracting $(s^Tw)s$ and normalize its residual to $p$. If the residual vanishes the interaction is the identity. Each translated term has the form

$$
L_h=c_h(p_hq_h^T-q_hp_h^T)\otimes r_hr_h^T,
\qquad q_h=r_h=S_hs,\quad p_h=S_hp.
$$

The coefficient is the residual norm for the central term and its negative divided by $2d$ for a neighbor. Here locality concerns the translations used in the decomposition. The vector loaders themselves may be global.

Each term is a two-dimensional real rotation on a subspace controlled by the state of the second register. The hardware construction rotates $r_h$ to the zero address and maps the first-register plane to addresses zero and one with two Householder reflections. A controlled $R_y$ acts there, and the changes of basis are undone. The preparation gates use [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). All temporary bits are erased. The Fourier representation is used in the derivation. Implementing the equivalent position-space terms avoids a separate Fourier circuit.

Neighbor terms and the central term generally do not commute. With $2d$ neighbor terms we apply each neighbor for half a step, the center for a full step, and the neighbors again in reverse order for half a step. This uses $4d+1$ rotations per symmetric slice. We explicitly compare this [product formula](https://arxiv.org/abs/1912.08854) with the exact exponential. Intermediate digital substeps can contain same-sector terms. Only their sum has the exact projected generator.

### Why the circuit remains classically simulable

Let $n=2d+1$. Every update lies in the span of $p_h\otimes r_h$ and $q_h\otimes r_h$, over all $n$ translations. All powers of the generator and all product-formula steps preserve this span plus the initial vector. The measured joint amplitude has the form

$$
T=-s e_0^T+\sum_{h=1}^{n}(a_hp_h+b_hq_h)(J_sr_h)^T.
$$

It has matrix rank at most $2d+2$, independently of the number of slices, for these fixed trained directions. The same reasoning applies to the exact continuous evolution. Form the Gram matrix of the $2n$ product vectors by multiplying the inner products of the two factors. The coefficient equation is affine and can be exponentiated in dimension $2n+1=4d+3$. Each gate step can instead be updated using just two Gram rows. We never need a $D^2$-component state for the estimator.

If $T_{ab}=\sum_{j=1}^r A_j(a)B_j(b)$, write $\check f(x)=f(-x)$. For these real amplitudes, the entire output is

$$q=\sum_{i,j}(A_i A_j)*\check{(B_i B_j)},$$

where $*$ is circular convolution on the original grid. Including construction of the factors, a full table costs $O(d^2D\log D+d^3)$ arithmetic after the pilot fits. Stored factors and streamed FFT batches use $O(dD+d^2)$ working space. $D=B^d$ is still exponential in dimension. This result is efficient relative to an explicit density table and does not establish efficient simulation of arbitrary quantum circuits in their qubit count.

Even the two original addresses can be sampled without rejection. For any prefix set $P$ of second-register addresses store $C_P=\sum_{b\in P} B(b)B(b)^T$. For fixed $a$ the joint probability of that address and the prefix is $A(a)^TC_PA(a)$. Sample the first marginal, then split prefixes according to these masses. Preprocessing the binary tree takes $O(Dr^2)$ time and space. A raw word takes $O(r^2\log D)$ time in the worst case. The supplied sampler does not reject shots or proposals.

### A second test with no preference for particular momentum transfers

The equal-cost variant takes $W_{ij}=\mathbf1_{P_i\ne P_j}$. Its generator is $G_0-\sum_t P_tG_0P_t$ with $P_t$ now the sector projector. The short translation representation above need not hold. The accompanying [equal-cost supplement](uniform.md) derives a separate simulator. The complete table uses $O(D^2\log D)$ work and linear memory. Keeping the $r$ largest same-sector subtractions yields a deterministic approximation. For an edge-normalized angle $\theta$, its distributional error obeys

$$H(q,q_r)\le\frac{|\theta|\,\lambda_{(r+1)}}{\sqrt2\,\kappa}\le\frac{2|\theta|}{r+1}.$$

The symbols and the proof are in the supplement. In the equal-cost comparison the angle is rescaled so that the unnormalized objective and quarter step are the same as above, $\theta=\tfrac14\kappa\|w-(s^Tw)s\|$. We retained 64 blocks on each fresh dataset. This retains the global interaction across all sectors and approximates only the same-sector subtraction. The resulting mean H was 0.17551444 with a deterministic bound of 0.00000684 on the error in that mean. This bound is separate from statistical uncertainty. Even the lower end of this numerical bound exceeds the mean for the classical blend by 0.00000966 on these inputs. No gate time or physical measurement result is claimed for this separate variant.

## 4. Did the sectors actually exchange amplitude?

On a $4\times4$ grid, take two real roots proportional to

$$
s(x,y)\propto[5+3(-1)^x][4+2\cos(\pi y/2)],\qquad
b_*(x,y)\propto[5+4\cos(\pi x/2)][5+3(-1)^y].
$$

The pilot has period two in $x$, so its Fourier support has even first momentum. Initially the first component of total momentum is even with certainty. For this diagnostic, transform both registers to their encoded momenta immediately after the interaction, omitting the position readout and its reflection. Average the single bit $c[0]\oplus c[4]$ over **every** shot. It is one for odd first-component total momentum.

| OpenQASM 2 circuit | Two successive symmetric pulses | Ideal probability of odd total momentum |
|---|---|---:|
| sector_transfer.qasm | $+1/2,+1/2$ | 0.155868 |
| sector_echo.qasm | $+1/2,-1/2$ | 0.000000 |

Each program uses 14 wires and 6,352 logical gates before transpilation. The second Schmidt coefficient in the active case is 0.12556, confirming entanglement in the ideal pure-state calculation. The measured odd fraction alone is a test of transfer, not an entanglement witness. The echo is exact for this symmetric sequence. On hardware, preserve its pulse boundary and check the compiled schedules so an optimizer cannot simply remove the inverse gates. Leakage and readout errors would require independent calibration.

Two further programs use the density readout at $\tau=+1,-1$. The mean $\cos[\pi(a_1-b_1)/2]$ changes from $+0.524976$ to $-0.104352$. Both use 3,275 gates. These high-contrast constructed inputs test the mechanism. For an actual fit from 2,048 simulated mixture observations, **sector_density.qasm** uses 14 wires and 3,551 gates. Its ideal decoded probabilities agree with the compressed simulator within $1.18\times10^{-15}$ per cell. The example also returns a complete histogram from 524,288 simulated raw outcomes.

### Independent numerical checks

| Check | Result |
|---|---|
| 24 dense Fourier projections against translated generators | Maximum entry error $9.75\times10^{-17}$ or smaller |
| Analytic loss derivative against central differences | Maximum error $1.65\times10^{-11}$ |
| Dense exponential against compressed continuous evolution | Maximum amplitude error $4.45\times10^{-16}$ |
| Symmetric sequences at strength 0.4 with 1, 2 and 4 slices | Maximum state errors $9.29\times10^{-4},2.32\times10^{-4},5.79\times10^{-5}$ |
| Changing the order of unsymmetrized learned rotations | Total variation change up to 0.00815 |
| 135 serialized gate programs plus six learned programs | Maximum probability error below $4.34\times10^{-15}$, scratch bits clean |
| 108 dense checks of the rejection-free joint sampler | Maximum probability error below $4.45\times10^{-16}$ |

The tests exercise noncommuting gates and compare independent calculations of the same physical law. They are classical simulations of ideal gates. No hardware timing or noise result is inferred from them.

## 5. Hellinger accuracy on multivariate samples

We used six synthetic continuous laws, a curved 2D ridge, a periodic 4D chain, a 4D beta mixture, a 6D interaction with every proper marginal uniform, a 3D block density and a nonlinear 4D conditional beta model. The grid contains 256 cells for the ridge and 4,096 otherwise. Each family has 24 datasets at each of 4,096 and 65,536 observations. There are 288 main datasets from the previous benchmark and 288 with fresh, disjoint seeds. Another 48 per suite test two harmonics of $u=x_4-x_1-x_2-x_3$, with density $1+0.52\cos(2\pi u)+0.40\cos(4\pi u)$. The 672 records include 336 reused inputs. Fresh observations test the same designed families, so the results cannot be generalized to arbitrary unknown densities.

For a normalized cell law $q$, the continuous density is $Dq_x$ on cell $C_x$. We score ordinary Hellinger distance, averaging $H$ across datasets,

$$
H(f,\hat f)=\sqrt{1-\sum_x\sqrt{q_x}\sqrt D\int_{C_x}\sqrt{f(z)}\,dz}.
$$

The integral uses the exact block formula, a Fourier calculation checked at two truncations for the joint and two-harmonic laws, or eight scrambled Sobol rules of $2^{19}$ points each. The estimated integration standard error for the main fresh circuit-minus-pilot difference was $4.32\times10^{-8}$. Both estimators use the same grid. The continuous loss includes discretization error. Hellinger distance is invariant under a common invertible change of variables, while rebinning after a change of variables can change the estimator.

### Main results on 288 fresh datasets

| Method | Mean H, lower is better |
|---|---:|
| Original classical Fourier pilot | 0.17565240 |
| Previous single-sector circuit | 0.17558757 |
| New transfer rule with raw held-out histogram and refit | 0.20278852 |
| Normalized mean of four subset roots alone | 0.17663553 |
| **Classical weighted root blend** | **0.17549794** |
| Single-register rotation from the same score | 0.17551478 |
| Classical normalized first-order update | 0.17550717 |
| Continuous intersector Hamiltonian | 0.17550474 |
| **Symmetric circuit, exact probabilities** | **0.17550474** |
| Circuit with both individual frequencies required to be nonzero | 0.17563426 |
| Reversed circuit | 0.17590042 |

The following paired differences are in millionths of H. Negative values favor the circuit. Intervals are nominal 95% paired intervals using equal weighting of the twelve family-size strata, within-stratum variances and Welch–Satterthwaite degrees of freedom. They describe sampling uncertainty conditional on this suite. They exclude integration and hardware errors and have no adjustment for model search or multiple comparisons.

| Exact circuit minus comparator | Difference | 95% interval |
|---|---:|---:|
| Original pilot | −147.66 | [−196.88, −98.44] |
| Previous single-sector circuit | −82.83 | [−131.04, −34.62] |
| Prior single-sector rule retrained on the same four-root target | −92.03 | [−139.83, −44.24] |
| Classical weighted blend | +6.80 | [−26.29, +39.88] |
| Single-register rotation | −10.04 | [−42.39, +22.31] |
| Classical first-order update | −2.43 | [−2.83, −2.03] |

The circuit improves on the pilot in 189 of 288 cases. Its fitted ignorance score decreases in all 288. The mean distance between the exact continuous and gate laws is only $2.68\times10^{-8}$. Thus the statistical comparison is insensitive to the product approximation here.

**What accounts for the improvement?** Holding the target fixed, the previous normalized single-sector rule gives 0.17559677. It restricts both individual frequencies to nonzero values. Imposing that restriction on the new rule reverses their ranking. The restricted new circuit is worse by 37.49 millionths [29.72, 45.25]. The two generators also have different normalizations and eligible edges. These comparisons support the broader model but do not isolate sector overlap as the cause. With the same four-root target, removing the intersector mask altogether gives an unentangled single-register rotation statistically competitive with the circuit.

On the fresh inputs, the measured second address was nonzero with mean probability $1.94\times10^{-6}$. A separate classical diagnostic computes and normalizes just the zero column algebraically, yielding 0.17550715. No shot was removed from any circuit estimate. The small gain over this diagnostic is measurable, though the full classical blend remains competitive.

On the reused 288 datasets, the exact circuit and blend gave 0.17576825 and 0.17572297. Their paired difference was +45.28 millionths [3.64, 86.92]. On the separate 48 fresh two-harmonic problems the difference was −4.66 millionths [−41.27, 31.95]. In an exploratory sweep, choosing one strength for each method by its mean true loss on the reused suite selected 0.5 for the circuit and 0.25 for the blend. Applied unchanged to the fresh suite these gave 0.17548846 and 0.17549794, a difference of −9.49 millionths [−42.84, 23.87]. The sweep used synthetic truth for development and supplies no deployable tuning oracle.

### Finite measurement budgets

For every dataset and shot budget we simulated six independent full multinomial histograms from the ideal circuit law. We averaged their six losses within the dataset. Each reported budget is for one run. No smoothing or removal of rare outcomes was used.

| Total shots divided by cell count | Mean H on fresh datasets |
|---:|---:|
| 16 | 0.20841998 |
| 1,024 | 0.17639974 |
| 8,192 | 0.17562836 |
| 32,768 | 0.17553813 |
| 131,072 | 0.17551443 |
| Exact probabilities | 0.17550474 |

At 32,768 shots per cell, the measured estimator loses to the blend on 188 of 288 datasets. The mean difference is +40.19 millionths [7.20, 73.17]. At 131,072 shots per cell the interval includes zero. These are empirical budgets for this histogram decoder. They are not a lower bound for other measurement protocols.

## 6. Runtime and resource accounting

The timed task starts with an array of observations and ends with 1,024 evaluated density queries. We used the first fresh case in each of twelve strata, Python 3.12.3 on an Intel Core i9-14900HX, and single-threaded numerical libraries. The numbers are medians across cases of within-case medians, with five timed repetitions after warmup except for one complete OpenQASM serialization per case.

| Implementation | Median time |
|---|---:|
| Original pilot | 1.674 ms |
| Classical weighted blend | 8.198 ms |
| Exact CPU simulation of the symmetric circuit | 12.068 ms |
| Circuit host given free compilation and instant counts | 8.524 ms |
| Circuit host including OpenQASM serialization, instant counts | 1,572.932 ms |

Both host pathways receive a complete precomputed histogram immediately. They include learning the interaction and evaluating the final queries. They omit sampling, device communication, physical gate execution, aggregation of raw measurements and queue delays. Free compilation was faster than the blend in 3 of 12 cases. The host that emitted the full program was faster in none. Serialization cost depends on implementation. These measurements establish no universal lower bound on a future processor.

At 32,768 shots per cell the median program has 46 wires, 1,429,727 logical gates per preparation and 134,217,728 shots, or $1.92\times10^{14}$ logical gates over repeated preparations. Counts are before physical routing or decomposition into a native gate set. A separate CPU test with existing factors on a 4,096-cell mixture constructed the joint sampler and returned 65,536 raw pairs in a median 5.21 ms.

## 7. Implication for the research program

The measurable effect is real in the ideal model. It is compatible with a short classical computation. The main constraint is the small number of independent translated product directions in the learned score. More slices of the same trained Hamiltonian cannot change that span. Even the equal-cost complete graph admits a different efficient approximation. These results rule out simulation resistance for these constructions at the cost scale of an explicit grid, while leaving other training laws and output models open.

A stronger future test would require a learned interaction whose effective directions grow during training, a readout using all outcomes, and a comparison against the corresponding classical update with identical observations and output access. The first falsification check is whether the **measured law** still has a compact classical representation. Gate noncommutation and transfer alone cannot answer that question.
