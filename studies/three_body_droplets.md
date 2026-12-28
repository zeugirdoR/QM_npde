# Three-body Droplet interactions from Hellinger ignorance

**Result.** The constrained gradient has an irreducible three-register component. It can create pure states entangled across every split. A three-qubit correlation separates its linear response from the response of every sum of one- and two-register generators at the same product input. Nevertheless, the fitted density and full joint measurement law have efficient classical algorithms in the explicit grid size. On 576 new datasets the three-body estimator had higher mean Hellinger distance than the earlier classical gradient estimator.

The experiment uses classical preprocessing once, before the first gate. During the interaction each register responds to the other two through quantum controls. The learned operator is held fixed, with all three states free to evolve. There is no state tomography, intermediate measurement, feedback of observed results or postselection. All predictions and gate checks are ideal simulations. No quantum processor was used.

![Correlation signal and change in Hellinger distance](three_body_results.png)

## 1. Derivation

### Observable and starting state

Use the manuscript *Spacetime From Ignorance* and its self-dual normalization $I_{1/2}(p:q)=2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$. On a periodic grid of $D=B^d$ cells prepare $\psi_0=s\otimes s\otimes s$ in distinguishable registers A, B and C. Here $s$ is the normalized nonnegative square root of a fitted pilot. It is known from ordinary observations, so three independent preparations require no cloning of an unknown state.

We use the average of the three position marginals. For $x$ a cell and $\rho$ the joint density matrix,

$$
\Pi_x=\tfrac13\sum_{a=A,B,C}(|x\rangle\langle x|)_a,\quad
q_x=\operatorname{Tr}(\Pi_x\rho),\quad
L=3\left[1-\sum_x b_x\sqrt{(1-\epsilon)q_x+\epsilon/D}\right].
$$

The factor 3 fixes pulse units. The slope floor $\epsilon=10^{-6}$ handles empty cells. The empirical target root $b$ is defined in section 5. The final evaluation uses unfloored Hellinger distance. Averaging marginals gives all three arms equal weight and changes the previous pair-difference readout. The choice of observable, target, generator metric, translation frames and pulse strength is additional model design. Ignorance by itself does not uniquely specify a physical Hamiltonian.

For any joint state, define $\mathcal D_\rho=3\sum_x (1-\epsilon)b_x\Pi_x/\sqrt{(1-\epsilon)q_x+\epsilon/D}$. Under $\dot\rho=[K,\rho]$ with $K^\dagger=-K$,

$$
\dot L=-\tfrac12\operatorname{Re}\langle [\mathcal D_\rho,\rho],K\rangle_F.
$$

At the product input write

$$
w_x=\frac{(1-\epsilon)s_x b_x}{\sqrt{(1-\epsilon)s_x^2+\epsilon/D}},
\quad P=ss^T,\quad L_s=ws^T-sw^T.
$$

The unconstrained skew gradient $G=[\mathcal D_{\rho_0},\rho_0]$ is the sum of $L_s\otimes P\otimes P$ and its two cyclic permutations.

### Removing every lower-body term

For one register let $\mathcal C(X)=X-\operatorname{Tr}(X)I/D$. This orthogonally removes the identity component of an operator. Applying $\mathcal C$ to each local operator factor gives $\mathcal P_3=\mathcal C^{\otimes3}$. With $Q=P-I/D$ the connected gradient is

$$
G_3=\mathcal P_3G
=L_s\otimes Q\otimes Q+Q\otimes L_s\otimes Q+Q\otimes Q\otimes L_s.
$$

Each single-register partial trace of $G_3$ vanishes. Consequently it is Hilbert–Schmidt orthogonal to any operator containing an identity on at least one register, including any sum of at-most-two-body terms. A nonzero $G_3$ is irreducibly three-body in this register decomposition. Its compilation can still use elementary one- and two-qubit gates.

### Relative translations and the optimum

For an unordered pair of registers $(a,b)$ and each signed unit step $h=\pm e_j$, translate $a$ by $h$, $b$ by $-h$ and leave the third register fixed. Let this product of translations be $T_{ab,h}$. The control metric uses

$$
\mathcal M(X)=X-\frac1{6d}\sum_{a<b}\sum_{h=\pm e_j}T_{ab,h}XT_{ab,h}^\dagger .
$$

This introduces relative motion between the registers. In momentum coordinates, for incoming and outgoing triples differing by $\Delta k$, each matrix entry is multiplied by

$$
W=1-\frac1{3d}\sum_{a<b}\sum_j\cos\!\left[\frac{2\pi}{B}(\Delta k_{a,j}-\Delta k_{b,j})\right]\ge0.
$$

The mask suppresses changes that leave all relative momenta unchanged. No conservation of total momentum is imposed. Since $\mathcal M$ is a sum of local conjugations, it commutes with $\mathcal P_3$. Forbid entries with $W=0$, restrict to connected skew generators, and minimize $\dot L+\frac14\sum_{W_{ij}>0}|K_{ij}|^2/W_{ij}$. Completing the square on this subspace gives

$$
\boxed{K_3=\mathcal M(G_3),\qquad H_3=iK_3,\qquad
\dot L(0)=-\tfrac12\langle G_3,\mathcal M(G_3)\rangle_F\le0.}
$$

For a general joint input the same projection gives $\mathcal M\mathcal P_3[\mathcal D_\rho,\rho]$. The tested circuit learns the coupling at the input. It does not assume free access to that nonlinear expression at each later instant. The sign guarantee concerns the initial empirical derivative. A finite pulse and population risk both require testing.

## 2. Coherent gate implementation

Let $p$ be the normalized component of $w$ perpendicular to $s$, with length $\nu$. For $\nu=0$ there is no pulse. At a translated frame an individual factor is

$$
\exp\left[\theta (pq^T-qp^T)_a\otimes
(uu^T-I/D)_b\otimes(vv^T-I/D)_c\right]
$$

with $p,q$ the shifted plane directions, and $u,v$ the respective shifted pilot roots of the other two registers. Here $q$ in the plane denotes a unit vector, distinct from the measured law. The other arms control the rotation coherently and become active arms in subsequent pulses. The sign and strength include $\nu$ and the frame weight. The finite circuit applies a symmetric forward and reverse product with the middle rotation combined, giving $2[3(1+6d)]-1$ rotations per slice. The sequence is specified in **triad.py**. Only the generator of the sum is exactly the masked optimum. The product formula has a finite splitting error.

In a basis sending $u,v$ to zero, the four commuting components of the conditional angle have coefficients $1,-1/D,-1/D,1/D^2$. Apply a rotation controlled on both zero addresses, one for each single zero address and an unconditional rotation in the active plane. Undo the basis changes. All temporary work bits return to zero. The implementation uses [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010) for the real loaders and a [symmetric product formula](https://arxiv.org/abs/1912.08854) for the noncommuting sum. Known input loading and all inverse operations are included in the gate inventories.

### Verification

* Eighteen small dense checks included arbitrary complex perturbations. The three partial traces were below $1.95\times10^{-16}$ in maximum entry. The momentum mask agreed within $6.68\times10^{-16}$. The finite-difference derivative error was below $1.61\times10^{-10}$. The quadratic optimum identity agreed within $2.06\times10^{-15}$.
* Fifty-four independent dense versus compressed propagations agreed within $2.11\times10^{-15}$ per amplitude. Forty-seven separate serialized gate programs passed the compiler tests, with maximum marginal error below $3.12\times10^{-15}$.
* On the $2\times 2$ diagnostic, $s\propto(7,2,5,1)$ and $b\propto(2,4,1,8)$. At strength 1 the three one-versus-rest purities were 0.83655, 0.83579 and 0.83447. All are below one. For this ideal pure state that certifies [genuine tripartite entanglement](https://www.gtoth.eu/Publications/PhysRep09.pdf#page=24). The same test on a noisy mixed state would be insufficient. The commutator norm of the first two generator components was 0.33115. State errors against the exact exponential at 1, 2, 4 and 8 slices were 0.02191, 0.00552, 0.00138 and 0.000346.
* **three_fit.qasm** is a learned ten-qubit example from 128 checkerboard observations. Its 10,423 logical gates produced ideal cell masses $[0.417978,0.062420,0.055065,0.464537]$. All 393,216 address readings from 131,072 simulated triples were pooled. The maximum error between the independently simulated joint circuit and compressed joint law was $2.64\times10^{-15}$.

## 3. How to isolate a three-body effect with three qubits

### Match every first-order marginal response

A weak comparison would remove both control arms completely. A stronger one replaces each control product $Q_u\otimes Q_v$ with

$$
\mu_v Q_u\otimes I+\mu_u I\otimes Q_v-\mu_u\mu_v I\otimes I,
\qquad \mu_u=\langle s|Q_u|s\rangle.
$$

Including the active factor leaves only one- and two-register terms. The omitted factor is $(Q_u-\mu_u I)\otimes(Q_v-\mu_v I)$. Each factor sends $s$ into its orthogonal complement, as does the real skew active operator. Thus $(K_3-K_{\le2})\psi_0$ is orthogonal to $s$ on **every** register. Tracing any register out kills the first-order difference in the density matrix. All one- and two-register reduced derivatives match. The first-order information distinguishing the two generators is a three-register correlation.

### A minimal experiment

Use one qubit per Droplet, $s=(\cos(\pi/8),\sin(\pi/8))$ and $b=(0,1)$. These are constructed diagnostic inputs. For this case $L_s=-icY$ with $c=0.92387749$ including the floor. The relative mask gives the Pauli expansion

$$
H_3=\frac c6\sum_{a=A,B,C}Y_a(X_bX_c+X_bZ_c+Z_bX_c),
$$

where $b,c$ in the Pauli subscripts denote the other two arms. Each term acts on all three qubits. This version uses a symmetric product of the nine Pauli terms and needs no scratch qubits. It is a separate splitting of the same generator. **witness.py** independently checks the Pauli expansion, serialized gates and signs against direct matrices.

Measure $Z$ on every qubit. With bit $n_i$ assign $z_i=(-1)^{n_i}$ and form

$$
F=\prod_{i=1}^3(z_i-1/\sqrt2),\qquad
S(t)=\frac{\overline F(+t)-\overline F(-t)}{2t}.
$$

All eight outcomes are used. Each factor has zero initial mean. For any one- or two-body Hamiltonian the untouched arm contributes its zero mean in the initial commutator with $F$. The slope at zero therefore vanishes. For the connected interaction it is $c/(4\sqrt2)=0.16332001$. This argument requires the specified product preparation and a differentiable family through the identity. Two-body dynamics can generate a nonzero signal at finite time.

| Pulse magnitude | Three-body slope | Matched control slope | Ideal standard error of difference |
|---:|---:|---:|---:|
| 1/4 | 0.16272 | 0.01902 | 0.01640 |
| 1/8 | 0.16318 | 0.00482 | 0.02948 |
| 1/16 | 0.16328 | 0.00121 | 0.05718 |

The last column assumes 10,000 independent shots per sign and circuit. For $t=1/4$ the difference is 0.14369. The three-body program uses 202 logical gates, including 68 CNOTs. The control uses 218 logical gates, including 46 CNOTs. On hardware, interleave signs and controls, calibrate the initial product means, inspect native circuits, test zero angle and estimate the intercept of $S(t)$ versus $t^2$. Unequal noise, imperfect centering or unwanted initial correlations can imitate a slope. This test concerns the effective generator. It cannot establish an elementary three-body force, quantum computational advantage or a unique physical origin for the interaction.

## 4. Why exact classical simulation survives

The stress circuit escapes a natural three-register extension of the earlier simultaneous-translation span. On the four-cell test at strength 1 the amplitude residual outside all common translates of $s^{\otimes3}$ and the three single-$b$ substitutions has norm 0.12008. A more general restriction remains.

Define the local space

$$
\mathcal V=\operatorname{span}\{S_hs,S_hw:\ h=0,\pm e_1,\ldots,\pm e_d\},
\qquad r=\dim\mathcal V\le \min(D,4d+2).
$$

Every active plane and every control projector uses vectors in $\mathcal V$. Identity terms preserve it. Hence each pulse, every product of pulses from this dictionary and the exact exponential of their sum preserve $\mathcal V^{\otimes3}$. This argument applies for any number of slices with the same learned directions. It need not hold for an arbitrary circuit that constructs new local directions throughout its evolution.

Take an orthonormal basis $U$ containing the span. The amplitude is exactly

$$
\psi_{abc}=\sum_{ijk}Y_{ijk}U_{ai}U_{bj}U_{ck}.
$$

The code uses a thin QR factorization, which can retain extra columns when some directions coincide. For six dimensions the core has at most $26^3=17,576$ real entries, even on the 4,096-cell grid where the full joint tensor would contain 68,719,476,736 amplitudes. The reported density follows from the three small reduced matrices $Y_{(a)}Y_{(a)}^T$ by taking the diagonal after lifting each with $U$.

The classical cost after the input fits is $O(Dr^2+Nr^3+r^4)$ for $N$ logical plane pulses. Each rotation contracts the core into its two active components and applies four commuting projector blocks. Storage is $O(Dr+r^3)$ for the core, basis and final law. At fixed slices $N=O(d)$. The exponential dependence of $D=B^d$ on dimension remains. The comparison is to the explicit density grid and known amplitude loaders, not to arbitrary circuits specified by a polynomial in their qubit count.

**Raw outcomes are also accessible.** To sample $(a,b,c)$, first sample $a$ from the first marginal. Contract its basis row to obtain $V_a=\sum_i U_{ai}Y_{i::}$. For a prefix set $P$ store $G_P=\sum_{b\in P}U_{b:}^TU_{b:}$. The joint probability for the chosen $a$ and a prefix of $b$ is $\operatorname{Tr}(G_P V_a V_a^T)$. With $b$ fixed, the third address uses the vector $V_a^TU_{b:}^T$ and the same prefix tree. Each draw costs $O(r^3+r^2\log D)$ after preprocessing. No proposals or shots are rejected. Ninety-two small dense comparisons reproduced probabilities within $5.00\times10^{-16}$. From existing factors, 4,096 triples including sampler setup took median 41.8 ms for a 4D mixture and 96.6 ms for a 6D joint law.

## 5. Accuracy from ordinary multivariate observations

### Inputs and comparison design

The full-data root $s$ is the earlier Fourier and histogram pilot. It selects among thresholded Fourier counts, cosine coefficients of square-root counts and histograms, checks dyadic filters using a 75/25 split and refits on all observations. Four further fits omit each of four consecutive quarters of the independent observations in turn. Their mean root is $b_*$ and $b=b_*/\|b_*\|$. The same five fits enter the principal comparisons. The true population density is used for scoring and development only.

A previous set of 576 datasets was used to choose one strength per method from $0.125,0.25,0.375,0.5,0.625,0.75,1$. The three-body, corresponding single-gradient, local exponential and earlier classical gradient estimators all selected 0.375. The normalized square of $(1-\lambda)s+\lambda b_*$, the classical Hellinger barycenter, selected 0.25. The previous two-register controls used their earlier strengths. These choices were held fixed on **576 new independent datasets**.

There were 48 new datasets per family and size at 4,096 and 65,536 observations. The suite includes a 2D curved ridge, a 4D periodic chain, a 4D beta mixture, a 6D high-order interaction with uniform proper marginals, a 3D block law and a nonlinear conditional 4D beta model. The first grid has 256 cells and the others 4,096. A cell mass $q_i$ gives continuous density $Dq_i$ on cell $C_i$. We score

$$
h(q)=H(f,\hat f)=\sqrt{1-\sum_i a_i\sqrt{q_i}},\qquad
a_i=\sqrt D\int_{C_i}\sqrt{f(x)}\,dx.
$$

The block integrals are exact. The high-order periodic law uses a Fourier calculation checked at two truncation levels. Other weights use eight scrambled Sobol integrations of $2^{19}$ points. The estimated numerical integration standard error of the three-body minus prior-gradient difference was $3.63\times10^{-9}$. This scores Hellinger distance itself and includes grid approximation error. The estimator still depends on the coordinate grid.

### What does the interaction add?

The three-body initial-gradient control keeps just the normalized square of $s+\tau v$, where $v$ is the first-order root velocity. For each frame, write $q_a$ for its shifted pilot on arm $a$, $L_a$ for its shifted plane generator and $\mu_a=|\langle q_a,s\rangle|^2-1/D$. Then $v=\sum_{\rm frames}w_{\rm frame}\mu_B\mu_C L_A s$. Symmetry makes the other two velocities identical. The fixed product control replaces both quantum controls with their initial expectations at every pulse. The updating product control recomputes those expectations from three evolving unentangled vectors. The matched two-body control retains all one- and two-register responses to first order as derived above.

The earlier **classical gradient** is a distinct method. With $s_h=S_hs$, $b_h=S_hb$, $c_h=s_h^Ts$, $d_h=b_h^Ts$, weights $w_0=1$, $w_{\pm e_j}=-1/(2d)$, it returns the normalized square of

$$s+0.375(s^Tb)\sum_h w_h(c_h^3 b_h-d_hc_h^2 s_h).$$

All comparisons use paired mean Hellinger differences. Intervals are nominal 95% intervals using equal weights on the twelve family-size strata, within-stratum variances and Welch–Satterthwaite degrees of freedom. They omit model-search multiplicity, quadrature error and hardware noise. A negative difference favors the three-body model.

| Method | Mean H | Three-body minus method in millionths of H, with interval |
|---|---:|---:|
| Starting pilot | 0.17588012 | −115.25 [−152.29, −78.21] |
| Initial gradient of this three-body model | 0.17576819 | −3.32 [−3.62, −3.02] |
| Fixed product control | 0.17576821 | −3.34 [−3.64, −3.04] |
| Updating product control | 0.17576805 | −3.18 [−3.47, −2.90] |
| Matched two-body control | 0.17576497 | −0.101 [−0.123, −0.079] |
| **Three-body circuit, exact probabilities** | **0.17576487** | — |
| Classical root blend | 0.17570617 | +58.70 [39.17, 78.23] |
| **Earlier classical gradient** | **0.17569708** | **+67.79 [55.23, 80.34]** |
| Earlier two-register refreshed circuit | 0.17569640 | +68.46 [49.21, 87.72] |
| Earlier frozen circuit evaluated on CPU | 0.17569511 | +69.76 [57.23, 82.29] |

The three-body estimator beat its starting pilot in 384 cases and the earlier classical gradient in 153. It improved its empirical score on all 576 cases to numerical precision. The smallest single-cut impurity exceeded $10^{-12}$ on 574. Median smallest impurity was only $7.52\times10^{-7}$. The high-contrast diagnostic amplifies the effect relative to most fitted cases. Two symmetric slices in place of one changed the mean H by only $6.76\times10^{-9}$. The three-body result beat the previous gradient on the block family, but lost on average across the suite. The tiny advantage over the derivative-matched control cannot support a claim of quantum computational advantage.

### Shots and the effect of pooling

The pooled estimator adds all three observed addresses from each shot to a histogram and divides by three times the shot count. In a separate exact raw-sampling test at 4,096 whole shots per fit, repeated three times per dataset, this gave mean H 0.271216. Using only one uniformly preassigned register per shot gave 0.379705. No trial was filtered by its value.

To test much larger budgets with an exactly multinomial law, we also used one arm selected uniformly and independently for each shot, before seeing the outcome. All trials count. The means below average six ideal multinomial runs per dataset. These values apply to that single-address protocol. The three observations in a pooled shot must not be treated as three independent trials.

| Total shots divided by D | Mean H |
|---:|---:|
| 16 | 0.20872947 |
| 1,024 | 0.17667290 |
| 8,192 | 0.17588949 |
| 32,768 | 0.17579846 |
| 131,072 | 0.17577470 |

For the preferred **pooled** histogram, the [shot-bound derivation](three_body_shots.md) proves a stronger result on this fixed benchmark. Its average expected H cannot drop below the mean exact-law H for any common positive integer shot count or any common positive integer shots-per-cell ratio. The proof allows arbitrary correlation among the three outcomes of each shot. It assumes independent preparations across shots and the raw histogram decoder. It makes no claim about other learners, more informative measurements, smoothing, data-specific budgets or a minimax bound.

## 6. Runtime and resources

From an array of independent observations through 1,024 evaluated queries, we timed one new case from each of the twelve strata. The numbers are medians across cases of five-trial medians after warmup in randomized method order. Hardware was an Intel Core i9-14900HX with single-threaded numerical libraries and Python 3.12.3.

| Method | Median ms |
|---|---:|
| Pilot | 1.62 |
| Classical blend | 7.66 |
| Earlier classical gradient | 7.85 |
| Initial gradient of the three-body method | 7.90 |
| Exact CPU simulation of three-body circuit | 14.04 |
| Circuit host, free compilation and instant counts | 7.80 |
| Circuit host building reusable program blocks, instant counts | 124.00 |

Both host pathways include the initial statistical fits and queries. They receive a complete ready-to-use single-address histogram instantly. They exclude physical execution, transfer, decoding raw words, native compilation, queueing and device noise. The 0.05 ms difference between the cost-free scenario and the earlier gradient does not establish a physical speed advantage. The pathway that built the program was slower in all twelve cases.

The median program had 70 wires and 12.46 million logical gates per preparation. At 32,768 shots per cell the median was 134,217,728 shots and $1.67\times10^{15}$ logical gate applications per fit before native transpilation. These are counts for this implementation. A direct multinomial draw produced the large-budget simulation records. It did not execute that many physical or state-vector circuits.

## 7. Interpretation

The three-body effect is identifiable in the joint measurement. The density learner keeps only one-register marginals, which the matched lower-body model reproduces through first order. A future study could use a different loss or decoder that directly exploits the joint correlation. That change alone cannot produce a separation here because the conditional sampler already reproduces every raw triple. For this family a stronger design would also have to escape the small span of local directions while keeping loading and measurement costs manageable.
