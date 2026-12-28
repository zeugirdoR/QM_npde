# Three-body Droplet inference with growing local subspaces

**The circuit learns a signal, but the classical estimator wins overall.** On 576 new datasets the ideal two-pass circuit lowered mean Hellinger distance by 0.0000291 relative to its starting pilot. It lost 0.0001851 against a classical gradient using the same pilot fits. In a separate stress test every register had effective rank above 16,350, yet a classical simulator needed only 16 MiB for the state. A bound on the raw histogram shows that increasing the number of shots cannot reverse the aggregate accuracy result in expectation.

Every numerical quantum result here comes from an ideal simulation. The circuits use fixed gates learned before execution, final measurements only, and every outcome. No physical quantum processor was used. The statistical inputs are ordinary classical observations. The model does require classical fitting and angle compilation.

![Paired comparisons with a classical estimator and a dephased circuit](correlation_results.png)

## 1. Statistical objective and growing spaces

Use the self-dual normalization from the previous Droplet derivations,

$$
I_{1/2}(p,q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q),\qquad
H^2(p,q)=1-\sum_x\sqrt{p_xq_x}.
$$

The ignorance functional specifies the target geometry. I chose the binary grid, interaction graph, control metric, data estimates and time schedule. They are engineering assumptions. The minimization below determines the optimal directions once those choices have been made.

On the unit cube, divide each of $d$ coordinates into $2^b$ bins. Each cell has an $m=db$ bit address, $D=2^m$, with the first coordinate in the low bits. The returned density is $Dq_x$ on cell $x$. Here $W_{xk}=D^{-1/2}(-1)^{x\cdot k}$ is the orthogonal Walsh transform, with inner products of bits modulo two. All additions of addresses below are XOR, denoted $\oplus$.

Let $s$ be the unit nonnegative root of a full-data pilot. Let $b_*$ be the mean of four root fits, each omitting a different quarter of the data, and let $b_0=b_*/\|b_*\|$. These fits overlap. They provide a data-dependent regularization target, not independent validation against truth. The normalized mean minimizes the sum of the four squared Hellinger distances, by maximizing its scalar product with $b_*$. The pilot uses a fixed train/validation split to select among thresholded Fourier, cosine, dyadic and empirical estimates, then among root smoothing rules, followed by refitting. See **model.py**, **fast_control.py** and **sectors.py**.

### A nested Hellinger solution

Write $c=Ws$. Reveal the most significant bit of each coordinate first, then its next bit, cycling through the coordinates. Let $V_j$ contain the $2^j$ Walsh labels supported on the first $j$ revealed bits, and let $P_j$ be the corresponding diagonal projection. Within the roots constant on those dyadic cells the pilot ignorance minimizer is

$$
s_j=W c_j,\qquad c_j=P_j c/\|P_j c\|.
$$

Indeed, $W P_jW s$ is a block average of $s$, hence nonnegative. Cauchy–Schwarz gives the optimum after normalization. Lift a label to $|k,k,k\rangle$ and denote this isometry by $E_0$. With $n_j=\|(P_j-P_{j-1})c\|$, $d_j=(P_j-P_{j-1})c/n_j$, use

$$
K_j=E_0(|d_j\rangle\langle c_{j-1}|-|c_{j-1}\rangle\langle d_j|)E_0^\dagger,\qquad
\alpha_j=\operatorname{atan2}(n_j,\|P_{j-1}c\|).
$$

Skip a zero increment. The two directions have disjoint support. Thus $e^{\alpha_j K_j}$ maps the previous solution to the next, with every nonzero transition changing all three registers. Each one-register partial trace of $K_j$ vanishes. The local Schmidt ranks at level $j$ equal the number of occupied labels, generically $2^j$. This part prepares a known pilot in a sequence of optimal spaces. Its cost belongs in the comparison.

**ladder.py** implements the nested planes. It undoes the equal-label encoding, maps the two directions to the reference pair, turns that pair, and restores the basis and encoding. The gate extension outside the occupied space need only agree on the prepared input. The compact compiler prepares the same final signed vector directly. Neither version assumes a free state loader.

## 2. A correlation observable that uses all three arms

Introduce $\ell=\lfloor m/2\rfloor$ reused offset bits, $R=2^\ell$, with $r$ embedded in the low bits of a word. Let $S$ rotate an $m$-bit word one step to the left, cyclically. The active physical basis and initial amplitudes are

$$
|k,r\rangle_E=|k,\ k\oplus r,\ k\oplus Sr\rangle,\qquad
C_{rk}=h_rc_k,\qquad h=(\sqrt{1-p},\sqrt p)^{\otimes\ell},\quad p=1/4.
$$

After the interactions apply a Hadamard to every qubit. Measure the three words $A,B,C'$ and return $x=A\oplus B\oplus C'$. Write $v$ for the low $\ell$ bits of $B\oplus S^TC'$. For any final amplitude matrix $C$, the full law and decoded mass are

$$
\Pr(A,B,C')=\frac{R}{D^2}\left|(W_R C W)_{v x}\right|^2,\qquad
\boxed{q_x=\sum_r |(C W)_{rx}|^2}.
$$

To see this, the binary phase in each measurement amplitude is $k\cdot x+r\cdot v$. Each $(v,x)$ has $D^2/R$ preimages. Summing and using orthogonality gives the second formula, including unit total mass. Initially $q=s^2$. Final phases between distinct rows disappear under the decoder. Coherent mixing before readout can still change those rows.

For a nonzero mask $u$ write $\chi_u(A)=(-1)^{u\cdot A}$. An output moment with masks $(a,b,c')$ can survive only if $a\oplus b=t$ and $a\oplus c'=St$ for an allowed offset difference $t$. This follows by translating the input labels by the three masks. The only fixed word of $S$ supported on the low $\ell<m$ bits is zero. Consequently all single-arm character means and all same-mask two-arm moments vanish. Hence

$$
\operatorname{cum}\big(\chi_u(A),\chi_u(B),\chi_u(C')\big)
=\mathbb E[\chi_u(A)\chi_u(B)\chi_u(C')]
=\sum_x q_x\chi_u(x).
$$

The nonconstant coefficients of the learned law are exactly connected three-body correlations. An independent shuffle of one arm across independent shots erases them in the population. Unequal-mask pair correlations can survive. A connected moment alone does not certify entanglement or a speedup.

## 3. Deriving the learned gates

For memory bit $i$, take $r_i=0$ and a one-bit mask $\delta$. Simultaneously rotate every pair

$$
|k,r\rangle_E\ \longleftrightarrow\ |k\oplus\delta,r\oplus e_i\rangle_E
$$

by the real matrix with rows $(\cos\theta_k,-\sin\theta_k)$ and $(\sin\theta_k,\cos\theta_k)$. The physical differences are $(\delta,\delta\oplus e_i,\delta\oplus Se_i)$. Choosing $\delta\notin\{0,e_i,Se_i\}$ ensures that each edge generator has vanishing partial trace over any arm. It is orthogonal to any sum of one- and two-register operators in this decomposition. This is an effective three-register interaction, compiled into single-qubit rotations and CNOTs.

The first pass uses $i=0,\ldots,\ell-1$ and $\delta=e_{(i+2)\bmod m}$. The second revisits the same bits in reverse order, shifting the index by an additional $\lfloor m/2\rfloor$ for $m\ge6$. The small examples use an additional one for $m=4,5$. Distinct angle tables generally do not commute. For one edge generator $J=|2\rangle\langle1|-|1\rangle\langle2|$ the Hermitian generator is $iJ$ in units $\hbar=1$. A layer exponentiates the sum of its disjoint angle-weighted generators. The finite product defines the circuit exactly.

Use the smoothed empirical loss
$$
L(q)=1-\sum_x b_{0x}\sqrt{(1-\epsilon)q_x+\epsilon/D},\qquad \epsilon=10^{-6}.
$$

At the initial state define
$$
z=W\!\left[\frac{(1-\epsilon)s b_0}{\sqrt{(1-\epsilon)s^2+\epsilon/D}}\right].
$$

Products and square roots inside the brackets are elementwise. The negative derivative with respect to $C_{rk}$ is $h_r z_k$. For a pair let $j=k\oplus\delta$. Its initial velocity is $(-h_{r\oplus e_i}c_j,h_r c_k)$. Sum over the spectator bits to obtain the negative angle derivative and the occupied mass on that set of pairs,

$$
g_{ik}=\sqrt{p(1-p)}(c_kz_j-c_jz_k),\qquad M_{ik}=(1-p)c_k^2+p c_j^2+\epsilon/D.
$$

For $G$ tables minimize $-\sum g\theta+G\sum M\theta^2/(2\tau)$ over $|\theta|\le\pi/4$. This gives

$$
\boxed{\theta_{ik}=\operatorname{clip}_{[-\pi/4,\pi/4]}\frac{\tau g_{ik}}{G M_{ik}}.}
$$

The metric penalizes rotation of occupied pairs and puts a floor on empty pairs. For positive time the derivative at a common multiplier of zero is $-\sum g\theta\le0$. It says nothing about a finite step's population risk. All tables use the same initial state. No later-state oracle, feedback, state tomography or acceptance flag enters the protocol.

## 4. Why the simulation attempt succeeds

**Exact simulation.** Every layer keeps the state inside the $DR$-dimensional code. Store $C$, rotate each disjoint pair once and perform $R$ Walsh transforms. The full decoded law costs $O(DR(G+m))$ time and $O(DR)$ state memory. For the two passes $G=2\ell$ this is $O(D^{3/2}\log D)$ or better. For raw samples, apply the offset transform too, draw $(v,x)$ from the squared entries, choose $C'$ and the high bits of $B$ uniformly, solve the low bits of $B$ from $v$, then set $A=x\oplus B\oplus C'$. Every draw is used. Thus the shortcut also handles the full measurement record.

**Two simpler limits.** A single pass admits a classical trajectory algorithm. After the only visit to a bit, rotate it into the measurement basis, sample it using its two branch norms and continue with one length-$D$ conditional vector. In the two-pass circuit, if $\theta_j=-\theta_k$ on the paired labels, the gate has the form $\exp(J\otimes X_i)$ with $J|k\rangle=\theta_k|j\rangle$. All memory $X_i$ are then conserved. Sample each sign at the start with probabilities $(\sqrt{1-p}\pm\sqrt p)^2/2$ and evolve one signed logical vector. Both shortcuts take $O(D(G+m))$ time per trajectory. The asymmetric metric deliberately breaks the second symmetry. Replacing the learned angles by $(\theta_k-\theta_j)/2$ tests the symmetric limit.

**A classical approximation.** At every layer replace the memory operation by its expectation in the initial memory state. With $a_k=\cos\theta_k$, $b_k=\sin\theta_k$ and $j=k\oplus\delta$, update one classical vector by
$$
u'_k=[(1-p)a_k+p a_j]u_k+\sqrt{p(1-p)}(b_j-b_k)u_j.
$$
Start at $u=c$, transform and normalize the squared result. This is a classical deterministic approximation. No quantum outcome is selected. Its mean distance from the exact circuit output was 0.00016255. Its mean risk was only 0.00000100 worse. A separate, linearized classical estimator uses the normalized square of $W(c+\tau v)$ where $v$ is the first derivative of this update at zero duration.

**Local growth tests.** For $\ell<m$, any two physical labels identify $(k,r)$, since $I\oplus S$ is injective on the allowed offsets. The one-arm reduced states are diagonal in the encoded frequency basis. Their eigenvalues are sums of squared amplitudes over the corresponding label. We count eigenvalues above $10^{-14}$ and also report inverse purity $1/\operatorname{Tr}(\rho^2)$.

* Among the 576 full fits, 247 attained numerical rank $D$ on all arms. The median of the smallest arm inverse purity was only 1.92. Many occupied modes carry little probability.
* To isolate growth **during the learned interaction**, average the initial root across its weakest bit outside both offset supports, then renormalize. The training target remains unchanged. All three arm ranks grew in 480 of 576 cases. At a separately calibrated duration 4, the mean H fell from 0.199569 to 0.197395. A classical linearized update from that same reduced root reached 0.184759 at duration 8. In a multibit stress example with $D=4096$, the minimum rank grew from 128 to 768 during the learned rotations alone.
* To exclude small effective rank as the explanation, use $s_x=1/D$ for $x\ne0$, $s_0=\sqrt{1-1/D+1/D^2}$ and a target formed by adding $0.4/\sqrt m$ at every one-bit address and normalizing. At $D=16,384$, all three arm ranks were full. Their inverse purities were 16,352.77, 16,367.25 and 16,367.24. The fit moved by $H=0.01616$. The real $128\times16,384$ amplitude array occupied 16 MiB, excluding scratch arrays. The physical space has 42 qubits. This is a stress test of simulation, separate from the accuracy benchmark.

The exact algorithm is polynomial in the **explicit grid size**. It is exponential in the address length. The observations are processed into dense length-$D$ arrays and the implemented gates use order $D$ elementary gates per table in the unrolled decomposition. Thus a polynomial-in-qubits speedup for a compact input/output oracle is not assessed here.

## 5. Accuracy on new observations

The earlier 576 datasets served as development data. The time grids in **develop.py** and **growdev.py** selected duration 1 for reuse, 0.5 for one pass, 0.5 for the linearized estimator and 4 and 8 for the two reduced-start methods. We then drew 48 new independent datasets for each of 12 family and sample-size combinations. The six synthetic families were a curved ridge in 2D, a periodic chain in 4D, a beta mixture in 4D, a pure joint mode with uniform proper marginals in 6D, a block density in 3D and a bent conditional beta chain in 4D. Each had 4,096 and 65,536 observations per dataset. The 2D grid had 256 cells and the rest had 4,096. The families were reused, so this tests new samples within known families.

For continuous truth $f$ and equal-volume cells $B_i$, the ordinary Hellinger distance is
$$
a_i=\sqrt D\int_{B_i}\sqrt f,\qquad H(q)=\sqrt{1-\sum_i a_i\sqrt{q_i}}.
$$
This includes within-cell error. We used exact block weights, a converged Fourier integral for the joint mode, and eight scrambled Sobol integrations of $2^{19}$ points elsewhere. The estimated integration standard error for the main paired difference was $2.18\times10^{-8}$. The distance is invariant under a common invertible change of variables. Grid choice and fitting are coordinate dependent.

| Estimator | Mean H |
|---|---:|
| Raw empirical histogram | 0.28202737 |
| Starting pilot | 0.17586213 |
| Coherent two-pass circuit | 0.17583306 |
| Memory dephased at the turnaround | 0.17581444 |
| One pass at its selected duration | 0.17582116 |
| One pass at duration 1 | 0.17584771 |
| Antisymmetric angles with exact classical sign sampling | 0.17583489 |
| Classical one-vector approximation | 0.17583406 |
| Classical linearization of this circuit | 0.17582652 |
| Classical root blend | 0.17567327 |
| Earlier classical gradient | 0.17564801 |
| Earlier frozen projector model, exact classical evaluation | 0.17564595 |

The classical blend normalizes $0.75s+0.25b_*$ and squares it. For the earlier gradient use translations $s_h,b_h$ of $s,b_0$, $c_h=s_h^Ts$, $d_h=b_h^Ts$, and weights $w_0=1$, $w_{\pm e_j}=-1/(2d)$ for periodic cell shifts in each coordinate. Normalize and square
$$
s+0.375(s^Tb_0)\sum_h w_h(c_h^3b_h-d_hc_h^2s_h).
$$
This is a purely classical comparator with the same information. It needs only a small set of translations. The frozen projector reference is included separately because it came from a previous circuit design.

### Which comparisons are informative?

* Against the pilot, the coherent circuit improved mean H by **0.00002907**, with a paired 95% interval for the improvement of 0.00000884 to 0.00004929. It reduced empirical ignorance by more than $10^{-12}$ on 562 datasets.
* Against the earlier classical gradient, the coherent circuit's mean H was **0.00018505 higher**, with paired 95% interval **[0.00013577, 0.00023433]**. It won 236 of 576 individual comparisons. It had lower mean H on blocks and the bent chain. On the bent chain it also lost to the pilot.
* The dephasing control removes all off-diagonal offset blocks in the computational basis after the first pass, then applies the identical second pass. We propagated every branch and summed its probability. This preserves the state of the logical register at the intervention. Dephasing changed the output on all 576 trials, with mean H between the two predictions of 0.00299641. **Keeping the coherence increased mean error by 0.00001862**, interval [0.00000802, 0.00002922]. It helped on the curved ridge, where the classical gradient still won.
* Reuse beat a single pass at the same duration but lost to the separately tuned single pass by 0.00001190, interval [0.00000164, 0.00002216]. Reversing table order moved the law by 0.001119 on average. Noncommutation had observable consequences without establishing an accuracy advantage.

Intervals use paired differences, equal weight on each of the twelve strata, separate within-stratum variances and Welch–Satterthwaite degrees of freedom. They are nominal, without multiplicity correction. Treat subgroup and diagnostic comparisons as exploratory. These are finite experiments, not minimax bounds or a theorem about every family.

## 6. Runtime and end-to-end resource accounting

Times start at the observation array and end after 1,024 density queries. We used one dataset from each stratum, one warmup, five timed repetitions in random order, one thread per numerical library and the median of the twelve within-dataset medians. The host cases were given an already accumulated histogram instantly. They exclude device time, transfer, native routing, queuing and acquisition of shots.

| Measured path | Median ms |
|---|---:|
| Classical pilot | 1.83 |
| Classical blend | 8.86 |
| Earlier classical gradient | 8.98 |
| Classical linearization | 9.60 |
| Classical one-vector approximation | 10.07 |
| Exact simulation of the two-pass law | 23.20 |
| Fit and compute angles, with free compilation and instant histogram | 9.19 |
| Fit and build compact gate list, with instant histogram | 24.84 |

The gate-list path lost to the classical gradient in all 12 timing cases. With free compilation it lost in 11. Close timings can vary across machines and implementations. These measurements do not establish a lower bound on quantum hardware time.

The compact compiler uses $3m$ qubits. It prepares signed real amplitudes with [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010). Align each pair by CNOTs from the memory bit to the shifted address bit, multiplex $R_y(2\theta_k)$ on the memory bit, then undo alignment. A linear encoding sends the logical and memory bits to the three arms. Repeated encodings and their inverses cancel. The final Hadamards and measurements remain. In the 12 timing cases there were 24 or 36 qubits and 4,669 to 106,589 logical gates per shot, excluding measurements and routing. The median was 84,244. At 32,768 shots per cell the median total was $1.13\times10^{13}$ logical gate applications.

For these unrolled circuits the table decomposition already uses $D$ CNOTs per table per shot. With $G$ proportional to $m$, $L$ independent evaluations require order $LmD$ such gates. A classical implementation can compute the full law once in $O(mDR)$, build a sampling table, and reuse it. At $L\ge R$ this implementation has no asymptotic gate-work advantage over that classical route. This compares computational work, not parallel wall clocks. It leaves other encodings, density oracles and specialized compilation open.

**Gate verification.** An independent physical state-vector calculation checked 96 small serialized programs, including signs and reused offsets. Maximum decoded probability discrepancy was $1.25\times10^{-15}$ or less. Sixteen additional comparisons checked both learned compilers. The maximum nested-prefix amplitude error was $2.89\times10^{-15}$, maximum connected-moment error $6.67\times10^{-16}$, and finite-difference loss derivative error $1.34\times10^{-10}$. A 12-qubit example fitted to 256 observations has 293 gates with explicit growth, or 179 after fusion. Both forms match the predicted law within $3.61\times10^{-16}$. Only small gate programs were simulated gate by gate. The large benchmark used the exact contraction.

## 7. Can more shots fix the gap?

For an empirical XOR histogram of $L$ independent final measurements, six simulated histograms per fit gave these averages. The risk uses ordinary H, which is why an argument only about expected squared H would be incomplete.

| Shots per cell | Mean H |
|---:|---:|
| 16 | 0.20885402 |
| 1,024 | 0.17673581 |
| 8,192 | 0.17595899 |
| 32,768 | 0.17586747 |
| 131,072 | 0.17584341 |
| Exact law | 0.17583306 |

**A separate certificate covers every positive integer budget for each of these 576 fits.** Fix one fitted law $q$, its numerical evaluation weights $a$ and $h=H(q)>0$. Write $Y$ for the histogram divided by $L$. Assume $\sum a_i^2\le1$ as follows from Cauchy–Schwarz for the actual cell integrals, and as checked numerically. Define
$$
A=\frac{2-h^2}{8h},\qquad
C(L)=\sum_i \frac{L a_i\sqrt{q_i}(1-q_i)}{8(2Lq_i+1-q_i)}.
$$
Then
$$
\mathbb E H(Y)\ \ge\ h+\frac{C(L)-A}{L}.
$$
A second bound is $H(Y)\ge\sqrt{1-\sqrt{\sum_{i\le\min(D,L)} a_{(i)}^2}}$, with weights sorted decreasingly. It follows from the support size and Cauchy–Schwarz.

**Proof of the first bound.** Omit cells of zero probability in denominators. Put
$$
Z=-\frac12\sum_i\frac{a_i}{\sqrt{q_i}}(Y_i-q_i),\qquad
T=\frac12\sum_i\frac{a_i}{\sqrt{q_i}}(\sqrt{Y_i}-\sqrt{q_i})^2.
$$
Then $H(Y)^2=h^2+Z+T$, $\mathbb E Z=0$ and $\mathbb E Z^2\le(2h^2-h^4)/(4L)$ by the multinomial covariance. For $Z\ge-h^2$, use $\sqrt{h^2+Z}\ge h+Z/(2h)-Z^2/(2h^3)$ and the fact that adding $T$ to its squared argument increases the root by at least $T/2$ since the final root is at most one. For $Z<-h^2$, the same combined inequality follows from $H(Y)\ge H(Y)^2/2$ and $h+Z/(2h)-Z^2/(2h^3)\le(h^2+Z)/2$.

For $\mu=q_i$ in $(0,1)$, weight the binomial proportion's law by $(Y_i-\mu)^2$ and renormalize. Its new mean is $\mu+(1-2\mu)/L\le\mu+(1-\mu)/L$ by the third central moment. Since $(\sqrt{Y_i}+\sqrt\mu)^2\le2(Y_i+\mu)$, Jensen's inequality on this weighted law gives
$$
\mathbb E(\sqrt{Y_i}-\sqrt\mu)^2\ge
\frac{\mu(1-\mu)}{2(2L\mu+1-\mu)}.
$$
The endpoints are immediate. Combining the two estimates proves the bound.

**Numerical verification.** The support bound decreases with $L$ and $C(L)$ increases. At a cutoff of 128 shots for five families and 1,024 shots for blocks, every dataset passed both inequalities individually. The smallest support bound minus $h$ was 0.16766 or more, and the smallest $C-A$ was 1.81249 or more. Thus each tested fit has expected raw histogram H at least its ideal H for every independent fixed budget, even if chosen separately from its training data. This is a statement for the recorded evaluation weights. The cutoffs are proof devices, never supplied to the fit. The claim does not cover smoothing after readout, outcome-dependent stopping, correlated hardware errors, or different estimators.

## Conclusion

The strongest positive observation is that a genuine connected three-arm signal and large local ranks can coexist with straightforward classical simulation. The decisive structure is the short description of the allowed triples by a single label and an offset. There is also a direct statistical warning. Of the two families that beat the earlier gradient, neither supplied convincing evidence that coherent memory caused the win. A future advantage claim should compare the same accuracy target against the best classical control and the dephased circuit on the same data, and include all acquisition and output costs.
