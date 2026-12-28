# Droplet rotations on overlapping bipartitions

**Overlapping cuts break the previous common spectral decomposition. An exact classical simulation still exists.** The one-register phase estimator needs a single vector of cell amplitudes. The interacting two-copy walk needs four such vectors for any number of passes over three cuts. On 576 ordinary datasets the walk improved on the earlier single-cut walk, but its second-order classical approximation gave essentially the same mean Hellinger distance. On 192 high-order test datasets the earlier single-cut walk and classical spectral shrinkage both did better.

![Order test, classical scaling, loss differences and runtime](overlapping_cuts.png)

## 1. Two ways to implement overlapping cuts

The observations are independent points in the unit cube. A classical pilot fits cell masses $p$ using validation-selected spectral or histogram smoothing, root gains, and an omitted-quarter gradient correction, as in the preceding experiment. Let $x=\sqrt p$, a unit vector of length $D$. The root metric satisfies $2\|\sqrt p-\sqrt q\|^2=4H^2(p,q)$. The choice of cuts, Hamiltonians and calibration procedure are design decisions.

Partition the address into three nonempty blocks A, B and C. With three or more variables use contiguous groups of variables as equal in count as possible, assigning extras to the first groups. For the two-variable ridge, A is the first coordinate and B and C are the lower and upper two bits of the second coordinate. That case tests overlap at the level of resolution bits.

For a mask $M$ in the ordered list $(AB,BC,CA)$, reshape the same original vector into $X_M$, with $M$ as rows and its complement as columns. Work in the original tensor order after applying each pulse. Define
$$
 \rho_M=X_MX_M^\top,\qquad H_M=\rho_M\otimes I_{\bar M}.
$$

### Phase rotations on one register

Set $H_1=H_{AB},H_2=H_{BC},H_3=H_{CA}$. The observed probability vector is
$$
 \boxed{q_{\rm ph}=\left|e^{-itH_3}e^{-itH_2}e^{-itH_1}x\right|^{\odot2}} .
$$
Each pulse preserves the magnitudes in its own eigenspaces. Later pulses can mix the earlier eigenspaces. There is no single Schmidt spectrum preserved across the three cuts in general. All Grams are frozen at the initial fit. No density matrix is estimated from intermediate measurements.

With $K=H_1+H_2+H_3$ and $C=\sum_{j>i}[H_j,H_i]$, expansion of the ordered product gives
$$
 q_{\rm ph}=p+t^2\{(Kx)^{\odot2}-x\odot(K^2+C)x\}+O(t^4).
$$
The odd powers vanish because changing every angle's sign complex-conjugates the amplitudes. Reversing the order changes the leading commutator sign. Thus $q_{\rm forward}-q_{\rm reverse}=-2t^2x\odot Cx+O(t^4)$. Across the ordinary fitted datasets, the average total variation between orders was 0.000359. The mean residual after subtracting the predicted difference, in half the $\ell_1$ norm, was $5.53\times10^{-7}$.

**Exact obstruction to a common sector decomposition.** Take three binary variables, $v=(1,1,1,2,2,1,3,4)^\top$, $x=v/\sqrt{37}$, in little-endian mask order 3, 6, 5. The integer matrices $A=37H_1,B=37H_2,C_0=37H_3$ obey $\|[A,B]\|_F^2=99702$. Stack the three operators $M\otimes I-I\otimes M$ to form $L$. The identity is in its kernel. Exact integer elimination gives a strictly positive 63-by-63 principal minor of $L^\top L$. Its value is in the verification log. Thus the only common commuting matrices are scalar multiples of the identity. A common proper reducing subspace would supply a nonscalar commuting projector. This example rules that out, even over complex scalars.

**Why simulation remains accessible.** For any current amplitude vector reshaped as $Y$, write the thin singular value decomposition $X_M=U\Sigma V^\top$. Then
$$
 e^{-itH_M}Y=Y+U\left(e^{-it\Sigma^2}-I\right)U^\top Y .
$$
For cut dimensions $r,s$ with $rs=D$, this costs $O(D\min(r,s))$ arithmetic including the thin factorization. A classical processor can keep one length-$D$ vector and reuse each factorization. The supplied circuit compiler computes the spectral basis on the host and uses a thin decomposition where it saves gates.

### A two-copy walk using partial exchanges

Prepare two independent copies from the fitted loader. Let $Wz=z\otimes x$, $P=WW^\dagger$, $Z=2P-I$, and let $S_M$ exchange the selected bits across the two copies. With $R=e^{-ibZ}$ and $U_j=e^{-iaS_{M_j}}$, apply
$$
 \boxed{|\Psi\rangle=U_3 R U_2 R U_1 W x,\qquad
 q_{\rm walk}(u)=\sum_v|\Psi_{uv}|^2 .}
$$
The exchange operators themselves commute. The intervening return phases make the ordered operations noncommuting. Equivalently one can move both return rotations to the end, where they are invisible on the first copy, leaving generators $S_{M_1}, R^{-1}S_{M_2}R, R^{-2}S_{M_3}R^2$. At $b=0$ the order effect vanishes. This is a variation on [controlled exchanges for nonlinear state functionals](https://arxiv.org/abs/quant-ph/0203016) and [unitary rotations in invariant subspaces](https://arxiv.org/abs/1610.06546).

The walk needs a global reflection on the second copy implemented through inverse loading, a zero-state phase and reloading. It requires no spectral decomposition on the host. No measurement changes a later pulse. The second register and all records are traced unconditionally.

## 2. The exact four-vector simulation

Let $V_g=S_g W$, $V_0=W$. Exchanging a bit twice cancels, so $S_g S_h=S_{g\mathbin{\rm xor}h}$. The three masks generate exactly
$$
 \mathcal G=\{0,AB,BC,CA\},\qquad AB\mathbin{\rm xor}BC=CA .
$$
Moreover $V_g^\dagger V_h=H_{g\mathbin{\rm xor}h}$, with $H_0=I$. Store the state as $\Psi=\sum_{g\in\mathcal G} V_g a_g$, initially $a_0=x$ and the other vectors zero. The following assignments are simultaneous.

- A partial swap sends $a_g$ to $\cos(a)a_g-i\sin(a)a_{g\mathbin{\rm xor}M}$.
- Up to an irrelevant phase, a return pulse sends $a_0$ to $a_0+(1-z)\sum_{g\ne0}H_g a_g$ and each other $a_g$ to $z a_g$, where $z=e^{2ib}$.

These updates remain exact for arbitrary depth and angles. Taking the first-copy marginal does not require expanding to $D^2$ entries. For a diagonal branch the marginal is the product of the fitted $g$ marginal and the complementary marginal of $|a_g|^2$. A cross term with branch zero contributes $2\operatorname{Re}(\overline{a_0}\odot H_g a_g)$.

For distinct nonempty masks, call the two omitted block indices $i,j$ and the shared index $k$. Use arrays in $i,j,k$ order. The complex cross term before adding its conjugate is
$$
 \sum_{k'}\left(\sum_{j'} a_g(i,j',k')x(i,j',k)\right)
 \overline{\left(\sum_{i'}a_h(i',j,k')x(i',j,k)\right)} .
$$
The code performs these contractions with batched matrix multiplication. If $r_A,r_B,r_C$ are the block sizes, the complete cost of $J$ passes is $O(JD(r_A+r_B+r_C))$ using the direct Gram products. For balanced blocks this is $O(JD^{4/3})$. Storage for the four coefficients is exactly $4D$ complex numbers, with $O(D)$ additional work arrays.

### Why two vectors no longer suffice for a fixed invariant space

For the same positive three-bit example, form the eight columns
$$
 v,\ Av,\ Bv,\ C_0v,\ BAv,\ C_0Av,\ ABv,\ B^2Av .
$$
Their determinant is $-1,866,240,000$. Since $P=(I+Z)/2$ and $PS_gW=WH_g$, the smallest linear invariant space containing $Wx$ under the swaps and return reflection contains $W$ applied to every address vector. It must also contain each swapped copy of that space.

The block Gram matrix of the four embeddings is diagonalized in mask space by a four-point Walsh transform. The determinants of the four integer blocks $37I\pm A\pm B\pm C_0$, with the third sign the product of the first two, are 120492933763072, 1013600, 4793600 and 4793600. All are positive. The invariant span therefore has dimension exactly $4D=32$, versus at most $2D=16$ for one cut. This is a linear-span result. It does not lower-bound the time of arbitrary classical algorithms.

### Simulation tests and limits

The four-vector calculation matched a dense joint-state calculation in 84 cases, including three successive passes and unequal blocks, to $2.23\times10^{-15}$ per cell. Independent serialized-gate simulations on 96 walk settings and 72 phase settings agreed within $4.45\times10^{-15}$.

| Cells | Passes | Four-vector time | Direct two-copy time |
|---:|---:|---:|---:|
| 512 | 1 | 0.27 ms | 4.14 ms |
| 512 | 4 | 0.73 ms | 18.70 ms |
| 512 | 16 | 2.24 ms | 72.05 ms |
| 4,096 | 16 | 10.87 ms | Unmeasured |
| 32,768 | 16 | 144.82 ms | Unmeasured |

These times exclude fitting. At 32,768 cells the coefficient representation has 131,072 entries versus 1,073,741,824 for the dense two-copy state. The explicit cell count itself grows exponentially in the number of address bits.

For an arbitrary collection of masks of binary rank $r$, the exchange expansion uses at most $2^r$ vectors. For adjacent two-bit cuts around an $m$-bit ring the masks generate the whole even-parity subspace, of size $2^{m-1}$. So the four-vector argument has a definite boundary. In a separate scaling test, a 10-bit ring had 512 mask words and the ordinary dense two-copy simulation took 124.75 ms. Single-register ring phases on 16 bits took 7.80 ms. These are simulation checks on generated roots, not additional density benchmarks. General two-copy state propagation still gives an $O(JD^2)$ upper bound for $J$ elementary exchange or return steps. No lower bound for approximate simulation follows.

## 3. Controls and classical approximations

**Return dephasing** copies the return-subspace flag of the second register at each intervening phase. It erases cross terms between $P$ and $I-P$. The law is independent of $b$. It is evaluated by averaging over independent choices of inserting $I$ or $Z$ at the two boundaries.

**Randomized walk pulses** average each pulse over the two angle signs independently. For an involution $G$ acting on state $\sigma$, the channel is $\cos^2(t)\sigma+\sin^2(t)G\sigma G$. The code evaluates the 32 possible words exactly, grouped by numbers of swaps and reflections. Recording every generator eigenvalue instead sets both branch probabilities to one half and discards all angle information.

**Randomized phase signs** choose independent signs on the three single-register rotations before each shot. A coherence between eigenvalues $\lambda,\mu$ in the current basis is multiplied by $\cos(t(\lambda-\mu))$. This is partial dephasing. It does not remove all phase information. Global sign reversal complex-conjugates the output, so four equally probable sign programs suffice. The tested randomizations use only open-loop choices. Every shot counts.

For randomized phase signs the quadratic classical approximation reduces to
$$
 q_{\rm rand,2}=p+t^2\sum_i\left\{(H_i x)^{\odot2}-x\odot H_i^2x\right\}.
$$
Independent signs remove every term involving two different cuts at this order. The ordered phase approximation uses the full expression in Section 1, including the commutators.

For the walk let $y_i=H_i x$, $m_i=p_{M_i}p_{\bar M_i}^\top$ in the original tensor order, and let $L_{ij}$ denote the diagonal first-copy cross term of $V_i x$ and $V_j x$ before adding its conjugate. Here the subscripts $i,j$ label cuts in chronological order. Put $c_{ij}=\cos(2(j-i)b)$. The second-order coefficient is
$$
 B=\sum_i(m_i-p)+2\sum_{i<j}
 \left[(1-c_{ij})(y_i\odot y_j-x\odot H_j y_i)
 +c_{ij}(L_{ij}-x\odot H_{M_i\mathbin{\rm xor}M_j}x)\right].
$$
To derive it, insert a single swap at each possible pulse. The projected component is $Wy_i$ and the orthogonal component picks up a phase $z$ at each later boundary. Two insertions at $i,j$ have projected amplitude $H_jy_i+z^{j-i}(H_{M_i\mathbin{\rm xor}M_j}x-H_jy_i)$ before multiplying by $-a^2$. Combining these terms with the squared single insertions and the three cosine terms gives $q=p+a^2 B+O(a^3)$. Each approximate law is clipped at zero and normalized. No observed probabilities are subtracted in a physical run.

## 4. The density benchmark

The main test used 96 earlier datasets for calibration, then 576 independent ordinary datasets and 192 high-order stress datasets. The ordinary suite consisted of a curved ridge, periodic chain, beta mixture, six-way sinusoid, block density and bent conditional chain. It used 48 draws per population at each of $n=4096,65536$, in two to six dimensions. The ridge used 256 cells and other ordinary cases used 4,096. These are familiar population families with new observations.

The stress suite used 32 draws per size for 4, 8 and 12 binary variables with uniform within-cell jitter. Split the bits evenly. The sign is the parity of the first half of the bits on each side plus the binary inner product of the remaining strings. Assign cell mass $(1\pm0.8(-1)^{\rm sign})/2^d$, balancing both orientations. Stress laws were excluded from calibration.

For continuous truth $f$, Hellinger loss includes within-cell error,
$$
 H(f,q)=\sqrt{1-\sqrt D\sum_j\sqrt{q_j}\int_{\mathrm{cell}\ j}\sqrt{f(x)}\,dx}.
$$
The block and stress integrals are exact. The sinusoid uses a converged Fourier calculation. The other scores use eight scrambled Sobol replicates of $2^{19}$ points. The pooled paired quadrature standard error for walk minus its approximation was $1.30\times10^{-10}$.

All searches included zero rotation. The main walk chose $a=0.0325,\ b=5\pi/16$, and the return-record version chose $a=0.03$. Randomized walk pulses chose $a=0.035,\ b=-7\pi/16$. Coherent single-register phases chose $t=0.045$ and randomized phases $t=0.08$. The approximations were tuned separately. The fitted quadratic walk uses the same cosine weights as the coherent walk. The walk grid was accelerated by exact trigonometric interpolation. Its frequencies in $2a,2b$ are bounded by three and two because there are three exchange pulses and two return phases. Direct evaluations were checked against the interpolated values.

| Estimator | Ordinary mean H | Stress mean H |
|---|---:|---:|
| Starting law | 0.17581791 | 0.03435306 |
| Prior single-cut walk | 0.17560549 | 0.03264887 |
| **Overlapping walk** | **0.17557221** | **0.03357303** |
| Walk with reversed order | 0.17557291 | 0.03359336 |
| Walk with return records, same angles | 0.17558148 | 0.03347599 |
| Walk with return records, retuned | 0.17558058 | 0.03358174 |
| Randomized walk pulses, retuned | 0.17558500 | 0.03363206 |
| **Overlapping phase rotations** | **0.17558175** | **0.03353214** |
| Randomized phase signs, same angles | 0.17563984 | 0.03403744 |
| Randomized phase signs, retuned | **0.17556769** | 0.03350425 |
| Classical quadratic walk | 0.17557218 | 0.03356842 |
| Classical quadratic phase | 0.17558175 | 0.03353172 |
| Classical randomized-phase expansion | 0.17556772 | 0.03350318 |
| Classical Walsh and Fourier shrinkage | 0.17574572 | **0.03046190** |

Each entry averages the ordinary Hellinger distances across fitted datasets. Intervals below use paired differences, with variance estimated within equally weighted population and size strata and Welch degrees of freedom. They are nominal 95% intervals with no multiplicity or tuning adjustment. Negative favors the first named method.

| Difference, millionths of H | Ordinary | Stress |
|---|---:|---:|
| Walk minus earlier single-cut walk | −33.27 [−43.12, −23.43] | +924.16 [873.96, 974.37] |
| Walk minus retuned return records | −8.37 [−9.35, −7.39] | −8.70 [−12.15, −5.26] |
| Walk minus retuned randomized pulses | −12.78 [−15.28, −10.29] | −59.03 [−68.21, −49.85] |
| Walk minus classical quadratic walk | +0.034 [−0.170, 0.239] | +4.61 [3.79, 5.43] |
| Phase minus retuned randomized phase | +14.06 [11.57, 16.55] | +27.90 [15.25, 40.55] |
| Phase minus classical quadratic phase | +0.00046 [−0.0130, 0.0139] | +0.423 [0.380, 0.467] |

Reversing the walk changed the fitted probabilities on 564 of 576 ordinary cases above a total-variation threshold of $10^{-12}$. The mean forward-minus-reverse H difference was only −0.70 millionths [−2.58, 1.19]. The corresponding phase difference was −0.75 [−3.13, 1.63]. The order effect was measurable, yet neither ordering consistently won on the main suite. At matched walk angles the return-record version did better on stress data. The average ordinary probability discrepancy between walk and classical approximation was $2.03\times10^{-5}$ in total variation.

### Independent sample-size check

Pooling both training sizes masked an important effect. At 65,536 observations the main walk was worse than its starting law by 50.60 millionths on ordinary data. I then selected separate settings for each size from the same historical calibration split, and tested on **another 576 ordinary and 192 stress draws**. This is a secondary analysis on new samples. The sizes are observable before execution, so choosing the schedule requires no measurement feedback.

| Sample size | Walk $a,b$ | Phase $t$ | Randomized phase $t$ |
|---:|---:|---:|---:|
| 4,096 | $0.055,-\pi/4$ | 0.08 | 0.14 |
| 65,536 | $0.015,5\pi/16$ | 0.02 | 0.035 |

| Second test, mean H | Ordinary | Stress |
|---|---:|---:|
| Walk with original fixed settings | 0.17548003 | 0.03299769 |
| Size-specific walk | 0.17531163 | 0.03197969 |
| Size-specific return records | 0.17533004 | 0.03181780 |
| Size-specific phase | 0.17531849 | 0.03184436 |
| Size-specific randomized phase | **0.17530163** | 0.03182114 |
| Classical randomized-phase expansion | 0.17530174 | 0.03181405 |
| Classical Walsh and Fourier shrinkage | 0.17563240 | **0.03009503** |

On these ordinary data, selecting by sample size reduced walk H by 168.40 millionths [143.69, 193.10]. Randomized phase minus its quadratic approximation was −0.112 millionths [−0.335, 0.111]. The two methods were unresolved. On stress data the same approximation beat randomized phase by 7.09 millionths [6.36, 7.81]. The simpler statistical adjustment was materially larger than the measured benefit from pulse ordering.

## 5. Runtime and readout

One numerical-library thread was used. The main experiment timed raw observations through 1,024 queries on the first draw per stratum, with a warm-up and seven randomized repetitions per method. The table reports the median of the workload medians. It excludes calibration, truth evaluation and data generation.

| Workload | Ordinary CPU ms | Stress CPU ms |
|---|---:|---:|
| Validation-selected simple pilot | 0.82 | 1.35 |
| Starting law | 8.92 | 8.88 |
| Earlier single-cut walk on CPU | 9.25 | 9.10 |
| Classical randomized-phase expansion | 9.16 | 9.29 |
| Classical quadratic phase | 9.18 | 9.28 |
| Classical quadratic walk | 9.56 | 9.21 |
| Classical Walsh and Fourier shrinkage | 9.99 | 9.06 |
| Exact overlapping phase on CPU | 9.62 | 9.39 |
| Exact overlapping walk on CPU | 10.61 | 9.49 |
| Exact randomized phase on CPU | 10.51 | 9.42 |
| Exact return-record control on CPU | 14.84 | 9.74 |
| Randomized walk by word enumeration | 33.97 | 13.31 |
| Walk host, cached loading template | 9.27 | 9.01 |
| Walk host, building gates | 15.01 | 9.11 |
| Phase host, building gates | 31.19 | 11.81 |

Host times charge zero for data transfer, device execution and hardware readout. They include normalization of an already available count array. A slower control enumeration says little about the time to draw a single sample on hardware. Small timing differences are machine dependent.

The 4,096-cell walk uses 35 qubits and 25,164 CNOT-equivalents per shot, with six per Toffoli. Phase circuits on 12 address qubits used 32,668 or 40,670 CNOTs depending on split. Counts include initial loading and exclude routing, noise mitigation and fault tolerance.

For a reusable histogram we drew six independent multinomial replicates per fit and budget and averaged their H values. Random sign choices use one preassigned program per shot at fixed total budget.

| Shots per cell | Ordinary walk | Ordinary phase | Ordinary randomized phase | Stress walk |
|---:|---:|---:|---:|---:|
| 256 | 0.17877397 | 0.17876997 | 0.17875082 | 0.04360037 |
| 4,096 | 0.17580619 | 0.17581620 | 0.17579834 | 0.03461312 |
| 65,536 | 0.17558664 | 0.17559697 | 0.17558217 | 0.03363961 |

At 65,536 shots per cell the walk remained worse than its deterministic classical approximation by 14.46 millionths [13.79, 15.14] on ordinary data. At 4,096 cells that is 268,435,456 shots. A single preselected measurement event is much cheaper.

## 6. A three-qubit ordering experiment

Use the three-bit input from the exact rank proof. The two primary programs apply phase time 2 radians on each cut, once forward and once in reverse. Each has 42 logical CNOTs. Count addresses 1, 3, 5 and 6 in little-endian integer notation, divided by **all** shots. This event and the larger angle were chosen using simulated contrast, separately from the density benchmark.

| Ideal probability | Forward | Reverse | Difference |
|---|---:|---:|---:|
| Coherent phase | 0.630676 | 0.238225 | 0.392451 |
| Independently randomized signs | 0.516696 | 0.360772 | 0.155924 |

The coherent ordering signal is 39.25 percentage points. Random signs leave some order dependence. The difference between the two contrasts is about 23.65 percentage points. This test can detect noncommutation and sensitivity to phase randomization. The same probabilities are classically predictable. No hardware execution or quantum advantage is claimed.
