# Can transport between coordinates produce a quantum advantage in density estimation?

**The transport works. It removes the frozen-bit constraint and can defeat small tensor-network simulations. The settings that estimate densities well are much easier to simulate.** In the new 240-dataset comparison at 4,096 cells, the coherent circuit improved on a version with its cross-coordinate links disabled. A randomized bit-swap estimator and a dephased circuit both achieved smaller Hellinger distances and took less CPU time.

![Paired Hellinger differences by family and end-to-end CPU times](cross_coordinate_transport.png)

## 1. Deriving a transport circuit

Draw two independent training indices with replacement, keeping duplicate observations at their empirical frequency. On $[0,1)^d$, divide each coordinate into $2^b$ equal bins. Pack its bits into an address with $m=db$ bits and $D=2^m$ cells. Prepare the two classical addresses $x,x'$ as quantum registers A and B. Connect their sites in the order

$$
A_{p(0)},B_{p(0)},A_{p(1)},B_{p(1)},\ldots,\qquad
p(k)=(k\bmod d)b+\lfloor k/d\rfloor.
$$

This cycles through the coordinates at each bit significance. With four coordinates and two bits per coordinate, the bit order in each row is $0,2,4,6,1,3,5,7$. An even edge exchanges corresponding bits of the two observations. An odd edge connects different coordinates across the observations.

On edge $i,i+1$ define

$$
H_i=i(|10\rangle\langle01|-|01\rangle\langle10|),\qquad
R_i(\theta)=e^{-i\theta H_i}.
$$

Each edge conserves $n_i+n_{i+1}$, where $n=|1\rangle\langle1|$. With $N=\sum_i n_i$ and $N_j=n_{A_j}+n_{B_j}$, an odd edge touching coordinate bit $j$ has $[H_i,N]=0$ and $[H_i,N_j]\ne0$. Successive layers overlap and generally fail to commute. The only conserved linear combination of the site occupations common to all active edges on the connected chain is proportional to $N$, since its coefficients must agree on every edge.

Apply $L$ forward layers. Layer $\ell$ uses all disjoint edges with $i\bmod 2=\ell\bmod 2$, with zero-based angles

$$
\theta_{\ell i}=a\,\kappa^{\ell\bmod 2}
2^{-u\lfloor i/(2d)\rfloor}[1+0.35\sin(\ell(i+1))].
$$

The multiplier is one on even layers, including at $\kappa=0$. Write $V$ for the forward product. Insert a phase whenever adjacent sites are both occupied, then undo the transport,

$$
P_\phi=\exp\!\left(i\phi\sum_{i=0}^{2m-2}n_i n_{i+1}\right),
\qquad U=V^\dagger P_\phi V.
$$

We tried $\phi=\pi$ and $\pi/2$. Without the phase the forward and backward exchanges cancel. For a measured A label $y$, the other row can now have several possible outputs $v$. Thus

$$
T(y\mid x,x')=\sum_v\left|\sum_z
V_{z,(y,v)}^* e^{i\phi E(z)} V_{z,(x,x')}\right|^2,\qquad
E(z)=\sum_i z_i z_{i+1}.
$$

Amplitudes add within a common final state. The sum over unobserved B outcomes is a sum of probabilities. The exact old identity $v=y\oplus x\oplus x'$ no longer holds.

### Direct verification

Take $d=2,b=1,x=x'=01,L=2,a=0.65,\kappa=1,u=0,\phi=\pi$. Both rows initially have zero occupation in the second coordinate. The probability of finding exactly one excitation there after the circuit is **0.979709**. The visible bit $A_1$ alone becomes one with probability **0.620890**. With $\kappa=0$ transport into that coordinate is impossible. For the same inputs the coherent probability of $A=11$ is 0.393489, versus 0.196744 after midpoint dephasing.

A separate nonlinearity test used independent observations from $p=(\delta_0+\delta_3)/2$. The active output had total variation distance 0.494901 from the average of the two outputs obtained using the pure input distributions separately. This checks that interactions between different observations matter after averaging.

## 2. Estimator and ignorance objective

Let $p$ denote the empirical cell-frequency vector. The active law and reported density are

$$
Q_y(p)=\sum_{x,x'}p_xp_{x'}T(y\mid x,x'),\quad
q=(1-\lambda)p+\lambda Q(p),\quad
\widehat f(t)=Dq_{x(t)} .
$$

The quantum part processes a pair of observations at a time. It induces a quadratic map of the empirical law. Successive input pairs are chosen classically. There is no coherent oracle over the training data and no persistent memory between shots.

For $S$ shots we use the known empirical term exactly and replace $Q$ by the complete normalized A histogram $C/S$. Every input pair and every outcome counts. All choices of angles, pairs and dephasing masks can be made before any measurement. No feedback, rejection, postselection or amplitude tomography is required. Producing a table of classical density values still costs readout and storage.

For the square-root ignorance objective $\mathcal I=4H^2$ define $w_i=\sqrt D\int_{\mathrm{cell}\ i}\sqrt f$ and $\delta=Q-p$. Then

$$
\mathcal I=4(1-\sum_i w_i\sqrt{p_i+\lambda\delta_i}),\qquad
\mathcal I''=\sum_i\frac{w_i\delta_i^2}{(p_i+\lambda\delta_i)^{3/2}}\ge0.
$$

For each candidate we minimized mean development ignorance by a derivative bisection in $\lambda\in[0,1]$ with endpoint checks. This optimization works with either ideal probabilities or fixed simulated shot histograms. The topology, pulse schedule and choice of readout are engineering assumptions. Ignorance minimization selects parameters within that design. It does not uniquely imply this Hamiltonian.

### Classical and dephased controls

* **Midpoint dephasing** gives the joint probability kernel $(V\odot V)^T(V\odot V)$ before marginalization, where $\odot$ denotes elementwise multiplication. Independent random Z masks realize this average. **Full dephasing** converts each exchange into a random swap of probability $\sin^2\theta_{\ell i}$ on both passes. We independently fitted both controls and also tested the coherent settings unchanged.
* **Random bit crossover** copies the second observation's bit independently with probability $r\,2^{-u(j\bmod b)}$. Coordinate crossover copies all bits of a coordinate together. **Random transport** applies stochastic exchanges along the same forward and reverse chain, with separately calibrated probabilities for vertical and cross-coordinate edges.
* **Local interference approximation.** Write $A_i=\sum_{\ell\text{ touching }i}\theta_{\ell i}/a$. A single swap changes the phase energy by $(z_{i+1}-z_i)(z_{i-1}-z_{i+2})$, using empty exterior sites. At small $a$ this gives the transition probability $4a^2 A_i^2\sin^2(\phi/2)$ when the central bits differ and the two exterior bits differ. Negating every angle is conjugation by alternating Z signs, so the next probability term is fourth order. We used the positive continuation $\sin^2(2aA_i)\sin^2(\phi/2)$ on these allowed swaps and randomized the sweep direction. It runs in linear time per pair after preparing the rates. Matching the second-order response does not guarantee a good approximation at large angles.
* **Other estimators** include the histogram, a validation-selected multivariate pilot, and a classical estimator that shrinks noisy Walsh and Fourier modes of a square-root density. Neither conventional estimator needs pair sampling. They see the same original observations.

## 3. Statistical comparisons

There were 144 development datasets and **1,104 distinct held-out datasets**. We used 256, 4,096 or 65,536 training observations. The initial test contained 576 ordinary datasets across six families and 288 signed-interaction datasets in 4, 6 and 12 dimensions. An additional 240 fresh ordinary datasets were reserved for the separately calibrated large-grid follow-up. Multiple resolutions reuse observations where applicable. They are never added to the count of independent datasets.

The ordinary families were a curved ridge, a periodic chain, a beta mixture, a six-way interaction with uniform proper marginals, random blocks and a bent conditional beta chain. The last five admit the common 4,096-cell grid used below. Distances are to the generating density and include within-cell approximation error. We used exact cellwise integrals, a Fourier integral for the six-way model and eight scrambled Sobol integrations for other smooth families. Every score is a mean of $H$, while training minimizes mean $4H^2$. These criteria can rank close methods differently.

### A. Compact grids and growing transport depth

The compact grids use 16 or 64 cells. Their coarse resolution makes full pair enumeration practical and can dominate absolute error. We separately tested the large grids below. The main search included $L=2$ and $L=2m$, extended the angle range on development data before testing, and selected the following parameters.

| Observations | $L$ | $\phi$ | $a$ | $\kappa$ | $u$ | $\lambda$ |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | $2m$ | $\pi$ | 0.06 | 1 | 0 | 0.264921 |
| 4,096 | 2 | $\pi/2$ | 1.42 | 1 | 1 | 0.006219 |
| 65,536 | 2 | $\pi/2$ | 1.42 | 1 | 1 | 0.000010 |

At the largest sample size the selected rule nearly switched the interaction off. We also calibrated independent policies for 1,024 shots and for $\lambda=1$.

| Exact mean H | Ordinary, 576 datasets | Signed 4D and 6D, 192 datasets |
|---|---:|---:|
| Selected coherent transport | **0.329564** | **0.052534** |
| Midpoint dephasing | 0.329368 | 0.057918 |
| Full dephasing | 0.329502 | 0.058910 |
| Random bit swaps | 0.329683 | 0.055090 |
| Random transport on chain | 0.329423 | 0.053684 |
| Local interference approximation | 0.329580 | 0.052593 |
| Classical spectral shrinkage | 0.328241 | 0.047386 |

**A real but limited accuracy gain.** The coherent method beat both dephasing controls and both randomized pair methods on the compact signed distributions. A local approximation came within 0.000060 in mean H, and spectral shrinkage did better. On compact ordinary data, coherence helped relative to simple bit swaps, but midpoint dephasing and random transport improved on the coherent result. Both ordinary cohorts agreed on that ordering.

Disabling the cross-coordinate edges without retuning gave 0.329881 on ordinary data. An independently tuned vertical-only model reached 0.329629, with an interval for the difference from coherence containing zero. With $\lambda=1$, the recalibrated coherent and dephased models scored 0.329724 and 0.329505. The strong $a=0.8$, $L=2m$ settings used to stress the simulator scored 0.419451 at $\pi$ and 0.389146 at $\pi/2$, both worse than the histogram's 0.334893.

**Exact finer-grid check.** We took the 96 four-variable datasets with 256 observations, increased their grid to 256 cells, and computed the deep prediction over all 65,536 possible ordered pairs using sectors of fixed total excitation. The fitted deep circuit scored 0.467657. The corresponding separately calibrated scores were 0.455065 for midpoint dephasing, 0.453933 for full dephasing, 0.463969 for bit crossover and 0.466197 for random transport. Spectral shrinkage reached 0.422963. The settings came from the compact calibration.

### B. Transfer and recalibration on 4,096 cells

The full statistical comparison on 12-bit addresses uses the shallow $L=2$ circuit. The growing-depth experiments at 12 bits per observation were not run across the full study. We tested both a transfer of settings calibrated on compact grids and a follow-up with direct calibration at 4,096 cells. These are different test cohorts.

When transferred to 480 ordinary datasets at 65,536 pairs, the shallow coherent model scored 0.400491. Its separately fitted shallow dephased control scored 0.400816, while **the same angles and weight with dephasing** gave 0.378559. The nominal benefit across separately tuned settings did not survive the matched comparison. The 12-dimensional signed test gave 0.364458 for the coherent model, 0.363562 for the dephased model, 0.360279 for random bit swaps and 0.147902 for spectral shrinkage. With 1,024 pairs and settings trained for that budget, large ordinary scores were 0.453600 for coherent transport and 0.452129 for dephasing.

The follow-up used the ordinary development rows at the target resolution and 65,536 draws per candidate. We froze the new policies and evaluated **240 previously unused datasets** across five families, three sample sizes and 16 replications. The cross-coordinate multiplier was one. The table below gives the selected coherent settings.

| Observations | $a$ | $u$ | $\phi$ | $\lambda$ |
|---:|---:|---:|---:|---:|
| 256 | 0.48 | 1 | $\pi$ | 1.000000 |
| 4,096 | 0.48 | 1 | $\pi/2$ | 0.790895 |
| 65,536 | 0.18 | 0 | $\pi$ | 0.021052 |

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Coherent transport | **0.307436** | **50.07** |
| Same settings with cross-coordinate links disabled | 0.335621 | — |
| Matched dephasing | 0.304694 | 21.63 |
| Independently fitted dephasing | 0.304805 | 21.62 |
| Independently randomized bit swaps | 0.301097 | 3.52 |
| Random transport on the same chain | 0.320846 | 21.84 |
| Classical pilot | 0.246516 | 1.84 |
| Classical spectral shrinkage | 0.245114 | 11.13 |

The paired coherent excess over independently fitted dephasing was $+0.002632$ with a 95% interval $[0.002414,0.002850]$. Against bit swaps the excess was $+0.006339$ $[0.006048,0.006630]$. All five family means favored bit swaps. The coherent circuit beat random transport on the same chain by 0.013410, but that control was faster. Intervals use within-family and sample-size pairing, equal stratum weights and a Satterthwaite correction. They condition on the chosen families, fitted settings and integration weights. They are pointwise, without a multiple-testing correction.

Mean ignorance also favored independent dephasing and bit swaps. For the matched dephasing comparison the mean $4H^2$ difference instead favored coherence, while mean H favored dephasing. A conclusion based on the matched comparison alone would depend on the loss aggregation.

## 4. What resists simulation?

### Two forward layers admit exact linear-time sampling

At $L=2$ every edge acts once on the forward pass. The net excitation current through a cut is determined by the change in the population of its left prefix. Each permitted forward input and output therefore determines a unique exchange history for that half of the circuit. Midpoint and full dephasing coincide at this depth. The coherent round trip can still have several interfering midpoint configurations.

The state can be sampled exactly with a moving window of at most three corresponding A/B bit pairs. Prepare the next pair, apply the forward exchange spanning the next boundary, and insert every phase needed before reversing the leftmost exchange. The phases commute with each other, and later gates have no further action on the finished pair. Sample that pair, retain its A bit, reduce the remaining conditional state and advance the window. The classical simulator samples an internal B bit to marginalize it. The physical circuit simply leaves B unread. No observation is accepted or rejected according to a measured bit.

The working state has at most 64 complex entries and the conditional draw costs $O(m)$ after setting the angle schedule. Independently, the pure state has a matrix product representation of bond dimension at most 16 across every cut. The implementation matched small full-state joint probabilities to within $9\times10^{-16}$. Another exact tensor-network sampler handled 192 bits per observation, or 384 qubits, at this depth.

### Strong transport can defeat a small tensor network

Here simulation error is Hellinger distance **to the exact circuit output**, distinct from statistical error to the generating density. At $m=10$, $a=0.8$, $\kappa=1$, $u=0$ and $\phi=\pi$, the following are active conditional predictions. The rank counts the central Schmidt terms needed for 99.9% squared norm.

| Input labels | Forward layers | Central rank out of 1,024 | H error at bond 32 |
|---|---:|---:|---:|
| 0 and 1,023 | 2 | 8 | below $10^{-13}$ |
| 0 and 1,023 | 20 | 801 | 0.2603 |
| 0 and 1,023 | 40 | 854 | 0.3824 |
| 341 and 341 | 20 | 821 | 0.2799 |

The equal-input example is useful because previously it could never move. Now A changes with probability 0.99444. These examples establish a failure of this particular small-bond simulation. They do not give a complexity lower bound for sampling register A.

On a fixed pool of 32 independent four-variable chain pairs at eight bits per observation and $L=16$, the strong setting had median rank 117 of 256 and pooled bond-16 output error 0.07629. The fitted deep setting $a=0.06$ on those same pairs had median rank 4 and active error $1.97\times10^{-6}$. Including its empirical bypass reduced that error to $9.99\times10^{-7}$. The other selected compact policies used two layers. These small pools test emulation accuracy, and are separate from the full training datasets.

### A limitation even at growing exchange depth

The midpoint phase can leave the fermionic Gaussian class. For two excitations on four sites, Slater amplitudes satisfy $\psi_{01}\psi_{23}-\psi_{02}\psi_{13}+\psi_{03}\psi_{12}=0$. An accessible input $(1,2)$ with $L=2,a=\pi/4,\kappa=1,u=0$ gave absolute residuals of 0.5000 at $\pi$ and 0.2772 at $\pi/2$. This excludes a single Slater determinant in the physical chain basis.

A different simplification survives. The exchange network $V$ is a number-conserving fermion rotation. A product of $k$ output occupations becomes a sum of monomials with $k$ creation and $k$ annihilation operators when passed backward through the final exchange network. Conjugating one fermion operator by the nearest-neighbor phase introduces factors involving at most two neighboring occupations. Each monomial therefore needs at most $5k$ creations and $5k$ annihilations. The state before that phase is a Slater determinant, so the terms can be evaluated by determinants of its one-particle correlations.

Consequently, **every fixed-order output marginal can be computed classically in polynomial time for any exchange depth**. Its dependence on the starting occupation word is a Boolean polynomial of degree at most $5k$. The determinant calculation agreed with 96 direct checks to $2.45\times10^{-15}$. The cost bound grows with $k$ and gives no efficient general sampler for the entire joint distribution at growing depth. The mathematical details are in XC_THEORY.md and XC_RANK.md in the archive.

There is also a remaining invariant. A product law with a common Bernoulli bias across all bits gives equal two-input probability to every basis vector of a fixed total occupation. It is unchanged by any such unitary. Unequal bit biases no longer have the same guarantee.

## 5. Runtime, physical resources and reproducibility

All timings are **CPU measurements of ideal simulations or classical estimators**. No quantum processor was timed. The host used an Intel Core i9-14900HX, Linux, Python 3.12.3 and NumPy 1.26.4. Timings use one CPU thread and report medians of per-dataset medians, three measurements after a warmup, with randomized method order. The follow-up timing set had 30 datasets, two per family and sample size. Each run started with raw observations, formed a density, and answered 1,024 queries. Pair methods drew 65,536 pairs. Data generation, calibration, library loading and true-density scoring were excluded.

On the compact study the selected circuit took 20.60 ms with fresh preparation and 2.72 ms with a precomputed conditional table. Random bit swaps took 1.96 ms directly and 2.52 ms using a table. The conditional table has $D^3$ entries. On the 4,096-cell follow-up the coherent simulation used the three-pair window with no such table. Its 50.07 ms was about 14.2 times the 3.52 ms for direct bit swaps. The latter estimate also had smaller error, so accelerating only circuit execution would leave the accuracy gap.

The direct OpenQASM implementation uses $2m$ qubits. There are $N_R=mL-\lfloor L/2\rfloor$ forward exchanges. The round trip uses $8N_R$ CX and $4N_R$ Y rotations, plus $2m-1$ CZ gates at $\pi$ or $2(2m-1)$ CX and $3(2m-1)$ phase gates at $\pi/2$. At $m=12,L=2$ this is 24 qubits with 207 or 230 two-qubit gates per shot before routing and hardware optimization. The program loads both addresses by basis-state preparation and measures A. Device noise, routing, reset latency and hardware data loading are unmeasured.

Independent gate replay checked 84 OpenQASM examples to $5.33\times10^{-15}$ or better and verified complete mask averages on small examples. Nine additional fitted programs agreed with the estimator to $3.67\times10^{-15}$. The study includes a second full-chain check, independent sampling and determinant calculations, saved per-dataset scores and source code.

## Conclusion

Changing coordinates achieved genuine excitation transport and, on some signed distributions, better accuracy than the tested dephased and randomized pair controls. Strong interactions made the full state difficult for small tensor networks but generally damaged density estimation. The useful settings retained efficient classical simulations or accurate classical approximations.

The next unresolved issue is whether several **separated** occupation-dependent phase stages can preserve a statistically useful high-order signal. Increasing the number of exchange layers around a single phase stage leaves the fixed-order marginal bound in place. Breaking that bound would still require independent evidence of improved inference and end-to-end physical runtime.
