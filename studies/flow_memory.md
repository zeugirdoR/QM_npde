# Redistributing conserved evidence between density modes

**The circuit moves evidence directionally and conserves its total exactly. It did not beat the strongest classical controls in Hellinger distance or measured runtime.** At 4,095 modes the main coherent estimator's mean H was .245432, versus .245398 with full dephasing and .245127 with a local classical score. The complete sampled circuit has a linear-time classical simulation after encoding.

![Mode redistribution under structured and uniform inputs, with Hellinger and timing comparisons](flow_memory.png)

## 1. Defining evidence and choosing a direction

Let $p,q$ be cell probability vectors and $W$ the orthonormal Walsh transform. The root-density ignorance loss
$$
 I(p,q)=2\|\sqrt p-\sqrt q\|_2^2=4H^2(p,q)
$$
is unchanged by applying $W$ to both roots. For a noisy unbiased scalar estimate of a root coefficient $u$ with variance $v$, a linear gain $a$ has pre-normalization squared risk $(1-a)^2u^2+a^2v$. Minimizing gives $u^2/(u^2+v)$. This motivates a bounded reliability score.

Split the observations into disjoint halves A and B. For each nonconstant Walsh character $\chi_i(x)=(-1)^{i\cdot\operatorname{cell}(x)}$ with a binary dot product, compute
$$
 \hat\mu_{ir}=\frac1{n_r}\sum_{x\in r}\chi_i(x),\quad
 \theta_{ir}=\arctan\!\left(\frac{\sqrt{n_r}\hat\mu_{ir}}{\tau}\right),\quad
 f_{ir}=\sin^2\theta_{ir}=\frac{\hat\mu_{ir}^2}{\hat\mu_{ir}^2+\tau^2/n_r}.
$$
Independence gives $\mathbb E[\hat\mu_{iA}\hat\mu_{iB}]=\mu_i^2$. The bounded transforms do not retain exact unbiasedness. A density moment is twice the nonconstant root coefficient to first order around a uniform density, which motivates using the former as a proxy. No such global identity is assumed. The choice of proxy, network, pulses and gain budget are modeling decisions. The loss alone does not fix them.

A Droplet consists of a record qubit A and a charge qubit B for one mode. Prepare both with $R_y(\pi/2-\theta_{ir})$, apply CX from A to B, then apply $R_z(\phi_i)$ to B with $\phi_i=\lambda f_{iA}$. The record stays inert. The reduced B input has
$$
 z_i=\langle Z_i\rangle=\sin\theta_{iA}\sin\theta_{iB},
 \qquad w_i=\langle X_i\rangle+i\langle Y_i\rangle
 =\cos\theta_{iB}e^{i\phi_i}.
$$
The nonnegative evidence operator is $E_i=(I+Z_i)/2$. Its expectation is the probability of agreement after the CX. We use the word evidence for this specific observable. It does not count bits of information about the unknown law. Two preset orientations swap the folds, including the phase source. Each receives 32 shots.

## 2. Exchange creates a zero-sum current

Preserving $E_i+E_j$ allows mixing only inside the degenerate subspace spanned by $|01\rangle,|10\rangle$. Choose an X rotation in that subspace and a phase between equal and unequal bits. In units $\hbar=1$ this gives the integrated generator
$$
 G_{ij}=\tfrac12[g(X_iX_j+Y_iY_j)+d Z_iZ_j],\qquad U_{ij}=e^{-iG_{ij}} .
$$
Overlapping edge generators generally do not commute. On the odd subspace the gate is $e^{id/2}(\cos g\,I-i\sin g\,X)$ and on the even subspace it is $e^{-id/2}I$. Thus every gate commutes with $Q=\sum_i Z_i$ and every charge-sector projector. The **entire distribution** of total evidence is preserved. There is no need to measure any initial charge.

Set $s=\sin g,c=\cos g$. Conjugating $Z_i$ gives
$$
 \Delta z_i=s^2(z_j-z_i)+sc\langle Y_iX_j-X_iY_j\rangle,\qquad
 \Delta z_j=-\Delta z_i .
$$
The transfer of nonnegative evidence is half this signed change. The first term mixes populations and survives full Z dephasing. For the initial product of reduced B states the coherent contribution is
$$
 D_i=sc\cos\theta_{iB}\cos\theta_{jB}
       \sin[\lambda(f_{iA}-f_{jA})],\qquad D_j=-D_i.
$$
For $0<g<\pi/2$ and $0\le\lambda\le\pi$, $(f_{iA}-f_{jA})D_i\ge0$. Relative to the dephased gate, the first coherent transfer favors the larger written reliability. At small $g$ the coherent term is linear and the diffusive term quadratic. Later gates change transverse phases, so this sign guarantee only applies to the initial edge in a given orientation. The signal can also follow sampling noise. See [the full current derivation, uniform-data calculation and shot bounds](FLOW_CURRENT.md).

### Three connected layouts

Sort the $m$ modes by dyadic scale, coordinate support size, then binary address. At layer $t$ put $q=2^t$ and divide the sites into aligned blocks of length $2q$. In each block connect site $a$ to $a+q$ using local indices and skipping missing endpoints. The circuit makes a single ascending sweep through $\lceil\log_2 m\rceil$ layers.

| Layout | Permitted offsets $a$ | Edges at $m=4095$ | Main readout |
|---|---|---:|---|
| Tree | 0 | 4,094 | Full correlated shots |
| Cascade | 0 on even $t$, both 0 and $q/2$ on odd $t$ | 5,458 | Full correlated shots |
| Butterfly | Every $0\le a<q$ | 24,564 | Exact site means |

The main cascade joins groups of four with two exchange layers. Only the first site continues to the next group level. All sites are measured. The denser butterfly keeps every available site interacting. Its complete sampled outputs were also tested separately at 15 modes.

## 3. Forcing the decoder to redistribute a fixed budget

At the end, read all wires once in Z, retaining every outcome. Let $\hat z$ be the average signed B results across both arms. No step uses intermediate measurements, parameter feedback, postselection, tomography or a data oracle. The input angles, pilot and final decoder use classical arithmetic.

Conserving $Q$ alone would still allow independent clipping to change the total gain. To eliminate this confound, choose the closest vector to $\kappa\hat z$ in a box with fixed sum,
$$
 h=\arg\min_{0\le h_i\le1,\ \sum h_i=m\rho}
       \tfrac12\|h-\kappa\hat z\|_2^2 .
$$
The multiplier for the sum gives $h_i=\operatorname{clip}_{[0,1]}(\kappa\hat z_i+b)$, with $b$ set by the budget. The minimizer is unique. A common offset in $\hat z$ has no effect, since its inner product with $h$ is constant over the feasible set. This is an additional constraint on decoding. The evidence count and the gain budget are distinct conserved quantities.

Let $p_0$ be a validation-selected classical pilot, $a=W\sqrt{p_0}$, and set the constant gain $h_0=1$. Compute
$$
 v=W^\top(h\odot a),\qquad q_j=v_j^2/\|v\|_2^2 .
$$
The unchanged positive constant coefficient ensures the denominator is nonzero. The height on cell $j$ of the unit cube is $Nq_j$, with $N=m+1$. The pilot uses a fixed 75/25 split to select Fourier, cosine, empirical or coarse histogram smoothing with optional root smoothing, then refits on all observations. The grid requires exponentially many cells at fixed resolution per coordinate.

**Controls.** Full dephasing places independent preset random Z masks on every B before every layer. The exact integrated transition is a random swap with probability $\sin^2g$. Partial dephasing starts these masks only from the second layer, leaving the first coherent current intact. Other controls include no phase write, reversed phases, no intermode gates, analytical means, raw gains $(1+\hat z_i)/2$, and independent clipping. The direct agreement estimator uses $u_i v_i$ with $u_i=\sin\theta_{iA}$ and $v_i=\sin\theta_{iB}$. A stronger classical control uses both quantities supplied to the coherent circuit,
$$
 z_i^{\rm local}=u_iv_i+\frac{\beta}{2}(u_i^2+v_i^2).
$$
For $\beta=1$ this reduces to $(u_i+v_i)^2/2$. The score is fed to the same fixed-budget projection. Classical butterfly averaging computes the exact dephased means by repeatedly replacing each pair with $(c^2z_i+s^2z_j,\ s^2z_i+c^2z_j)$. It has no shot noise.

## 4. Accuracy and runtime

There were 60 development datasets and two independent test sets of 240, each with 16 draws per law and sample size. The five primary laws were a four-dimensional periodic chain, four-dimensional beta mixture, six-dimensional interaction with uniform proper marginals, three-dimensional block density and four-dimensional curved conditional beta law. Sample sizes were 256, 4,096 and 65,536. A 12-dimensional signed law provided a separate 48 tests. All used 4,096 cells. The held-out samples use fresh random seeds. The distribution families are shared with the earlier work.

For continuous truth $f$, the scoring rule is the ordinary unsquared Hellinger distance
$$
 H=\sqrt{1-\sum_j\sqrt{q_j}D_j},\qquad
 D_j=\sqrt N\int_{\text{cell }j}\sqrt{f(x)}\,dx .
$$
Integrals are exact for the block and signed cases, use a converged Fourier series for the six-dimensional interaction and eight scrambled Sobol quadratures for the others. Hellinger distance is invariant to a common invertible reparameterization. The grid estimator remains coordinate dependent.

Each method and sample size was calibrated separately on mean development $4H^2$. The primary search used $\tau\in\{.5,1,2.5\}$, $g\in\{.12,.35,.6\}$, $d=.74$, $\lambda\in\{.75,2.25\}$, $\rho\in\{.35,.5,.65,.8,.9,.975\}$ and $\kappa\in\{.125,.5,2,8\}$. The local alternative allowed $\beta\in\{-.5,.5,1,2\}$ and selected $1,2,1$ respectively. The coherent cascade selected $g=.12$ throughout and $(\tau,\lambda,\rho,\kappa)$ equal to $(1,.75,.65,.5)$, $(2.5,2.25,.8,.5)$ and $(2.5,.75,.975,.125)$. Test truth is excluded from fitting.

| Method | Test 1 H | Test 2 H | Pooled H | CPU ms |
|---|---:|---:|---:|---:|
| Coherent cascade, 64 shots | .246206 | .244658 | .245432 | 18.94 |
| Fully dephased cascade | .246136 | .244661 | .245398 | 6.24 |
| Dephasing from layer two | .246133 | .244557 | .245345 | 11.93 |
| Coherent tree, 64 shots | .246168 | .244622 | .245395 | 16.22 |
| Fully dephased tree | .246589 | .245299 | .245944 | 5.96 |
| No intermode interaction, 64 shots | .246248 | .244636 | .245442 | 5.13 |
| Exact cascade means | .245914 | .244650 | .245282 | 4.77 |
| Exact butterfly means | .245870 | .244483 | .245177 | 6.86 |
| Classical butterfly averaging | .245863 | .244383 | **.245123** | 4.87 |
| Classical local score | .245846 | .244407 | **.245127** | **3.59** |
| Direct agreement | .246081 | .244675 | .245378 | 3.41 |
| Pilot alone | .248389 | .246458 | .247423 | 2.41 |

Timings are CPU measurements of fitting from the observations and 1,024 density queries. There was one warmup and three timed repetitions in randomized method order on each of 30 balanced datasets. We report the median of within-dataset medians with single-threaded numerical libraries. Synthetic generation, offline calibration, truth scoring, QASM compilation and device access were excluded. There was **no quantum hardware execution**. A physical speed comparison would need preparation, routing, reset, gates, shots, transfer and decoding.

### Paired contrasts

Each difference subtracts the second estimator's H from the first on the same data. Negative favors the first. Intervals are pointwise 95% paired intervals stratified by law and sample size, using a Satterthwaite approximation. These exploratory intervals condition on the selected settings and integration weights. They exclude selection and quadrature uncertainty and are not multiplicity-adjusted.

| First minus second | Mean difference | 95% interval |
|---|---:|---:|
| Cascade minus fully dephased | +.000034 | [−.000024, +.000092] |
| Cascade minus dephased at identical settings | +.000009 | [−.000049, +.000066] |
| Cascade minus partial dephasing | +.000087 | [+.000017, +.000157] |
| Cascade minus classical local score | +.000305 | [+.000175, +.000436] |
| Cascade minus classical butterfly averaging | +.000309 | [+.000194, +.000425] |
| Tree minus separately tuned dephased tree | −.000549 | [−.000765, −.000334] |
| Tree minus dephased tree at identical settings | −.000012 | [−.000063, +.000038] |
| Exact butterfly means minus classical butterfly averaging | +.000054 | [−.000020, +.000128] |

The tree beat its separately tuned dephased version. The comparison changed sharply when both used identical settings. In particular, the 256-row dephased tree selected a much steeper decoder and a different input scale. This limits attribution to coherence. The tree still lost to the local score by .000268 [+.000137, +.000399]. The dense butterfly showed the opposite sensitivity. Against dephasing at its own settings its analytical means improved H by .000104, but independent calibration of the classical alternative removed that advantage. The comparison with an equally informed alternative is central to the advantage question.

On the separate 12D stress test the cascade scored .156844, full dephasing .156304, the local score .156957 and classical spectral shrinkage .148184. This is a different suite. No single estimator is claimed to dominate all laws.

### Sensitivity to the decoder

Refitting only the budget on the original development data over .10 to 1.00 in .01 increments gave .245306 for the cascade, .245287 for full dephasing, .245124 for the local score and .245138 for classical butterfly averaging. The refined cascade minus local difference was +.000182 [+.000085, +.000279]. This follow-up reuses the test sets.

With raw probabilities as gains, coherent H was .246444 versus .246449 dephased, with the paired interval spanning zero. Independent clipping without a fixed gain budget gave .245327 versus .245644 for separately tuned full dephasing. The matched clipping contrast was −.000061 [−.000135, +.000014]. The local classical rule still did better. Independent clipping used $\operatorname{clip}_{[0,1]}(\rho+\kappa(\hat z_i-\gamma\overline{\hat z}))$ with $\rho\in\{0,.5,.8,1\}$ and $\gamma\in\{-1,0,1\}$.

## 5. What the current actually learned

For 120 balanced test cases, compare the exact coherent and fully dephased means at the same fitted cascade parameters. Average the per-dataset root mean square difference over modes. The corresponding diagnostic on independent uniform samples uses identical sizes and settings.

| Quantity | Value |
|---|---:|
| Final coherent contribution on structured data | .03265 |
| Final coherent contribution on uniform samples | .03086 |
| Per-mode RMS measurement error, 64 shots | .11978 |
| RMS measurement error of the collective average | .00195 |
| Maximum absolute drift of the exact mean charge across layers | $5.56\times10^{-17}$ or less |

The shared shift from the previous design is eliminated. The remaining score differences are directional, but almost as large under uniform sampling. Even two distinct Walsh characters of uniform observations produce independent random empirical powers. The circuit steers evidence toward whichever power fluctuated higher. At a fixed $\tau$, the $\sqrt n$ scaling keeps standardized noise of order one. If the angles are identically zero, the current vanishes. A finite sample from the uniform law is different.

To check alignment with real structure after fitting, take the true cell-integrated root vector $D$, square its nonconstant Walsh coefficients and normalize them to weights summing to one. The mean weighted coherent-minus-dephased score was +.01488. After budget projection the corresponding weighted gain change was only +.00102. This truth-weighted diagnostic was never supplied to the estimator. It indicates some alignment, yet cannot establish a reduction in H.

A fresh 512-shot run on this subset supplied nested prefixes from both orientations. The last column uses exact means before the nonlinear decoder with the same finite-shot settings. It is distinct from the expected finite-shot loss.

| Method | 8 shots | 64 shots | 512 shots | Exact means |
|---|---:|---:|---:|---:|
| Coherent cascade | .245479 | .244836 | .244837 | .244856 |
| Full dephasing | .245867 | .244977 | .244869 | .244862 |
| No intermode gates | .245632 | .244971 | .244905 | .244884 |

The local classical score gave .244429 on these same 120 datasets. Increasing the measurement budget did not close the gap.

## 6. Resistance to classical simulation

**Tree and cascade.** All A records stop interacting after preparation, so a classical sampler may draw them first. Conditional on each A value the B input is a known pure qubit. Merge up to four independent live sites using the exact gates. Jointly sample the retiring outputs, keeping the remaining conditional one-qubit vector for the next level. Distinct groups are independent conditional on their respective retired outputs. This implements the chain rule for terminal probabilities with no rejection. Every shot, including all A bits, is reproduced with $O(m)$ arithmetic operations and at most 16 amplitudes per active four-site group. A full implementation also needs storage for data, live representatives and outputs. Applying the same classical decoder gives exactly the same distribution of fitted densities and losses in the ideal arithmetic model.

**Dense butterfly.** In one ascending sweep, the two sites entering an edge belong to independent earlier blocks. The current formula plus
$$
 w_i'=c\,w_i(\cos d+i z_j\sin d)+s\,w_j(\sin d-i z_i\cos d)
$$
and its symmetric partner propagate all exact means in $O(m\log m)$. Terminal bits are correlated. Sampling them independently would give an incorrect joint law. A separate recursive reduction gives a specified $k$-site marginal in $O(m\,\mathrm{poly}(k)\,16^k)$ work, tested against 342 dense cases. The cost of exact full-word sampling for unrestricted butterfly width remains open here.

**Repeated sweeps.** On synthetic 16-site conditional pure states, at $g=.55$ the median rank needed to retain 99.9% of the squared norm across the half cut was 4 for the tree, 7 for the cascade and 90 for the butterfly. After three sweeps it was 19, 61 and 160 respectively. On eight-site mixed inputs, reusing the independent-pair update on a second butterfly sweep gave median Z RMS error .07433. This is a failure of a specific approximation. The [simulation analysis](FLOW_RANK.md) includes a high-rank example with a trivial sampler and details why these tests do not certify hardness.

### Sampling a full butterfly at smaller width

At 15 modes, four layers and 30 qubits, we propagated the entire conditional B state per shot and sampled each complete record. The test used 144 additional 4D datasets from the chain, mixture and curved laws with the same three sample sizes and 16 draws per combination. It used one bit per coordinate and the locked large-grid parameters. This test has much coarser spatial resolution. Its absolute H values should only be compared within this table.

| Estimator | Mean H | CPU ms |
|---|---:|---:|
| Coherent butterfly, 64 full words | .509938 | 84.72 |
| Full dephasing, same settings | .510005 | .64 |
| Full dephasing, transferred dephased settings | .510023 | .60 |
| Exact coherent means | .509957 | .77 |
| Classical butterfly averaging | .509736 | .69 |
| Classical local score | .510222 | .57 |

The coherent-minus-matched-dephased interval was [−.000168, +.000034]. Against classical butterfly averaging the difference was +.000203 [+.000086, +.000319]. Timing used nine balanced datasets and the same fitting and query protocol. The dense implementation is a verification method, with no claim that its cost is unavoidable.

## 7. Reproduction and scope

- The [six-qubit demonstration](flow_memory_demo.zip) includes two fitted OpenQASM 2 circuits and a standalone counts decoder. Each program has 15 CX gates before routing. The example estimates four cell masses and fixes the three nonconstant gains to sum to 1.95.
- The [six full-width programs](flow_memory_circuits.zip) implement the cascade, with two orientations per sample size, 8,190 wires and 36,843 CX gates each before routing. They were structurally checked and simulated by exact conditional sampling. There was no full-width state-vector replay.
- The standalone gate verifier checked 84 synthetic circuits with maximum amplitude discrepancy below $8\times10^{-16}$. Independent dense-state checks covered 126 current and charge cases. Native-sampler tests used 4.2 million small-circuit draws. The maximum absolute empirical joint-bin discrepancy was .00249. Exact site means matched independent calculations within $5.67\times10^{-15}$. The maximum gain-budget or translation-invariance error in numerical checks was below $1.44\times10^{-14}$.
- The [full package](flow_memory.zip) includes code, parameter selections, seeds, row-level losses, timing data and diagnostic notes. The deterministic benchmark was rerun from the stored seeds. There is no experimental QPU timing, routing or device-noise claim.

**Conclusion.** Exact conservation solved the common-offset problem. A further obstacle is distinguishing genuinely repeatable modes from unusually large sample fluctuations. The local classical score has access to the same split-sample agreement and power as the circuit. It remains a demanding baseline even when the quantum means are computed exactly.
