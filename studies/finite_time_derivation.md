# Finite-time noncommuting Droplet learning

## Finding

Early stopping was useful. On 256 fresh data sets, the ordered estimator had mean population Hellinger distance 0.14893. Driving the register through all modes gave 0.24163. Reversing the same pulses gave 0.15369. The useful order is therefore measurable.

There is an exact classical formula for the full finite-time trajectory. A small classical model search also reached mean Hellinger distance 0.14943 in 0.764 ms versus 2.255 ms for ideal CPU pulse evolution. Across the primary and independent follow-up runs, the latter never beat this compact comparator in both accuracy and CPU time. A shot-driven version was slower and less accurate. No QPU was connected. The experiments establish the statistical and computational properties of this construction on a CPU and the logical resources of its circuits. They establish no hardware speed advantage.

## 1. Define the time-dependent interaction

A register of $m$ logical two-level Droplets represents $M=2^m$ equal cells. Initialize the real state $e=M^{-1/2}(1,\ldots,1)^T$ with Hadamards. From $N$ classical observations and cell counts $n_i$ form

$$
b_i=\sqrt{\frac{n_i+\alpha}{N+M\alpha}},\qquad \alpha=0.01.
$$

This pseudocount square root is a new pilot choice. The comparison to the previous equilibrium estimator therefore changes the statistical model as well as its dynamics. Let $F$ be an orthonormal multidimensional Fourier, cosine or Walsh transform with $Fe=e_0$, and $c=Fb$. Conjugate Fourier partners are put in the same group, so the cell-space directions below are real.

Group the nonconstant modes by decreasing empirical strength

$$
z_k=\frac{2\sqrt{N+M\alpha}|c_k|}{\sqrt{\log M}}.
$$

This dimensionless scale is motivated by the approximate standard deviation $1/2$ of a square root of a large Poisson count. It is a tuning rule, not a finite-sample confidence guarantee. Let $P_j$ project onto band $j$ in transform coordinates. Skip empty bands. Define

$$
a_j=\|P_jc\|_2,\qquad
v_j=F^*P_j c/a_j,\qquad
G_j=i(|v_j\rangle\langle e|-|e\rangle\langle v_j|).
$$

All $v_j$ are mutually orthonormal and orthogonal to $e$. One pulse transfers amplitude into a whole band. For $j\ne k$,

$$
[G_j,G_k]=|v_j\rangle\langle v_k|-|v_k\rangle\langle v_j|,
\qquad \|[G_j,G_k]\|_F=\sqrt2.
$$

Set $r_0=1$ and $r_j^2=1-\sum_{h\le j}a_h^2$. Because $c_0>0$, all residuals are positive. A pulse of duration $\Delta$ uses the Hamiltonian

$$
\boxed{H(t)=\hbar\,\frac{\theta_j}{\Delta}G_j,\quad
\theta_j=\arcsin(a_j/r_{j-1}),\qquad (j-1)\Delta\le t<j\Delta .}
$$

The whole schedule for a fitted basis is set by its counts before a stopping time is chosen. $\Delta$ is an abstract control duration. The circuit cost of a band grows with the grid. No physical duration can be inferred just by counting bands.

### Exact transient and regularization

The rotation acts only on $e,v_j$. For a fraction $s\in[0,1]$ of pulse $j$,

$$
\psi(t)=\sum_{h<j} a_h v_h+
r_{j-1}\left[\cos(s\theta_j)e+\sin(s\theta_j)v_j\right].
$$

At the end of band $J$ the state is

$$
\boxed{\psi_J=r_J e+\sum_{j\le J}a_jv_j.}
$$

This identity follows by induction, since $r_{j-1}\sin\theta_j=a_j$. Norm is conserved, earlier bands stay fixed, and later bands remain absent. Completing every band gives $b$. During an individual pulse the derivative of $b^T\psi$ with respect to pulse angle $u$ is $r_{j-1}(a_j\cos u-c_0\sin u)$. It is nonnegative because $\tan u\le a_j/r_j$ and $r_j\ge c_0$. This is signed pilot alignment. It is not a theorem about the true population loss.

The output of every pulse is a valid probability law $q_i=|\psi_i|^2$. Some intermediate cell amplitudes can be negative. Therefore the Hellinger square root is $|\psi_i|$, and a signed overlap with an arbitrary positive target is generally not its Hellinger affinity. The average probability on negative-amplitude cells in the main stopped fits was $2.29\times10^{-5}$ and the maximum was $2.58\times10^{-4}$. All evaluations use the absolute amplitude through $\sqrt{q_i}$.

For a true positive grid square root $f$ with transform $d=Ff$ and retained set $S$, the following bound makes the trade-off explicit by Parseval's identity and $||x|-f_i|\le |x-f_i|$ for a scalar $x$ and $f_i\ge0$.

$$
2H^2(f^2,q_J)\le \|f-\psi_J\|_2^2
=(r_J-d_0)^2+\sum_{k\in S}|c_k-d_k|^2+
\sum_{k\notin S, k\ne0}|d_k|^2.
$$

Adding a band can reduce omitted signal and introduce more estimation error. There is also a penalty from the residual constant component. This is an inequality for realized data. It assumes neither Gaussian noise nor independence of selection and estimation.

### Stopping without consulting the truth

The successive lower strength boundaries are 16, 8, 4, 2, 1.5, 1.15, 0.95, 0.78, 0.60 and 0. The first four partition the strongest coefficients into separate physical pulses. Candidate stopping boundaries are 1.5, 1.15, 0.95, 0.78 and 0.60, plus no fitting and the end of the path. The controller compares bases and stopping boundaries using the first 75% of rows to fit and the last 25% for validation. It minimizes held-out log loss with a 0.001 uniform mixture for scoring, then recomputes bands on every row with the chosen rule. This mixture is absent from the reported density. Strengths and grouping are data-dependent. The optimizer has no access to the test density. The fixed-stop ablation uses 0.95 in the basis selected by the main learner.

## 2. Why time ordering matters and why it is classically reproducible

For two pulses applied in order, the nonconstant amplitudes along $v_1,v_2$ are $(\sin\theta_1,\cos\theta_1\sin\theta_2)$. Reversing the same angles gives $(\cos\theta_2\sin\theta_1,\sin\theta_2)$. Taking one exponential of the sum instead gives $\sin(\|\theta\|)\theta/\|\theta\|$. All three preserve norm. There is no postselection.

The same derivation gives a classical algorithm for **every** stopping time. At a completed boundary keep the selected transform coefficients, put $r_J$ in the constant coefficient, zero the other modes, and invert the transform. Within an interval use the fractional sine and cosine above. This takes $O(M\log M)$ arithmetic and $O(M)$ storage per candidate after binning, comparable to constructing the data-dependent controls. A chosen endpoint can even be reached with one tailored rotation by setting $v=(\psi_J-r_Je)/\sqrt{1-r_J^2}$ and angle $\arccos r_J$ for a nonuniform endpoint. This latter rotation differs from naively exponentiating the sum of the scheduled generators.

The useful regularization is the data-dependent choice of bands and their transfer from the constant mode. Pulse order alters the state for a fixed pulse list. It does not make the estimator classically inaccessible.

## 3. A complete unitary implementation

For a normalized real vector $w$, let $R_w=I-2|w\rangle\langle w|$. With $w_j=\cos(\theta_j/2)e+\sin(\theta_j/2)v_j$,

$$
e^{-i\theta_jG_j}=R_{w_j}R_e .
$$

Multiplying the two reflections gives the desired two-dimensional rotation and the identity on the orthogonal complement. Each reflection is synthesized by unpreparing its axis, changing the sign of the all-zero state, and preparing that axis again. The uniform axis uses Hadamards. For the other axis, signed real state preparation uses uniformly controlled $R_y$ gates with a Gray-code decomposition. All work wires are uncomputed. The marked zero word supplies a phase, with no conditioning on a measurement.

For the supplied decomposition, $m\ge2$, one compiled pulse uses $2(M-1)$ CNOTs, $2(M-1)$ single-qubit rotations and $4(m-2)$ Toffolis, plus elementary Hadamard and X gates. The logical width is $2m-2$. This is a dense implementation. It requires the signal directions and their preparation angles to be computed classically. These are implementation costs, not universal lower bounds on quantum density estimation.

The sample-driven controller scores each distinct nonempty candidate prefix on fresh registers with 65,536 shots. The uniform model has a known score and the full path has one common probability law across bases. It is measured only once. A half count per cell stabilizes the validation histogram. The chosen model is refitted and the final table is the raw output histogram divided by its shot count. No outcome is filtered. The adapter fails on incomplete raw logs. The smaller tests use a full gate-by-gate interpreter. The larger benchmark applies the exact two-dimensional unitary actions and samples the corresponding multinomial law on a CPU.

### Independent circuit checks

- A four-label-qubit example, with two extra work qubits, used four nonempty rotations. Reversing them changed the output by 0.070864 in total variation. The matrix exponential and direct formula agreed within $1.7\times10^{-16}$ per amplitude. Serialized gate replay agreed within $3.0\times10^{-15}$.
- A further test covered two through six label qubits and all three bases. Maximum amplitude or workspace error was $3.11\times10^{-15}$. Resource counts matched the serialized gates.
- For the first 2D ridge data set with 4,096 rows, all 17 circuits were independently replayed as elementary gates on 14 logical wires. Their 1,114,112 simulated shots reproduced every count of the faster emulator under the same random seed. The largest amplitude discrepancy was $1.88\times10^{-15}$, with zero final workspace norm outside the clean subspace. The two simulators check the same ideal law. This check does not measure physical gate error.

## 4. Accuracy and runtime

Each of the four main laws was tested with 4,096 and 65,536 rows on 32 independent data sets apiece. We held the two earlier stress laws separate. Six pilot data sets per setting were excluded from the benchmark. Every comparison used the same rows, grid and output type for the methods being paired. The output is a complete normalized table. A cell sampler or a single density query would be a different task.

We evaluate ordinary Hellinger distance, with $H^2=1-\int\sqrt{f\widehat f}$. On a unit cube with equal cells and fitted masses $q_i$, this becomes

$$
H=\sqrt{1-\sum_i\sqrt{q_i}\int_{C_i}\sqrt{M f(z)}\,dz}.
$$

This includes discretization error. The grids are $16^2$, $8^4$, $8^4$ and $4^6$. The reference integrals use eight scrambled Sobol rules of $2^{19}$ points each, a checked Fourier reduction for the six-way interaction, or exact integrals for the block stress law. The largest estimated integration standard error of $H$ on the main fits was $4.62\times10^{-6}$. The truth integrals are never used to choose the basis, angles or stop.

The broad classical estimator tests Fourier and cosine shrinkage on cell probabilities, Gaussian boundary rules and other simple candidates. The compact classical estimator chooses among thresholded empirical Fourier coefficients, thresholded square-root cosine coefficients, dyadic histograms and an empirical table. It was developed on other seeds. Both classical estimators refit after validation. The classical shortcut implements the exact spectral formula for the Droplet estimator itself.

### Main CPU comparison

| Method | Mean H | Median CPU ms | Pairs in which ordered evolution beat this method in both |
|---|---:|---:|---:|
| Compact classical | .149428 | .764 | 0 / 256 |
| Broad spectral search | .150947 | 4.895 | 147 / 256 |
| Gaussian smoothing | .163682 | 2.247 | 77 / 256 |
| Walsh thresholding | .168606 | 5.099 | 247 / 256 |
| Direct formula for the same stopped state | .148931 | 2.129 | Identical probability law |
| Ordered rotations, exact validation | .148931 | 2.255 | — |
| Shot-driven circuit emulator | .168349 | 17.509 | — |

The exact ordered fit uses the direct spectral formula for validation and applies the selected rotations to the final full-data state. The direct formula alone reproduces every stopped table to within $1.05\times10^{-17}$ per probability. The shot-driven version uses circuits for the validation candidates and final table. Its sampled CPU implementation beat neither the compact nor broad comparator on both measures in any primary fit.

Each CPU measurement begins with the rows and ends with the normalized table. Timings include binning, model selection, refit and table production. The sampled path additionally builds angle payloads, performs ideal plane evolution and generates shot records. Gate-list serialization, remote job overhead, routing, hardware execution, error correction and data transfer are absent. Population integration, data generation and independent checks are excluded. One warm-up precedes each condition. Methods were interleaved in pseudorandom order with three timing repetitions on the same inputs, then each method's median time was used for that pair. Times are implementation- and host-specific. All three repeats of a sampled case used its same random seed. They measure timing variation, not independent statistical replications.

### Does the order itself help?

| Intervention on the primary data | Mean H |
|---|---:|
| Ordered, validated stopping time | .148931 |
| Fixed strength cutoff 0.95 in the selected basis | .150573 |
| One exponential of the sum of the chosen generators | .150730 |
| One exponential, with separate validation and refit | .150975 |
| Reversed order with the original angles | .153693 |
| Reversed order, with separate validation and refit | .154562 |
| Complete every band | .241632 |
| Previous collective equilibrium, refitted on these rows | .151938 |

Of 256 fitted sequences, 227 had at least two active pulses. For the other 29 there is no noncommutation between active pulses. Reversing the selected order changed the predicted law by median total variation 0.01102 and by at most 0.07763. Ordered minus reversed mean $H$ was −0.004761 with nominal 95% paired interval [−0.004903, −0.004619]. Ordered minus fixed cutoff was −0.001642 [−0.001898, −0.001386]. These are comparisons of specified schedules. A specially calibrated single rotation can reproduce any one chosen endpoint.

The earlier equilibrium estimator was refit on all primary inputs. The transient scored lower mean $H$ by 0.003007 but won only 123 of 256 individual pairs. The methods use different regularization schemes, so this comparison cannot attribute the gap to time ordering alone.

### Accuracy by setting

| Law | Rows | Ordered | Compact | Broad | Shot-driven |
|---|---:|---:|---:|---:|---:|
| Curved ridge, 2D | 4,096 | .06575 | .06357 | .06268 | .07075 |
| Curved ridge, 2D | 65,536 | .04830 | .04761 | .04767 | .05313 |
| Periodic chain, 4D | 4,096 | .13155 | .13952 | .14144 | .16544 |
| Periodic chain, 4D | 65,536 | .12246 | .12135 | .12113 | .15627 |
| Beta mixture, 4D | 4,096 | .22344 | .22249 | .22462 | .24135 |
| Beta mixture, 4D | 65,536 | .19451 | .19430 | .20330 | .21378 |
| Six-way interaction | 4,096 | .20269 | .20374 | .20391 | .22504 |
| Six-way interaction | 65,536 | .20277 | .20284 | .20283 | .22103 |

The 64 extra stress tests used a 3D dyadic block density and a 4D nonlinear, varying-width conditional Beta chain. Their pooled mean H was 0.24113 ordered and 0.23333 compact classical. The former won on the bent chain, while the compact estimator handled aligned discontinuities particularly well.

### Independent check against the two strongest comparators

We kept all rules fixed and ran an additional 512 paired data sets, 64 for each primary setting. Positive differences below would favor the classical comparator. Intervals are nominal 95% paired t intervals using stratified variance over eight fixed settings with Satterthwaite degrees of freedom. They do not cover uncertainty in the choice of test populations and are not adjusted for multiple comparisons.

| Run | Comparator | Ordered minus classical H | Interval | Joint wins |
|---|---|---:|---:|---:|
| Main | Compact | −.000496 | [−.001153, +.000160] | 0 / 256 |
| Repeat | Compact | −.000187 | [−.000579, +.000204] | 0 / 512 |
| Main | Broad | −.002016 | [−.002572, −.001459] | 147 / 256 |
| Repeat | Broad | −.001613 | [−.001997, −.001229] | 297 / 512 |

The replicated difference against the broad search is a result for particular CPU implementations. The exact classical shortcut, along with the compact estimator's speed, rules out interpreting it as a demonstrated advantage from quantum execution.

## 5. How much does reading out the density cost?

In the main study, using shots to select the basis and stopping rule raised the ideal mean $H$ from 0.148931 to 0.150362 before final sampling. Exact and shot-based choices matched on 106 of 256 fits. The final frequency table raised the mean further to 0.168349. A separate sweep held the fitted states fixed and averaged eight new multinomial readouts per final shot budget and data set.

| Final shots | Exact selection, H | Selection by circuit shots, H |
|---:|---:|---:|
| 65,536 | .167067 | .168412 |
| 262,144 | .153439 | .154861 |
| 1,048,576 | .150065 | .151492 |
| 4,194,304 | .149214 | .150646 |
| 16,777,216 | .149004 | .150434 |
| Ideal probabilities | .148931 | .150362 |

The second column uses perfect candidate scores. The third uses the original finite validation record at 65,536 shots per distinct candidate. Even 16.8 million final samples left mean H 0.001007 above the compact baseline in this latter experiment. The sweep does not prove a universal minimum number of shots. Conditional on a fitted law, an unbiased frequency table increases expected **squared** Hellinger loss relative to ideal probabilities by Jensen's inequality for the square root. We measured ordinary H separately.

A median fit ran 17 circuits with 1,114,112 total shots and 22 logical wires. For this dense decomposition the median totals were 38.65 billion CNOT executions, 38.65 billion single-qubit rotations and 191.89 million Toffoli executions. Counts aggregate over repetitions and are not circuit depth. Even replaying the same raw count records instantaneously, the controller needed a median 11.61 ms to fit, calculate pulse parameters and return the table. This excludes every quantum operation. It was slower than the compact estimator on all primary pairs. This is evidence against the current implementation, not a lower bound on an optimized device.

## Scope and related work

The proposal is a new finite sequence of mode transfers. It is not simply truncating the previous nonlinear equilibrium flow. It admits exact classical simulation. It uses dense, globally controlled directions built from the classical rows. A changed output contract, such as samples alone or a few observables, would require matching new classical controls. A hardware comparison would also need all preparation, calibration, host transfers, device execution and readout times. No result here establishes impossibility for other quantum architectures.

[Early stopping and regularization](https://doi.org/10.1007/s00365-006-0663-2) gives context on statistical stopping rules. [Aya Moreno, Geenens and Penev](https://arxiv.org/abs/1708.08321) study classical square-root density estimation. [Möttönen et al.](https://arxiv.org/abs/quant-ph/0407010) describe state synthesis with uniformly controlled rotations. The pulse law, benchmark and gate counts in this note are derived and tested for the implementation provided.
