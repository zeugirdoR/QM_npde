# A Droplet estimator with coherent memory

## What the experiment establishes

The same memory register interacts with the signal repeatedly, including through the inverse of its first interaction. The observable recovers some information that had left the signal. A new classical calculation tracks just four amplitudes per mode for arbitrarily many returns of this form. On 256 paired multivariate samples, the resulting estimator lost to a compact classical competitor on mean continuous Hellinger distance and median CPU runtime. Even the best of five tested return counts was behind on mean accuracy. The hardware timings remain unknown.

The derivation below is a proposed circuit design in the square-root-density Droplet representation. Neither the gates nor the statistical tuning choices follow uniquely from the original ignorance functional. Classical observations and an explicit table of estimated cell masses are the input and output. No postselection, state oracle, access to the true density, or reflection about the entire data state is assumed.

## 1. Where adaptation enters

Divide the unit cube in $d$ dimensions into $M=B^d=2^m$ equal cells. Train on counts $n_x$ totaling $N$. Define

$$
b_x=\sqrt{\frac{n_x+0.01}{N+0.01M}},\qquad
c=Fb,\quad p_k=|c_k|^2,\qquad U=F^\dagger.
$$

$F$ is an orthonormal tensor-product Fourier, cosine, Walsh or Haar transform. The first mode is constant. For an exposure parameter $a$, define

$$
\Lambda=\frac{16(N+0.01M)}{a^2\log M},\qquad
s_k=\Pr\{\mathrm{Poisson}(\Lambda p_k)\ge4\},\quad
s_0=1,\quad t_k=\sqrt{1-s_k^2}.
$$

These are the previous four-match collision coefficients. Independent references prepared from the pilot would, for a Poisson number of references, produce Poisson mode counts. Here the host computes the coefficients from the observations and programs the gates. This cost is included. The coherent circuit implements the phases and the response to those coefficients. It does not learn an unknown distribution from a single physical copy.

## 2. A pulsed Hamiltonian with no memory reset

There are $m$ signal qubits $S$, a flag $f$, and an $m$-qubit persistent label register $E$. The last two form the environment. Write $P_k=|k\rangle\langle k|$, $n_j=(I-Z_j)/2$, $P_0^f=I-n_f$, and set the pulse area $K=\tau H/\hbar$. Time evolution under a pulse is $\exp(-iK)$. Identity factors are implicit.

$$
K_y=\sum_k P_k^S\arccos(s_k)Y_f,\qquad
K_c=\frac{\pi}{2}\,n_f\sum_{j=0}^{m-1}n_{S,j}(I-X_{E,j}),\qquad
T=e^{-iK_c}e^{-iK_y}.
$$

The $Y_f$ rotation and the flag-controlled copy fail to commute. From a blank memory the action is

$$
T|k,0,0\rangle=|k\rangle(s_k|0,0\rangle+t_k|1,k\rangle).
$$

The two alternatives interfere on subsequent passes. Let $\omega=e^{i\pi/3}$, $h=M-1$, $X_h=X^{\otimes m}$, and define

$$
K_R=-\tfrac{\pi}{3}P_0^f,\quad
K_{D,j}=K_R+\delta_j n_f X_h,\quad
R=e^{-iK_R},\quad D_j=e^{-iK_{D,j}}.
$$

$R$ phases **all** records with flag zero. $D_j$ also rotates tagged records between an address and its bitwise complement. The first kick has $\delta_0=\pi/8$. For the depth study use $\delta_j=(\pi/8)(1+0.25\sin j)$ starting at $j=0$. One return is $L_j=T R T^\dagger D_j$, with the rightmost gate applied first. After $J$ returns the measured state is

$$
|\Phi_J\rangle=(U\otimes I)L_{J-1}\cdots L_0\,T
\bigg(\sum_k c_k|k\rangle\bigg)|0,0\rangle,\qquad
q_x=\sum_{f,e}|\langle x,f,e|\Phi_J\rangle|^2.
$$

$T^\dagger$ acts on the already perturbed memory. There is no reset or intermediate measurement. All outcomes contribute to the density $\widehat f(x)=M q_{\mathrm{cell}(x)}$. The multi-qubit kick is synthesized with basis changes, a parity network, controlled phases and inverse parity gates. The mode rotation is a table of controlled rotations. Gate counts include its synthesis.

### Why use a phase of pi over three?

This applies [Grover's fixed-point phase construction](https://arxiv.org/abs/quant-ph/0503205) separately inside each mode. Set the kick to zero for one return. Write $\eta=\omega-1$ and $\beta_k=t_k^2$. The new flag-one amplitude, conditional on mode $k$, is

$$
t_k\,[1+\eta(\omega s_k^2+t_k^2)]=\omega t_k^3.
$$

Thus the conditional flag probability falls from $\beta_k$ to $\beta_k^3$. The overall remaining mass is $\sum_k p_k\beta_k^3$, generally different from $(\sum_k p_k\beta_k)^3$. The cubic identity applies only to this zero-kick single return. For example, a completely tagged weak mode remains completely tagged. Reducing the tagged mass can also restore noise, so a better Hellinger fit does not follow from the identity.

## 3. Memory is detectable

Hold the trained gates fixed and send in $(|0\rangle\pm|1\rangle)/\sqrt2$ with $s_0=1$ and $s_1=1/\sqrt2$. After the first tag the signal trace distance is 0.707107. After the first return at $\delta_0=\pi/8$ it is 0.910027. A common completely positive trace-preserving map on the two intermediate signal states cannot increase trace distance. This witnesses information returning through the retained memory.

The channel at fixed gates is still a Schur product with the Gram matrix $G_{kl}=\langle e_l|e_k\rangle$ of final memory states. It preserves mode populations and is unital. The old independent-sign rule implies off-diagonal coefficients of the form $G_{kl}=\mu_k\mu_l^*$, forcing $G_{02}G_{13}-G_{03}G_{12}=0$. For the eight frozen gains $(1,1/\sqrt2,.3,.4,.7,.5,.8,.1)$ its magnitude is $0.000434924$. This rules out that factorization. It does not rule out correlated stochastic models or an efficient simulation.

## 4. Exact classical simulation for every return count

Fix mode $k$ and denote bitwise complementation by $\bar k=k\oplus h$. At each completed return only four records can occur,

$$
|e_k\rangle=A_k|0,0\rangle+D_k|0,h\rangle
             +B_k|1,k\rangle+C_k|1,\bar k\rangle .
$$

Here $D_k$ is a scalar amplitude, distinct from the kick operator. The first tag gives $(A,D,B,C)=(s,0,t,0)$. Form two vectors $a=(A,D)$ and $b=(B,C)$. Each return uses the following recurrence for each mode independently,

$$
a'=\omega a,\quad b'=(\cos\delta_j I-i\sin\delta_j X)b,\qquad
u=(\omega-1)(s_k a'+t_k b'),\qquad
a_{\rm new}=a'+s_k u,\quad b_{\rm new}=b'+t_k u.
$$

To see why it closes, the kick interchanges only the two tagged labels. The inverse conditional copy maps both sectors to the same labels $0,h$. A phase conjugated by the real rotation is a rank-one update on each of those two pairs. The final copy restores the four-record form. This proves closure by induction even when the kick angle varies.

For pointwise products $a=cA$, $d'=cD$, $b'=cB$ and $e=cC$, trace out the flag and address,

$$
\begin{aligned}
q_x={}&|(Ua)_x|^2+|(Ud')_x|^2\\
&+\sum_k|U_{xk}|^2\left(|b'_k|^2+|e_k|^2\right)\\
&+2\,\mathrm{Re}\sum_k U_{xk}\overline{U_{x\bar k}}\,
                  b'_k\overline{e_{\bar k}} .
\end{aligned}
$$

The last line contains the interference between complementary labels. The classical calculation retains this term. Complementation acts independently on the bits of each coordinate. Both the diagonal kernel and the cross kernel therefore factor into products of one-dimensional $B$ by $B$ matrices.

For a given candidate after binning, the implemented cost is $O(JM+M\log M+dBM)$ with $O(M+B^2)$ working storage. Binning ordinary rows also costs $O(Nd)$. A full validation path multiplies the transform and recurrence work by the candidate count, with reuse between candidates. This is efficient relative to the requested $M$-cell table. $M=2^m$ and the curse of dimensionality remains. The proof applies to this choice of interactions, including arbitrary repetitions of the same complement mixer.

## 5. Independent checks

- The elementary OpenQASM interpreter and the contraction agreed within $1.56\times10^{-15}$ over 32 one-return examples. Twenty additional circuits spanning all five tested depths and four transforms agreed within $2.18\times10^{-15}$.
- Direct joint-state simulations of 120 cases, including reset and dephasing controls, agreed within $5.56\times10^{-16}$. Twenty-four separate 12-return dense checks agreed within $4.17\times10^{-16}$.
- A complete small adaptive fit used 18 gate simulations and 73,728 shots. With a common sampling seed, every raw count vector matched the contraction. The included nine-qubit, 12-return Fourier example contains 1,209 logical gates before measurement.
- The larger statistical study used the verified exact marginal and multinomial draws. No physical quantum processor was used.

## 6. Hellinger distance on fresh multivariate observations

Each method received the same ordinary data rows, grid and output task. Four continuous laws at two sample sizes contributed 32 independent trials each, for 256 primary data sets. Another 64 cases cover the 3D block law and a bent 4D conditional Beta chain. Seeds differ from those of the preceding Droplet study. Fixed choices are engineering assumptions. These synthetic cases do not establish population-wide dominance or minimax rates.

The first 75% of observations trained each rule. Held-out log loss selected the rule, which was refitted on all rows. Selection used a 0.001 uniform mixture for log stability. The memory search included $a\in\{1.50,1.10,0.85,0.62\}$ for each of four bases and a detector-off pilot. Finite shots used a half-count per bin only for validation. The final estimate is the raw frequency vector.

For equal-volume cells $C_x$ the continuous loss is

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(z)}\,dz}.
$$

This includes the approximation error within cells. The known test law is used only for evaluation. Integration uses eight scrambled Sobol rules of $2^{19}$ points per law, exact block weights, or a checked Fourier calculation for the six-way interaction. The largest estimated integration standard error of $H$ in the primary suite was $4.38\times10^{-6}$. The invariance of the distance does not remove the estimator's sensitivity to its grid and coordinates.

| Law and grid | N | One return | Fresh detector | Compact classical | Finite shots |
|---|---:|---:|---:|---:|---:|
| 2D ridge, $16^2$ | 4,096 | .06207 | .06247 | .06541 | .06662 |
| 2D ridge, $16^2$ | 65,536 | .04791 | .04794 | .04746 | .05268 |
| 4D chain, $8^4$ | 4,096 | .14898 | .14886 | .13422 | .17323 |
| 4D chain, $8^4$ | 65,536 | .12189 | .12180 | .12144 | .15484 |
| 4D mixture, $8^4$ | 4,096 | .25237 | .25286 | .22190 | .26451 |
| 4D mixture, $8^4$ | 65,536 | .19549 | .19568 | .19442 | .21514 |
| Six-way interaction, $4^6$ | 4,096 | .20535 | .20498 | .20424 | .22416 |
| Six-way interaction, $4^6$ | 65,536 | .20281 | .20280 | .20282 | .22105 |

The primary mean difference for one return minus the compact classical competitor was $+0.005618$, with a nominal 95% paired interval $[+0.005069,+0.006167]$. Against the prior fresh detector it was $-0.000066$ with interval $[-0.000197,+0.000064]$. The intervals average eight fixed strata equally and use paired sampling variances with a Satterthwaite approximation. There is no multiplicity adjustment. The 64 extra stress cases yielded mean $H=0.24672$ for memory and $0.23288$ for the compact competitor.

### Does coherent reuse itself improve the estimate?

At the one-return model's selected settings, dephasing the flag alone before the kick increased mean $H$ by 0.000470. Resetting both environment registers increased it by 0.000521. Their median changes in the measured distribution, in total variation, were 0.00966 and 0.00969 respectively. The dephasing control averages over the two relative signs of the flag, with the rest of the circuit unchanged. Reset preserves the reduced signal and replaces the entire memory with its blank state.

After independent retuning, mean $H$ was 0.15463 for flag dephasing and 0.15471 for reset, compared with 0.15461 for coherent reuse. Both paired intervals for these retuned differences include zero. The memory affects the measured law. Its statistical contribution is small relative to the differences among estimators.

### More returns

An exploratory sweep on the same data selected the basis and exposure separately at each depth. Mean exact $H$ at 1, 2, 4, 8 and 12 returns was 0.15461, 0.15441, 0.15754, 0.15706 and 0.15641 respectively. The best fixed depth was selected retrospectively and is an optimistic comparison. Letting validation also select the depth yielded 0.15496 and a median 43.83 ms for the expanded CPU search. This additional timing pass used one run per input. In the stress cohort two returns were worse than one. There is no monotonic improvement with depth.

## 7. End-to-end costs and output noise

| Estimator | Mean H | Median CPU ms |
|---|---:|---:|
| Raw pilot | .24146 | — |
| Fresh detector | .15467 | 5.32 |
| One return, zero kick | .15466 | 7.30 |
| One return, mixed labels | .15461 | 10.11 |
| One return, simulated finite shots | .17153 | 15.02 |
| Classical normalized shrinkage with the same gains | .15074 | 4.96 |
| Broader classical spectral and Gaussian search | .15065 | 4.85 |
| Earlier transient estimator, closed form | .14918 | 2.04 |
| Compact classical estimator | .14899 | .79 |

The compact competitor validates Fourier probability thresholding, cosine square-root thresholding, empirical counts and coarser dyadic histograms. The matched classical shrinkage directly normalizes $|U(sc)|^2$ in software. That baseline requires no physical branch selection. The broader search uses both hard and continuous shrinkage and Gaussian filters.

The exact memory calculation won 61 of 256 comparisons against the compact estimator on $H$, zero on elapsed CPU time and zero on both. With finite shots it won 11 on $H$ and zero on both. Timings cover binning through table output, including validation, preparation of numerical parameters and refitting. They are medians of three randomized interleaved repetitions per input, after a warm-up for each setting. Data generation, evaluation against the truth and verification are excluded. The exact model uses the contraction. The finite-shot timing includes drawing from that law. Neither duration represents quantum-device latency.

**Readout.** Each fit used 65,536 simulated shots on each of 17 validation circuits and the selected refit, for 1,179,648 outcomes. With sampled validation and exact final probabilities, mean $H$ was 0.15513. With exact validation and sampled final probabilities it was 0.17109. Sampling both stages gave 0.17153. Most of the observed degradation came from estimating the final table.

**Hardware workload.** In a separate timing pass the host prepared parameter arrays on cached gate layouts. Raw measurement records were supplied instantaneously. This favorable implementation took a median 7.90 ms on the host, versus 0.84 ms for the compact classical baseline in that same pass. It was slower on all 256 primary inputs. Median logical width was 25 qubits. The compiled protocol executes an estimated 18.66 billion CNOTs and 40.1 million Toffolis across the shots of a fit. Counts precede hardware mapping. They are neither depths nor lower bounds for all possible circuits. Even with zero host time, matching 0.7874 ms at the specified shot count would require about 1.50 billion completed shots per second in aggregate.

## 8. A local Hamiltonian that escapes the four-record restriction

The separate ladder diagnostic uses two full $m$-qubit legs and six repetitions of

$$
U_{\rm period}=e^{-i\sum_j g_j X_{S,j}X_{E,j}}\,
e^{-i\sum_{a=S,E}(\sum_j z_{aj}Z_{aj}+\sum_j J_{aj}Z_{aj}Z_{a,j+1})}
e^{-i\sum_{a=S,E}\sum_j y_{aj}Y_{aj}}.
$$

The bath never resets. To test memory, replace the signal after three periods by the same pure state for two different histories. After three further periods their outputs differ by 0.01249 in total variation. Dephasing the stored memory changes one output by 0.01920. With maximally mixed input and no break, the measured deviation from uniform is 0.02897. That last result excludes an input-independent mixture of unitary signal evolutions for this fixed ladder. It is separate from the unital primary circuit.

Direct evolution reached 20 total qubits. At that size the signal entropy was 8.90 bits, and 741 Schmidt components were needed for 99% weight across the two legs. The cell Hellinger distance worsened from 0.19797 for the input pilot to 0.26027 for the evolved law. These four small, untuned diagnostics use cell probabilities, so their errors are excluded from the continuous benchmark. The package includes the exact coefficients, code and measurements in the memory_stress directory.

### What is known about classical cost here?

The local ladder admits a direct $O(JmM^2)$ state-vector calculation. A stronger fixed-depth sampling bound follows by grouping each rung as one site. Across any adjacent cut, each period has two crossing ZZ gates, each of operator Schmidt rank at most two. Hence the unitary has a matrix product operator representation with bond dimension at most $4^J$. For a requested prefix of output bits, insert its product projector between this unitary and its adjoint and contract the input environment with vacuum. The resulting signal operator has bond dimension at most $\chi=16^J$. Applying it to the dense length-$M$ pilot and taking its expectation gives the prefix probability in $O(m M\chi^2)$ arithmetic using a left-to-right contraction. At most $m$ successive conditional draws suffice for one signal sample. This bound can be extremely loose at six periods. It establishes a classical sampling upper bound for fixed depth relative to explicit input size. It is no lower bound for growing depth or a near-linear bound for returning the entire exact table.

The four-record proof and ladder diagnostics exclude an advantage claim for the demonstrated implementations. They leave open distinct interactions, source access models and tasks whose required output is smaller than a density table.
