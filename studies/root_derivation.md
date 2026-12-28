# Learning with interacting real rotations

## What a Droplet denotes here

One digital Droplet is a two-level mode. In a dual-rail interpretation the logical basis is the single-excitation pair |10⟩ and |01⟩. On that subspace the operators are $Z=n_a-n_b$ and $Y=-i(a^\dagger b-b^\dagger a)$. These are a number difference and a mode mixing generator. An entangling logical controlled phase between Droplets, together with local rotations, supplies a controlled NOT. We use the standard gate model and ideal qubit readout. The oscillator realization and its loss budget have not been tested. These gates are a proposed physical implementation, with no claim that an epistemic principle uniquely determines them.

For $d$ variables and $b$ bits per coordinate there are $m=db$ qubits, $M=2^m$ cells, and equal cell volume $1/M$. Encode the coordinate indices in blocks, with the first coordinate in the least significant bits. The state and reported density are

$$
|\psi\rangle=\sum_x\psi_x|x\rangle,\qquad \psi_x\ge0,\quad
\sum_x\psi_x^2=1,\qquad \hat f(z)=M\psi_x^2\quad(z\in C_x).
$$

Consequently $\sqrt{\hat f(z)}=\sqrt M\,\psi_x$. The circuit learns square roots of cell masses. Its output defines a normalized, piecewise constant density. Resolution and pulse count may grow with data size. This is a nonparametric estimation scheme with a finite grid in each experiment. We have no universal consistency or dimension-independent complexity theorem for the greedy fitting rule.

## Deriving a data target

Given counts $n_x$, use a symmetric Dirichlet prior with parameter $\alpha=1/2$ on the unknown cell masses. This regularization choice is shared with the classical Walsh estimator. For $a_x=n_x+\alpha$, $a_+=\sum_x a_x$,

$$
E[\sqrt{p_x}\mid n]=
\frac{\Gamma(a_+)}{\Gamma(a_++1/2)}
\frac{\Gamma(a_x+1/2)}{\Gamma(a_x)}.
$$

Write $r_x=\Gamma(a_x+1/2)/\Gamma(a_x)$ and $t=r/\|r\|_2$. The posterior expected squared Hellinger loss on cells is $1-C\langle t,\psi\rangle$ for a positive factor $C$ independent of the candidate. Maximizing the overlap with $t$ therefore minimizes the posterior loss over the available amplitudes. The unrestricted Bayes estimate of the binned law is $t_x^2$. Restricting the rotation sequence regularizes the fit. The continuous evaluation includes within-cell error, which is absent from this training objective.

## Interactions, interference and circuit synthesis

Initialize every qubit in $|+\rangle$. For a target $j$ and any set $S$ of other wires, use

$$
P_{j,S}=Y_j\prod_{k\in S} Z_k,\qquad
U_{j,S}(\theta)=\exp(-i\theta P_{j,S}).
$$

For example, $P=Y_1 Z_2$ and $Q=Y_2 Z_3$ have $[P,Q]=-2iY_1 X_2 Z_3$. Different pulses revisit earlier wires and can interfere. For the remaining bit string $z$ let $\chi_S(z)=(-1)^{\sum_{k\in S} z_k}$. Each amplitude pair $x=\psi_{0z},y=\psi_{1z}$ changes to

$$
(x',y')=(x\cos\theta-\chi_S y\sin\theta,\quad
         y\cos\theta+\chi_S x\sin\theta).
$$

The logical independence of initial |+⟩ states does not prevent entanglement after these interactions. To implement a pulse, apply one CNOT from each control to $j$, then $R_y(2\theta)$ on $j$, then reverse the CNOT sequence. This uses $2|S|$ two-qubit gates and one local rotation. The identity $X Y X=-Y$ supplies the parity sign. No many-body Hamiltonian, oracle, ancillary success flag or outcome filter is assumed.

A useful check is to completely dephase the state between logical pulses, starting from the dephased uniform state. Every pulse then acts by a doubly stochastic mixture on each pair. It leaves the uniform distribution invariant. The fitted nonuniform distributions require coherence. For the 12-qubit feedback example, reversing the pulse order changes the predicted distribution by 0.08954 in total variation. Dephasing changes it by 0.26621. Its ideal pure state has 0.2853 bits of bipartite entanglement entropy across the first six wires and the rest. These are model diagnostics, not speed or accuracy guarantees.

## Choosing the next pulse

Cycle through the target wires. With $A=\langle t,\psi\rangle$ the alignment after a pulse is

$$
A\cos\theta+B_S\sin\theta,\qquad
B_S=\sum_z\chi_S(z)(t_{1z}\psi_{0z}-t_{0z}\psi_{1z}).
$$

All $B_S$ for one target form one Walsh-Hadamard transform. Select the mask with largest absolute derivative. The unrestricted best angle for that mask is $\operatorname{atan2}(B_S,A)$. The exact fit clips that angle to 85% of the angular distance to the first axis crossing, in the direction of ascent. For each pair the distance is $\arctan(x/y)$ if $\chi_S\theta>0$ and $\arctan(y/x)$ otherwise. The minimum over pairs keeps every amplitude strictly positive. This fit never lowers training alignment. It is a greedy algorithm without a global optimality guarantee. Validation selects among zero, one, two, four, eight or sixteen sweeps. The algorithm refits on all rows at the chosen depth.

A digital computer executing this update already has every amplitude. We charge the entire procedure as classical work. The exact circuit can be exported and measured separately to isolate readout effects.

## A version driven by measurements

Initially the uniform amplitudes are known. Subsequently each prefix circuit is run on fresh all-zero registers for $S_0=65,536$ shots. The next mask and angle use $\sqrt{k_x/S_0}$ from the entire count vector in place of the exact amplitudes. The controller can access the training counts and its own gate history. The backend provides only outcomes. The square-root estimates are biased at finite shot count, so the alignment need not improve on every step.

Measurement counts cannot certify that unobserved amplitudes are nonnegative. The circuit enforces positivity by construction. Maintain $R_j\ge1$ bounding both amplitude ratios of every pair differing in bit $j$. Initially all bounds are one. For a rotation of wire $t$, set $u=|\tan\theta|$, $v=uR_t$ and clip so that $v\le0.8$. Dividing out the positive cosine, each component changes by at most a fraction $v$ of itself. This guarantees strict positivity in the ideal model independently of errors in the estimated gradient.

The bounds can be updated without a full state vector. Use only old bounds on the right side.

$$
R'_t=\frac{R_t+u}{1-v},\quad
R'_j=\frac{R_j(1+v)}{1-v}\ \ (j\in S),\quad
R'_j=\min\left\{\frac{R_j(1-u/R_t)}{1-v},
                 \frac{R_j-v/R_j}{1-v}\right\}\ \ (j\ne t,\ j\notin S).
$$

To see the last case, consider two corresponding components $a,A$ and their partners $b,B$. The signs of the two updates agree. For addition the ratio is a weighted average bounded by $R_j$. For subtraction, $a-ub\le a(1-u/R_t)$ while $A-uB\ge A(1-v)$. Alternatively $a\le R_j A$ and $b\ge B/R_j$, so the ratio is at most $(R_j-w/R_j)/(1-w)$ where $w=uB/A\le v$. Swap numerator and denominator to get the other direction. Opposite signs require the looser bound. The target-wire formula follows directly from the two-dimensional rotation. All ratios here refer to the noiseless logical state. Physical gate faults need a separate model.

The measurement learner validates up to four sweeps and can stop after a sweep of negligible steps. Validation compares every prefix, including the uniform model. It then refits using all rows and the selected length. Every queried prefix and the final readout uses a full batch. This is ordinary model selection. No samples or unfavorable fits are dropped. Ten of the 128 fits selected the uniform model. The remaining 118 used genuinely noncommuting pulses. The exact-amplitude fits all contained noncommuting pulse pairs.

This guard can be conservative. On the larger four-dimensional chain, substituting noiseless probabilities for every feedback batch while retaining the same guard and stopping rule gave mean H of 0.25744. The noisy-training model before final readout gave 0.25739. The exact-amplitude fit with its different safety rule and validation schedule gave 0.13614. This diagnostic shows that more shots alone need not close the gap. It does not isolate the individual effects of the guard and depth selection.

## Statistical and computational interpretation

For a continuous truth $f$, define $a_i=|C_i|^{-1/2}\int_{C_i}\sqrt{f(z)}\,dz$. Ordinary Hellinger distance to a table of masses $q_i$ is

$$
H(f,\hat f)=\sqrt{1-\sum_i a_i\sqrt{q_i}}.
$$

The best table on that grid has distance $\sqrt{1-\|a\|_2}$. This is generally positive. All reported mean distances average H over independent fits, never the square root of mean squared loss. A finite histogram read from a fixed state obeys
$$
E[H^2(f,\hat f_{\rm shots})\mid q]
=1-\sum_i a_i E[\sqrt{K_i/S_0}]\ge 1-\sum_i a_i\sqrt{q_i},
$$
since $K_i$ is binomial with probability $q_i$. This inequality applies to expected squared H and raw readout. The ordinary H comparisons come from direct evaluation. Different decoders or a sampler-only task have different costs.

Each fitted pulse uses a Walsh transform costing $O(M\log M)$ on the controller. A known pulse can be applied to a classical amplitude array in $O(M)$ using the pair formula. Reading and returning the full density table already costs $O(M)$ entries. Thus both the classical grid and this training approach confront $M=2^{db}$. For a sequence of T pulses the ideal amplitudes can be propagated in $O(TM)$ work. In contrast the adaptive hardware protocol reruns successively longer prefixes plus a refit and readout. Its total gate executions depend on the selected masks and prefix lengths. All are tabulated in trials.json. This mechanism explains why interference and entanglement need not create a computational advantage on this task.

## Experimental design

There are 16 independent training sets at each of two sample sizes, 4,096 and 65,536, for each of four laws. Training uses the same numerical rows for every strategy. Validation uses a common 75/25 split with log loss on predicted cell masses mixed with 0.1% uniform mass for validation only. Refit uses the full set. No model receives the truth. All return the same type of normalized grid table.

- The 2D curved law has a uniform first coordinate. Its conditional second coordinate has density $1+0.85\cos(2\pi(y-0.31\sin(2\pi x)))$ with periodic boundaries. Use four bits per variable.
- For the 4D chain use a uniform first coordinate and transitions $1+0.8\cos(2\pi(x_j-x_{j-1}))$. Use three bits per variable.
- The 4D mixture weights 0.57 and 0.43 multiply product beta densities with shape vectors (2,3,5,2) and (6,4,2,5), swapped for the second component. Use three bits per variable.
- The 6D joint density is $1+0.85\cos(2\pi(x_6-\sum_{j=1}^5x_j))$. Every proper marginal is uniform. Use two bits per variable.

Continuous evaluation averages the integral over eight independent scrambled Sobol rules of $2^{19}$ points each. This evaluation time is excluded for all methods. For the six-variable sensitivity analysis, a separate Fourier integral uses 64 harmonics of the square root of the periodic density. Each harmonic acquires a factor $\operatorname{sinc}(k/4)^6$ under bin averaging, with sinc normalized to $\sin(\pi t)/(\pi t)$. The two numerical integrations differ slightly. Tables in the original benchmark use the common Sobol procedure. The readout sweep and fresh test use the refined Fourier calculation.

Classical alternatives are a raw histogram, validation-selected Gaussian smoothing on the grid with reflected or wrapped boundaries, symmetric Dirichlet shrinkage and the sparse Walsh estimate. The last keeps the largest absolute Walsh coefficients of the square-root target, takes the positive part of the inverse transform and normalizes. The original retention choices are powers of two. The follow-up includes three times powers of two as intermediate choices. The additional choices were tested on 32 previously unused training samples from the same law. This is an exploratory comparison followed by a separate check, not a claim to have found an optimal classical method.

The procedure times in-memory row processing, validation, refitting and requested readout on the host. All runs used single-thread BLAS and a warm-up case per law. Timed measurements exclude synthetic row generation and ground truth integration. The feedback simulator reuses the ideal state of a prefix to generate multinomial counts while charging every shot. The independent gate-level interpreter replayed all 42 batches for the shipped example. Controller timing replays the same sequence with already decoded responses and excludes circuit generation and quantum execution. No physical device timing or universal lower bound on hardware runtime is inferred.

## Related work

[Zhu and colleagues](https://arxiv.org/abs/2109.06315) demonstrated joint generative learning on trapped-ion processors. [Rudolph and colleagues](https://arxiv.org/abs/2305.02881) examined the trainability of generative losses. [Möttönen and colleagues](https://arxiv.org/abs/quant-ph/0407010) developed controlled rotations for state transformations. The positive rotation update, circuit experiments and timings in this package are separate calculations.
