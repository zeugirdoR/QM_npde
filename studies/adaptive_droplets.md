# One-pass adaptive sparse Droplets

## What changed

The previous circuit scanned the rows in every amplitude-amplification step and stored at most four directions. This design reads each raw observation once, chooses its output size from the data, and returns coefficients that can be queried without rerunning the experiment. On the five-signal test every one of 768 simulated fits recovered the correct set. The circuit had a higher mean Hellinger distance than the classical estimator using the same observations and features.

Two implementations clarify what a single pass buys. The qubit circuit reuses a compiled description of the accumulated sums for every shot. The oscillator circuit accumulates the sums directly in physical modes and measures them once. Both measured laws admit classical simulations. The qubit result is stronger than an exponential-size transform shortcut. A classical sampler that never allocates a full frequency table reproduces each discovery draw in $O(kd)$ arithmetic for $k\le N$ occupied buckets. It also returns the exact signed coefficient.

All empirical results come from CPU calculations, simulated finite measurements and small ideal gate programs. No hardware runtime or noise-calibrated device performance is asserted. The two implementations are statistical designs using the Droplet pair encoding. The choice of features, threshold and state preparation is additional engineering.

![Threshold sensitivity and full-grid Hellinger tests](adaptive_results.png)

## 1. One sufficient summary for the signed features

Start with ordinary independent observations in $[0,1)^d$, quantized to four bins per coordinate. For $m=d-1$, $D=2^m$, and $b\in\{0,1\}^m$, take

$$
h_b=(1,1-2b_1,\ldots,1-2b_m),\qquad
\chi_b(x)=i^{h_b\cdot x}.
$$

Each character involves every coordinate. This family targets joint effects, and it excludes many other multivariate distributions. Section 6 removes that restriction.

A row contributes the address $u=x_{2:d}\bmod 2$ and phase $v=i^{\sum_jx_j}$. In one streaming pass increment $A_u$ by $v$ and increment $N$. Only integer real and imaginary counters are needed. Then

$$
z_b=\frac1N\sum_i\chi_b(x_i)
    =\frac1N\sum_u(-1)^{b\cdot u}A_u,\qquad
S=\sum_b |z_b|^2=\frac{D\|A\|_2^2}{N^2}.
$$

These identities follow from the sign encoding and Parseval. Write $k$ for the number of occupied keys after cancellation. It is at most $\min(N,D)$. The exact $S$ is available without computing a single frequency. It can be maintained during the stream by adding $2\Re(A_u^*v)+1$ to the running squared norm before each update. The software computes it from the summary once. The previous four-stage algorithm required 98 full row scans for the ten-variable case. Here the row iterator need only be consumed once. The public workflow tests this with a deliberately nonrewindable input.

## 2. Interacting pair dynamics and adaptive readout

Encode the logical state $|b\rangle$ in the one-excitation-per-species sector as $|-h_b,h_b\rangle$. For each bit $j$, a balanced rotation acts on all matched pairs of states differing in that bit. With $E_{bc}=a^\dagger_{-h_b}c^\dagger_{h_b}c_{h_c}a_{-h_c}$ and $b'=b\oplus e_j$, a dimensionless generator is

$$
L_j=\frac{\pi}{2}\left[I-\frac1{\sqrt2}
\sum_{b:b_j=0}(E_{bb}-E_{b'b'}+E_{bb'}+E_{b'b})\right].
$$

The $c$ operators represent the second species. The bracketed matrix has eigenvalues 0 and 2, so $\exp(-iL_j)$ applies one logical Hadamard. All pulses conserve total pair momentum. Sector-dependent phases and the balanced couplings generally do not commute. This is a logical scattering construction, with no claim that a spatially local oscillator device automatically realizes these couplings.

### Discover an unknown number of frequencies

Prepare $|A\rangle=\sum_u A_u|u\rangle/\|A\|_2$. An $m$-bit Walsh rotation $W=H^{\otimes m}$ gives

$$
W|A\rangle=\sum_b\frac{z_b}{\sqrt S}|b\rangle,\qquad
p_b=\Pr(b)=|z_b|^2/S .
$$

The inputs are complex bucket amplitudes. For ordinary observations a single normalized empirical-root state would give a different spectrum. We explicitly pay for loading the bucket state. If $S=0$ the model is uniform.

Select a magnitude cutoff $\tau$. The main test uses $\tau=2\sqrt{\log(4D/0.01)/N}$, as in the earlier experiment. This conservative choice follows by applying bounded-variable tail bounds to real and imaginary parts and taking a union bound over $D$ features. Let

$$
L=\min(D,\lfloor S/\tau^2\rfloor),\quad
T=\left\lceil 8 S\tau^{-2}\log(L/\delta)\right\rceil,\quad
c=\left\lceil T\tau^2/(2S)\right\rceil,\qquad \delta=0.01 .
$$

If $L=0$, directly return uniform. Otherwise measure $T$ prepared states and retain the candidate set $C=\{b:n_b\ge c\}$. The number of candidates $a=|C|$ is learned. No four-slot limit or repetition until success is used. A frequency with empirical $|z_b|\ge\tau$ has expected count at least $T\tau^2/S$. The binomial lower-tail bound and a union bound over at most $L$ such frequencies give

$$
\Pr(\text{any empirical mark missing from }C\mid A)\le\delta .
$$

This concerns the first screen only. It does not guarantee detection of every true population signal, or accurate phase estimates.

### Recover signed coefficients by interference

The first measurement loses the complex phases. For $a>0$ define $|r\rangle=a^{-1/2}\sum_{b\in C}|b\rangle$. Use a reference qubit, putting

$$
\frac{|0\rangle W|A\rangle+|1\rangle e^{i\theta}|r\rangle}{\sqrt2}
$$

through a Hadamard on that qubit. For $\theta=0,\pi/2$ the exact joint laws are

$$
P_\theta(b,t)=\frac14\left|\frac{z_b}{\sqrt S}
        +(-1)^t e^{i\theta}\frac{\mathbf1_{b\in C}}{\sqrt a}\right|^2 .
$$

The compiled implementation prepares the two branches jointly before the Walsh gates, using $W^\dagger|r\rangle$ on the reference branch. The only precomputed transform is of the chosen reference. No empirical $z_b$ is needed to generate these gates. This construction fixes the relative phase that separate uncontrolled preparations would lose.

With $R=\lceil 2NS\rceil$ shots per quadrature and $D_{\theta,b}=n_{\theta,b,0}-n_{\theta,b,1}$, the estimator is

$$
\widetilde z_b=\frac{\sqrt{aS}}R\left(D_{0,b}+i D_{\pi/2,b}\right).
$$

Every shot enters $R$, even when the address is outside $C$. Those outcomes contribute zero to the signed difference. If $C$ is empty there are no phase jobs and the result is uniform. Classical feed-forward selects the two phase circuits after discovery. The protocol has no postselection.

Conditional on $A,C$ the estimator is unbiased before the final cutoff. Its exact mean squared coefficient error is

$$
\mathbb E|\widetilde z_b-z_b|^2=\frac{S+(a-1)|z_b|^2}{R},\qquad
\sum_{b\in C}\mathbb E|\widetilde z_b-z_b|^2
\le\frac{(2a-1)S}{R}\le\frac aN.
$$

Use $J=\{b\in C:|\widetilde z_b|\ge\tau\}$ and output the compact density

$$
\widehat f(x)=1+
\frac{2\Re\sum_{b\in J}\widetilde z_b\overline{\chi_b(x)}}
{\max(1,2\sum_{b\in J}|\widetilde z_b|)} .
$$

It integrates to one by character orthogonality and is nonnegative by the triangle inequality. It takes $O(d|J|)$ arithmetic per new query. The last threshold and radial contraction can introduce bias. The risk calculations apply both operations before measuring the Hellinger distance of each returned model.

## 3. Exact classical simulation without a full spectral table

The classical Walsh transform evaluates every $z_b$ in $O(D\log D)$ after binning. There is a more decisive test when even $D$ is too large to store.

Split the sparse array according to its next input bit. For each remaining suffix $v$, form

$$
B_0(v)=A_{0v}+A_{1v},\qquad B_1(v)=A_{0v}-A_{1v}.
$$

Generate the next output bit $t$ with probability $\|B_t\|_2^2/(2\|A\|_2^2)$, then replace $A$ with $B_t$. The unperformed Hadamards on the other coordinates preserve each branch norm. Induction gives exactly the Born law of the entire address. A zero branch has probability zero and there are no rejected samples. At the last step the surviving scalar is $Nz_b$, including its phase. Each level has at most $k$ nonzero suffixes.

Thus the classical simulation needs $O(kd)$ arithmetic and $O(k)$ stored key-value entries per draw, assuming ordinary word operations on addresses. Bit costs for long keys and integer counters add polynomial factors. No $2^d$-length vector is needed. The implementation checks the full distribution on small grids and checks individual sampled numerators in 20, 48 and 80 dimensions.

For the phase stage draw a label from an equal mixture of the discovery law and the uniform distribution on $C$. Writing $w_b=z_b/\sqrt S$ and $r_b=e^{i\theta}\mathbf1_{b\in C}/\sqrt a$, sample the reference bit with probability

$$
\Pr(t=0\mid b)=\frac{|w_b+r_b|^2}{2(|w_b|^2+|r_b|^2)} .
$$

For a reference label, a direct sum over occupied bins gives its signed numerator. Updating the screen using the same observed counts simulates the complete adaptive process. The mathematical probabilities are exact, with ordinary floating-point evaluation in the supplied implementation. The cost scales polynomially with the number of requested shots, $N$ and $d$. The requested number of shots itself can grow exponentially. This proves an efficient simulation relative to shots for this family, without making a claim about arbitrary interacting quantum systems.

## 4. Runtime and preparation costs

The gate examples use a Gray-code tree of [uniformly controlled rotations](https://arxiv.org/abs/quant-ph/0407010) with a diagonal phase circuit. The dense implementation takes $2D-4$ CNOTs per discovery preparation and $4D-4$ per quadrature preparation, plus single-qubit gates. These are counts for the supplied compilation, not universal lower bounds. A sparse loader could reduce the cost on sparse inputs. The preceding classical sampler already works with sparse inputs. No unit-cost quantum random-access oracle or reusable copy of an unknown state was assumed.

In the five-signal benchmark the median was **5,340 preparations** and **9,618,576 logical CNOTs** per fit. The direct Walsh learner, including 1,024 predictions, took **0.766 ms** median on one CPU thread. The corresponding simulation using the full transformed probability law and multinomial draws took **0.838 ms**. Neither CPU time estimates a physical quantum runtime. To beat that measured CPU time with this particular gate count would require more than 12 billion aggregate logical CNOTs per second even if all other costs were free. The comparison is a resource target only.

A separate timing check used the actual three-program export and the recorded measurement histograms for the five-signal gate example. Across 20 warm runs, processing the rows, generating the QASM, decoding the two rounds and making 1,024 predictions took **12.141 ms** median even with the device replies supplied immediately. The direct Walsh path took **0.899 ms** on the same data. The exported job would additionally execute 1,338 discovery shots and 2,138 shots per quadrature, totaling 10,104,904 logical CNOTs. This result is specific to the supplied Python exporter and the one fixed dataset. It does not bound an optimized native controller.

The growth in shots has a statistical cause. For independent rows and true moments $\mu_b$,

$$
\mathbb E S=\frac DN+\left(1-\frac1N\right)\sum_b|\mu_b|^2 .
$$

With distinct row addresses $S=D/N$ exactly. Noise in exponentially many frequencies dilutes the discovery probability for each useful direction. Selected one-signal examples with $N=1,024$ illustrate this cost. Phase shots assume a nonempty screen.

| Dimensions | Occupied bins | $S$ | Discovery shots | Shots per quadrature | Dense logical CNOTs |
|---:|---:|---:|---:|---:|---:|
| 6 | 32 | 0.203 | 274 | 416 | 119,608 |
| 10 | 412 | 0.676 | 820 | 1,384 | 6,494,192 |
| 14 | 950 | 8.156 | 10,622 | 16,704 | 1,268,568,072 |
| 18 | 1,016 | 129 | 180,319 | 264,192 | 324,292,099,716 |
| 20 | 1,021 | 514 | 738,342 | 1,052,672 | 5,189,422,706,536 |

These large counts are arithmetic extrapolations from the loading circuit. The large programs were not executed. Single-pass input solves repeated raw data access. It leaves a state-preparation and measurement cost that grows rapidly with dimension.

## 5. A physical one-pass alternative without state reloading

Use $D$ oscillator memories, one per parity bucket. For each row apply the single-mode displacement generated, in unit time and $\hbar=1$, by

$$
H_i=i\alpha(v_i a^\dagger_{u_i}-v_i^*a_{u_i}).
$$

Displacements at the same address add up to a global phase. After the stream a balanced Walsh interferometer on the oscillator modes yields coherent amplitudes $\alpha Nz_b/\sqrt D$. Each of the $m$ stages mixes $D/2$ pairs using beam splitters and phase shifts. A simultaneous heterodyne readout supplies both quadratures. Its calibrated complex variance is $D/(\alpha^2N^2)$ in the ideal coherent case. All modes are measured once. This uses a physically large bank with a sparse output selected after measurement.

For an entangled version, initialize a signal and an idler in a two-mode squeezed state per address, and displace only the signal. Apply identical real Walsh networks to both banks. Read the commuting differences $X_s-X_i$ and sums $P_s+P_i$ with balanced couplers and homodynes. In units $[X,P]=i$, each joint quadrature has variance $e^{-2r}$ before loss. With equal pure loss $\eta$ on both arms after encoding, calibrated estimates satisfy

$$
\widetilde z_b=z_b+\sigma\xi_b,\qquad
\sigma^2=\frac{D}{\alpha^2N^2}\left(e^{-2r}+\frac{1-\eta}{\eta}\right),
\qquad \mathbb E|\xi_b|^2=1 .
$$

Here the $\xi_b$ are independent circular complex Gaussian variables. The real interferometers preserve the cross-covariance proportional to the identity. This gives an exact classical simulation by a Walsh transform and independent Gaussian draws, consistent with [classical simulation of Gaussian processes](https://arxiv.org/abs/quant-ph/0109047) and the [Gaussian quantum information review](https://arxiv.org/abs/1110.3234). The code also checks the full 16-mode covariance transformation directly.

The model assumes lossless storage during the stream, stable phase references and equal readout loss. It does not model accumulated storage decay, detector saturation, address routing costs or finite bandwidth. Unequal dwell times would weight the observations differently. No device feasibility claim follows from the idealization.

At $r=0.7$, $\eta=0.8$ and $\alpha=0.25$, compare the entangled receiver against a coherent one with the same realized stored photon count $E=\alpha^2\|A\|^2+2D\sinh^2r$. The coherent comparator has $\alpha_{\rm eq}^2=E/\|A\|^2$. This is a conditional resource control using the recorded norm. It is not a preset live gain. On the fresh five-mode test, mean H was 0.01021 with squeezing, 0.01132 with this coherent control, and 0.00924 with the ordinary classical transform. A sensor noise benefit alone does not establish a computational advantage over a computer already given the observations.

## 6. Numerical evidence

The metric is $H(f,g)=\sqrt{1-\int\sqrt{fg}}$. Each data set generates a model, then its distance to the population is calculated. Averages include every readout, including empty models. No curve is evaluated by giving the estimator the true support.

### Sparse trial

The benchmark used 10 variables, 16,384 observations and 512 possible signed directions. For each support size $s>0$ choose directions uniformly without replacement, phases independently uniform, and coefficients of magnitude $0.4/s$. Generate from the compact density in Section 2 with these true coefficients. The null law is uniform. Uniform jitter within cells produces continuous densities. Every proper marginal is uniform, since each term vanishes on averaging any one coordinate. Risk is evaluated exactly over the $4D$ parity and phase configurations with their population weights.

The primary study used 32 datasets per size and 24 independent repetitions of the quantum measurement process per dataset. The higher precision control uses eight times the shots per quadrature with the same first screen. The Walsh comparator evaluates the same prediction rule and cutoff using exact empirical coefficients.

| True modes | Direct Walsh H | Qubit H | Qubit H with 8× phase shots | Correct final qubit support |
|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 100% |
| 1 | 0.00384 | 0.00476 | 0.00400 | 100% |
| 2 | 0.00627 | 0.00779 | 0.00646 | 100% |
| 3 | 0.00639 | 0.00866 | 0.00677 | 100% |
| 4 | 0.00807 | 0.01047 | 0.00841 | 100% |
| 5 | 0.00885 | 0.01142 | 0.00927 | 100% |
| 6 | 0.01120 | 0.01715 | 0.01168 | 79.95% |
| 7 | 0.04507 | 0.04702 | 0.04555 | 2.73% |
| 8 | 0.06307 | 0.06115 | 0.06326 | 0% |
| 12 | 0.05848 | 0.05846 | 0.05848 | 0% |
| Mean | **0.02112** | **0.02269** | **0.02139** | **68.27%** |

The discovery screen contained every empirical mark in all 7,680 repetitions. Substituting the exact scores for the selected candidates reproduced the direct estimator. The extra error comes from estimating phases and magnitudes, including how that noise changes the final threshold decisions. In the five-mode condition the paired H increase was 0.00258 with an approximate 95% interval of [0.00235, 0.00280] across the 32 independent datasets.

### Was the apparent gain at eight modes real?

At eight directions each true amplitude is 0.05, just below the original cutoff of about 0.0546. Additional measurement noise sometimes pushes a useful coefficient above that cutoff. This prompted a separate 224-dataset comparison at 0, 4, 5, 6, 7, 8 and 12 directions with 16 repetitions per dataset. The alternative cutoff $\sqrt{2\log D/N}\simeq0.0276$ was applied to both methods. It uses a less conservative rule with no promise of the original false-alarm bound.

| Eight-signal test, 32 fresh datasets | Direct Walsh H | Circuit H | Mean paired difference, circuit minus Walsh |
|---|---:|---:|---:|
| Original cutoff | 0.06413 | 0.06118 | −0.00295 [−0.00442, −0.00148] |
| Lower cutoff | **0.01105** | **0.01495** | +0.00390 [+0.00352, +0.00428] |

The favorable comparison at a fixed cutoff is reproducible. It disappears when the classical comparator can use the same lower cutoff. At the null law the lower cutoff also raised the qubit mean H to 0.000985 while the direct comparator scored zero. The intervals are paired Student intervals using one mean per dataset. These are exploratory comparisons on the stated populations.

### General multivariate extension

For a full grid $(\mathbb Z_B)^d$ with $M=B^d$, use the count array $A_x=n_x$ from one scan, prepared with amplitudes proportional to $n_x$ to obtain probability moments. Replace Walsh rotation by one positive-sign quantum Fourier transform per axis. Now $S=M\sum_x(n_x/N)^2$. Screen every frequency, retaining one representative per nonzero conjugate pair. The zero frequency and the unused conjugate labels still consume shots and appear in the probability normalization. The threshold is $\sqrt{\log M/N}$ for both model fits.

For compact positive readout, fill the conjugate partners, use real coefficients on self-conjugate indices and let $g(x)=\sum_{k\ne0}y_k\exp(-2\pi i k\cdot x/B)$ be the resulting real series. Return the continuous piecewise-constant density

$$
\widehat f(x)=\frac{(1+g(x)/2)^2}{1+\sum_k|y_k|^2/4}.
$$

Orthogonality gives normalization. A list of coefficients suffices for evaluation. The benchmark materializes a small grid for risk calculations. This rule is a modeling choice, different from the linear signed-feature rule. It is used identically for the circuit and its exact classical counterpart.

There are 24 independent datasets at each of two sample sizes for each of six populations, with eight circuit repetitions per dataset. The sample sizes are 4,096 and 65,536. Integration uses analytic weights for the block law, a converged Fourier integral for the joint cosine, and scrambled Sobol quadrature of the true square root within cells for the others. The comparison includes a classical 75/25 held-out likelihood selector choosing among spectral, root-cosine, dyadic histogram, uniform and raw fits. Its model selection uses the training rows only and refits on the full data. It can accumulate the training and validation histograms during one row pass.

| Population | Dimensions | Qubit H | Same series with exact empirical scores | Classical selection H |
|---|---:|---:|---:|---:|
| Curved periodic ridge | 2 | 0.07004 | 0.06702 | 0.05747 |
| Periodic chain | 4 | 0.15155 | 0.14754 | 0.12854 |
| Beta mixture | 4 | 0.27609 | 0.27275 | 0.20859 |
| Six-way interaction | 6 | 0.20685 | 0.20359 | 0.20342 |
| Block density | 3 | 0.20975 | 0.20302 | 0.02840 |
| Conditional beta density | 4 | 0.46683 | 0.46284 | 0.43727 |
| Mean over 288 datasets | **0.23019** | **0.22613** | **0.17728** |

The median preparation count across datasets, averaging over repeated readouts per dataset, was about one million. The sparse branch sampler extends to this grid by taking a length-$B$ transform on each group of stored entries with equal remaining coordinates and sampling one frequency digit by its squared norm. Unperformed axis transforms preserve those norms. For fixed $B$ this again has polynomial cost per shot in occupied cells and dimension. A reference readout adds work linear in the number of selected labels or less with indexed membership.

## 7. Verification and interpretation

- A replay of 16 serialized OpenQASM 2 programs, including signed and full-grid transforms, matched the output formulas within $7.8\times10^{-16}$ per probability. The tested circuits use 3 to 10 qubits.
- The sparse prefix sampler and phase mixture agreed with the full laws within $1.7\times10^{-16}$ on small tests. The high-dimensional checks used direct coefficients at sampled addresses, without claiming a full fit in 80 dimensions.
- The audit rebuilt all 832 independently seeded datasets, including the follow-up. Timing records are machine-dependent. The analytical simulation uses the transformed coefficients to generate Born probabilities only. The circuit-building workflow reads the input summary and the preceding measurement histogram.
- An empty screen returns a uniform density. In a six-variable gate example the screen contained three candidates and all three fell below the final cutoff. Its empty result is retained.

The contribution is an adaptive estimator with one-pass acquisition and a compact readout. The classical calculation explains why the extra coherent processing does not establish either computational hardness or better statistical accuracy. A future candidate needs a measured distribution that escapes the sequential norm calculation while still returning enough phase information to make useful predictions.
