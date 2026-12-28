# Local Droplet couplings from the self-dual ignorance action

## Answer in brief

The original action determines statistical interactions and a training criterion. Once a hardware graph and pulse family are supplied, it gives a constructive rule for updating each coupling. The action alone leaves the graph, Hilbert-space phases, time scale and dynamical law open.

I tested two local realizations. The first learns the individual Pauli couplings of a signal–memory ladder. The second moves a single memory qubit along the signal chain and back. Both are exactly classically simulable at the stated physical depths. The second improved on the unrestricted minimum of the *same* action in average Hellinger error on the main suite, but a compact classical estimator was both more accurate on average and much faster. None of the experiments used physical quantum hardware.

## 1. What comes from the original functional?

**Primary sources in the supplied research tree.** The definitions are in Spacetime_From_Ignorance.tex, lines 98–105 and 137–145, with the distinction between the unconstrained and normalized problems at 260–273. Line 92 explicitly separates the statistical amplitudes from a unitary phase principle. TOI-droplet/exploration/NOTES.md, section 1, lines 6–31, gives the joint observation and escort variation and its Gram representation. I use the corrected escort coefficient $\beta\nu$ and the unnormalized model weights. The primary experiment is an inference design, independent of the helicity experiment in version 5.

For normalized models $p_i$, normalized candidate density $q$, and $f_i=\sqrt{p_i}$, $r=\sqrt q$, the original divergence satisfies $I_{1/2}(p_i:q)=2\|f_i-r\|^2=4(1-f_i^Tr)$. Put $z_i=\sqrt{\eta_i}$ and $c_i=\sqrt{\pi_i}$. The self-dual escort action becomes

$$
\mathcal A(z,r)=2\|z-c\|^2+
8\beta\sum_i z_i(1-f_i^Tr),\qquad z\ge0,\ r\ge0,\ \|r\|=1 .
$$

With columns $F=[f_1,\ldots,f_K]$, its two exact coordinate minimizers are

$$
z_i^*=[c_i-2\beta(1-f_i^Tr)]_+,\qquad
r^*=\frac{Fz}{\|Fz\|}\quad(Fz\ne0).
$$

Replacing the escort term by the expectation of a diagonal observable on amplitudes $z_i$ would use $z_i^2$ and change the functional. Here the training algorithm explicitly uses the linear dependence on $z_i$.

Eliminate $r$ and differentiate where $L=\|Fz\|>0$ and the active set is stable. Write $u=Fz/L$. The resulting statistical response matrix is

$$
\boxed{\nabla_z^2\mathcal A_{\rm red}
=4I-\frac{8\beta}{L}F^T(I-uu^T)F.}
$$

This is the direct coupling supplied by ignorance minimization. The off-diagonal terms involve centered overlaps. They can have either sign and need not vanish for models assigned to distant qubits. The numerical Hessian check gave maximum absolute error $6.63\times10^{-11}$ and all ten possible off-diagonal pairs were present in a five-model example.

A real symmetric curvature matrix is insufficient to determine local unitary dynamics. For example, any environment-only unitary after the last interaction leaves $r_x=\|\Psi_{x,:}\|$ unchanged. Arbitrary final signal phases do too. Even a known gate only fixes a pulse area up to generator choices and periods. A duration $\tau$ is needed to turn a dimensionless angle into a coupling in energy units. Locality in a bit register also differs from proximity of cells in the statistical manifold.

## 2. A conditional derivation of learned Pauli pulses

Take the persistent two-leg ladder from the preceding experiment. Each period consists of local $Y$ pulses, then $Z$ and nearest-neighbor $ZZ$ pulses within each leg, then $XX$ pulses across rungs. Its piecewise Hamiltonian on one time interval is

$$
H_\ell=\frac{\hbar}{\tau_\ell}\theta_\ell P_\ell,\qquad
P_\ell\in\{Y_{aj},Z_{aj},Z_{aj}Z_{a,j+1},X_{S,j}X_{E,j}\}.
$$

Here $a$ denotes the signal or the environment. The order matters. No observation of the memory is made during training-state propagation or circuit execution. For joint amplitudes $\Psi_{xe}$ the signal root is $r_x=\sqrt{\sum_e|\Psi_{xe}|^2}$. Every signal outcome contributes.

For fixed optimal $z$ let $w=Fz$. The remaining problem is to maximize $w^Tr$. For the current state define a tangent target

$$
T_{x,:}=w_x\,\frac{\Psi_{x,:}}{\|\Psi_{x,:}\|}.
$$

Use any unit row direction on a zero row. By Cauchy–Schwarz, $\mathrm{Re}\langle T,\Psi'\rangle\le\sum_x w_x\|\Psi'_{x,:}\|$ with equality at the current state. This bound treats complex phases, sign changes and the memory trace correctly.

Freeze $T$ for a sweep. Let $B$ be the pre-gate state and $C$ the tangent target propagated backwards through the updated suffix. Since $P_\ell^2=I$,

$$
\mathrm{Re}\langle C,e^{-i\theta P_\ell}B\rangle
=a\cos\theta+b\sin\theta,\qquad
a=\mathrm{Re}\langle C,B\rangle,\quad b=\mathrm{Im}\langle C,P_\ell B\rangle.
$$

The exact maximizer of this **local bound** is

$$
\boxed{\theta_\ell^*=\operatorname{atan2}(b,a),\qquad
J_\ell^*=\frac{\hbar}{\tau_\ell}\theta_\ell^*.}
$$

Retain the old angle if the score is flat. Iterate backward through the gates, then recompute $z$ and $T$. Every coordinate can retain its old value. The frozen bound cannot decrease, it started tight, and the subsequent exact weight update cannot increase the action. This proves descent at completed sweeps. It does not prove global circuit optimality, a unique physical dynamics or improved population Hellinger risk. The coefficients require state and target contractions, which are computed classically in this experiment.

### Direct test on the full ladder

The three-period ladder with separate learned coefficients for every pulse lowered the action in all 48 sweeps over six small tests. On the 8+8-qubit ridge example, the action fell from 2.19512 to 1.01123. The final cell Hellinger distance was 0.23146, versus 0.09235 at the unrestricted classical optimum. On the 8+8 independent-bit example it achieved 0.02461 versus 0.08943 unrestricted, but a simple classical product model reached 0.01723. A separate note in the ladder directory gives all six tests and the dephasing control. Each diagnostic uses one sample and discrete cell Hellinger distance.

For the exported 4+4 ridge example, the first four $XX$ areas are approximately $(-0.021421,0.067149,-0.080648,0.038014)$ radians in the convention $e^{-i\theta XX}$. The package contains all 78 areas and the input count vectors. Independent replay of the serialized circuit with 190 elementary gates gave maximum marginal error $7.15\times10^{-16}$.

## 3. A more economical local implementation

For the repeated multivariate study, I used one persistent two-level memory initially in $|0\rangle$ and $m$ signal qubits in $|+\rangle^{\otimes m}$. The memory visits signal bits in the order $0,1,\ldots,m-1,m-2,\ldots,0$. SWAP gates implement this path on a line. At each encounter allow a real two-qubit rotation $G\in SO(4)$ instead of one Pauli pulse. This is a second design with the same training objective.

Reshape $B,C$ to four rows indexed by the two active qubits. The local linear objective is $\mathrm{Tr}[(CB^T)^TG]$. If $U\Sigma V^T=CB^T+\epsilon G_{\rm old}$, its proximally stabilized maximizer is

$$
G_{\rm new}=U\operatorname{diag}(1,1,1,\det(UV^T))V^T.
$$

The tiny $\epsilon=10^{-10}$ adds a preference for the old gate in undetermined directions. Since $\mathrm{Tr}(G_{\rm old}^TG)\le4$, this update also cannot decrease the original linear bound. The code starts from fixed small rotations independent of the data. It decomposes each learned gate into six two-level rotations by Gray-ordered QR. Each plane is a one-bit controlled rotation $e^{-i\theta P_b\otimes Y}$, with $P_b=(I+(-1)^b Z)/2$. Thus the actual pulse generator is a sum of local $Y$ and $ZY$ terms. The gate order and signs are specified in circuit.py.

## 4. Can the Hamiltonian resist classical simulation?

For the ladder, group signal and environmental qubits by rung. Each crossing $ZZ$ gate has operator Schmidt rank at most two. Only two such gates cross an adjacent cut per period. Starting from a product, the spatial Schmidt rank after $D$ periods is bounded by $4^D$, hence at most 64 for three periods. Learning the angles does not change this bound. It makes no claim for depth that grows without bound.

For the travelling memory each cut is crossed by a two-dimensional memory index once in each direction. The paired index has dimension four. More explicitly, with forward and backward gates $G_j^+,G_j^-$ and input signal $|+\rangle$, the site tensor is

$$
A_j^s[(l,r),(a,b)]=\frac1{\sqrt2}\sum_{x,y}
(G_j^+)_{ya,xl}\,(G_j^-)_{sr,yb}.
$$

At the far end a single gate turns the memory around. At the near end set the initial memory index to zero and retain the final one. This builds an exact matrix product state with bond dimension at most four. The standard connection between sequential ancilla coupling and matrix product states is discussed by [Schön et al.](https://arxiv.org/abs/quant-ph/0501096). The two-pass construction and checks here are specific to this implementation.

The suffix contraction and conditional draws in mps.py require $O(m\chi^3)$ arithmetic per sample including setup, with $\chi\le4$. Filling an explicit table entails at least $M=2^m$ output entries. The implemented dense training sweep costs $O(mM)$ for fixed model count and memory, since each local update visits the joint amplitudes. The exact classical sampler needs no access to those arrays once the gates are known.

The matrix product implementation reproduced the fitted records across all 320 main and stress trials within $9.37\times10^{-17}$, including selected path probabilities. Random gates on a separate 64-signal-qubit plus one-memory circuit generated 256 draws at bond dimension four. This last test concerns sampling only. It did not train on a $2^{64}$-cell table. Independent gate-by-gate replay of 20 small to medium circuits agreed to within $1.17\times10^{-15}$ in probability.

## 5. The unrestricted classical solution to the same action

The primary choices are $c_i=1$, $\beta=0.49$, and four models. All weights remain positive because $2\beta<1$. This prevents a dead initial fit and isolates local regularization. A separate $\beta=1.5$ clipping check in structure.py suppresses one distant point model and lowers the action from 2.60064 to 2.02093 on the three surviving diffuse models. No claim of optimal $\beta$ is made.

Write $b=2\beta$, $a=(1-b)\mathbf1$, and $G=F^TF$. Eliminating $z$ converts minimization into maximization of $\|a+bF^Tr\|^2$ over nonnegative unit roots. Solve the scalar secular equation

$$
\left\|F(LI-bG)^{-1}a\right\|=1,\qquad L>b\lambda_{\max}(G).
$$

The left side decreases from infinity to zero by the eigendecomposition and the positive leading overlap. The vector $r_*=F(LI-bG)^{-1}a$ is nonnegative by the positive series expansion of the inverse. It satisfies $Lr_*=Fa+bFF^Tr_*$. The difference in maximized score between $r_*$ and any unit $r$ is

$$
b(r_*-r)^T(LI-bFF^T)(r_*-r)\ge0.
$$

This proves global optimality for the chosen regime. Only a four-by-four Gram matrix and a scalar solve are needed. The action is a data-fit objective, and its unrestricted minimum can overfit finite observations.

## 6. Statistical experiment and classical controls

The input consists of ordinary data rows in the unit cube. There is no quantum source or prepared amplitude oracle. Four continuous laws at two sample sizes contribute 32 independent trials each. The additional stress suite uses 16 trials per condition for two other laws and two sample sizes. The follow-up uses 64 fresh draws from the same 4D mixture, making 384 distinct data sets in total, separate from the six small ladder diagnostics.

Each candidate fit uses four model densities. Split its available rows into four contiguous groups and omit one group at a time. Use $(n_{-i,x}+0.01)/(N_{-i}+0.01M)$ on each cell. The four estimates overlap and are not treated as independent observations. The outer 75% / 25% split selects 1, 2, 4, 8, 16, 32 or 64 training sweeps by held-out log loss, followed by a refit on all data. Validation uses a 0.001 uniform floor. With sampled outputs it also uses a half-count per bin in the validation histograms only. The final frequency table uses every raw outcome. The exact unrestricted comparator has no tunable stopping point and uses all rows.

The compact classical estimator selects among thresholded Fourier masses, thresholded cosine roots, empirical counts and coarser dyadic histograms. The separate tensor estimator applies tensor-train singular value truncation to the unrestricted root, validates ranks one through four, then squares and normalizes the reconstructed vector. This is a statistical comparator, distinct from the exact classical contraction of the circuit. There is also a wider spectral and Gaussian search and the previous transient estimator.

For cells $C_x$ with volume $1/M$, the measured distance is

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(y)}\,dy}.
$$

This uses the generating density only for evaluation, including within-cell variation. Integration uses eight scrambled Sobol rules of $2^{19}$ points, exact block integrals or a checked Fourier calculation for the six-way interaction. The maximum estimated integration standard error on the primary suite was $4.92\times10^{-6}$.

| Population | N | Local circuit | Compact classical | Unrestricted | Simulated shots |
|---|---:|---:|---:|---:|---:|
| 2D ridge, $16^2$ cells | 4,096 | .07581 | .06338 | .10425 | .07641 |
| 2D ridge | 65,536 | .05385 | .04763 | .05125 | .05852 |
| 4D chain, $8^4$ cells | 4,096 | .21445 | .13738 | .38327 | .23814 |
| 4D chain | 65,536 | .19289 | .12132 | .15328 | .21478 |
| 4D mixture, $8^4$ cells | 4,096 | .21327 | .22214 | .34180 | .23553 |
| 4D mixture | 65,536 | .19678 | .19436 | .20686 | .21599 |
| Six-way interaction, $4^6$ cells | 4,096 | .24314 | .20376 | .46507 | .25946 |
| Six-way interaction | 65,536 | .23933 | .20280 | .22116 | .25464 |

### The training criterion and the statistical question differ

Over 11,828 completed sweeps in the selected primary refits, the action never increased beyond numerical tolerance. Its mean fell from 2.69694 to 1.11624. The unrestricted solution reached a much lower mean action of 0.25515, but its population $H$ was 0.24087, versus 0.17869 for the circuit. Restricting the representable roots and stopping the fit can regularize this particular estimation problem.

Holding the learned pulses fixed and dephasing the travelling memory at the turn worsened mean $H$ to 0.27636. The coherent fit was better on 253 of 256 data sets. The median change in the measured law was 0.23280 in total variation. This tests dependence on coherence for the fitted circuit. A retuned classical competitor is still necessary. Removing all entangling gates and fitting product rotations gave mean $H=0.35758$.

### Overall results and runtime

| Method | Mean H | Median CPU ms |
|---|---:|---:|
| Compact classical | .14910 | .791 |
| Previous transient formula | .14911 | 2.150 |
| Broader classical search | .15066 | 5.025 |
| Tensor estimator, ranks 1–4 | .15993 | 2.103 |
| Learned local circuit, exact | .17869 | 46.899 |
| Learned local circuit, 65,536 shots per program | .19418 | See host timing below |
| Unrestricted action optimum | .24087 | .359 |
| Empirical histogram | .25356 | — |

Against the compact estimator the local circuit won 39 of 256 trials on $H$, zero on runtime, and zero on both. The paired mean difference was $+0.02959$, with nominal 95% interval $[+0.02838,+0.03081]$. Against the classical tensor estimator the difference was $+0.01876$ with interval $[+0.01752,+0.02000]$. Estimates use paired within-condition differences, equal condition weights and a Satterthwaite approximation. They quantify variability on the tested populations. There is no adjustment for multiple comparisons. The stress suite gave local $H=0.35265$ versus compact $0.23269$.

The main timings include ordinary inputs, fitting and selection where applicable, refitting, and returning all cell probabilities. They are medians of three randomized interleaved repetitions for each input after warm-up. The tensor estimator was timed in a separate pass with three repetitions. The classical implementation of local training used compiled C++ and Eigen for the inner sweep. The main timing omits truth integration and circuit verification. It is a CPU measurement. Once gates were trained, their entire exact output table took a median 0.207 ms in the separate tensor contraction pass.

**Finite shots and device cost.** Seven validation programs and the refit use 524,288 shots per fit at the primary setting. The controller receives ordinary data, optimizes the gates using classical amplitudes, and emits the eight circuits. Even assuming instantaneous device replies from a cached count trace, it took a median 57.35 ms versus 0.94 ms for the compact competitor on that separate pass. It was slower on all 256 inputs. The median compiled width was 13 qubits and the estimated CNOT count was 179,306,496 across all shots, counting each SWAP as three CNOTs. These are design costs before physical mapping, not fundamental lower bounds. A full small gate replay kept all 524,288 signal outcomes and reproduced every count at the same seed. No hardware timing, device-noise data or claim about every potential implementation is implied.

With finite validation alone the main mean $H$ was 0.17876. With only final readout sampled it was 0.19422. The main degradation came from converting the state to a probability table.

## 7. Additional checks prompted by the results

**Longer fitting.** The 64-sweep cap won on 167 of the 256 primary fits. I therefore expanded validation to 128 and 256 sweeps on the same cases. The mean improved to 0.17466, still above 0.14910 for the compact baseline. The new upper limit won on 131 cases. These data do not demonstrate convergence to the best possible local fit. Increasing training sweeps changes the coefficients, without adding physical interactions to the deployed circuit.

**Fresh replication of the strongest setting.** The local method beat the compact comparator on 30 of 32 original 4D mixture trials at $N=4096$. In 64 additional independent trials from that law, the original local method won all 64 with exact probabilities. Its mean was 0.21367 versus 0.22259 for the compact model. The classical tensor estimator reached 0.21331. The difference between local and tensor was +0.00036 with nominal 95% interval [−0.00030,+0.00102]. With the expanded training budget, local reached 0.21235, a small conditional improvement over tensor of 0.00096 with nominal interval [0.00050,0.00141] in its favor. This result is exploratory and specific to the chosen law. The original learned fit required 60.07 ms versus 2.09 ms for tensor and 0.70 ms for compact in a single-pass timing check on these new rows. The learned fit never won on time.

| Shots per circuit, original schedule | Mean H | Wins over compact | Wins over tensor |
|---:|---:|---:|---:|
| 65,536 | .23513 | 0/64 | 0/64 |
| 262,144 | .21952 | 51/64 | 0/64 |
| 1,048,576 | .21547 | 61/64 | 16/64 |
| 4,194,304 | .21401 | 64/64 | 35/64 |
| Exact probabilities | .21367 | 64/64 | 36/64 |

The shot sweep repeats model selection and readout on those same 64 data sets. Each row uses eight programs per fit. These are ideal multinomial draws with no hardware errors. No outcomes are accepted or rejected based on the flag, memory or fit quality.

## Interpretation

The most useful positive result is that local restrictions and coherent memory can regularize a noisy ignorance fit. The exact contraction and the rank-controlled classical fit separate that effect from a quantum computational advantage. The ladder and the travelling-memory model leave open other physical interactions, growing hardware depth and alternative observation models. These tests give no evidence of simultaneous runtime and Hellinger superiority for general multivariate density estimation.
