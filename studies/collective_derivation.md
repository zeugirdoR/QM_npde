# Collective Droplet learning with exact scores

## What the experiment established

A feedback Hamiltonian can move many density modes at the same instant. On a 16-cell test, 117 pair rotations were initially active and all 15 nonconstant density modes had nonzero initial velocity. The generator had full rank. Its values at two times failed to commute. The resulting state agreed with the independently calculated classical optimum to within $7\times10^{-12}$ in Euclidean norm.

The regularized model improved substantially on the earlier sequential Droplet and on two classical baselines. Against a classical estimator that directly smooths cell probabilities, the mean Hellinger difference across 768 fresh paired data sets was +0.00020, with a nominal 95% interval from −0.00023 to +0.00063. The interval contains zero. This is no evidence of a general advantage over the strongest comparisons. The same regularized optimum can be obtained classically on every individual data set.

These are CPU computations with exact learning scores up to numerical precision. No quantum device, state preparation oracle, finite-shot readout, or postselection was used. We consider the ideal accuracy question before attempting a hardware implementation.

## 1. Separate the statistical target from the dynamics

Partition $[0,1)^d$ into $M=2^m$ equal cells. A register of $m$ two-level Droplets represents a real state $\psi$ with

$$
\psi_x\ge0,\qquad \|\psi\|_2=1,\qquad
q_x=\psi_x^2,\qquad \widehat f(z)=M q_x \quad(z\in C_x).
$$

Use the convention $H^2(p,q)=1-\sum_x\sqrt{p_x q_x}$. From classical counts $n_x$ take the symmetric Dirichlet posterior with parameters $a_x=n_x+\alpha$, $a_+=\sum_xa_x$. Define

$$
r(a)=\frac{\Gamma(a+1/2)}{\Gamma(a)},\qquad
t_x=\frac{r(a_x)}{\sqrt{\sum_j r(a_j)^2}} .
$$

The Beta marginal gives $E[\sqrt{p_x}\mid n]=r(a_x)/r(a_+)$. Hence posterior expected squared Hellinger loss equals $1-C t^T\psi$ with $C=\|r(a)\|_2/r(a_+)>0$. The optimal unrestricted square root for this objective is simply $t$. No algorithm that exactly maximizes this same objective can improve on it in posterior expected loss.

Ordinary samples leave the true density unknown. “Exact scores” here means derivatives of the data-based training objective calculated without shot noise. The known synthetic density is used only in evaluation.

### How to learn many modes without fitting all the sampling noise

Use a symmetric positive definite matrix $B$ held fixed during a fit. Maximize

$$
\boxed{A_B(\psi)=\frac{t^T\psi}{\sqrt{\psi^TB\psi}}}
\quad\text{on}\quad \psi\ge0,\ \|\psi\|_2=1 .
$$

With $B=I$, this is the raw Hellinger objective up to a fixed positive scale and offset. With $B\ne I$, this is a regularized alignment criterion. The denominator penalizes amplitude in poorly supported modes. Its monotonicity does **not** imply monotonic improvement in either true Hellinger distance or raw posterior risk. Both the choice of penalty and the estimator's generalization must be checked statistically.

For the adaptive version let $F$ be an orthonormal multidimensional Fourier or cosine transform, $c=Ft$, $\sigma=1/(2\sqrt{N+\alpha M})$, and $a$ a threshold multiplier. Define

$$
d_0=1,\qquad
d_k=\max\left\{\frac1{32},
\frac{|c_k|^6}{|c_k|^6+(a\sigma)^6}\right\},\qquad
B=F^*\operatorname{diag}(1/d_k)F.
$$

The Fourier gains respect conjugate symmetry. This produces a real operator with eigenvalues in $[1,32]$. The sixth power, lower bound and noise scale are modeling choices. The scale is motivated by the large-count delta method for square roots and only sets the validation grid. At $a=0$ we use $B=I$ throughout. A smoother alternative uses $B=I+\rho L$, with $L$ the grid Laplacian under periodic or reflecting boundaries.

## 2. Derive the collective Hamiltonian

Write $z=\psi^TB\psi$. The exact gradient is

$$
g=\frac{t}{\sqrt z}-\frac{t^T\psi}{z^{3/2}}B\psi,
\qquad g^T\psi=0.
$$

On the nonnegative boundary define $u_i=0$ if $\psi_i=0$ and $g_i<0$, and $u_i=g_i$ otherwise. This removes only directions that would make a zero amplitude negative. In the interior $u=g$.

For $i<j$ put

$$
G_{ij}=i(|i\rangle\langle j|-|j\rangle\langle i|),\qquad
s_{ij}=u_i\psi_j-u_j\psi_i .
$$

The interior score is exactly the derivative of $A_B(e^{-i\theta G_{ij}}\psi)$ at zero. For distinct ordered $i<j<k$, $[G_{ij},G_{jk}]=iG_{ik}$. Rotations on overlapping cells are noncommuting. To see the connection to the earlier Droplets, a pair differing only in bit $a$, ordered from 0 to 1, has $G_{ij}=-Y_a|z_{\neg a}\rangle\langle z_{\neg a}|$ on the other bits. Expanding that projector gives a sum of the previous $Y_a Z_S$ terms. Arbitrary cell pairs require more general controlled operations.

Give each pair a positive weight. In the tests, $w_{ij}=1+(M/m)\mathbf1\{i,j\text{ differ in one bit}\}$. At each instant all channels act together through

$$
\boxed{H(\psi)=\hbar\kappa\sum_{i<j} w_{ij}s_{ij}G_{ij},\qquad \kappa>0.}
$$

This is a state-dependent feedback generator. For each frozen set of coefficients it is Hermitian. Updating the coefficients requires new information about the state. A single fixed, autonomous unitary on an unknown state would not supply this law. In particular, no efficient physical score oracle is assumed or demonstrated here.

### Why the scores add constructively

Schrödinger evolution gives the real equation

$$
\dot\psi_i=\kappa\sum_{j\ne i}w_{ij}(u_i\psi_j-u_j\psi_i)\psi_j .
$$

Every pair exchanges norm with opposite signs, so $d\|\psi\|^2/dt=0$. At a zero component, $\dot\psi_i=\kappa u_i\sum_j w_{ij}\psi_j^2\ge0$. The positive orthant is invariant. Wherever $g_i$ was clipped, $\dot\psi_i=0$, hence $g^T\dot\psi=u^T\dot\psi$. Consequently, along the projected flow, almost everywhere,

$$
\boxed{\dot A_B=\kappa\sum_{i<j}w_{ij}s_{ij}^2\ge0 .}
$$

This identity concerns simultaneous infinitesimal feedback. Finite frozen pulses or a finite product of approximate noncommuting gates need their own error analysis.

Equal weights alone collapse the sum to a rank-two generator $i\hbar\kappa(u\psi^T-\psi u^T)$. The enhanced one-bit edges prevent this collapse in general. The 16-cell test checks full rank and a nonzero commutator between two actual generators. The dense part can still be applied efficiently to a vector. At $M=4,096$ the formal sum contains 8,386,560 unordered pairs, including 24,576 enhanced ones. These counts describe terms, not an established gate count. The structured action costs $O(M\log M)$ classical operations per feedback evaluation using transforms and bit flips.

## 3. Identify the exact optimum, independently of the Hamiltonian

Consider the strictly convex classical problem

$$
y_* = \mathop{\rm argmin}_{y\ge0}
\left[\tfrac12 y^T B y-t^T y\right].
$$

For a unit nonnegative direction $v$, minimize first along the ray $y=rv$, $r\ge0$. The minimizer is $r=(t^Tv)/(v^TBv)>0$ and the value is $-A_B(v)^2/2$. Therefore

$$
\boxed{\psi_*=y_*/\|y_*\|,\qquad q_* = \psi_*^2 .}
$$

Strict convexity gives a unique solution. If $B^{-1}t\ge0$, it is the normalized filtered square root. When some components are negative, merely clipping that vector can give the wrong answer. The supplied solver enforces the nonnegative quadratic program. Its dual variable $z\ge0$ gives $y=B^{-1}(t+z)$, $y\ge0$, $y_i z_i=0$. We minimize $z^TB^{-1}z/2+z^TB^{-1}t$ on $z\ge0$ and stop at small complementarity residual.

### Why the feedback reaches this solution

For $w_{ij}\ge1$ the sum of unweighted squared scores is $\|u\|^2$ since $u\perp\psi$ and $\|\psi\|=1$. Put $A_*=A_B(\psi_*)$ and $\|v\|_B=\sqrt{v^TBv}$. By positivity and Cauchy–Schwarz,

$$
\|u\|\ge u^T\psi_*\ge g^T\psi_*
\ge \frac{\|\psi_*\|_B}{\|\psi\|_B}(A_*-A_B).
$$

Thus $\dot A_B\ge\kappa(A_*-A_B)^2/\operatorname{cond}_2(B)$. Integration shows that the objective gap tends to zero. Compactness and uniqueness imply convergence of the state. This proof includes active zero cells. For $B=I$, all $t_i$ are positive and the stronger inequality $\dot A_I\ge\kappa(1-A_I^2)$ follows. In either case the limiting state is independent of the enhanced edge weights. They change the learning trajectory.

**Implication.** The classical quadratic program has exactly the same final Hellinger distance for every possible truth and training table as this converged Hamiltonian. Any advantage over another estimator at convergence is a property of the statistical objective and tuning. No strict accuracy advantage over all equally informed classical procedures can be attributed to noncommutation here.

## 4. Independent numerical checks

- **Simultaneity.** On a four-qubit, 16-cell example with a reflecting penalty, the number of nonzero initial pair scores was 117 of 120. The derivatives of all 15 nonconstant cosine coefficients of the density had magnitude above $10^{-10}$. The initial real generator had rank 16. The Frobenius norm of the commutator of generators at 0 and 0.3 was 0.04175 in the chosen units.
- **Direct integration.** Explicit pairwise matrix construction and a high-order ODE solver gave initial objective slope 0.17406687169. A central difference of exact frozen matrix exponentials agreed within $10^{-10}$. The objective rose from 0.956399 to 0.988409. The amplitude error versus the classical endpoint was $6.95\times10^{-12}$, and the largest norm drift was $3.18\times10^{-13}$.
- **Change the couplings.** With uniform pair weights the amplitude trajectory differed by 0.04994 in Euclidean norm at time 0.3. The limiting error relative to the same solution was below $3\times10^{-13}$ at time 30. These are dimensionless integration times.
- **Active constraints.** Of 100 independent small quadratic-program checks, 84 had zero cells. A Cholesky-based nonnegative least-squares solve and the transform-based dual solver agreed to within $2.86\times10^{-11}$ in amplitude norm. The algebraic slope identity also held at deliberately constructed boundary states.
- **Representative large cases.** Numerical integration of the projected feedback from the uniform state for the first fresh fit in each of 12 settings gave maximum amplitude error below $2\times10^{-7}$ relative to the convex endpoint. Finite-step projection is a numerical integrator, not a physical gate. The full statistical benchmark used the proved endpoint, avoiding any dependence on integration time or step size.

## 5. Paired experiments under continuous Hellinger loss

### Inputs, output and tuning

The primary experiment used four previous test laws, each at 4,096 and 65,536 rows, with 32 fresh paired data sets per setting. The first two pilots per setting used separate seeds and were excluded. The four laws are a curved periodic ridge in two dimensions, a periodic chain in four dimensions, a two-component mixture of independent Beta coordinates in four dimensions, and a six-way periodic dependence with uniform proper marginals. All methods produce the same type of piecewise-constant probability density, on grids of $16^2$, $8^4$, $8^4$ and $4^6$ cells respectively. In particular, the six-dimensional resolution is coarse.

We chose the objective from 63 options with validation log loss on the last 25% of the observations. The model was then refitted on all observations. The options were the uniform starting state plus 31 choices for each of $\alpha=0.5$ and $0.05$. Each prior allowed the raw fit, ten thresholds per Fourier or cosine basis, and five Laplacian strengths per boundary convention. The threshold multipliers were 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6 and 8. The Laplacian strengths were 1/64, 1/16, 1/4, 1 and 4. The tiny uniform floor in validation log loss is shared across the classical comparisons and does not enter evaluation. The second pseudocount choice and the mode penalties extend the prior sequential experiment. The raw and fixed-prior ablations isolate their effects.

The prior sequential estimator used its original exact count-derived slopes and validation gain rule. The Gaussian estimator selects a grid bandwidth and boundary rule. The Walsh estimator thresholds the posterior square root, including intermediate cutoffs. A stronger direct spectral competitor operates on empirical **probabilities**, uses hard or continuous shrinkage of Fourier or cosine coefficients, and includes the Gaussian alternatives. It also selects by validation log loss. Both spectral procedures can be run entirely on a CPU. No test density, true label or quadrature value enters fitting.

For truth $f$ and grid masses $q_x$ we report ordinary Hellinger distance

$$
H(f,\widehat f)=\sqrt{1-\sum_x\sqrt{q_x}\int_{C_x}\sqrt{M f(z)}\,dz}.
$$

The integral includes the error within each cell. We estimated it by eight scrambled Sobol rules with $2^{19}$ points each. The six-way example used a more precise one-dimensional Fourier reduction with cell-integration factors, verified at 64 and 128 harmonics. This accounts for the small difference from previous quadrature when re-evaluating old seeds. The largest estimated integration standard error of $H$ in the main study was $3.41\times10^{-6}$. The discontinuous block stress test has exact cell integrals. Training and evaluation share no sampled points.

### Main study

| Estimator | Mean H | Collective wins out of 256 |
|---|---:|---:|
| Sequential Droplet with exact scores | 0.196580 | 255 |
| Raw collective Hellinger optimum, half pseudocount | 0.209180 | 256 |
| Laplacian or raw options only | 0.170761 | 240 |
| Adaptive modes, half pseudocount only | 0.161138 | 120 |
| Gaussian smoothing | 0.163862 | 232 |
| Walsh estimator | 0.168528 | 252 |
| Direct spectral estimator | 0.150865 | 107 |
| **Collective with validation-selected regularization** | **0.151761** | — |

The unrestricted, unregularized collective optimum did worse on average than the earlier sequential estimator. Simultaneous optimization alone therefore did not fix the problem. Validation selected the adaptive Fourier or cosine option on 240 of the 256 fits and a Laplacian option on 16. The regularized estimator beat both Gaussian and Walsh on the same 231 data sets. The larger tuning dictionary is part of the method, so the comparison to the earlier circuit is not a controlled test of noncommutation in isolation.

### Replication against the stronger classical control

After the first close comparison, we kept the two procedures fixed and used 64 new data sets for each setting. The table uses the sign convention $H_{\rm collective}-H_{\rm direct}$, so negative values favor Droplets.

| Sample of data sets | Collective H | Direct H | Mean difference | Nominal paired 95% interval |
|---|---:|---:|---:|---:|
| 256 main | .151761 | .150865 | +.000896 | [.000079, .001712] |
| 512 independent repeats | .150832 | .150979 | −.000147 | [−.000635, .000340] |
| 768 combined, descriptive | .151142 | .150941 | +.000200 | [−.000226, .000627] |

The main comparison favored the direct estimator. Its small edge did not replicate. The interval overlapping zero is not a proof of exact equivalence. The classical quadratic program from section 3, in contrast, is mathematically equivalent to the converged collective learner.

| Test law | Observations | Collective H | Direct H | Collective wins out of 96 |
|---|---:|---:|---:|---:|
| 2D curved ridge | 4,096 | .062678 | .063703 | 51 |
| 2D curved ridge | 65,536 | .047887 | .047656 | 32 |
| 4D chain | 4,096 | .144776 | .140100 | 24 |
| 4D chain | 65,536 | .121870 | .121221 | 6 |
| 4D mixture | 4,096 | .228477 | .224834 | 51 |
| 4D mixture | 65,536 | .194530 | .203415 | 96 |
| 6D interaction | 4,096 | .206191 | .203760 | 8 |
| 6D interaction | 65,536 | .202724 | .202841 | 76 |

Win counts and mean distances describe different features of the error distribution. In the small-sample mixture, a majority of small wins coexisted with larger losses. Each study averages the settings equally. Intervals use paired differences within each fixed setting and a stratified standard error with a Satterthwaite approximation for pooled estimates. They are descriptive, unadjusted for multiple comparisons or sequential decisions, and do not quantify uncertainty over the choice of populations.

### Additional checks on generality

An extra 128 fresh data sets covered two other distributions. The first was a discontinuous three-dimensional density with random weights on aligned blocks. Walsh won all 64 comparisons with the collective estimator on this law. The second was a four-dimensional chain of conditional Beta densities with a nonlinear mean and varying concentration. The collective estimator beat Walsh on all 64 of those fits. Across these two stress laws it beat the direct competitor 120 times out of 128. The direct estimator selected its Gaussian option throughout these tests. These results are reported separately from the primary populations.

The previous 128 seeds were also replayed separately. On them, collective mean $H$ was 0.15080 compared with 0.19709 for the previous sequential model, 0.16398 for Gaussian smoothing, 0.16850 for Walsh, and 0.15136 for direct spectral smoothing. Those seeds played no role in the fresh-sample intervals.

## Interpretation and scope

The estimator is nonparametric on a grid whose size may increase with the sample size. Fixed finite grids still incur discretization error, and the present validation rule has no claimed universal optimality. The metric used for evaluation is invariant under common invertible transformations of the two distributions. The grid, basis and estimator construction can still depend on coordinates.

This experiment validates a simultaneous noncommuting mechanism and a useful statistical model. The exact limiting comparison cannot establish a uniquely quantum accuracy advantage because the classical optimization gives the same point. An open computational question is whether any particular useful transient or restricted-output task can be implemented faster after data loading, score acquisition and readout. No hardware speed claim follows from this study.

### Background

[Aya Moreno, Geenens and Penev](https://arxiv.org/abs/1708.08321) develop classical multivariate density estimation through a square-root representation. [Magann et al.](https://arxiv.org/abs/2103.08619) discuss feedback control in quantum optimization. These provide related context. The objective, flow, paired estimates and tests in this note are given explicitly here and in the accompanying programs.
