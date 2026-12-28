# Coherent count controls for the actual decoded Hellinger score

A finite circuit can approximate the state-dependent derivative of the original square-root loss. This supplement gives a realization that refreshes both the score and the density operator without measuring either. The approximation converges for positive probability floor. Its classical simulation eliminates the large tree of quantum preparations.

## 1. Differentiate the decoded score

Work in the decoded basis $|x,z\rangle$, where $x$ is the reported difference and $z$ the other address. Let $R$ apply the fixed pilot reflection on the second register and then compute $x=a-z$. Write $C_h=R(S_h\otimes S_h)R^\dagger$ for a simultaneous translation in this basis. Put

$$
\mathcal M(X)=X-\frac{1}{2d}\sum_{h=\pm e_j}C_h X C_h^\dagger,\qquad
P_x=|x\rangle\langle x|\otimes I,\qquad q_x=\operatorname{Tr}(P_x\rho).
$$

The map is positive semidefinite as an operator on matrices with their Hilbert–Schmidt inner product. In the momentum representation its weights are $1-\frac1d\sum_j\cos[2\pi (P_i-P_k)_j/B]$, with $P_i,P_k$ here denoting the two total momenta. Its kernel removes same-sector transitions.

For $D$ cells, a fixed target root $b$ and $f(u)=\sqrt{(1-\epsilon)u+\epsilon/D}$ define

$$
L=1-\sum_x b_xf(q_x),\quad
D_\rho=2\sum_x b_x f'(q_x)P_x,\quad
X=[D_\rho,\rho].
$$

For a skew-Hermitian $K$, $\dot\rho=[K,\rho]$ gives $\dot L=-\tfrac12\operatorname{Re}\operatorname{Tr}(X^\dagger K)$. Minimizing the derivative plus a quarter of the squared generator norm weighted by the inverse of the allowed mask entries gives $K=\mathcal M(X)$. This works for **mixed** as well as pure inputs. The ideal flow has $\dot L\le 0$. The measurement is always the full difference distribution, summed over all hidden addresses.

### Why the exact universal derivative is difficult

For a simple counterexample, take $D=B=2$, a router calibrated to $e_0$ and target $b=e_0$. In the decoded basis the nontrivial simultaneous shift is $-I\otimes X_{\rm Pauli}$. On the family $\psi_\theta=(\cos\theta,\sin\theta)\otimes e_0$ the translated term annihilates $\psi_\theta$ because it acts on the other hidden label. The prescribed derivative of the first probability is

$$
\dot q_0=\frac{2(1-\epsilon)\cos^2\theta\sin^2\theta}
{\sqrt{(1-\epsilon)\cos^2\theta+\epsilon/2}} .
$$

Any fixed finite number of input density matrices, processed by a data-independent differentiable circuit, gives a trigonometric polynomial in $2\theta$ for each output probability and its pulse derivative. For $0<\epsilon<1$ the displayed function cannot be such a polynomial. Squaring a proposed equality and multiplying through by the denominator squared gives a Laurent polynomial identity in $e^{2i\theta}$. At a nonzero complex root of $(1-\epsilon)\cos^2\theta+\epsilon/2$, one side vanishes and the numerator squared does not. For $\epsilon=0$ on the open first quadrant the derivative is $2\cos\theta\sin^2\theta$, which has odd harmonics. This excludes a universal exact derivative from a fixed finite number of copies of an otherwise unknown input. Known state descriptions, extra state-preparation oracles and approximation require their own analyses.

## 2. A fixed, measurement-free circuit

Let $n=m+1$ and replace $f$ by the Bernstein polynomial $B_nf(u)=\mathbb E f(Y/n)$ for $Y\sim\mathrm{Bin}(n,u)$. Differentiate the binomial sum to obtain

$$
2b_x(B_nf)'(q_x)=\mathbb E g_x(N_x),\quad
g_x(k)=2nb_x[f((k+1)/n)-f(k/n)],\qquad N_x\sim\mathrm{Bin}(m,q_x).
$$

Prepare $m+2$ independent active registers in the same state $\rho$. They may each be entangled with separate untouched environments. Use two as the retained and partner pairs, called $A$ and $B$. The remaining $m$ serve as **coherent controls**. A reversible equality comparator counts how often a requested decoded label occurs among these controls. The circuit never learns $q$. Multinomial probabilities appear only when calculating its reduced state on paper or in the simulator.

Construct $D_N=\sum_x g_x(N_x)P_x$. A coherent selector chooses the identity frame with weight $1/2$ and sign $+1$, or each neighboring frame $C_h$ with weight $1/(4d)$ and sign $-1$. These weights are squared amplitudes. In a frame $C$ with sign $\sigma$, first apply $C^\dagger$ to $A$. Then use the unitary

$$
U_N=\exp\{2\eta\sigma[D_N\otimes I,\mathsf{SWAP}_{AB}]\}.
$$

Apply $C$ back to $A$. The exponential is an explicit two-level rotation on each unordered pair $|i,j\rangle,|j,i\rangle$ with angle $2\eta\sigma(g_{x_i}-g_{x_j})$ in a fixed ordering. One implementation sorts the two addresses reversibly, retains the order bit, computes both counts and rotates that bit. Undo the arithmetic and sorting. Equal addresses are unchanged. The angle table depends on the known target, floor, copy count and step. There is no branch acceptance rule. All selector, count and partner registers remain unmeasured, and the final density measurement uses every outcome of $A$.

The derivative follows from

$$
\operatorname{Tr}_B\{[D_N\otimes I,\mathsf{SWAP}](I\otimes\rho)\}=[D_N,\rho].
$$

Averaging the orthogonal controls and selector after the interaction gives

$$
\rho'=\rho+\eta[\mathcal M([\mathbb E D_N,\rho]),\rho]+O(\eta^2).
$$

Thus the first derivative is **exact for the polynomial loss**. Finite pulses generally leave the retained register mixed. There is no assumption that any finite pulse improves the true loss. For fixed $\epsilon>0$, $(B_nf)'$ converges uniformly to $f'$ because $(B_nf)'(u)=\mathbb E f'((N+V)/n)$ for $N\sim\mathrm{Bin}(n-1,u)$ and independent uniform $V$ on $[0,1]$. The root-mean-square displacement of $(N+V)/n$ from $u$ is at most $\sqrt{n/4+1/12}/n$. Multiplying this by $\sup|f''|$ bounds the derivative error. This worst-case factor grows as $(D/\epsilon)^{3/2}$. A small score floor does not make rare-cell adaptation cheap. For fixed $m$ the small-step limit gives the polynomial flow, after which $m\to\infty$ gives the original flow at fixed grid and floor.

## 3. Classical contraction and quantum preparation cost

To refresh the controls without copying an unknown state, build independent subtrees. For $T$ rounds, this implementation uses $(m+2)^T$ initial pair preparations per retained sample. This is the cost of the specified tree, not a lower bound on all possible circuits. A pure global state can retain every spent register throughout. No measurements or conditional resets are needed.

A classical simulator can reuse the same reduced density matrix at every node of one layer. In a frame define $a=C^\dagger\rho C$, $r=\rho$, $c_{ij}=\cos\theta_{ij}$ and $s_{ij}=\sin\theta_{ij}$, with the above signed angle. Before applying $C$ back, the retained entries are

$$
R_{ik}=\sum_j\mathbb E\big[
c_{ij}c_{kj}a_{ik}r_{jj}+s_{ij}s_{kj}r_{ik}a_{jj}
+c_{ij}s_{kj}a_{ij}r_{jk}+s_{ij}c_{kj}r_{ij}a_{jk}
\big].
$$

Use $CRC^\dagger$ and sum over frame weights. Each expectation depends on the counts of at most **three** decoded cells. Their joint multinomial marginal plus a residual category can be summed using $O((m+1)^3)$ terms. Coincident labels share a count. The moments for all triples need $O(D^3(m+1)^3)$ arithmetic per round. The matrix sums involve three pair addresses with $D^2$ possibilities each. Dense frame changes cost $O(dD^6)$. A sufficient exact classical arithmetic bound is therefore

$$
O\big(T[dD^6+D^3(m+1)^3]\big)
$$

with $O(D^4)$ working memory when streaming the multinomial sums. This is polynomial in the grid size, which itself grows exponentially with dimension. For the four-cell example the supplied code vectorizes the full four-category histogram instead. No extrapolation to polynomial runtime in the qubit count follows.

## 4. Small numerical check

Run `OPENBLAS_NUM_THREADS=1 python -B bernstein.py` in the extracted directory. The synthetic example uses two axes with two bins each, pilot $(0.42,0.12,0.29,0.17)$, target $(0.24,0.30,0.14,0.32)$ and $\epsilon=10^{-6}$. The initial Hellinger distance to that fixed target is 0.240916. Direct classical integration of the exact masked gradient to time 0.2 gives 0.201243. The table uses four refreshed collisions with $\eta=0.05$.

| Count copies $m$ | Relative initial derivative error | H to target | H to exact flow | Initial pairs per output |
|---:|---:|---:|---:|---:|
| 1 | 54.37% | 0.214059 | 0.019405 | 81 |
| 3 | 15.94% | 0.196470 | 0.006159 | 625 |
| 7 | 37.27% | 0.186951 | 0.016245 | 6,561 |
| 15 | 31.84% | 0.190793 | 0.012210 | 83,521 |
| 31 | 12.31% | 0.197052 | 0.004975 | 1,185,921 |
| 63 | 3.52% | 0.199112 | 0.002414 | 17,850,625 |

Relative derivative error is the Frobenius norm of the difference of the two initial density derivatives divided by the exact derivative norm. It reaches 0.0427% at $m=4095$ when evaluated analytically by binomial sums. Finite-copy errors need not be monotonic. A more aggressive approximating flow can move closer to a chosen target at fixed time while following the exact trajectory less accurately. At $m=3$, raising the round count from 2 to 16 reduces H to its own polynomial flow from 0.004900 to 0.000606.

The independent first-round pure-state and second-round mixed-state checks at $m=1$ agree with the reduced calculation to within $5\times10^{-16}$ per entry. A central difference on a separately generated mixed state agrees with the analytic polynomial derivative to within $6\times10^{-11}$ in Frobenius norm. The code checks the translated mask against direct multiplication in the spectral basis. These are classical tests on a known target. They provide no population-risk estimate or physical hardware timing.
