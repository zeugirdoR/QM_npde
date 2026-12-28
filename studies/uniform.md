# A complete graph of momentum transfers

This supplement treats the gradient with equal cost for every pair of distinct total momenta. The graph contains every allowed transfer, including transitions sharing an incoming or outgoing mode pair. The result is a classical simulation of the resulting **unitary**, with a deterministic bound on the error in the measured law. The analysis here does not require spatial locality, sparsity of the observed data or small entanglement.

## Direction chosen by the loss

Use the grid $G=(\mathbb Z_B)^d$ with $D=B^d$, positive-sign unitary transform $F$, nonnegative unit training root $s$, and nonnegative unit refit root $S$. The second memory uses the conjugate transform. Pair $(k,l)$ lies in sector $t=k-l$ since the physical momentum of the second label is $-l$. Write $P_t$ for the corresponding orthogonal projector on pair space.

The validation loss is $1-\sum_x\sqrt{h_x q_x}$, which is the self-dual ignorance divided by four. If a floor $\epsilon$ is used in scoring, replace $q$ in this expression by $(1-\epsilon)q+\epsilon/D$. At the training pilot $q=s^2$ take the real score vector

$$
w_x=(1-\epsilon)s_x\sqrt{\frac{h_x}{(1-\epsilon)s_x^2+\epsilon/D}}.
$$

At zero pulse the position-space matrix after routing is $-s e_0^T$. Only that occupied column contributes to the derivative. The first variation with a change $Y$ to the frequency matrix is $-\operatorname{Re}\langle (Fw)v^\dagger,Y\rangle_F$, where $v=Fs$. Here $Y$ is the two-register coefficient matrix before transforming back. The router sends $e_0$ to $-s$, and the sign cancels that of the occupied column when differentiating probabilities.

Subtracting the real multiple $(s^Tw)s$ from $w$ leaves the derivative on the unit sphere unchanged. If the centered vector vanishes, choose the identity. Otherwise normalize it to unit length to obtain $h_0$, and put $u=Fh_0$, $M=vv^\dagger$, $Z=uv^\dagger$. We use matrices as vectors in pair space. The vectors $M,Z$ are orthogonal and have unit norm.

For a skew-Hermitian generator $K$ with $\lVert K\rVert_F=\sqrt 2$ and $P_tKP_t=0$ for all $t$, the directional objective is to maximize $\operatorname{Re}\langle Z, KM\rangle$. This equals half the real Frobenius pairing of $K$ with $G_0=|Z\rangle\langle M|-|M\rangle\langle Z|$. Orthogonal projection onto the allowed entries followed by normalization gives

$$
G_t^{\rm block}=P_tG_0P_t,\qquad
K=\frac{G_0-\sum_t G_t^{\rm block}}{\kappa},
\qquad \kappa=\left\|G_0-\sum_t G_t^{\rm block}\right\|_F/\sqrt 2.
$$

The Hermitian pulse Hamiltonian in dimensionless units is $iK$. We apply $e^{\tau K}$ to the refitted pair $Q=(FS)(FS)^\dagger$ without relearning the direction. This is an optimal first derivative in a specified geometry. It supplies no guarantee of finite-pulse generalization.

## A bound independent of the grid size

Write $m_t=P_tM$, $z_t=P_tZ$ and define
$a_t=\|m_t\|^2,\ b_t=\|z_t\|^2,\ c_t=\langle m_t,z_t\rangle$.
The two possibly nonzero eigenvalues of each skew block are
$i(\operatorname{Im}c_t\pm\sqrt{a_tb_t-(\operatorname{Re}c_t)^2})$. Thus

$$
\lambda_t=\|G_t^{\rm block}\|_{\rm op}
=|\operatorname{Im} c_t|+\sqrt{a_tb_t-(\operatorname{Re}c_t)^2},
\qquad
\kappa^2=1-\sum_t\big(a_tb_t-\operatorname{Re}(c_t^2)\big).
$$

The bound $\sum_t\lambda_t\le 2\sum_t\sqrt{a_tb_t}\le2$ follows from Cauchy–Schwarz. A second fact needed below is $\kappa\ge1/\sqrt2$.

**Proof of the second fact.** In tensor notation $G_0=L\otimes|\bar v\rangle\langle\bar v|$ with $L=|u\rangle\langle v|-|v\rangle\langle u|$ and $\|L\|_F^2=2$. Put $p_k=|v_k|^2$ and $A_h=\sum_l p_lp_{l-h}$. The fraction of the squared Frobenius norm removed by deleting all same-sector entries is the average of $A_{k-i}$ weighted by $|L_{ki}|^2/2$. Indeed equality of total momenta requires $k-i=l-j$ for the second labels $l,j$. Now $\sum_h A_h=1$ and $A_h\le A_0$.

If $A_0\le1/2$ the conclusion follows immediately. Otherwise, nonnegativity of $s$ implies $p_0=\max_k p_k\ge A_0>1/2$. Since $s,h_0$ are real, $L_{kk}=2i\operatorname{Im}(u_k\bar v_k)$ vanishes at self-inverse frequencies. For the remaining frequencies $p_k=p_{-k}\le(1-p_0)/2$. The fraction of the weight on the diagonal is therefore at most $2\sum_{k\ne-k}|u_k|^2 p_k\le 1-p_0<1/2$. For every nonzero shift $A_h\le1-A_0$. Consequently the weighted average is at most $(A_0+1-A_0)/2=1/2$. This proves the bound.

Let $R$ contain the $r$ largest $\lambda_t$ and replace $K$ by $K_R=(G_0-\sum_{t\in R}G_t^{\rm block})/\kappa$, keeping the original $\kappa$. This is an approximation to the classical simulation. It still acts on all sectors and retains the whole global term. Only the same-sector subtractions are approximated. Because those subtractions have disjoint supports, Duhamel's formula for the difference of the unitaries gives

$$
\left\|(e^{\tau K}-e^{\tau K_R})Q\right\|
\le \frac{|\tau|}{\kappa}\max_{t\notin R}\lambda_t .
$$

For any orthogonal measurement followed by classical aggregation, Hellinger distance is at most the state-vector error divided by $\sqrt 2$, by the reverse triangle inequality on each outcome block. Thus, with $\lambda_{(r+1)}$ in descending order,

$$
H(q,q_R)\le \min\left\{1,\frac{|\tau|\lambda_{(r+1)}}{\sqrt 2\kappa}\right\}
\le \frac{2|\tau|}{r+1}.
$$

For $r=D$ use zero as the first bound. The bound applies to the absolute change in Hellinger distance from any target, by the triangle inequality. It concerns the law for a fixed direction and pulse. Selecting a pulse with approximate validation scores would require a separate stability check. Numerical roundoff is outside this analytic truncation bound.

## Classical computation

All sector Grams are cyclic correlations. For example $a_t=\sum_l |v_{l+t}|^2|v_l|^2$ and $c_t=\sum_l\overline{v_{l+t}}u_{l+t}|v_l|^2$. The overlaps $A_t^0=\langle m_t,Q\rangle$ and $B_t^0=\langle z_t,Q\rangle$ use the same FFTs with the refitted amplitudes. The evolved state stays in the affine space

$$
Y=Q+\alpha M+\beta Z+\sum_{t\in R}(\xi_t m_t+\eta_t z_t).
$$

For $A=\langle M,Y\rangle,\ B'=\langle Z,Y\rangle,\ A_t=\langle m_t,Y\rangle,\ B'_t=\langle z_t,Y\rangle$ the closed equations are

$$
\kappa\dot\alpha=-B',\quad \kappa\dot\beta=A,\quad
\kappa\dot\xi_t=B'_t,\quad\kappa\dot\eta_t=-A_t.
$$

For example $A_t=A_t^0+a_t(\alpha+\xi_t)+c_t(\beta+\eta_t)$ and $B'_t=B_t^0+\bar c_t(\alpha+\xi_t)+b_t(\beta+\eta_t)$. The global overlaps require only the same coefficients. Each matrix-vector action costs $O(r+1)$. The code uses a scaled Taylor exponential action to floating point accuracy.

For each retained sector form $h_t(l)=(\xi_t v_{l+t}+\eta_t u_{l+t})\bar v_l$ and $g_t=F^\dagger h_t/\sqrt D$. Let $\chi_t(a)=\exp(-2\pi i\,t\cdot a/B)$. Before routing the position-space amplitude is

$$
S_a S_b+f_a s_b+\sum_{t\in R}\chi_t(a)g_t(a-b),\qquad f=\alpha s+\beta h_0 .
$$

Set $d_0'=(S+e_0)/\|S+e_0\|$, $J=I-2d_0'd_0'^T$ and $C=\sum_t\chi_t(g_t*d_0')$, using cyclic convolution. After routing, the first two terms and the correction to the last term form three products $A_i(a)B_i(b)$ with factors $(-S,e_0),(f,Js),(-2C,d_0')$. The remaining sum over $t$ is unchanged. For the decoded cell $x=a-b$, different characters are orthogonal when summed over $b$. With $\check y(x)=y(-x)$ this gives the exact table

$$
q_R=\sum_{i,j}(A_i\bar A_j)*\check{(B_i\bar B_j)}
+D\sum_t |g_t|^2
+2\operatorname{Re}\sum_{i,t}\bar g_t[(\bar\chi_t A_i)*\check B_i].
$$

No pair of distinct sectors contributes a separate quadratic term. The full table costs $O((1+r)D\log D)$ time for fixed pulse size and fixed arithmetic precision. The implementation streams batches of sectors in two passes, with $O(D)$ working memory. Full accuracy uses $r=D$ and fixed Hellinger tolerance $\varepsilon$ needs at most $\min(D,\lceil 2|\tau|/\varepsilon\rceil)$ retained blocks. The table still has $D$ entries, exponential in the dimension at fixed grid resolution.

## Checks and limits

Run **python uniform.py** with single-threaded numerical libraries. The independent reference exponentiates the full $D^2$ by $D^2$ generator on small grids. All 24 comparisons agreed within $1.23\times10^{-15}$ per cell, including distinct training and refitted pilots. The code checked 108 individual truncation bounds. On the 1,024-cell random example with pulse strength 0.25, one retained block gave $H(q,q_R)=0.0001396$ with an upper bound of 0.0006100. The measured full and one-block times in **uniform.txt** were about 168 ms and 1.5 ms. Those timings are for this simulator alone. An error bound of that size is insufficient to resolve an accuracy difference of order $10^{-5}$.

The result applies to the complete equal-cost intersector gradient above. It leaves more general interaction graphs and other measurement tasks open.
