# Which readouts can be simulated efficiently?

**A classical computer can evaluate any one output row's entire label probability in polynomial time in both group size and row width.** It can sample one uniformly chosen row in the same asymptotic arithmetic cost. Consequently the expected pooled histogram given the input groups is classically accessible, even at growing group size. A different question is how to sample every row with all of their joint correlations preserved.

This supplement uses the collective circuit of the main experiment. A group contains $g$ input rows of $m$ bits each. Relabel the bit positions in physical column order as $j=0,\ldots,m-1$. Each column has its own chain of adjacent row-exchange gates, with forward unitary $V_j$. Write $V=\bigotimes_j V_j$. Between $V$ and $V^\dagger$, a phase $P$ assigns the energy $E(X)=\sum_{j=0}^{m-2} X_j\cdot X_{j+1}$ to the occupation words $X_j\in\{0,1\}^g$. Each dot product counts the rows occupied in both neighboring columns. The phase is $\exp(i\phi E(X))$.

## 1. A polynomial calculation of row probabilities

### Step 1. Use one fermionic representation per column

Within one column, an exchange has rows $(\cos t,-\sin t)$ and $(\sin t,\cos t)$ in the two-qubit basis $01,10$. It fixes $00,11$. On the one-particle basis in row order it has the real matrix with rows $(\cos t,\sin t)$ and $(-\sin t,\cos t)$. Its determinant is one. The induced action on ordered antisymmetric products agrees on all four occupation patterns. This follows without a nonlocal sign because the two sites are adjacent. Composition gives a real orthogonal one-particle matrix $G_j$ for the column. Each column has its own fermion ordering. All cross-column factors below have even parity in each column, so the calculation uses ordinary tensor products between columns.

For fixed basis inputs, the state just before the phase is a product of column Slater determinants $|s_j\rangle$. Column $j$ has one-particle projector

$$
C_j=G_j\operatorname{diag}(x_j)G_j^T,
$$

where $x_j$ is the starting column word. Pull the measured projector for row $r$ back through the final exchange layers. The projector selecting bit one becomes

$$
V_j n_r V_j^\dagger=\sum_{u,v=0}^{g-1} G_j[u,r]G_j[v,r] c_u^\dagger c_v .
$$

To select zero, subtract this sum from the identity. For an unobserved column use the identity alone. This handles full labels, prefixes, arbitrary masks and the empty event.

### Step 2. Reduce the horizontal interaction to local factors

Let $e_j$ be either $I$ or $(u,v)$, $O_{e_j}$ the corresponding operator, and $w_j(e_j)$ the coefficient just given. Define $d_I=0$ and $d_{uv}=\mathbf e_u-\mathbf e_v$, using standard unit vectors. There are at most $N=1+g^2$ choices per column. Whenever a matrix element is nonzero its ket word $X$ and bra word $Y$ obey $Y_j=X_j+d_{e_j}$. With zero shifts beyond the boundaries,

$$
E(X)-E(Y)=-\sum_j X_j\cdot(d_{e_{j-1}}+d_{e_{j+1}})
            -\sum_{j=0}^{m-2}d_{e_j}\cdot d_{e_{j+1}}.
$$

The sign is fixed by $P^\dagger O P$ acting on the pre-phase state. Define the triple factor

$$
T_j(l,e,h)=e^{-i\phi d_e\cdot d_h}
 \langle s_j|O_e\exp[-i\phi n\cdot(d_l+d_h)]|s_j\rangle .
$$

The complete probability of any event on row $r$ is

$$
\sum_{e_0,\ldots,e_{m-1}}
\prod_{j=0}^{m-1} w_j(e_j)T_j(e_{j-1},e_j,e_{j+1}),
\qquad e_{-1}=e_m=I.
$$

This is a one-dimensional sum with interactions on triples. The identity choice matters, including in the first unobserved column next to a measured one.

### Step 3. Evaluate the factors without enumerating column states

Let $D$ be diagonal with entries $D_{vv}=\exp[-i\phi(d_l+d_h)_v]$. Only a set $S$ of at most four sites has $D_{vv}\ne1$. Write $\eta=D_{S,S}-I$ and $L=I+\eta C_{S,S}$, omitting the column index on $C$. The expectation for $O_I$ is $\det L$. For a bilinear it is

$$
\langle s|c_u^\dagger c_v \prod_q D_{qq}^{n_q}|s\rangle
=D_{vv}\det\begin{pmatrix}
 L & \eta C_{S,u}\\
 C_{v,S} & C_{v,u}
\end{pmatrix}.
$$

To verify, expand the diagonal product into occupation projectors. Terms outside $S$ vanish from the expansion. Each spectator subset contributes a minor of the projector $C$ because the occupied orbitals form a Slater determinant. For $u\ne v$ the ket has $v$ occupied and $u$ empty. Pull out $D_{vv}$ and suppress duplicate spectator indices using the zero determinants with repeated rows or columns. For $u=v$ the operator is $n_v$, so the same factorization applies. Expansion in the rows of the displayed block determinant gives exactly these minors. The largest determinant has order five.

The implementation evaluates the block determinant as $\det(L)C_{v,u}-C_{v,S}\operatorname{adj}(L)\eta C_{S,u}$. There is no division by $\det L$. In particular, the method covers vanishing overlaps. It uses no generic low-rank approximation.

### Step 4. Contract the chain and sample a row

Start with $A(I,e)=1$ and zeros elsewhere. Process one column at a time,

$$
A_{\rm next}(e,h)=w_j(e)\sum_l A(l,e)T_j(l,e,h).
$$

After the last column sum $A_{\rm next}(e,I)$ over $e$. This costs $O(mN^3)=O(mg^6)$ arithmetic. Only $O(N^2)$ message entries are necessary if factors are generated on demand. The supplied Python implementation caches triple factors, using up to $O(mg^6)$ storage to speed repeated checks.

To sample a row, sweep in column order. For the conditional probability of the next bit, evaluate the transfer with that bit set to one and all remaining columns unobserved. Only the first unobserved column contributes an additional factor $T_{j+1}(e,I,I)$ to the sum over $A_{\rm next}(e,I)$. Later factors are one. Draw the bit and propagate the message with the selected weight, normalized by the conditional probability. Thus sampling one row also costs $O(mg^6)$ operations. The internal conditioning occurs only in the classical simulator. The physical circuit has fixed gates and terminal readout.

The arithmetic statement uses exact real or complex operations. The script uses floating point. Small probabilities may require increased precision. For example, a brute bound on the number of summands is $N^m$ and the magnitude of each exact factor before contractions is at most one. With computable angles the factor precision needed for an additive error target $\epsilon$ scales with $m\log N+\log(m/\epsilon)$ plus guard bits for the one-particle calculation. For approximate sequential sampling one may independently recompute both child prefix masses to exponentially small additive tolerance in $m$ before normalizing. Summing errors over at most $2^m$ prefixes per level costs only $O(m+\log(m/\epsilon))$ additional bits for total variation tolerance $\epsilon$. No uniform relative precision is claimed for extremely rare outcomes.

## 2. Consequences for density estimation

For a fixed input group $X$, let $H_X$ be the random histogram of its $g$ output labels divided by $g$. The law of a uniformly chosen output row is

$$
\bar q_X(y)=\mathbb E[H_X(y)\mid X]
             =\frac1g\sum_{r=0}^{g-1}\Pr(Y_r=y\mid X).
$$

One point of this law costs $O(mg^7)$ by direct averaging. Sampling one chosen row needs only $O(mg^6)$ because the row index can be drawn first. The calculation works for arbitrarily specified input words. It does not assume that row outputs are independent or identically distributed.

For $L$ groups, the classical estimator that averages $\bar q_X$ over precisely the same inputs and keeps the same empirical bypass is the conditional expectation of the quantum estimator given those groups. Its cost is $O(Lmg^7)$ per requested cell, or $O(L D m g^7)$ for all $D=2^m$ cells. This is polynomial in explicit output size. For any fixed target density $f$ and estimator $\widehat f$ using the pooled counts, concavity of the square root gives

$$
H^2(f,\mathbb E[\widehat f\mid\text{inputs}])
\le\mathbb E[H^2(f,\widehat f)\mid\text{inputs}].
$$

This comparison concerns mean **squared** Hellinger distance. It does not order mean Hellinger distance, guarantee faster runtime, reproduce the noisy count vector, or prove efficient exact sampling of every output row jointly. For a fixed number $h$ of requested rows, each column instead has at most $(1+g^2)^h$ operator terms. Normal ordering gives finite sums of bounded-size Slater determinants for fixed $h$. The same transfer therefore gives $O_h(mg^{6h})$ arithmetic, including $h=2$ for second moments of pooled counts. That argument loses efficiency when $h$ itself grows with $g$.

## 3. How difficult is the full state?

### Column cuts

Before the phase, columns are independent for any specified basis input. Across any cut between neighboring columns, all phases on either side commute with the crossing phase and can be moved to act after it. The final column exchanges are also local to the two sides. Consequently the Schmidt values across that cut equal the singular values of the matrix

$$
J_{X,Y}=s_{\rm left}(X) s_{\rm right}(Y) e^{i\phi X\cdot Y}
$$

for just the two boundary columns. Each column stays in its input charge sector. At equal half filling the matrix dimension is $\binom{g}{g/2}$. For $\phi=\pi$ and fixed right charge, complementary left masks have proportional phase rows, further limiting rank to half that dimension at half filling.

The table uses alternating inputs with both columns occupied exactly at even-numbered rows, $u=0$, $\phi=\pi$. The central entries count Schmidt terms required for 99.9% squared norm. The last two columns use $a=\pi/2$ and keep the 16 largest Schmidt terms at that cut, renormalize, and finish the inverse exchanges. Their Hellinger errors compare with the exact measured circuit, first for the entire two-column output, then for the pooled two-bit row law. They do not measure statistical error to a generating density.

| Rows | Sector dimension | Terms at $a=0.36$ | Terms at $a=\pi/2$ | Joint H error | Pooled H error |
|---:|---:|---:|---:|---:|---:|
| 4 | 6 | 3 | 3 | below $10^{-13}$ | below $10^{-13}$ |
| 6 | 20 | 9 | 9 | below $10^{-13}$ | below $10^{-13}$ |
| 8 | 70 | 20 | 32 | 0.189859 | 0.003165 |
| 10 | 252 | 46 | 103 | 0.382107 | 0.008526 |
| 12 | 924 | 104 | 328 | 0.507068 | 0.001734 |
| 14 | 3432 | 234 | 1041 | — | — |

At $g=12$ the joint Hellinger error is 0.5071 but pooling brings it down to 0.00173 for this example. Retaining additional components need not improve the error of a particular marginal monotonically. The $g=14$ check computed only the spectrum. At $a=\pi$ each exchange is a signed swap, the pre-phase state has one basis word, and rank collapses to one. Thus the coupling strength does not give a monotone measure of difficulty.

### Row cuts

When the chain is ordered by entire rows, the horizontal phases are local to a row. Across a row boundary at most four exchange gates per column cross over the full circuit. Each two-qubit gate increases Schmidt rank by at most four. An initial product input therefore admits an exact row-ordered matrix product state with bond at most $4^{4m}$ at every step. Treat each row as a site of dimension $2^m$. This gives full-state propagation and joint sampling polynomial in $g$ for fixed $m$, with a large exponential dependence on $m$. A column sweep is efficient for fixed $g$. Neither observation settles joint sampling when both dimensions grow. The polynomial projected calculation in Section 1 avoids either fixed-width requirement for the density queries.

## 4. Reproduction and checks

The following commands use the archive's Python environment from the experiment directory.

~~~sh
python grp_rank.py --read
python grp_rank.py --check
python grprank_wide.py
python grp_rank.py
~~~

The first command displays the saved results. The second repeats small-state checks and wider self-consistency tests. The third checks the polynomial calculation against a separate double-layer contraction in fixed-occupation sectors. The last repeats every spectrum and truncation experiment, including the larger cases. SVD vectors in a degenerate subspace can differ by numerical library. The regeneration check compares retained norms and spectra for those cases.

The transfer was compared with the independent circuit evaluator for 24 configurations, 1,088 row-label probabilities and 4,256 prefix probabilities, plus arbitrary binary masks. The maximum discrepancy was below $3.11\times10^{-15}$. Eighteen two-column comparisons with the spectrum code agreed within $1.28\times10^{-15}$. The independent second contraction checked 48 probabilities for groups and widths $(g,m)=(4,40),(6,24),(8,12),(10,6)$ at two angle settings. The largest absolute error was below $6.78\times10^{-15}$. The largest case represents 160 qubits using only selected marginals. No full 160-qubit state was allocated.

To query particular inputs directly, use the following example.

~~~python
import numpy as np
from grprank_transfer import RowTransfer
op = RowTransfer([1, 6, 3, 5], m=3, b=1, a=1.3, u=0., phi=np.pi/2)
print(op.prob(0, 3))                  # First row has label 3
print(op.pooled(3))                   # Expected pooled mass of label 3
print(op.pooled(1, mask=1))           # First bit equals one
print(op.sample(np.random.default_rng(357)))  # One uniformly chosen row
~~~
