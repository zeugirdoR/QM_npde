# Which statistics remain easy to compute?

The alternating circuit has a simple classical rule for every pooled one-bit probability. A two-bit statistic can require the entire charge-preserving memory of a left-to-right **linear** transfer at the tested group sizes. Nevertheless, the same statistic admits a much smaller approximation on those examples. These results concern the measured estimator, with the input observations held fixed.

## The one-bit probabilities have a closed recursion

Index columns by their sweep positions $k=0,\ldots,m-1$. Let $z_k$ be the fraction of input ones in column $k$. Write $h_k$ for the expected fraction in the column entering link $k$, $q_k$ for the final pooled probability of bit one, and $s_k=\sin^2\beta_k$. Then

$$
h_0=z_0,\qquad
q_k=(1-s_k)h_k+s_k z_{k+1},\qquad
h_{k+1}=s_k h_k+(1-s_k)z_{k+1},\qquad
q_{m-1}=h_{m-1}.
$$

To see this, commute the controlled phase through its same-pair rotation. The phase cancels from the left and right number observables. The rotated left occupation is $(1-s_k)n_L+s_kn_R$ plus a current term proportional to $|01\rangle\langle10|+|10\rangle\langle01|$. The continuing and fresh columns are independent just before this link, and the fresh state has fixed total occupation. Its one-site raising or lowering expectation vanishes, so the current has zero mean. Other rows' gates act on disjoint pairs. Summing over rows eliminates all vertical rotations by number conservation. The derivation holds after each of the specified dephasing controls as well.

This costs $O(mg)$ including the input scan. The first column influences the final bit with coefficient $\prod_{k=0}^{m-2}s_k$, which can be small. All controls share this transport. Any benefit of coherence in the **expected pooled** row law must occur in joint statistics. The result does not equate the sampling variances.

## Exact column transfer for a requested label

Set $D=2^g$, $V_k=V(a_k)$, and $|v_k\rangle=V_k|x_k\rangle$. Conditional on the input, prepare each fresh column immediately before it is needed. Move the inverse rotation on a retiring column to just after its horizontal link. For left and right columns, in that order, the step unitary is

$$
U_k=(V_k^\dagger\otimes V(\beta_k))\,R_k P_k,
\qquad K_{k,y}=\langle y|_L U_k(I\otimes |v_{k+1}\rangle).
$$

Here $R_k$ is the product of all horizontal exchanges on this link, and $P_k$ applies the overlap phase. Start with $\rho=|v_0\rangle\langle v_0|$. For a condition on the retiring column, use the indicator $w_k(y)$ for a matching outcome and update

$$
\rho\longmapsto \sum_y w_k(y)K_{k,y}\rho K_{k,y}^\dagger.
$$

Use $w=1$ for an unobserved column. For the last column, sum the selected diagonal entries of $V_{m-1}^\dagger\rho V_{m-1}$. Choosing one row's bit at each link and averaging over the row index yields any pooled label probability. The **cut** control replaces the continuing matrix by its diagonal between links. The **mid** control diagonalizes the initial states $|v_k\rangle\langle v_k|$ once. Full dephasing reduces to input-independent random swaps, each with probability equal to the squared sine of its exchange angle.

Each memory matrix commutes with occupation number. A Kraus operator for outcome $y$ shifts occupation by $|x_{k+1}|-|y|$, so a charge-diagonal input remains charge-diagonal. The real dimensions of the Hermitian and real symmetric block spaces are

$$
Q=\sum_{w=0}^g\binom gw^2=\binom{2g}{g},
\qquad Q_{\rm real}=(Q+D)/2.
$$

At phase $\pi$ the amplitudes are real. With a cut between links the memory is diagonal, of dimension at most $D$.

For the coherent circuit the stacked Kraus matrices have $D^3$ entries and can be formed with $O(gD^3)$ work by applying local gates to $D$ input columns. Their dense multiplication costs $O(D^4)$ per step for one requested row and label. A full **joint draw** is cheaper. Evolve a pure state on two columns, sample the retired column, normalize the surviving vector and append the next fresh column. The cost is $O(mg4^g)$ arithmetic and $O(4^g)$ working space per group. Phase masks also permit pure-state draws for the dephased variants. This conditioning implements a classical simulation of terminal measurements. The physical circuit has no intermediate feedback or postselection.

Conversely, across each horizontal cut between rows at most $6m-2$ two-qubit gates connect the sides. Each contributes operator Schmidt rank at most four. A row-ordered matrix product state thus gives a bound polynomial in $g$ at fixed $m$, with an exponential dependence on $m$. Neither orientation proves a polynomial bound when both grow. The formulas are arithmetic bounds. The reference script deliberately uses dense joint operators and enumerates all labels only on small correctness checks.

## A measured two-bit statistic can use all these dimensions

Fix $m=d=4$, $b=1$, and define a matrix with row index $(x_0,x_1)$ and column index $(x_2,x_3)$, where each $x_k$ is a $g$-bit column. Its entries are

$$
F(x_0,x_1;x_2,x_3)=\frac1g\sum_r
\mathbb E[(-1)^{Y_{r,2}+Y_{r,3}}\mid x_0,x_1,x_2,x_3].
$$

This is a pooled row correlation. If a linear transfer sends $L$ scalars across this cut and contracts them against suffix-dependent coefficients, $\operatorname{rank}F\le L$. One can write $F=\operatorname{Tr}(\rho_{01} B_{23})$ entrywise by tracing out column 0 and pulling the final parity back through the last two links. The script computes these prefix states and suffix observables independently.

For $a=8\arctan(1/12)$ and $c=1/2$, $\cos(\beta/2)=143/145$ and $\sin(\beta/2)=24/145$. All entries are Gaussian rationals. The exact rank check reduces them modulo 65537, taking $i$ to 256, and evaluates the conjugate circuit with the opposite phase before reduction. All denominators are invertible. Modular elimination gives full column dimension for the spans on both sides. A nonzero minor modulo the prime is nonzero over the original field. The trace pairing is nondegenerate on the full charge blocks and on the symmetric blocks. Hence the upper bounds are attained exactly at these settings.

| $g$ | Exact rank at $\pi/2$ | Exact rank at $\pi$ | Rank for 1% error at $\pi/2$ | Rank for 1% error at $\pi$ |
|---:|---:|---:|---:|---:|
| 2 | 6 | 5 | 5 | 4 |
| 3 | 20 | 14 | 7 | 8 |
| 4 | 70 | 43 | 9 | 12 |
| 5 | 252 | 142 | 11 | 15 |

The last two columns use $a=0.65$, $c=1/2$. At this angle the numerical ranks also equal the first two columns at a relative singular-value threshold of $10^{-10}$. The reduced ranks use the smallest number of singular values retaining at least $1-10^{-4}$ of the squared Frobenius norm. For comparison, $c=0$ at $g=5$ gives numerical ranks 15 and 11 for the two phases.

This exact result rules out a single-pass linear summary with only $1+g^2$ entries on the higher-rank examples. It makes no assertion about all $g$, nonlinear algorithms, or other contraction orders. In particular $m=4$ is fixed here. The approximation criterion weights all raw inputs equally, gives no worst-case or Hellinger guarantee, and uses an explicitly formed matrix. It is evidence that the exact rank can overstate the cost of approximation.

## A separate all-width obstruction to the old simplification

In the older $c=0$ circuit, pulling one spin back through its final vertical exchange gives a scalar plus adjacent-chain fermion bilinears. The adjacent exchange acts as the same determinant-one rotation on fermion modes, because its double-occupation state is fixed. Each bilinear moves at most one excitation between two sites of the measured column. Conjugating by all controlled phases adds only occupation factors from those same two rows on the two neighboring columns, at most four factors. Pulling through the initial vertical rotations preserves the maximum number of creation-annihilation pairs. The diagonal on an input word is therefore a multilinear polynomial of degree at most five per measured spin in the raw input bits. For the final pair the support is even restricted to the last three columns. Full dephasing has degree at most two for this pair, since every path is a permutation.

For the alternating circuit take $g=2$, $m=d$, $c=1$. Write $f(X)$ for the pooled product of the last two measured spins, averaged over the circuit outcomes conditional on the input. Let $\kappa_m=2^{-2m}\sum_X f(X)\prod_{(r,k)\in S}(-1)^{X_{r,k}}$.

* At $\phi=\pi/2$ and $a=2\arctan(3/4)$, select row 0 everywhere and row 1 on the interior columns. For every $m\ge3$, $\kappa_m=\kappa_3(-151776/390625)^{m-3}$, with $\kappa_3\simeq-0.01619424$. At $m=8$ the degree is 14 and the coefficient is $0.000143409$.
* At $\phi=\pi$ and $a=\arctan(3/4)$, select every bit of row 0. For even $m\ge4$, $\kappa_m=\kappa_4(9289728/244140625)^{(m-4)/2}$, with $\kappa_4\simeq-0.01732241$. At $m=12$ the degree is 12 and the coefficient is $-3.63128\times10^{-8}$.

The following finite check proves both recurrences. Replace each fresh state in the linear transfer by $A_s=V\operatorname{diag}((-1)^{s\cdot x})V^\dagger/4$, where the mask $s$ selects the signed input rows in that column. This sums over the raw inputs with their Walsh weights. Let $X_0=A_{\{0\}}$ and let $T$ be the unobserved-column update using the interior mask. The final scalar is a fixed linear functional of $T^{m-2}X_0$ obtained by applying the last link with the endpoint mask and measuring the last pair. Using integer real and imaginary numerators, the script verifies entrywise $T^2X_0=(-151776/390625)TX_0$ for the first case and $T^3X_0=(9289728/244140625)TX_0$ for the second. It also verifies the nonzero base coefficients and the identical coefficients for interchanged rows. These are exact equalities, independent of fitted slopes.

For example, for independent rows from $p(x)=2^{-m}(1+\eta(-1)^{\sum_jx_j})$, the second witness contributes $2\eta\kappa_m$ to the mean parity at linear order. In the first case add an interior parity with coefficient $\xi$ and require $|\eta|+|\xi|\le1$. The mixed coefficient is $2\kappa_m\eta\xi$. Thus the row average does not automatically eliminate the effect. The raw-input degree is distinct from the polynomial degree in the sampling law, which is at most two for two observations. Both examples have constant-size classical memory and geometrically decaying witness coefficients.

## Reproduction

Run `python alt_transfer.py` beside `alt_gate/verify.py`. Use `--read` to display the stored summary or `--save` to regenerate `alt_transfer.json`. The reference checks cover five input groups per control, including different bit orders and angles. The largest one-bit discrepancy is below $1.3\times10^{-15}$. The coherent, midpoint and cut transfers reproduce all pooled label probabilities on those groups to within $5\times10^{-16}$. Full dephasing uses the independent random-swap reference for the one-bit check only. An exhaustive comparison on 256 groups for each phase verifies the $m=4$ Walsh predictions to within $1.1\times10^{-17}$.
