# How much of the state does the estimator use?

A large Schmidt rank can obstruct one particular compression of a pure state. The estimator reads a uniformly chosen output row, equivalently the mean of the row histograms. The two tasks can have very different costs. All distances here compare the circuit distribution to a simulation of that same circuit. The estimation risk against the generating density is measured separately.

## Exact cut spectra

Use a column of \(g\) qubits as the matrix product state (MPS) site. At link \(k\), append the input vector \(v_{k+1}=V(a_{k+1})|x_{k+1}\rangle\) to the active column with reduced state \(\rho_k\). Write \(G_k\) for all horizontal controlled phases and exchanges. Then

\[
\rho_{k+1}=V(\beta_k)\,
\operatorname{Tr}_{k}\left[G_k(\rho_k\otimes v_{k+1} v_{k+1}^\dagger)G_k^\dagger\right]
V(\beta_k)^\dagger .
\]

The outgoing inverse rotation acts on the traced side. All subsequent operations are confined to the right side of this cut. The eigenvalues of this reduced matrix are therefore the squared Schmidt coefficients of the **final pure state** across the cut. The rank is at most \(2^g\), independent of chain length. The fixed total occupation makes the reduced matrix block diagonal in occupation. The script propagates all blocks. It drops numerical eigenvalues no larger than \(10^{-16}\) in the reduced-state calculations and checks the remaining trace. The two-column tests use direct singular values.

Define \(r_{.999}\) to be the fewest Schmidt coefficients carrying 99.9% of the squared norm. This is a lower bound on MPS bond dimension in this column order at that cut for pure-state squared overlap at least .999. Entropies use base two. Neither quantity lower-bounds the cost of a classical sampler or a density query.

For 12 identical masks with rows alternating 1,0,1,0,… in each column, \(a=1.3, u=0, \phi=\pi\), the peak values over 11 cuts were

| Rows | Maximal bond | Vertical only | Exchange \(c=.5\) | Exchange \(c=1\) |
|---:|---:|---:|---:|---:|
|2|4|1|4|4|
|4|16|3|16|16|
|6|64|9|64|64|
|8|256|27|253|256|

For eight rows and \(c=.5\), the first three ranks were 174, 252, 253. The peak entropy was 7.326 bits. A separate 12-column random input with \(d=6,u=.5,c=.5\) reached 252. These are examples, without an asymptotic hardness inference.

## An exact counterexample to using the rank as a hardness test

Take two columns with masks \(0^g,1^g\) and equal vertical angles. Vertical preparation and the controlled phases act trivially. With \(\beta=ca\), the horizontal exchanges prepare

\[
\bigotimes_{r=1}^g (\cos\beta\,|01\rangle_r+\sin\beta\,|10\rangle_r).
\]

All remaining rotations are local to the two sides. At \(\beta=\pi/4\) this state has exactly \(g\) ebits and \(r_{.999}=\lceil .999\,2^g\rceil\), yet even the full classical output distribution has a polynomial-time exact sampling procedure in real arithmetic.

Let \(F=X^{\otimes g}\) complement a mask and \(D_{zz}=\sin^{|z|}(\beta)\cos^{g-|z|}(\beta)\). With \(A=V(-a)\) and \(B=V(-a)V(\beta)\), the final amplitude matrix (left mask by right mask) is

\[
A D F B^T=U D F,\qquad U=V(-a)V(\beta)V(-a).
\]

This follows from \(FV(t)F=V(-t)\), the palindromic order of vertical exchanges, and commutation of \(D\) with number-preserving gates. Each adjacent exchange acts on the one-particle subspace by an ordinary rotation, on the empty state by one, and on two occupied sites by its determinant, also one. Adjacency prevents any reordering sign from an intervening occupied site. Products thus act on fixed occupation by the corresponding exterior power. Let \(R\) be the one-particle matrix of \(U\). With \(q=\sin^2\beta\),

\[
P(x,\bar z)=q^{|z|}(1-q)^{g-|z|}\,
|\det R_{x,z}|^2,\qquad |x|=|z|,
\]

with zero mass otherwise. The subscripts select occupied rows and columns. Draw independent Bernoulli \(q\) bits for \(z\), output its complement on the right and sample the left from the projection kernel \(K=R_{:,z}R_{:,z}^T\). In detail, at rank \(r>0\), choose site \(i\) with probability \(K_{ii}/r\), include it, and update \(K\leftarrow K-K_{:i}K_{i:}/K_{ii}\). Each step removes one dimension. The Schur complement formula makes the product for each ordering equal to the desired principal minor divided by \(|z|!\), so summing over orders gives the determinant law. This takes \(O(g^3)\) arithmetic operations.

For the pooled estimator the formula is simpler. Given \(z\), the left occupancy expectation at row \(r\) is \(\sum_j R_{rj}^2 z_j\), while the right occupancy is \(1-z_r\). Put \(\gamma=g^{-1}\sum_r R_{rr}^2\). In left/right bit order,

\[
p_{00}=p_{11}=q(1-q)(1-\gamma),\qquad
p_{10}=q-p_{11},\qquad p_{01}=1-q-p_{11}.
\]

Computing \(R\) by rotating pairs of rows requires \(O(g^2)\) operations. Dense checks through \(g=8\) gave maximum pooled Hellinger distance \(8.87\times10^{-16}\). The 5,088 determinant probability checks through \(g=6\) had maximum absolute error \(1.56\times10^{-15}\). This special input isolates what rank can certify. The reduction does not extend by assumption to general input masks or additional links.

## What truncation does to the density

At each cut, project onto the largest retained Schmidt terms of the current state, then renormalize. This is an offline classical approximation. It is never an operation or a success condition in the proposed experiment. When a degeneracy lies across the threshold, different singular vector choices may yield different output errors. The state rank and retained norm remain meaningful.

For 12 rows and two identical alternating columns, with \(\phi=\pi\), rank 16 gives the following results. Distances are to the corresponding untruncated output probabilities, with \(H=\|\sqrt p-\sqrt q\|_2/\sqrt2\).

| \(a\) | \(c\) | \(r_{.999}\) | Discarded squared norm | Joint H | Pooled H |
|---:|---:|---:|---:|---:|---:|
|1.3|0|231|.37536|.39676|.01416|
|1.3|.5|2,307|.75749|.59641|.00915|
|π/2|.5|2,987|.87423|.65780|.00366|
|1.3|1|383|.08325|.19479|.00651|

The pooled distribution here has just four labels. Its contraction under forgetting row identity and all other rows follows from Cauchy–Schwarz. This does not guarantee tiny errors on larger grids. For example, at \(g=4,m=5,a=1.3,c=.5\) with alternating masks, sequential rank 8 gave joint H .4490 and pooled H .03857. The archive includes 20 multicolumn dense tests.

## Four-row circuits on the 4,096-cell grid

The MPS calculation contracts all 4,096 output probabilities for each of four possible row choices and averages them. Each fixed-row contraction sums the bra and ket over the same unobserved bits. Equal bra and ket occupation is preserved at every step. The simulator was checked against dense joint output summation on 16 smaller cases, including truncation, with maximum H below \(5\times10^{-16}\).

The same 24 independent input groups were used for each setting, four groups each from chain, mixture, joint, blocks, bend and sign12. Each input group contains four observations. The sample size in the table identifies the already fitted angles. No blend or shot noise enters these comparisons. The mean peak is the mean over groups of their largest exact \(r_{.999}\) across 11 cuts. Each error compares one compressed pooled distribution to the corresponding uncompressed pooled distribution.

| Rule | Mean peak out of 16 | Mean H at rank 4 | Mean H at rank 8 | Largest H at rank 8 |
|---|---:|---:|---:|---:|
|\(a=1.3,u=0,c=0\)|3.71|0|0|0|
|\(a=1.3,u=0,c=.5\)|16.00|.19019|.081343|.106687|
|Fitted for 256|13.17|.06641|.011608|.025215|
|Fitted for 4,096|9.50|.03302|.003732|.009676|
|Fitted for 65,536|3.88|.00650|.0001345|.0005091|

For a common histogram \(P\), blend weight \(\lambda\), and common group weights \(w_i\), joint convexity of squared Hellinger gives

\[
H^2\!\left((1-\lambda)P+\lambda\sum_i w_i Q_i,
           (1-\lambda)P+\lambda\sum_i w_i Q'_i\right)
\le \lambda\sum_i w_i H^2(Q_i,Q'_i).
\]

The inequality concerns exact pooled probabilities for any fixed groups. It does not couple the individual random draws of two finite-shot runs. For eight rows, the transferred angles were also tested on one fixed mixture group, seed 149735980. The three peak ranks were 156, 57 and 12 out of 256. This one group illustrates the effect of changing angles.

**Interpretation.** The additional exchanges can substantially increase the required pure-state bond dimension. In these tests the fitted angles put less pressure on that representation than the strong exchange setting. Truncation can still distort a single group's readout. These checks neither show a lower bound for a growing general sampler nor establish a faster implementation of truncated simulation. A sampler that emits each completed column immediately only needs the active conditional state, which can have fixed occupation given the observed prefix.

## Reproduction

Run from the experiment folder after building the native simulator. The calibrated rules are read from `alt_study_cal.json`.

- `python alt_rank.py --read` prints the stored diagnostics.
- `python alt_rank.py --check` checks 52,608 outcome probabilities against the independent native sampler, tests the determinant formula and verifies the MPS contraction.
- `python alt_rank.py` reruns the full study and compares ranks and entropies to `alt_rank.json`. The `--save` option updates that file and the text summary.
- `alt_rank.json` records input masks, angles, per-cut ranks and individual errors. In the two-column records, `r_tol` counts squared Schmidt values above \(10^{-20}\). In the summary, `uniform` means the same alternating mask occurs at each column. The label `random` indicates varying masks.
