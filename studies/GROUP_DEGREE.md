# Does the pooled density genuinely depend on the whole group?

Yes. At every finite group size $g$ there are grids and a fixed exchange angle for which the expected pooled distribution has **exact degree $g$** in a mixture weight. A witness on six binary coordinates already has degree eight from eight observations. The effect specific to that highest degree is small in the example, and the active transport weakens a genuine population correlation.

## 1. Meaning of degree and pooling

Use $g$ independent inputs with law $p_t=(1-t)p_0+t p_1$. Let $F_x$ be the expected vector of output frequencies for a specified assignment $x\in\{0,1\}^g$ of the two input distributions to the rows. All $g$ output labels count. Each $F_x$ is a normalized nonnegative vector. The expected active law is

$$
Q(t)=\sum_x t^{|x|}(1-t)^{g-|x|}F_x,
\qquad [t^g]Q=\sum_x(-1)^{g-|x|}F_x.
$$

A fixed kernel on at most $g-1$ independent observations has degree at most $g-1$. Thus a nonzero coefficient rules out reproducing this law for every $t$ by such a kernel, including an input-independent mixture of them. An estimator with access to the entire dataset need not satisfy that constraint. Concentrating the output on a uniformly random row gives the expected pooled law. Its sampling covariance differs from the covariance obtained by reading and pooling all rows.

For $n$ equally weighted observed rows with $j$ of type 1, take a uniformly random permutation and form groups of $g\le n$ distinct indices. At $t=j/n$ the weight of any specified assignment of weight $w$ is $(j)_w(n-j)_{g-w}/(n)_g$ with falling factorials. The leading coefficient above is multiplied by $n^g/(n)_g$. There are $n+1$ possible values of $t$, so this is still a degree-$g$ witness. It concerns the expected law, regardless of dependence among groups in the same permutation. Unconditionally, when the original observations are iid, a single group of distinct indices has the corresponding iid law.

### Constraints that do survive pooling

Every gate conserves the occupancy count of each bit column. For a given input group the pooled mean of each bit equals its input mean **for each individual shot**. Any law of independent Bernoulli bits, with arbitrary and possibly different success probabilities across the columns, is fixed in population. Indeed, all basis words with a given vector of column totals have equal probability under this input law. The circuit is a unitary on each such sector. Mixing the active law with the empirical law at a fixed positive weight simply scales the highest coefficient when $g>1$.

In particular, on a product Bernoulli population, one complete balanced pass with $g\mid n$ and no empirical bypass gives exactly the histogram's sampling law and Hellinger risk. Each disjoint group has its original joint product distribution after the circuit, unconditionally over the sampled training rows. Multiple passes reuse the observations and need not be independent. The exact one-pass statement does not treat the output as a fresh sample independent of its inputs.

At a specified output row, a $k$-bit event uses at most $k$ bilinears in separate columns after pulling the final rotations backwards. In a column the adjacent rotations act as number-preserving single-particle rotations on fermionic modes ordered by row. A bilinear transfers an occupation between two row positions. Pulling it through the horizontal phase brings in at most four spectator occupations, two positions in each neighboring column. In the product of transfers there can also be constant phases from adjacent transfers. The initial rotations preserve the total fermion order or reduce it after normal ordering. Diagonal evaluation on basis inputs therefore gives multilinear degree at most $5k$ in the input bits. Averaging over the row assignments cannot increase the number of distinct rows in a monomial. The mixture degree is at most $\min(g,5k)$.

Both dephasing controls have degree at most $k$ for these events. A midpoint mask erases the occupation phase and separates columns. For a fixed output row in one column, the probability of occupation is a linear combination of the input bits with matrix $M^T M$, where $M_{ij}=|O_{ij}|^2$ for the column's single-particle rotation $O$. This follows by propagating one-body means forwards, deleting off-diagonal entries and propagating backwards. With every exchange dephased, replace $M$ by the product of the individual stochastic swap matrices. Columns are conditionally independent in either control, so multiplying $k$ such factors suffices. These are claims about a single row and the expectation of its pooled average.

## 2. A constructive witness

Take $m=3h$ binary coordinates, $p_0=\delta_{0^m}$ and $p_1=\delta_{1^m}$. For a given assignment $x$, every column has exactly the same input word $x$. Use $a=2\arctan(3/4)$, no scale attenuation, and $\phi=\pi/2$. Each vertical edge acts in the single-particle basis by the block with rows $(4/5,3/5)$ and $(-3/5,4/5)$, in the order $0,1,\ldots,g-2,g-2,\ldots,1,0$.

Consider the event that **the middle bit of every consecutive triple is one** in an output row, using zero-based columns $1,4,7,\ldots$. Its true probability is $t$. Conditional on $x$, each such output bit sees only its own triple in the backwards circuit. All horizontal phases commute, so the phases connecting different triples cancel when computing this event. The triples have disjoint supports on the product input. Let $D_r(x)$ be the conditional probability of occupation of one middle bit in row $r$. The pooled event then has conditional probability and top coefficient

$$
f_h(x)=\frac1g\sum_{r=0}^{g-1}D_r(x)^h,
\qquad c_g(h)=\sum_x(-1)^{g-|x|}f_h(x).
$$

### Exact single-triple calculation

Let $C=O\operatorname{diag}(x)O^T$ be the single-particle projector of a forward column. Each neighboring column has the distribution of the occupied orbitals of this Slater determinant measured in the site basis. For distinct rows $s,t$, its joint occupation probability is $C_{ss}C_{tt}-C_{st}^2$. The expectation of the relative phase between positions $s$ and $t$ contributed by one neighbor is, up to complex conjugation,

$$
A_{st}=1-C_{ss}-C_{tt}+2(C_{ss}C_{tt}-C_{st}^2)+i(C_{tt}-C_{ss}),
\qquad A_{ss}=1.
$$

The two independent neighbors multiply these factors. Rotating the central column back gives

$$
D_r(x)=\sum_{s,t}O_{sr}O_{tr}C_{st}\operatorname{Re}(A_{st}^2).
$$

All quantities here are rational, or have rational real and imaginary parts. The program uses shared integer denominators and arbitrary precision Python integers, including the alternating sum. It records the reduced exact fraction for every coherent leading coefficient. For $g=2,3,4$ a separate full-sector simulation with all $3h$ columns directly checked the 28 possible input groups. The maximum absolute discrepancy over all output rows and three controls was $1.56\times10^{-15}$ or smaller.

### Why it works at every finite group size

First, $O$ has no zero entry at this fixed angle. Write $c=4/5$, $s=3/5$ and let $G_0$ be the rotation on the first two sites. The palindromic sweep obeys $O_g=G_0(1\oplus O_{g-1})G_0$, with $O_1=(1)$. Its leading diagonal entry satisfies $d_g=c^2-s^2d_{g-1}$, $d_1=1$. For $g\ge2$ it lies in $[7/25,337/625]$. The second diagonal entry is $-s^2+c^2d_{g-1}$, which is nonzero since $s^2/c^2=9/16$ lies outside this interval and differs from 1. The two off-diagonal entries of the top two-by-two block are $\pm cs(1+d_{g-1})$. Every other entry is inherited from the smaller matrix up to nonzero factors. This proves the claim inductively.

Now fix a mixed word $0<|x|<g$. All diagonal entries of $C$ lie strictly between zero and one. Denote the support of a measured neighboring column by $\mathcal S$. For each position $i$, the support includes a pair $y,y'$ differing only by exchange of $i$ and some $j$. To see this, the support consists of the nonsingular row bases of the matrix of occupied orbitals. There is a basis containing $i$ and one omitting it. Some row of the latter must extend the first basis with $i$ deleted, giving the exchange.

For $y,z\in\mathcal S$ define $v(y,z)_i=\exp[i\phi(y_i+z_i)]$. The difference $v(y,z)-v(y',z)$ is supported on $i,j$. The two choices $z=y$ and $z=y'$ give independent differences on that pair because $e^{2i\phi}\ne1$. Thus the vectors $v(y,z)$ span all $g$ dimensions. Multiplying by the diagonal matrix of the nonzero entries of $O e_r$ preserves their span. For each pair of neighboring patterns the central bit mean is the squared norm of the projection of that unit vector onto the occupied subspace of $C$, with complex conjugation immaterial here. Neither this subspace nor its orthogonal complement can contain the entire spanning family. Averaging gives $0<D_r(x)<1$ for every row.

The all-zero and all-one words have $D_r=0$ and $1$ respectively. Therefore $c_g(h)\to1$ as $h\to\infty$ for each fixed $g$. Some finite grid always exhibits degree $g$. This existence argument does not give a favorable scaling of the required grid width, and for $h\ge g$ it alone does not distinguish coherence from dephasing.

For $h>1$, $D_r(x)^h<D_r(x)$ on mixed input words. Conservation gives $\sum_r D_r(x)=|x|$. The coherent event probability is consequently **strictly below its true value $t$** whenever $0<t<1$. A nonzero group-order coefficient can accompany a loss of genuine correlation.

## 3. Size and detectability of the effect

The leading coefficient is a poor proxy for a directly observable improvement. The best uniform approximation of a scalar degree-$g$ polynomial on $[0,1]$ by any polynomial of degree at most $g-1$ has error $|c_g|/2^{2g-1}$. Indeed, subtract the leading term times the monic shifted Chebyshev polynomial $2^{1-2g}T_g(2t-1)$. Smaller error would force a degree-$(g-1)$ difference to change sign at least $g$ times by alternation at the $g+1$ extrema.

| Group $g$ | Target bits $h$ | Coherent $c_g$ | Midpoint $c_g$ | Full $c_g$ | Best lower-degree uniform error | Coherent probability at $t=1/2$ |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 0.372234 | 0.247249 | 0.499981 | 0.04653 | 0.406941 |
| 3 | 3 | 0.180579 | 0.194638 | 0.217169 | 0.005643 | 0.263898 |
| 4 | 2 | −0.0600467 | 0 | 0 | 0.0004691 | 0.320368 |
| 5 | 3 | −0.0316231 | 0 | 0 | 0.00006176 | 0.221281 |
| 6 | 2 | −0.0288812 | 0 | 0 | 0.00001410 | 0.309003 |
| 7 | 3 | −0.0108335 | 0 | 0 | 0.000001322 | 0.209937 |
| 8 | 2 | −0.00355047 | 0 | 0 | $1.084\times10^{-7}$ | 0.304316 |
| 9 | 3 | 0.000580593 | 0 | 0 | $4.430\times10^{-9}$ | 0.204024 |
| 10 | 2 | −0.0000442222 | 0 | 0 | $8.435\times10^{-11}$ | 0.301327 |
| 11 | 3 | 0.0000957113 | 0 | 0 | $4.564\times10^{-11}$ | 0.200356 |
| 12 | 4 | 0.0000288126 | 0 | 0 | $3.435\times10^{-12}$ | 0.142478 |

These rows are algebraic witnesses. The angle was chosen to permit exact arithmetic. They are separate from the fitted density benchmark. The lower-degree approximation concerns a single event on the stated population path. Its polynomial need not be a positive sampling rule.

### A general positive approximation along each mixture path

For any group experiment with normalized outcomes, let $c=[t^g]Q$ denote the entire leading vector. Then $\sum_y c_y=0$ and $\|c\|_1\le2^g$, by summing over the assignments in Section 1. Put $\delta=c/2^{2g-1}$ and $B=\|\delta\|_1$. The following vector polynomial has degree at most $g-1$,

$$
R(t)=\frac{Q(t)-\delta T_g(2t-1)+|\delta|}{1+B}.
$$

The adjustment to $Q$ in the numerator is componentwise nonnegative and sums to $B$. Hence $R(t)$ is a probability vector satisfying

$$
H^2(Q(t),R(t))\le \operatorname{TV}(Q(t),R(t))
\le \frac{B}{1+B}\le \frac{2^{1-g}}{1+2^{1-g}}.
$$

This applies to iid draws on a specified mixture line, regardless of the physics of the kernel. It gives neither an efficient reconstruction algorithm nor a global approximation on the entire probability simplex. A positive polynomial need not have nonnegative Bernstein coefficients at the reduced degree, so implementation by one fewer input is not guaranteed.

## Reproduction

Run `python grp_degree.py` from the archive directory. The script checks the rational numerators and denominators against grp_degree.json, compares the small examples to direct sector evolution, and prints the values in grp_degree.txt. Use --read for the saved results or --save to regenerate them. Only NumPy and the Python standard library are needed.
