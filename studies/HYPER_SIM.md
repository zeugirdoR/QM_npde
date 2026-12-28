# What a classical computer can recover from nonlocal memory

**Any specified parity of the final X/Y measurements has a bounded classical estimator**, even for an arbitrary efficiently evaluated diagonal phase. For pair phases, fixed-size parities also have an exact polynomial formula. The results include joint products of overlapping parities and the signed average over phase settings. They do not assume that entanglement is small.

## Flipped-bit representation

Take the product of single-site $R_y(\theta_i)|0\rangle$ states. Write $a(z)$ for the resulting real amplitude at word $z$, and apply the diagonal phase $e^{i f(z)}$. Let $Y$ be the set of sites measured in the Pauli Y basis. All other sites are measured in X. For $S$ a subset of sites, $Q_S$ denotes the product of their signed outcomes.

The corresponding Pauli operator sends $|z\rangle$ to $i^{|S\cap Y|}(-1)^{\sum_{i\in S\cap Y}z_i}|z\oplus S\rangle$. In the expectation, each flipped site contributes $\cos(\theta_i/2)\sin(\theta_i/2)$ to $a(z)a(z\oplus S)$. Each unflipped site contributes its usual computational-basis probability. Therefore, using independent bits $z_i$ that are fair in $S$ and Bernoulli with $p_i=\sin^2(\theta_i/2)$ elsewhere,
$$
\mathbb E Q_S =
\left(\prod_{i\in S}\sin\theta_i\right)
\mathbb E_z\operatorname{Re}\left[
 i^{|S\cap Y|}(-1)^{\sum_{i\in S\cap Y} z_i}
 e^{i(f(z)-f(z\oplus S))}
\right].
$$
Each draw costs two evaluations of $f$ and linear work in the register width. Its absolute value is at most $\prod_{i\in S}|\sin\theta_i|\le 1$. For $T$ means, $N\ge 2\log(2T/\delta)/\epsilon^2$ independent draws per mean suffice to bound every absolute error by $\epsilon$ with probability at least $1-\delta$, by Hoeffding's inequality and a union bound. This controls additive error. Relative precision for a small contrast can be expensive.

A joint product of parities reduces to their symmetric difference because every outcome squares to one. For the eight preselected leaf signs $\sigma$, the weights $-\sigma_1\sigma_2\sigma_3/8$ have absolute sum one. The same bound therefore covers the weighted mean. One may also randomly draw a sign setting in the classical estimator, or draw the partner group uniformly when averaging over neighbors. Signed classical weights do not require rejecting any outcome. This argument pertains to fixed terminal bases. Noncommuting dynamical layers between phase writes would require a new derivation.

## Exact calculation for weighted pair phases

Let $f(z)=z^\top Pz/2$ with $P$ real symmetric and zero on the diagonal. Write $J$ for the complement of $S$, $u=z_S$ and $v=2u-1$. The phase difference is
$$
f(z)-f(z\oplus S)=\tfrac12 v^\top P_{SS}\mathbf 1+v^\top P_{SJ} z_J.
$$
Integrate over the exterior bits by replacing the last exponential by
$$
\prod_{j\in J}\left(1-p_j+p_j e^{i(v^\top P_{Sj})}\right).
$$
Only $2^{|S|}$ assignments remain, each weighted equally. This takes $O(2^{|S|}|S|w)$ arithmetic for a nonempty support in a $w$-site register. The empty moment is one. The result works with arbitrary edge weights, independently of the rank or layout of the phase matrix.

In particular, let $A_a=Y_{a0}X_{a2}$ and $B_b=X_{b1}X_{b3}$ denote products of measurement results for four-site groups. The primary $A_aB_b$ readout needs 16 terms per setting and ordered pair. Products of two scores involve at most eight sites. When the two scores share an $A$ or $B$ pair, that pair disappears in the product. Thus all individual means and their covariance matrix are classically accessible for even a dense, irregular choice of couplings.

There is also a direct explanation of the leading term. Scale all input angles by $t$ at fixed register size. The exterior bits are zero to leading order. Pairing complementary assignments lets us fix the flipped hub to one, leaving three fair flipped leaves. With phase magnitudes $\phi$ on the own leaf and $\eta$ on the two partner leaves, the expectation inside the product of sines becomes the imaginary part of
$$
\prod_{r=1}^3\frac{1+e^{i\sigma_r d_r}}{2},
\qquad(d_1,d_2,d_3)=(s_{ab}\eta,\phi,s_{ab}\eta),
$$
where $s_{ab}=\pm1$. The signed average keeps the product of the three sine terms. It gives $\sin\phi\,\sin^2\eta/8$ times the product of the four input angles at order $t^4$, with corrections of order $t^6$. This term really involves all three phase edges. The same formula evaluates it classically.

## Recovering the finite-shot distribution

For one setting write $A_0,\ldots,A_{m-1},B_0,\ldots,B_{m-1}$ in that order. Let $x$ be their bit word, where a minus outcome is one. Compute the moment $M_u$ of the product selected by each $2m$-bit mask $u$. The joint law is
$$
\Pr(x)=2^{-2m}\sum_u(-1)^{u\cdot x}M_u.
$$
This is a Walsh inversion. Summing over unused suffix bits gives each prefix probability, and dividing child by parent probabilities gives the sequential conditional law on possible prefixes. No hardware feedback is involved. Sampling the table, or sampling its multinomial counts, preserves simultaneous-output correlations. For $m=3$ the table has 64 entries. The interior sum visits $\sum_j\binom{6}{j}4^j=15,625$ assignments across all moments since the six physical pairs are disjoint. All ordered-pair outputs are functions of this same word.

This inversion is exponential in general $m$. Efficient estimation of polynomially many moments alone does **not** establish an efficient sampler for a growing joint law. Special sign structures admit further reductions. The fixed-size method does work for an arbitrary sign matrix. Replacing the joint law by independent parities would ignore substantial correlations in the example below.

## Effect on square-root reconstruction

For a unit vector of real pilot coefficients $c$ with $c_0>0$, take $q(g)$ to be the normalized square of an orthonormal inverse transform of $g\odot c$, where $g_0=1$. Suppose each clipped gain changes by at most $K\epsilon$ under a uniform $\epsilon$ error in the mean estimates. This holds, for instance, for a fixed affine gain with absolute slope $K$ followed by clipping. For $u=g\odot c$ and $v=\tilde g\odot c$, both norms are at least $c_0$. The squared distance of their normalized directions is
$$
\frac{\|u-v\|^2-(\|u\|-\|v\|)^2}{\|u\|\|v\|}.
$$
An orthonormal transform preserves distance and componentwise absolute value contracts it. For any fixed pilot $p$ and blend weight $\alpha\in[0,1]$, joint convexity of squared Hellinger distance gives
$$
H((1-\alpha)p+\alpha q(g),(1-\alpha)p+\alpha q(\tilde g))
\le \frac{\sqrt\alpha K\epsilon}{\sqrt2\,c_0}.
$$
The triangle inequality bounds the change in Hellinger distance to the truth by the same amount. This is a guarantee for approximation of a mean-based decoder. It does not identify its risk with the risk of nonlinear decoding at a finite number of shots. A small $c_0$ or large gain can make the bound weak.

## Independent numerical checks

Run `python hyper_sim.py` in the study directory. The program uses NumPy and the saved values in `hyper_sim.json`. It compares direct state-vector basis changes, the bounded estimator summed over all words, the pair-phase formula and the Walsh-inverted law. Sixteen tests span two and three groups, structured and irregular signs, nonzero local and cross-group couplings, and limiting cases.

* Across 624 nonempty moments, the maximum discrepancy was $2.67\times10^{-15}$ or less. The largest discrepancy in joint probabilities of the measured pairs was below $4.45\times10^{-16}$.
* A 12-site example with $\phi=.72$, $\eta=.57$ and $\sigma=(1,-1,1)$ gave first-group reduced purity .744262. Two overlapping raw parities had means .025420 and −.152341 and joint moment .300236. Their covariance was .304108. For 100,000 independent bounded classical draws, the first mean estimate was .024225 and the joint estimate was .300850.
* A separate test added two cubic phase terms. The general flipped-bit expression agreed with direct simulation within $2.85\times10^{-16}$. The pair-only product rule was not used for this comparison.

These checks address how to compute a measurement statistic. They are separate from the downstream density benchmark.
