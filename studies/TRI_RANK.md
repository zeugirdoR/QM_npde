# Which parts of the repeated butterfly are difficult to simulate?

**The readout can be much easier to approximate than the state.** At 15 sites, two sweeps and exchange angle 0.12, a balanced cut needed a median 125 of 128 Schmidt terms to retain 99.9% of the squared norm. Yet a calculation tracking single-site states had RMS error 0.00337 on the final Z means. An exact 64-shot circuit has typical RMS measurement error 0.12375 on these probes. The approximation did miss substantial joint correlations. A small error in the means alone cannot certify a good sampler.

## Design and cost

The following measurements concern synthetic probes, separate from the fitted density benchmarks. For each width m in {8, 12, 15, 16, 18}, three independent seeds generate a fixed array of m × 3 standard normal variables. Transform each entry to u = sin(arctan X). The three values a, b, c for a site give

$$
 z=(ab+bc+ca)/3,\qquad
 \phi=2.25\,[ab(c^2-\nu)+bc(a^2-\nu)+ca(b^2-\nu)]/3,
$$

where $\nu=1-\sqrt{\pi/2}\exp(1/2)\operatorname{erfc}(1/\sqrt2)$ is the exact second moment of u for these Gaussian probes. The main study instead uses the finite-sample Walsh null and actual observations. Site selection by a pilot can also affect the angle distribution.

Prepare $R_z(\phi)R_y(\arccos z)|0\rangle$ once per site. Each sweep visits ascending address bits t, coupling i to $i+2^t$ if bit t of i is zero and the partner exists. Use $U=\exp[-i\{g(XX+YY)+0.74ZZ\}/2]$ on each edge. Use the same coherent state across up to four sweeps. The two g values, 0.12 and 0.35, use identical probes.

A direct state-vector update takes $O(Rm\log(m)2^m)$ arithmetic for R sweeps and $O(2^m)$ memory. After one propagation, forming a cumulative probability table and drawing S full words by binary search adds $O(2^m+Sm)$ operations. This already provides a classical implementation at the selected widths. For fixed m, or $m=O(\log N)$ where N is the number of reported cells, this bound is polynomial in the explicit output size for polynomial sweep and shot counts. For noninteracting tiles of at most B sites, sum the individual costs, at most $O(Rm\log(B)2^B)$ for m total sites, plus sampling. These statements concern evolution and measurement. Data loading, pilot fitting and density decoding are additional costs.

## Exact and approximate reductions

During a single sweep, every matching joins earlier independent halves. For a pair, set $w=x+iy$ in Bloch coordinates and $C=\cos g$, $S=\sin g$. The exact local update on independent inputs is

$$
 z'_i=z_i+S^2(z_j-z_i)+CS\operatorname{Im}(w_i w_j^*),\qquad
 w'_i=Cw_i(\cos d+i z_j\sin d)+Sw_j(\sin d-i z_i\cos d),
$$

with $d=0.74$ and the other output obtained by interchanging i and j. Applying this formula to later sweeps neglects correlations that may have formed earlier. It gives an $O(Rm\log m)$ approximation to the means.

The diagnostic implements three actual approximations. Partition consecutive sites into aligned blocks of width b equal to 1, 2 or 4, allowing a shorter last block. Propagate internal gates on each block's density matrix exactly. For a matching between blocks A and B, form $\rho_A\otimes\rho_B$, apply all gates between these two blocks, and retain each reduced block state. Discard their mutual correlations. At each layer every block meets at most one other block. The algorithm costs at most $O(Rm\log(m)16^b)$ work and $O(\lceil m/b\rceil 4^b+16^b)$ storage with these conservative dense bounds. Generating independent words across the preserved blocks is efficient at fixed b. Only the validation routine expands the resulting probabilities over all words.

The approximation preserves the mean total charge, yet it can distort the charge distribution. Keeping larger blocks need not improve every readout monotonically. Numerical verification used 40 small width, coupling and sweep combinations. A block containing the whole system recovered the exact joint probabilities to within $2.87\times10^{-15}$ total variation. All one-site Z means are exact after the first sweep up to rounding. Across all 120 stress cases the maximum first-sweep RMS error for b = 1 was below $4\times10^{-15}$. The exact charge-sector probabilities changed by at most $4.70\times10^{-15}$.

## Numerical results

Enumerate balanced bipartitions, choose one cutting the fewest butterfly gates per sweep and break ties by the smallest bit mask. No state data enter the choice. For m = 15 the selected side consists of sites 1, 3, 5, 7, 9, 11, 13. For m = 18 it consists of the even sites. This is a single cut at each width. It does not minimize numerical rank or contraction complexity. The truncated schedule for non-powers of two and the different choices of cut affect comparisons across widths.

R₉₉₉ is the minimum number of Schmidt coefficients whose squared values sum to at least 0.999 at that cut. Tail₁₆ is the squared norm lost by truncating after sixteen coefficients. ε₁ and ε₄ measure RMS error in the Z means of one- and four-site block calculations. TV₄ measures total variation between the exact and four-site approximations to the measured binary word. Every column reports its own median across three seeds.

| Sites | g | Sweeps | R₉₉₉ / maximum | Tail₁₆ | ε₁ | ε₄ | TV₄ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | .12 | 2 | 16 / 16 | 0 | .00489 | .00247 | .186 |
| 12 | .12 | 2 | 40 / 64 | .028 | .00460 | .00248 | .250 |
| 15 | .12 | 1 | 76 / 128 | .075 | <10⁻¹² | <10⁻¹² | .165 |
| 15 | .12 | 2 | 125 / 128 | .517 | .00337 | .00289 | .299 |
| 15 | .12 | 3 | 121 / 128 | .453 | .00535 | .00467 | .349 |
| 15 | .12 | 4 | 120 / 128 | .230 | .01572 | .01720 | .370 |
| 16 | .12 | 2 | 235 / 256 | .650 | .00321 | .00120 | .317 |
| 18 | .12 | 2 | 492 / 512 | .726 | .00412 | .00214 | .329 |
| 15 | .35 | 2 | 85 / 128 | .066 | .01692 | .01242 | .462 |
| 15 | .35 | 4 | 120 / 128 | .232 | .03355 | .02401 | .497 |
| 18 | .35 | 2 | 244 / 512 | .171 | .01740 | .01154 | .486 |
| 18 | .35 | 4 | 395 / 512 | .421 | .03286 | .02855 | .494 |

For m = 15 and g = .12 after two sweeps, the three R₉₉₉ values were 125, 122 and 126. Turning the three-sample phase off changed the exact site means by RMS .03027 at the median. At g = .35, the analogous value was .05078. The RMS measurement error at fixed data, averaged over independent shots, is $[\sum_i(1-z_{i,\mathrm{out}}^2)/(64m)]^{1/2}$. It requires no assumption of independence across sites. At this width and depth the medians were .12375 and .12429. Comparing these scales is useful for the readout, but sitewise errors can be correlated and statistical loss must be tested separately.

## Relating a mean approximation to Hellinger distance

Let $c=W\sqrt{p_0}$ be the orthonormal transform of the fixed pilot root, $c_0>0$, and hold the constant gain at 1. Suppose the other gains are the Euclidean projection of $\kappa z$ onto a fixed capped budget. If the approximate and exact score inputs differ on m active sites with RMS error $\varepsilon$, leaving other scores unchanged, then

$$
 |H(f,q_{\rm approx})-H(f,q_{\rm exact})|
 \le H(q_{\rm approx},q_{\rm exact})
 \le \min\!\left(1,\frac{|\kappa|\sqrt{m}}{\sqrt 2\,c_0}
                         \max_{i>0}|c_i|\,\varepsilon\right).
$$

Indeed, Euclidean projection is nonexpansive. Multiplication by the nonconstant pilot coefficients increases the norm by at most their largest magnitude, including coefficients outside the active sites because projection may shift other gains. The inverse transform is orthonormal. Both unnormalized inverse vectors have norm at least $c_0$. For any nonzero u and v the squared distance between their normalized vectors is $(\|u-v\|^2-(\|u\|-\|v\|)^2)/(\|u\|\|v\|)$. Taking absolute values cannot increase distances, and the square-root-density definition of H supplies the factor $1/\sqrt2$. This is a deterministic bound for the same pilot, score rule and budget. It is distinct from matching correlations in a finite-shot experiment.

## An exponential cut rank with an elementary classical sampler

For $m=2^k$ and zero writes the input is $|+\rangle^{\otimes m}$. Set g = 0. The ZZ gates are diagonal and commute, so every terminal word is exactly uniform. Independent fair bits suffice at any depth. Across the first and second halves only the final matching in each sweep crosses the cut, and all within-half gates factor as local unitaries relative to that cut. Each crossing pair has amplitudes in the orthogonal product directions $|++\rangle$ and $|--\rangle$ proportional to $\cos(Rd/2)$ and $-i\sin(Rd/2)$. The squared Schmidt spectrum is the tensor product of $m/2$ copies of $(\cos^2(Rd/2),\sin^2(Rd/2))$. Consequently

$$
 R_{999}\ge \frac{.999}{[\max(\cos^2(Rd/2),\sin^2(Rd/2))]^{m/2}} .
$$

This grows exponentially whenever both weights are nonzero at fixed R and d. The eight-site check at R = 2, d = .74 reproduced the spectrum within $2.78\times10^{-16}$ and uniform outcomes within $1.46\times10^{-15}$ total variation. The example explains why rank alone cannot establish hardness. The interacting probes with nonzero exchange require their own simulation tests. The small-width diagnostics leave asymptotic hardness for unrestricted butterfly blocks of growing width open.

## Reproduction

Run `python tri_rank.py --check` for the small independent checks, `python tri_rank.py --read` for the archived table or `python tri_rank.py` to recompute the full stress study and verify the numerical archive. The script uses NumPy. The optional `--save` flag overwrites the archive. The terminal-state simulator uses site 0 as the most significant tensor axis. This convention does not affect sitewise or permutation-invariant diagnostics.
