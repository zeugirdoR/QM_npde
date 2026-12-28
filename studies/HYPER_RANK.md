# Exact sampling from the nonlocal phase memory

**Two occupation counts suffice to simulate the complete measured word on the signed graph.** This includes correlations across all parities, with arbitrary site-dependent write angles. The cost per shot is $O(km^2+m^6)$ arithmetic and $O(km+m^4)$ storage for $m$ groups of $k$ qubits. The bound covers growth of both parameters. It is specific to a symmetry of the couplings. There is also a simpler method, exponential only in the number of hubs, that works with arbitrary bipartite couplings.

## Graph and charges

Index groups by $a=0,\ldots,m-1$. The first qubit of a group is its hub with terminal Y measurement. The other $k-1$ sites are leaves with X measurement. These labels describe the physical wiring. One may combine any measured bits in a subsequent statistic. Each site starts in $c_i|0\rangle+s_i|1\rangle$ with $c_i=\cos(\theta_i/2)$ and $s_i=\sin(\theta_i/2)$. Each edge contributes its phase on $|11\rangle$. The hub in group $a$ has phase $\phi$ to leaves of the same group and $\eta(-1)^{a+b+r+ab}$ to leaf $r\in\{1,\ldots,k-1\}$ of a different group $b$.

Write $h_b$ for a computational-basis hub label and $T_0,T_1$ for the numbers of occupied even and odd hubs. The two fields are $G_0=T_0-T_1$ and $G_1=-T_0-T_1$. Indeed an even destination has opposite signs from the two source classes, whereas an odd one has negative signs from both. Thus, for $d=b\bmod 2$, the total phase on the occupied leaf $(b,r)$ is

$$
F_{br}(h_b,T)=
\eta(-1)^r\big[G_d(T)-(-1)^d h_b\big]+\phi h_b.
$$

The subtraction removes the self edge before adding its actual phase. For setting $\sigma$, multiply the entire field $F_{br}$ by $\sigma_r$. Both aggregate counts and the proof below are unchanged. In the implementation pass the sign code as the optional fifth argument to Graph. The formula includes $\phi=0$. All leaves are conditionally independent given the hub labels in the computational basis.

## Sample the leaves and retain hub coherence

For the marginal law of all X outcomes on leaves, the hub register is traced out. Sample a temporary hub word with independent probabilities $s_{b0}^2$, compute the two counts and draw leaf bits $l_{br}$ independently with probabilities

$$
\Pr(l_{br}=1\mid h)=\frac{1-\sin(\theta_{br})\cos F_{br}(h_b,T)}{2}.
$$

Discard only the temporary classical labels. Every sampled leaf word is retained. Measuring the actual quantum hubs in Z here would destroy subsequent interference.

For the sampled leaf pattern $l$, let

$$
v_b(h,G_d)=c_{b0}^{1-h}s_{b0}^{h}
\prod_{r=1}^{k-1}
\frac{c_{br}+(-1)^{l_{br}}s_{br}e^{iF_{br}(h,T)}}{\sqrt2}.
$$

The unnormalized conditional hub wavefunction is exactly $\prod_b v_b(h_b,G_{b\bmod2}(T(h)))$. The same leaf data occur in each amplitude. All possible hub configurations must still be added coherently. The code scales each leaf factor by a positive constant common to all hub labels and charges. This cancels out of conditional probabilities.

## Sample the hubs

Process hubs in the physical order. For each class $d$ and field $g$, make a polynomial of already sampled Y outcomes $y_b$,

$$
A_{d,g}(z)=\prod_{b\ \mathrm{sampled},\,b\bmod2=d}
\frac{v_b(0,g)-i(-1)^{y_b}v_b(1,g)z}{\sqrt2}.
$$

The coefficient of $z^j$ sums amplitudes with $j$ occupied hub labels among those sites. For the remaining hubs use the polynomial

$$
B_{d,g,g'}(z)=\prod_{b\ \mathrm{remaining},\,b\bmod2=d}
\left[v_b(0,g)\overline{v_b(0,g')}+
zv_b(1,g)\overline{v_b(1,g')}\right].
$$

The two amplitude copies share the same remaining basis labels because these hubs are traced out. For every pair of total count vectors $T,T'$ let $g=G_d(T)$ and $g'=G_d(T')$. Form the kernel

$$
K_d(T,T')=\sum_j
A_{d,g}[T_d-j]\ \overline{A_{d,g'}[T'_d-j]}\ B_{d,g,g'}[j],
$$

with out-of-range coefficients set to zero. Here $j$ denotes the remaining count in class $d$. The probability weight for the sampled leaf word and the chosen Y prefix is

$$
\sum_{T,T'}K_0(T,T')K_1(T,T').
$$

This follows by expanding the two copies, sorting basis strings by their total counts and pairing equal unsampled labels. It is nonnegative and real in exact arithmetic. Evaluate the two possible extensions of the prefix, normalize their weights and draw the next Y outcome. These classical chain-rule calculations reproduce the original fixed measurement. They require no changes to the quantum program and no rejected outcomes.

Each $G_d$ has at most $m+1$ values. Tabulating $v$ needs $O(km^2)$ work. The suffix polynomials for every possible prefix length, class and field pair require $O(m^4)$ work and space by successive multiplication by linear factors. At most $O(m^4)$ pairs of count vectors occur in a kernel, each summing $O(m)$ entries. Repeating for $m$ sites proves the claimed cost. An independently chosen diagonal Z mask is handled by flipping the corresponding measured X or Y bits.

This is an arithmetic-cost statement. Floating-point code may need higher precision for long or nearly forbidden prefixes. For additive approximation one can also bound the required precision in a direct unscaled implementation. Products have at most $O(km)$ factors of absolute value at most one, with at most exponentially many elementary paths and polynomially many aggregations. Polynomially many guard bits suffice for exponentially small additive errors in prefix weights. The total mass of prefixes of probability below $\delta$ at any one step is at most $2^{km}\delta$. Thus prefixes requiring excessive relative precision can be assigned a correspondingly small total error budget. No uniform relative-error bound on all exponentially rare events is assumed.

## Arbitrary edge weights

For an unrestricted hub-to-leaf matrix $W$, sample leaves exactly as above, replacing $F$ by the vector $h^\top W$. Then evaluate the conditioned amplitude on all $2^m$ hub configurations, multiply by $(-i)^{|h|}$ and apply a normalized Hadamard transform on the hubs. The squared magnitudes, after normalization, give the complete conditional Y law. A direct implementation costs $O(km^2 2^m)$ arithmetic and $O(km2^m)$ storage per draw. The polynomial count argument requires the signed structure above and does not imply polynomial full-word sampling for arbitrary growing matrices. The ability to estimate a prescribed parity alone is a distinct, weaker simulation task.

## Numerical checks

Run `python hyper_rank.py --checks` for the comparisons to full statevectors, `python hyper_rank.py` for new timings or `python hyper_rank.py --read` for the stored results. NumPy is the only dependency. The code checked all output probabilities for widths 4, 6, 8 and 9, then 20 selected words each at widths 12, 16 and 18, along with prefix weights on distinct leaf patterns. The largest absolute discrepancy was $4.45\times10^{-16}$ or less. The three larger checks used $\phi=0$. In a second test using arbitrary random signs and zero same-group phases, 5,920 joint probabilities including repeated trials agreed to within $2.78\times10^{-17}$.

The following timings are for one raw word with random signed angles in $[-2.8,2.8]$, $\phi=0$, $\eta=-.64$. Each entry is the median of three single-process draws after a warmup. They include all conditional contractions and omit creating the input angles and graph object. They measure simulation scaling separately from density fitting.

| Groups | Sites per group | Total sites | CPU ms per draw |
|---:|---:|---:|---:|
| 3 | 4 | 12 | 0.34 |
| 8 | 4 | 32 | 1.02 |
| 12 | 4 | 48 | 2.31 |
| 16 | 4 | 64 | 6.27 |
| 24 | 4 | 96 | 41.29 |
| 4 | 32 | 128 | 1.78 |
| 4 | 128 | 512 | 6.65 |

A 512-site example has only four hubs. The 96-site example with 24 hubs exercises the growing charge space more strongly. The exact sampling proof applies at all sizes.

~~~python
import numpy as np
from hyper_rank import Graph
rng = np.random.default_rng(729)
graph = Graph(rng.uniform(-2.8, 2.8, 96), k=4, phi=0., eta=-.64)
word = graph.draw(rng)
print(word.reshape(24, 4))
~~~
