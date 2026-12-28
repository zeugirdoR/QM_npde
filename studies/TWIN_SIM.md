# Classical simulation of the persistent memory

**A bounded total write angle changes what increasing depth can accomplish.** At fixed depth, a classical algorithm exactly samples all the memory bits jointly in work linear in register width, with a constant exponential in depth. For the normalized writes, even growing depth permits an approximate joint sampler polynomial in width, depth and inverse total variation tolerance. We give a constructive bound and a reference implementation. The polynomial bound can have large constants.

## A local representation

Write $w$ for the memory width, $L$ for the number of rounds and $s=\pm1$. Population A supplies angles $x$. Population B supplies $y$, already rotated by the one-excitation action of the mixer if compensation is enabled. Include the sign in $B$. With $E$ the even then odd open-chain exchange-and-phase circuit, define
$$
A=\tfrac12\sum_j x_jY_j,\qquad B=\tfrac s2\sum_j y_jY_j,\qquad
U=\left[e^{-i E^\dagger B E/L}\,e^{-iA/L}\right]^L.
$$
Use zero-based positions and group $(0,1),(2,3),\ldots$ into cells. A final singleton is allowed. The first sublayer of $E$ acts within each cell. The second sublayer joins adjacent cells, acting on pairs $(1,2),(3,4),\ldots$.

Consequently $E^\dagger B E$ is a sum of **mutually commuting** terms. Each interior term $h_e$ is the conjugate of the two single-qubit $B$ terms on one second-sublayer pair. It acts on at most the two incident cells. Unpaired end terms act only in their own cells. The commutation follows by conjugating the original commuting $Y_j$ by the same $E$. Write $J=\max_e\|h_e\|$. The direct angles, of absolute value at most $\pi/2$, give $J\le\pi/2$. The rotated angles are at most $\pi$ because each row of the one-excitation mixer has Euclidean norm one and at most four nonzero entries. Thus $J\le\pi$ also covers the compensated circuit.

The pair decomposition reveals a cancellation. In propagating one observable backwards through a conjugated B pulse, commute all factors outside its initial support next to the observable, where they disappear. The support expands by at most one **cell** at each round. Population A adds no spatial spread. A single output-bit law is therefore exactly accessible from $2L+1$ cells or fewer. At an artificial window boundary omit the B angles belonging to the cut edge. Compute compensation before restricting the window. An exact dense calculation needs at most $4L+2$ qubits for that bit, regardless of $w$. Arithmetic here and below assumes ideal gate coefficients.

For example, at width 65,536, $\gamma=\pi/4$, $L=4$, with fixed synthetic random compensated angles, the bit at index 31,001 had probabilities $0.21450597$ and $0.37791644$ for arms $+$ and $-$. Each contraction used 18 qubits. These numbers concern one bit. The following construction handles correlations between bits as well.

## Two layers of independent blocks

Fix an integer radius $r\ge1$. Divide the chain into blocks of $2r$ cells, with a possibly shorter last block. Let $U_0$ be the evolution with the $b$ interblock bonds removed by zeroing their B angles. Let $U_0^{(\ell)}$ be its prefix through the A write in round $\ell$, just before that round's B pulse. Here $\ell=1,\ldots,L$. Then $U=U_0 W$. Commuting the omitted bonds through the retained B factors within each round gives $W$ as the chronologically ordered product of
$$
K_{e,\ell}=U_0^{(\ell)\dagger}\exp(-ih_e/L)U_0^{(\ell)}
$$
over cuts $e$ and rounds. In $K_{e,\ell}$ restrict the conjugating prefix to $r$ cells immediately to each side of this cut, or the available cells if shorter. Call the result $\widetilde K_{e,\ell}$. Different cut windows are disjoint. At each cut the product of restricted corrections telescopes to $U_{\text{window,cut}}^\dagger U_{\text{window,joined}}$, where the first evolution omits the center bond and the second restores it. Both omit bonds outside the window.

This gives two successive layers. First evolve the disjoint correction windows, then evolve the independent blocks under $U_0$. For $r\ge L$ this construction is exact by the one-cell support bound. In particular, the width need not fit in an exponential state vector. In `block_draw` the incoming left half of a block has a pure state conditional on previous simulated outcomes. Append the next correction-window state across the right boundary, run the block evolution, sample the retired block and retain the conditional half of the next block. This uses at most $6r$ qubits in a dense array and work $O(w L 2^{6r})$ up to constant factors. Conditioning is the classical chain rule for sampling a joint probability. No sampled history is rejected. Independent inputs and both sign circuits can be simulated this way.

## Error bound when $r<L$

A one-sided restriction of a conjugated operator $O$ costs at most
$$
\|O\|\binom{\ell-1}{r}(2J/L)^r
$$
in operator norm when crossing the edge outside the window needs $r$ outward expansions. To verify this, follow just the left frontier of the operator backwards. At each B pulse commute its frontier bond $F=e^{-ih/L}$ through the other factors. Split its action into leaving the operator unchanged and the difference $F^\dagger O F-O$. The latter has norm at most $2\|h\|\|O\|/L$ by integrating the commutator. All retained factors are unitary conjugations. The difference can expand the recorded frontier by one cell at most because adjacent factors commute within the layer. The unchanged term cannot cross that frontier. In the full and one-sided restricted circuits the expansion trees are identical until the first crossing of the deleted edge. Charge only the branch making this crossing and stop expanding it. It has paid the difference factor $r$ times in distinct layers, and the remaining conjugations preserve its norm. The possible ordered choices of layers number $\binom{\ell-1}{r}$. Restricting the other side by the same argument adds another such bound.

Apply the estimate to $O=e^{-ih_e/L}-I$, of norm at most $J/L$. The identity part cancels. Telescope the products of unitaries and sum $\sum_{\ell=1}^L\binom{\ell-1}{r}=\binom L{r+1}$ to obtain
$$
\boxed{\|U-\widetilde U\|\le b\binom L{r+1}(2J/L)^{r+1}
\le b\frac{(2J)^{r+1}}{(r+1)!}.}
$$

The first bound vanishes when $r\ge L$. The norm difference bounds the total variation distance of any final measurement on the same initial state. For a bounded $J$, $r=O(1+\log(w/\epsilon))$ suffices for TV at most $\epsilon$ by the factorial bound. Choose the smaller radius if the exact $r=L$ construction is cheaper. Substitution into the dense block cost proves the claimed polynomial approximation. For $S$ circuits or repetitions, a per-draw tolerance of $\epsilon/S$ controls the TV of the entire transcript by a union bound. Deterministic processing of the transcript cannot increase TV. The claim concerns sampling accuracy and does not assume numerical evaluation of tiny individual probabilities to relative precision.

These estimates apply to the ideal coherent circuit and to both angle conventions described above. Averaging independent uniform Z masks at a complete dephasing interface is equivalent to measuring there and forgetting the outcome. A classical sampler can internally keep that outcome. Each interval between the specified periodic complete dephasings has constant circuit depth, so it is efficient to sample using the same local structure or a constant-bond matrix product state. Arbitrary fixed intermediate masks need not preserve the bounded-action cancellation. If the physical write angles per round are held fixed as $L$ grows, $J$ in the normalized formula can grow proportionally to $L$. **The depth-independent approximation guarantee then no longer follows.** The rank tests below do not prove hardness in that regime.

## Numerical checks

The code uses seeded independent uniform input angles in $(-\pi/2,\pi/2)$ for the rank examples. These are stress tests of the physical memory. Density risk on held-out observations is evaluated separately. The table gives the fewest Schmidt terms retaining 99.9% of the squared norm across the middle cut for one 16-qubit input, $\gamma=\pi/4$, arm $+$, with maximum possible rank 256.

| Writes | 1 round | 2 rounds | 4 rounds | 8 rounds | 16 rounds |
|---|---:|---:|---:|---:|---:|
| Direct, bounded total angle | 2 | 2 | 2 | 2 | 2 |
| Compensated, bounded total angle | 2 | 2 | 2 | 2 | 2 |
| Direct, fixed angle per round | 2 | 3 | 5 | 13 | 54 |
| Compensated, fixed angle per round | 2 | 4 | 6 | 18 | 57 |

For a 14-qubit compensated example at $L=6$, $\gamma=\pi/4$, the actual TV of the complete output under block approximation was 0.009018, 0.00001431 and $7.42\times10^{-8}$ at radii 1, 2 and 3. The deterministic bound is much looser and can exceed one. The number of cuts also changes with the radius.

* The independent logical reference and dense code agreed across 11,504 amplitudes to $2.8\times10^{-16}$ and over 280 bit laws to $1.6\times10^{-15}$.
* The streaming sampler agreed with the corresponding two-layer state on 75 complete-word probabilities to $1.2\times10^{-16}$. The checks include both exact and truncated settings.
* Full joint draws with $r=L$ were obtained on registers of 4,096 qubits at one round, 1,024 at two rounds and 128 at three rounds, using at most 6, 12 and 18 live qubits respectively. These are classical samples, not hardware runs or full probability tables.

Run `python twin_sim.py --check` for the independent small-circuit checks, `python twin_sim.py --read` for the saved diagnostics, or `python twin_sim.py` to recompute. The `--save` flag regenerates both snapshots. Use the following from the extracted package.

~~~python
from math import pi
import numpy as np
from twin_sim import rotate, block_draw, local
rng = np.random.default_rng(84)
x, y = rng.uniform(-1.2, 1.2, (2, 128))
y = rotate(y, pi/4)
sample = block_draw(x, y, pi/4, 3, 1, 3, rng)
print(sample.bit_count(), local(x, y, pi/4, 3, 1, 24))
~~~

The sampled word uses little-endian bit positions. The reference code caps dense intermediates at 22 live qubits. For larger circuits the worst-case polynomial bound can be far too expensive for this implementation, even when the actual error at small radius is modest.
