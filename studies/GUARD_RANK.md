# A classical sampler for the entire protected readout

**At fixed depth the chosen matchings permit an exact joint sampler whose arithmetic cost grows linearly with the mode count.** This applies to one connected memory. Correlations among the measured bits are included. The constant can grow quickly with depth. In a separate 19-mode stress test, stronger gates made many conditional-state Schmidt coefficients substantial while the changing local signal declined.

## Begin with the conserved labels

There are $m$ modes, with $m$ odd. For pair $a$, use amplitudes $c_{ai}=\cos(\pi/4-\theta_{ai}/2)$ and $s_{ai}=\sin(\pi/4-\theta_{ai}/2)$ for physical qubit $i=0,1$. The observables $P_a=Z_{a0}Z_{a1}$ and $Q_a=X_{a0}X_{a1}$ commute. The interactions preserve every $P_a$. Therefore its measured bit $r_a$, with eigenvalue $(-1)^{r_a}$, can be sampled first by a classical simulator. These bits are mutually independent before conditioning, with
$$
\Pr(r_a=r)=\frac{1+(-1)^r\sin\theta_{a0}\sin\theta_{a1}}2.
$$
Conditional on this label, write $|q\rangle_{\mathrm{logical}}=|q,q\oplus r\rangle$. The initial logical amplitudes are proportional to $(c_{a0}c_{a1},s_{a0}s_{a1})$ for $r=0$ or $(c_{a0}s_{a1},s_{a0}c_{a1})$ for $r=1$. Each logical site undergoes $R_x(\beta)$ followed by the matching of $\exp(-i\gamma ZZ/2)$ gates in each round. The terminal $Q_a$ is logical X. The physical circuit uses a single fixed terminal measurement. The sampling order in the simulator follows the chain rule for that measurement and keeps every outcome.

## Why a change of ordering matters

At round $t=0,\ldots,L-1$ the matched mode of $a$ is $2c_t-a\bmod m$, where $c_t=2^t-1\bmod m$. The fixed point has no gate. For $L\ge2$ the graph is connected because the first two reflections compose to translation by 2, which generates the cyclic group when $m$ is odd.

In modular coordinates $z=(u a-d)/2$, for any unit $u\bmod m$ and translation parameter $d$, these gates pair $z$ with $u c_t-d-z$. Order the sites as
$$
0,1,-1,2,-2,\ldots,(m-1)/2,-(m-1)/2
$$
in the $z$ coordinate. Every prefix of length $p$ is a single modular interval. Its endpoints sum to $\delta_p=0$ for odd $p$ and 1 for even $p$. Reflection moves the interval by $u c_t-d-\delta_p$. Consequently the exact number of matching edges crossing this cut is
$$
b_{t,p}=\min\{p,m-p,|u c_t-d-\delta_p|_m\},
$$
where $|x|_m$ is distance to the nearest multiple of $m$. Each departing site accounts for one crossing gate. This formula remains valid for the unmatched fixed point.

Take $B=\max_p\sum_t b_{t,p}$. Already $u=1,d=0$ gives $B\le\sum_t(c_t+1)\le 2^L-1$ using nonnegative representatives. Searching translations tightens the bound. For $m=4095$ the code gives $B=1,1,4,9,22$ at depths 1 through 5. The ordering uses only the graph. For $m\le33$ the search checks all units and translations using the maximum of the odd and even untruncated crossing sums as its objective. Larger widths use $u=1$ and search translations. No optimality claim about physical qubit placement or the true minimal bond dimension is needed.

## Exact contraction

Expand every intersite phase as
$$
\exp(-i\gamma ZZ/2)=\cos(\gamma/2) I\otimes I-i\sin(\gamma/2)Z\otimes Z.
$$
A binary edge label specifies which term occurs. Carry each label along the folded order from its first to its second endpoint and place its scalar weight at the first endpoint. Passing labels that have neither endpoint at a site are copied unchanged. At each site multiply the selected Z factors and $R_x$ gates in their original chronological order, starting with the local conditional input and ending with a Hadamard. Summing contracted labels reproduces the exact conditional amplitudes. The matrix product state has bond dimension at most $D=2^B$.

For site tensors $A_j^x$, contract right environments via $E_j=\sum_x A_j^x E_{j+1} A_j^{x\dagger}$, starting with scalar 1. A row vector $q$ accumulated from the sampled prefix gives the next-bit weights $q A_j^x E_{j+1} A_j^{x\dagger} q^\dagger$. Draw according to these two weights, update $q$ and continue. The implementation rescales norms by common positive factors. The construction needs $O(m L D^2+mD^3)$ arithmetic and $O(mD^2)$ memory for fixed $L$, including the environments. The claim is exact in ideal arithmetic. Numerical checks use double precision without a Schmidt truncation. Independently imposed logical Z masks can also be inserted as one-site gates in this argument.

A depth of order $\log_2\log m$ with $2^L=O(\log m)$ still gives a polynomial bound. The bound becomes uninformative for many larger depths. A rapidly growing upper bound supplies no computational lower bound.

## Tests on large connected registers

The supplied implementation used angles $\arctan(g)$ for independent standard normal $g$ and $\beta=.7,\gamma=.55$. The timings below are single-threaded CPU medians for one complete sample over three runs after warming the graph templates. They include drawing the parity bits, site tensors for the input, environments and conditional X results. They exclude observation preprocessing and density reconstruction. These are individual simulated shots, separate from the density benchmark.

| Modes | Physical bits | Two rounds | Three rounds |
|---:|---:|---:|---:|
| 255 | 510 | 3.82 ms | 5.13 ms |
| 1,023 | 2,046 | 14.88 ms | 20.03 ms |
| 4,095 | 8,190 | 58.56 ms | 80.20 ms |

The maximum absolute amplitude discrepancy against dense conditional-state propagation was $2.49\times10^{-16}$ or smaller over 10,920 amplitudes with $m=1,3,5,7,9,11$ and $L=1,\ldots,4$. This comparison includes the final measurement basis transformation. The reference implementation caps $B$ at 10 to bound dense intermediates.

## What happens at greater depth

The table reports one random input and one sampled parity sector at $m=19$, shared between two angle choices. For the middle bipartition of the conditional pure state, each rank is the smallest number of Schmidt coefficients retaining 99.9% of the squared norm. The maximum is 512. Natural order uses ascending physical mode labels. Folded order is the graph-based ordering above, which can differ by depth. RMS is $\sqrt{m^{-1}\sum_a\langle Q_a\rangle_r^2}$ in the sampled sector. The protected parities themselves remain unchanged.

| Rounds | Natural rank, mild | Folded rank, mild | RMS, mild | Natural rank, strong | Folded rank, strong | RMS, strong |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 49 | 1 | .63789 | 226 | 1 | .40206 |
| 2 | 56 | 2 | .54576 | 223 | 2 | .17688 |
| 3 | 56 | 7 | .46162 | 223 | 16 | .09659 |
| 4 | 157 | 45 | .41332 | 495 | 341 | .03728 |
| 6 | 238 | 193 | .34478 | 505 | 501 | .01232 |
| 8 | 315 | 260 | .23103 | 507 | 506 | .00424 |
| 12 | 446 | 457 | .13451 | 507 | 507 | .00121 |

Mild uses $(\beta,\gamma)=(.7,.55)$ and strong uses $(1.07,1.18)$. For this strong example at 12 rounds, a rank-16 truncation on the folded cut would discard 91.6% of the squared norm. This demonstrates a limitation of a particular state approximation. It neither proves hardness of observable estimation nor implies a statistical benefit from the large state. The saved JSON includes results for 9, 13 and 17 modes as well as 19. These are synthetic stress tests, not an average over inference tasks.

Run the following from the extracted study folder. Use python guard_rank.py --check for the dense tests, --read to inspect the saved result, or no flags for a fresh study with verification against the stored ranks.

~~~python
import numpy as np
from guard_rank import sample
rng = np.random.default_rng(702)
theta = np.arctan(rng.standard_normal((4095, 2)))
word = sample(theta, .7, .55, 3, rng)
assert word.shape == (4095, 2)
print(word.sum(axis=0))  # numbers of 1 bits in Q and P, respectively
~~~
