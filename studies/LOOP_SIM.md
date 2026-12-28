# Classical simulation of a closed exchange loop

**At any fixed number of rounds, the expected pooled density at a requested cell is classically computable in time polynomial in group size and dimension.** For one round there is a small transfer matrix of order at most 16. This remains true for circuits whose full states require exponentially many Schmidt terms in the coordinate ordering.

The terminal histogram has correlated rows. Computing its conditional mean or sampling one selected row does not reproduce all those correlations. The conclusions about a density query and a joint draw therefore have different scopes.

## One round

Take a fixed group of $g=2h$ rows, each with $d$ coordinates. Switch $(i,k)$ pairs row $i$ with row $h+(i+k\bmod h)$, where the sum $i+k$ is reduced modulo $h$. The switch exchanges entire coordinate words. A row receives the larger value on a pair precisely when its switch equals a known literal. A tie disables the rotation and both literals. Each phase edge connects two switches in neighboring coordinate columns. The edge from the last coordinate to the first closes the ring when $d\ge3$. For $d=2$ there is only one link per row.

For a particular row $r$, put its one switch per coordinate in the target set $T$. Each measured row event can be specified by an allowed set of output switch values at each site. Write $M_j$ for that diagonal projector. For example, if neither available value matches the requested cell, the probability is zero.

Write $R(t)=R_y(2t)$, $v_j=R(t_j)|0\rangle$, and $D(s)=\exp(i\phi E(s))$ for the occupancy phase at a switch configuration $s$. After the local inverse rotations, the contribution of a target site carrying forward and conjugate path variables $x_j=(s_j,s'_j)$ is

$$
A_j(x_j)=v_j(s_j)\overline{v_j(s'_j)}
\langle s'_j|R(-t_j)^\dagger M_j R(-t_j)|s_j\rangle .
$$

At an unobserved switch the final rotations cancel exactly. Tracing sets $s_j=s'_j=e_j$. The two phases of every exterior–exterior edge cancel and $e_j$ has weights $(\cos^2t_j,\sin^2t_j)$. Sum each such bit locally. With $E_j$ the sum of edges from exterior switch $j$ to the target, this contributes the factor

$$
B_j=\sum_{e=0}^1|v_j(e)|^2
\exp\{i\phi[E_j(e,s_T)-E_j(e,s'_T)]\}.
$$

An exterior site in column $k$ sees only target sites in columns $k-1$ and $k+1$. Surviving target–target edges have range one. Grouping the $A$, $B$ and target phase factors therefore gives

$$
P_r=\sum_{x_0,\ldots,x_{d-1}}\prod_{k=0}^{d-1}
F_k(x_{k-1},x_k,x_{k+1})=\operatorname{Tr}\prod_{k=0}^{d-1}T_k ,
$$

where each $x_k$ has four values and $T_k[(i,j),(j',l)]=\mathbf 1_{j=j'}F_k(i,j,l)$. This is a cyclic transfer of order 16. The orientation and phase of every interaction survive the contraction. The identity also covers $d=2$, with repeated neighbor indices identified in the trace.

For $h\ge3$ with $h$ not dividing $d-2$, an exterior switch touches at most one target site. In the interior the two possible partner indices differ by two modulo $h$, and at the seam by $d-2$ modulo $h$. All $B_j$ are then single-site factors and order four suffices. The script uses the order-16 version throughout.

Building the incidence lists takes $O(gd)$ work. Each requested row probability then takes $O(d)$ arithmetic, and the pooled fraction $g^{-1}\sum_r P_r$ takes $O(gd)$ work. Each edge is incident to at most four target rows. These arithmetic counts treat one coordinate value and a local angle calculation as constant cost. Outputting all cells still costs at least the number of displayed cells.

One can also sample an entire chosen row in linear work. Precompute right products of unobserved transfer matrices. At each coordinate form the two traces for the current prefix, the next outcome and the remaining suffix. Their normalized values are the conditional probabilities. The script rescales the chosen prefix after each draw. This conditioning is internal to a classical algorithm. It neither controls the physical circuit nor rejects any result.

## More rounds

A diagonal phase layer consists of mutually commuting two-site gates. When propagating an observable backwards, disjoint gates cancel before its support grows. One phase layer enlarges the support by **one graph hop**. The single-switch rotations do not enlarge support. Starting with one complete row event, the backwards support is contained in an $L$-hop tube around that row after $L$ rounds.

The closing edge can shift the switch index by $d-1$, so a straight band of $2L+1$ sites per column is too optimistic in general. For a target in the first half of the group, measure transverse position relative to its fixed index $i$. For a target in the second half, measure it relative to $i(k)=r-h-k\pmod h$. Each graph step changes this transverse position, modulo $h$, by a number $e+fd$ with $e,f\in\{-1,0,1\}$. This includes the seam. Each column of the cone thus has at most

$$
w=\min\{h,(2L+1)^2\}
$$

sites. The number can be smaller because of ties and repeated indices.

Insert forward and conjugate path bits during each diagonal layer. For switches in the incoming support of the backwards observable these are two distinct path bits. For switches entering its boundary at that layer the two values are equal by the trace. Consecutive local rotations link time variables only in the same column. Every remaining interaction is within one column or between adjacent columns of the ring. A column contains at most $2Lw$ path bits. Summing the cyclic history network by matrix multiplication costs $O(d\,2^{O(Lw)})$ arithmetic per row, up to setup and polynomial factors in $L,w$. This proves the fixed-round result even when both $d$ and $g$ grow.

The reference routine uses local variable elimination inside the cone instead of dense columns. A one-million-entry temporary cap protects small machines. The cap can stop a larger request even when another ordering would fit. These arguments give no efficient guarantee as $L$ increases.

## The full joint draw

An unrestricted joint outcome has no thin row observable to propagate. The full history transfer uses at most $2Lh$ bits per column. An alternative orders blocks by the first-half row index $i$, keeping $d$ switches per block. Each ordinary neighboring coordinate link connects the same $i$ or a shift by one. The closing link also has a shift by $d-1$ modulo $h$. Across a cut in that ordering at most $2(d-1)$ shifted ordinary edges and $2(d-1)$ shifted closing edges cross per round. The phase on a crossing edge has operator Schmidt rank at most two. Equivalently, split it as a sum of two products and contract the two sides. The resulting tensor network gives a joint probability or marginal in $\operatorname{poly}(g,d,L)\,2^{O(L\min(h,d))}$ arithmetic. Conditioning on successive outcomes gives a sampler with only polynomial additional work.

This suffices at fixed depth if either dimension stays bounded. It leaves joint simulation when all sizes grow unresolved. An exponential cost of this algorithm would not be a classical lower bound.

## A large state rank can coexist with an easy density query

Take $d=2h$, $h\ge2$, two bits per coordinate, and let every first-half value equal 2 and every second-half value equal 1. All rotations are active with $t=a\exp(-u/9)$. Place the cut between the first and last $h$ coordinates. For one round, final rotations and phases confined to each side do not change the Schmidt spectrum. The two remaining boundaries are disjoint. At each boundary the $h$ same-index links and $h$ shifted links form two matchings. Up to single-site phases and relabeling, a boundary amplitude matrix is

$$
K_{s,t}=v(s)v(t)\exp[i\phi\,s^T(I+P)t],\qquad
v(s)=\prod_i(\cos t_i)^{1-s_i}(\sin t_i)^{s_i},
$$

with $P$ a cyclic shift. The two-boundary spectrum is the tensor square of the singular spectrum of $K$.

At $a=\pi/4$, $u=0$, $\phi=\pi$ the kernel is a binary character matrix. Over the two-element field $I+P$ has a one-dimensional kernel consisting of the two constant words. Thus there are $2^{h-1}$ distinct mutually orthogonal characters, each repeated twice. The full cut has **exactly $2^{2h-2}$ equal nonzero squared Schmidt coefficients**, each of value $2^{-(2h-2)}$. This example is a Clifford circuit, so a large state rank in this order gives particularly little evidence of general simulation hardness.

The table reports the smallest number of Schmidt terms retaining 99.9% of the squared norm on this same input. The last three columns use $a=.55$, away from the Clifford example.

| Rows and coordinates | Switches | $\pi/4,0,\pi$ for $(a,u,\phi)$ | $u=0,\phi=\pi/2$ | $u=1,\phi=\pi/2$ | $u=1,\phi=\pi/4$ |
|---:|---:|---:|---:|---:|---:|
| 4 | 8 | 4 | 8 | 8 | 6 |
| 8 | 32 | 64 | 107 | 92 | 36 |
| 12 | 72 | 1,023 | 1,198 | 863 | 158 |
| 16 | 128 | 16,368 | 11,728 | 7,031 | 633 |
| 20 | 200 | 261,882 | 105,799 | 52,084 | 2,235 |

The non-Clifford settings also show substantial numerical rank. Every row event in the last four examples still has the order-four representation. The table is a state compression test on specified inputs, with no timing or density-risk claim.

## Consequences for estimation

Condition on the data, the grouping schedule and the fitted blend weight. Compute the expected contribution of every measured row to a requested cell with the transfer above. This keeps the exact coordinate marginals because they are invariant in every shot. By convexity of $H^2(f,q)$ in the estimated density $q$,

$$
H^2(f,\mathbb E[\widehat q\mid\mathrm{data,groups}])
\le \mathbb E[H^2(f,\widehat q)\mid\mathrm{data,groups}].
$$

This is an accuracy guarantee for the conditional mean under squared loss. It is not a runtime guarantee or an inequality for mean unsquared $H$. Sampling individual rows independently also changes finite-sample covariances. The argument does not justify treating the $g$ outputs of one group as independent draws.

## Verification and use

The script independently checked 81 small circuits across one to three rounds. Maximum probability discrepancies against the logical state simulator were $1.78\times10^{-15}$ for 1,488 transfer entries, $3.11\times10^{-15}$ for 452 cone events and $1.12\times10^{-16}$ for 192 decoded pooled cells. In 4,096 independent conditional row draws the largest cell-frequency error was .00669. A separate large contraction evaluated the all-original first-row event for $h=64,d=128,a=.55,u=0,\phi=\pi/2$ at approximately $5.69866\times10^{-38}$ by both the order-16 recurrence and variable elimination. That case has 8,192 switches. It is a single marginal query and uses no full-state allocation.

From the study directory, run `python loop_sim.py --check` for the small-circuit checks and `python loop_sim.py --read` for the archived results. Run `python loop_sim.py` to recompute and compare ranks, entropies and event probabilities. The `--save` option updates both snapshots.

~~~python
from loop_sim import row_mass, pooled_mass
rows = [3, 44, 37, 5, 37, 7]
label = 3
print(row_mass(rows, 2, 3, 0, label, L=2))
print(pooled_mass(rows, 2, 3, label, L=1))
print(pooled_mass(rows, 2, 3, label, L=2, coords=[0, 2]))
~~~

The optional coordinate list specifies which packed digits must agree. These routines compute the active circuit law before any empirical blend. For direct row sampling use `OneRound(graph(rows,b,d,a,u),r,phi).draw(rng)` and read the bits as the selected row's switch outcomes in coordinate order.
