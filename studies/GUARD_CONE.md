# Exact classical Bell means on the connected network

**The ideal single-mode signals have an efficient classical contraction for this schedule through $L\le\lfloor\log_2 m\rfloor$.** This is a statement about computing the three means per mode. It does not give the full correlated finite-shot output distribution or the risk after nonlinear processing of noisy estimates. The separate full-word sampler addresses a different question.

## Reduction to one logical qubit per pair

Use the binary labels $b,r$ for physical bits $(b,b\oplus r)$. Then $P=Z_0 Z_1=(-1)^r$, $Q=X_0 X_1=X_b$, and $Z_0=Z_b$. Every gate acts identically in each parity sector on the logical qubits $b$. To compute $Q$ one can trace out all sector labels immediately. For $PQ$ at mode $a$, weight the trace at that mode by $(-1)^{r_a}$. The weighted trace is linear and need not give a positive matrix.

Use the four components $(\operatorname{Tr}\rho,\operatorname{Tr}\rho X,\operatorname{Tr}\rho Y,\operatorname{Tr}\rho Z)$ for each logical input. Writing $u=\sin\theta_0$, $v=\sin\theta_1$, $d=\cos\theta_0\cos\theta_1$, the two possible local input vectors are
$$
R=(1,d,0,u),\qquad W=(uv,0,0,v).
$$
Indeed $PQ=-Y_0Y_1$ initially has zero expectation and $PZ_0=Z_1$. The protected mean is $uv$ at any depth. The remaining means are the final logical X component with initial $R$ everywhere, and with $W$ substituted just at the target, respectively.

First update $(y,z)$ to $(y\cos\beta-z\sin\beta,y\sin\beta+z\cos\beta)$. On a ZZ edge with an independent, unweighted neighbor of rotated polarization $z'$, update
$$
x+iy\ \longmapsto\ (\cos\gamma+i z'\sin\gamma)(x+iy).
$$
The trace and $z$ are unchanged. The unmatched site skips this second update. This gives an $O(mL)$ vectorized calculation where backward branches are disjoint. In the weighted calculation use the unweighted neighbor on every side branch. If branches meet, the independence assumption may fail. We explicitly correct those outputs.

## Where the branches meet

Index modes by shifted labels $x=a+1$ modulo odd $m$. Layer $t=0,\ldots,L-1$ reflects a site to $r_t(x)=2^{t+1}-x$ modulo $m$, with fixed points left alone. Walk backwards from a target. A site either stays or also brings in its reflected partner. A collision occurs when distinct active sites are already paired. A single fixed point does not count as a collision.

Assume $2^L\le m$. Immediately before processing layer $t$ backwards, when $t\le L-2$, the active labels are the union
$$
A_j=x-Dj,\qquad B_j=D(j+1)-x,\qquad
D=2^{t+2},\quad J=2^L/D,\quad 0\le j<J .
$$
This follows inductively from the top pair $x,2^L-x$. At each descent the spacing halves. The children of $A_j$ are the new $A_{2j},B_{2j}$ and the children of $B_j$ the new $A_{2j+1},B_{2j+1}$. Coincident labels are counted only once when locating the cone.

A collision pairing an $A_j$ with a $B_l$ would require $D(l+1-j)-D/2=0$ modulo $m$. This is a nonzero half-odd multiple of $D$ with magnitude less than $m$, hence impossible. Pairing two A labels requires $x=D(j+l)/2+D/4$ modulo $m$. Pairing two B labels requires $x=D(j+l)/2+3D/4$. These right sides lie in $1,\ldots,2^L-1$, so only the first $2^L-1$ shifted labels can be affected. Both expressions have exactly $t$ factors of two. Therefore a target can have collisions at only one layer, $t=\nu_2(x)$. This argument also places any fixed point at that same layer, including the top singleton case $x=2^{L-1}$.

## Contracting the exceptional cones

At the collision layer put $C=(x/2^t-1)/2$. A site $A_j$ pairs with $A_{C-j}$, a site $B_j$ with $B_{C-1-j}$, whenever the partner index is in range. Otherwise its partner is external. Self-pairing means the site is unmatched. The lower subtrees are disjoint and can be evaluated by the single-qubit recursion. For a colliding pair keep both output legs using the exact two-qubit Pauli transfer tensor. For an external partner trace that second leg. The weighted input still occurs only at the target. No projection on a parity value is required.

Above this layer, the pairs $(A_j,B_j)$ feed a complete binary tree whose subtrees are aligned dyadic intervals in $j$. The child formulas above prove this ordering, allowing left-right swaps within a node. Process leaf pairs in increasing $|2j-C|$, as implemented in the center-out contraction. Every prefix is a contiguous interval. The A matching preserves this distance, and the B matching alters it by at most two. Each distance contains at most two indices. Consequently only a constant number of collision edges cross the prefix boundary. Merge available siblings as soon as both are present. A contiguous interval of $J$ leaves admits a maximal dyadic decomposition with at most $2\log_2 J+1$ pieces, since at most two incomplete boundary blocks remain at each scale.

The accumulator therefore holds $O(L)$ open indices, each of dimension four. The cone has $O(2^L)$ nodes. This proves an arithmetic upper bound $m\,2^{O(L)}$ for all ideal means in this regime, polynomial in $m$ even at $L=\lfloor\log_2m\rfloor$. The constants can be substantial. The argument depends on the specified reflection centers and does not extend automatically to a new matching schedule or to arbitrary depth.

## Numerical checks

Run `python guard_cone.py` to repeat the checks or `python guard_cone.py --read` to print the saved results. The NumPy implementation `moments(theta,beta,gamma,L)` uses a general greedy Pauli contraction on exceptional cones. It also works when $2^L>m$ if the contraction fits. The function `tree_moments` implements the proven center-out order for $2^L\le m$. Both return three rows ordered P, Q and PQ. The reference code caps live tensor ranks at 10 and 11 respectively. These are implementation limits.

Direct physical statevector simulation on 2, 6, 10, 14 and 18 qubits at depths zero through five agreed on 450 means to within $3.00\times10^{-15}$. Structural checks covered 501 root and depth combinations. In a separate connected example with 4,095 modes, 8,190 physical qubits, $\beta=.81$, $\gamma=.64$ and seeded uniform input angles in $(-1.5,1.5)$, both contractions agreed to within $6.67\times10^{-16}$.

| Rounds | Corrected modes | Peak open indices in corrections | Largest error if collisions ignored | Center-out CPU ms |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0.66 |
| 2 | 0 | 0 | 0 | 0.66 |
| 3 | 2 | 3 | .01913 | 1.22 |
| 4 | 8 | 5 | .04866 | 4.06 |
| 5 | 22 | 7 | .03233 | 18.83 |
| 6 | 52 | 9 | .04502 | 76.96 |

These are medians of three warmed numerical calls on already supplied angles. They exclude data processing, fitting and density queries. They are unrelated to a quantum hardware clock.
