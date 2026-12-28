# Classical sampling and depth stress tests

**Finding.** For the open chain the whole measured distribution has an exact classical sampler with only three active charge qubits at depth two. This result holds for any rotation angles and includes correlated fluctuations within each shot. On irregular graphs at greater depths, a state-vector compression diagnostic gets substantially worse, even with exact conservation. That diagnostic cannot certify sampling hardness.

## Exact sampler

Label each pair by its record qubit A and charge qubit B. Rotate each qubit about Y by π/2 − θ and apply CNOT from A to B. Since the remaining gates act on B alone and the records are read in Z, their joint terminal probabilities can be computed by sampling the A bits first. The probability for Aᵢ = 1 is (1 − sin θᵢₐ)/2. Given that bit, use the B vector (cos c, sin c), with c = π/4 − θᵢᵦ/2, reversing its two components if Aᵢ = 1. The charge input is a product of these vectors. This factorization is a classical calculation of the joint Born law. The physical circuit can measure all bits at the end. Both record values and every terminal outcome contribute.

For each layer alternate disjoint even and odd bonds on an open chain of m charge sites. Track the rightmost required input for every gate. Initialize rᵢ = i and process the gates in time order, assigning a gate on sites i, j the index k = max(rᵢ,rⱼ), then setting both r values to k. Group gates by k, preserving time order within a group. Along a wire the indices can only increase or stay constant. Consequently this grouping respects the circuit's causal order.

Supply the conditional product vectors from left to right. When vector k arrives, apply its group of gates. Measure the oldest active output as soon as its final r value is at most k, repeating for each ready output. Draw a bit with its Born probability, keep the corresponding normalized residual state, and continue. All later gates are disjoint from each finished wire. Reordering measurements in this way preserves their **full joint distribution**. The classical chain rule uses no rejection of shots.

Each layer moves the right edge of a backward light cone by at most one site. Thus output i is ready by input min(m − 1, i + L), where L counts two-qubit matching layers. At most w = min(m, L + 1) sites are live. The implementation takes O(m(L + 1) 2^w) arithmetic operations per draw, O(2^w) amplitudes, plus O(m(L + 1)) for the schedule and data. This is linear in m at fixed depth and polynomial for L = O(log m). Exactness refers to real arithmetic. The implementation uses double precision.

Two arbitrary matching layers also have a linear-time sampler. Their union is a disjoint collection of alternating paths, cycles, isolated sites and possible repeated edges. Order each component along its path or cycle. Across any prefix at most two gates cross the cut, so the Schmidt rank is at most 4², by decomposing each crossing gate into at most four product operators. Applying gates to a matrix product state, canonicalizing it, and sequentially sampling therefore cost O(m) total at this depth. This is an analytic extension. The supplied streaming implementation uses the open chain.

At any fixed L with arbitrary matchings, each individual Z mean depends on at most 2^L input pairs. One can evaluate it by contracting its backward cone with the product of the initial reduced charge states. This gives a separate O(m) bound for **all first moments at fixed L**, with a potentially very large depth-dependent constant. The argument does not extend to the full joint law for general irregular graphs beyond two layers.

## Numerical verification

The program compared the streaming probability of 2,340 conditional words with fully materialized charge states at sizes 1, 2, 3, 4, 6, 7, 10 and 11, depths 1–6, and e in {0, 0.04, −0.22}. It enumerated all words for each selected size up to six and tested twelve draws per case at larger sizes. Maximum absolute probability error was 6.11 × 10⁻¹⁶. The largest absolute drift in mean Z at e = 0 was 1.01 × 10⁻¹⁵.

Median milliseconds per complete record and charge word, with one warm-up and three timed runs, using single-threaded NumPy and a cached schedule, follow below. Inputs were already angles. The measurement includes record sampling, initialization, gate construction and charge sampling. These are classical simulator timings and exclude density fitting, preparation of input angles, decoding and device access.

| Pairs m | L = 2 | L = 4 | L = 6 | L = 8 |
|---:|---:|---:|---:|---:|
| 255 | 1.97 | 2.57 | 3.35 | 5.94 |
| 1,023 | 8.34 | 10.02 | 13.27 | 23.68 |
| 4,095 | 33.31 | 40.40 | 54.39 | 95.96 |
| Peak live B sites | 3 | 5 | 7 | 9 |

## Depth, entanglement and visible response

The separate stress test used m = 10, 14 and 18, g = 0.55, d = 0.74 and e = 0 or 0.04. For each size, three seeded probes drew independent θ = arctan N(0,1) and one record word per probe. Each probe used identical conditional inputs for both couplings and layouts. The irregular layout uses a fresh uniformly random perfect matching each layer. These probes concern conditional pure states and synthetic angles. They do not average over the records, swap input data halves, use fitted observations, or evaluate a density loss.

At each depth the program enumerated balanced site bipartitions, chose one crossing the fewest accumulated gates, counting repeated gates, and broke ties by the smallest bit mask excluding site zero. This choice uses no state amplitudes. R is the smallest number of Schmidt coefficients whose squared sum is at least 0.999 across that cut. Tail₁₆ is the squared norm lost by retaining only the largest sixteen coefficients. For the two gate strengths write zᵢ(e) for the terminal conditional Z mean and Δᵢ = zᵢ(0.04) − zᵢ(0). The common drift is the mean of Δ because the e = 0 dynamics preserve mean Z. The centered response is the population standard deviation of Δ across the m sites. It measures the part that survives subtraction of a common offset. All entries below are medians across three probes at m = 18. Each column is summarized independently.

| Layout | L | R at e = 0 | R at 0.04 | Tail₁₆ at 0.04 | Drift | Centered response |
|:---|---:|---:|---:|---:|---:|---:|
| Chain | 2 | 2 | 2 | 0 | −0.0542 | 0.0142 |
| Chain | 4 | 3 | 3 | <10⁻⁷ | −0.1043 | 0.0253 |
| Chain | 8 | 7 | 7 | 0.0000027 | −0.1808 | 0.0417 |
| Chain | 16 | 32 | 34 | 0.00982 | −0.2370 | 0.0833 |
| Chain | 24 | 92 | 99 | 0.0649 | −0.2218 | 0.1029 |
| Irregular | 2 | 4 | 4 | 0 | −0.0535 | 0.0113 |
| Irregular | 4 | 23 | 23 | 0.00278 | −0.1027 | 0.0200 |
| Irregular | 8 | 132 | 131 | 0.0704 | −0.1844 | 0.0238 |
| Irregular | 16 | 292 | 291 | 0.2584 | −0.2400 | 0.0308 |
| Irregular | 24 | 386 | 375 | 0.3523 | −0.1889 | 0.0224 |

At depth 24 the irregular median R rose from 28 to 99 to 375 at m = 10, 14, 18 respectively, with maxima allowed by the selected cut of 32, 128, 512. At m = 18 the three observed values were 382, 374 and 375. The median fraction (mean Δ)² / mean(Δ²) was 98.62% for this layout at depth 24. The change was dominated by a common offset. The large rank also appeared for e = 0. A small per-gate symmetry violation allows an appreciable cumulative drift at these depths.

These observations quantify the cost of approximating a **particular conditional pure state across a selected cut**. No rank minimization over cuts or full contraction orders was performed. A large rank here cannot exclude other orderings, mixed-state methods, direct observable calculations, approximate sampling, or another classical estimator with similar density risk. The small system sizes and probe count cannot determine an asymptotic exponent. At depth two, the constructive exact sampler is decisive regardless of those limitations. Applying the same classical decoder to exactly sampled words reproduces the circuit's distribution of fitted densities, hence every loss distribution including Hellinger distance.

## Reproduction

With NumPy installed, run the following from this directory.

```sh
python weak_rank.py --check
python weak_rank.py --read
python weak_rank.py
```

The first command checks the streaming sampler, the second summarizes the stored JSON, and the last reruns the stress tests and timings, comparing ranks and response RMS with the stored results. Pass `--save` to replace the stored run intentionally. The function `sample(theta,g,d,e,L,rng)` returns an m-by-2 array of record and charge bits for one input orientation. Swap the two angle columns before calling it for the opposite orientation.
