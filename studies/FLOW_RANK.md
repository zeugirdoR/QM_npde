# What a conserved redistribution network lets us simulate

The conclusions depend on the output requested. A one-pass tree or cascade admits an exact linear-time sampler for complete shots. In a full butterfly, even a large conditional state rank permits an exact calculation of all single-site means and any specified few-site marginal. The present tests leave the cost of sampling complete, unrestricted butterfly words open.

## Three networks and the record qubits

Number the charge wires B from 0 to m−1. At level t, each aligned block of 2q sites, with q = 2ᵗ, connects corresponding sites between its left and right halves. Discard edges that extend past the available sites. The tree keeps only the first edge. The cascade keeps that edge and, on odd t, the edge at offset q/2. The butterfly uses all q edges. One sweep visits t from zero through ⌈log₂ m⌉−1.

Each mode starts with two rotations Ry(π/2 − θ), a CNOT from record A to charge B, and a phase Rz(φ) on B. No subsequent gate touches A. For complete sampling, draw A first with P(A = 1) = (1 − sin θ_A)/2 and prepare the conditional B vector Rz(φ) Xᴬ Ry(π/2 − θ_B)|0⟩. This applies the chain rule to the terminal Born distribution. A physical implementation can measure all wires at the end, with no feedback or postselection. For B-only marginals one may average over each A at the start. Either procedure gives product inputs across modes.

Each two-site gate is exp[−i(g(XX + YY) + d ZZ)/2]. It preserves every sector of total B excitation count. All numerical probes here use d = .74 and φ = 1.5 sin² θ_A, with independent θ = arctan G for standard normal G. These synthetic states characterize simulation methods. They contain no fitted datasets or density losses.

## Exact joint sampling for the sparse networks

In the tree, each merger consumes two live B vectors from disjoint groups. Apply the gate and sample the right-hand site, which has no further interactions. Retain the conditional left-hand vector. In the cascade, combine two levels into a block of up to four incoming vectors. Apply all its gates, sample the up to three retiring outputs jointly and retain the conditional vector of the first site. The last partial group follows the same rule, including a possible two-site final level. Distinct groups remain independent conditioned on the previously sampled outputs. The largest local pure state has 16 complex amplitudes. The geometric series of group counts gives O(m) work per complete shot. This procedure preserves correlations, including the entire excitation-count distribution.

Even a fixed number T of repeated sparse sweeps still has a polynomial exact upper bound. Every spatial prefix cuts at most one aligned block per level. At most one tree gate or two cascade gates in that block cross the cut. With h = ⌈log₂ m⌉ the full sequence has at most Th or 2Th crossings per cut. A gate across a cut is a sum of at most four tensor products of operators. It multiplies the Schmidt-rank bound by at most four. For fixed T the resulting bounds 4^(Th) and 4^(2Th) are polynomial in m at every intermediate step. A matrix product state in index order suffices, with each nonlocal gate applied as a sum of four product operators and the state subsequently canonicalized. Sequential sampling then draws all the B outputs. This bound is loose and can be expensive. Repeating the one-pass conditional-vector shortcut directly would be incorrect.

## Exact low-order marginals in a full butterfly

Immediately before merging two halves, the states of those halves are independent. Internal sites within each half can be correlated. Each edge therefore receives two independent one-site inputs, and the edges within the merge are disjoint. Updating every pair of reduced matrices and tracing out its two endpoints separately gives **exact single-site means in O(m log m) work** for a single butterfly sweep. A tree and cascade need only O(m) gates.

More generally, request the joint reduced state on k specified output sites of a block. Keep all matching edges touching any requested site, along with requested unmatched sites. The ignored gates cancel under the trace. At most k sites in each child are required because every retained edge has exactly one endpoint in each child. Compute these two child marginals recursively, take their tensor product, apply the retained gates on at most 2k qubits and trace out all unrequested endpoints. At a leaf use the actual input density matrix. This proves the recursion by induction, including incomplete blocks and both sparse networks.

There are O(m) recursive nodes. The largest density matrix has at most 16ᵏ entries, and applying a local gate costs linear work in that number. The provided recursion therefore uses O(m poly(k) 16ᵏ) operations. Any **specified** k-site reduced state is polynomial to compute through k = O(log m). This does not bound the cost of listing all subsets or sampling the entire butterfly distribution by conditioning on a growing prefix. Simply drawing sites independently from their exact local means loses their correlations.

## Why a large rank is inconclusive

For m a power of two, consider conditional B inputs with one half entirely zero and the other entirely one. This limiting example is a circuit input, with no assumption that the fitted Walsh data realize it. In a butterfly all gates before the last level give phases only. The last level yields m/2 independent pairs in cos(g)|01⟩ − i sin(g)|10⟩, up to phase. For nonzero sine and cosine the exact Schmidt rank across the half cut is 2^(m/2). To retain .999 of the squared norm requires at least

    .999 / max(cos² g, sin² g)^(m/2)

terms, since the denominator is the largest squared Schmidt coefficient. The full word can nevertheless be sampled by independent draws of the pair outcomes. Thus even provably exponential rank across the selected cut cannot establish sampling hardness.

## Independent numerical tests

The script propagated dense mixed B states on 3, 5, 6, 7 and 8 sites, using three seeded inputs per size, both g values and all three layouts. It compared 342 ordered marginals on one to four sites with the recursive calculation. The largest absolute matrix-entry error was 6.72 × 10⁻¹⁶. The one-pass single-site Z error was at most 6.67 × 10⁻¹⁶. Through two sweeps the largest error in any excitation-count probability was 6.11 × 10⁻¹⁶.

Two distinct approximations fail for the dense butterfly. The first takes the product of the output one-site measurement laws after one pass. The second reuses the product-of-inputs update on the second sweep, when the two halves are already correlated. The following entries are medians over three eight-site mixed inputs.

| g | Total variation from independent output draws | RMS error in Z means after second sweep |
|---:|---:|---:|
| .25 | .18336 | .02508 |
| .55 | .11534 | .07433 |

For the rank stress test we sampled one A record word per probe and propagated the conditional pure B state. Each layout and coupling saw the same five probes at each size m = 8, 15 and 16. Each later sweep simply reapplied the same gates without new inputs or phase writes. The cut separates the two halves at the last merger. Define R as the fewest Schmidt coefficients retaining .999 of squared norm. Tail₁₆ is the squared norm discarded after keeping the largest 16 coefficients. The last column measures the RMS across sites of the difference between exact Z means and repeated one-site propagation. The table reports separate medians for m = 16, g = .55, where the maximum rank is 256.

| Layout | Sweeps | R | Tail₁₆ | Z error |
|:---|---:|---:|---:|---:|
| Tree | 1 | 4 | 0 | <10⁻¹² |
| Cascade | 1 | 7 | 0 | <10⁻¹² |
| Butterfly | 1 | 90 | .06182 | <10⁻¹² |
| Tree | 2 | 9 | 0 | .06742 |
| Cascade | 2 | 28 | .00510 | .07952 |
| Butterfly | 2 | 135 | .15291 | .05054 |
| Tree | 3 | 19 | .00158 | .08304 |
| Cascade | 3 | 61 | .03085 | .10985 |
| Butterfly | 3 | 160 | .22037 | .07535 |

The largest one-sweep single-site error across all conditional probes was 1.30 × 10⁻¹⁴. Every tested conditional charge-sector probability remained invariant within 3.22 × 10⁻¹⁵. The ranks describe one cut of individual pure conditional states. Alternative contraction orders, mixed-state methods, direct observable estimation and comparable classical density estimators remain possible.

## Reproduction

Use Python with NumPy. Run `python flow_rank.py --check` for the mixed-state checks, `python flow_rank.py --read` for the stored results, or `python flow_rank.py` to regenerate the stress diagnostics and compare ranks and RMS errors with the archive. The `--save` option replaces the stored run. The helper `marginal(inputs, G, layout, sites)` uses the given site order with the first listed site as the most significant bit. Its inputs are the single-site density matrices at the start of the sweep.
