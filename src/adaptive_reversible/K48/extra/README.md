# Exploratory direct Hellinger control

This is a post-design sensitivity check. It makes a separate classical estimate using the original public prior and computational-basis counts. It must not replace a frozen primary comparator after seeing results. It never takes truth, hardware outputs or graph identities as inputs.

From the parent directory, using NumPy and SciPy, call

    from extra.method import median
    unit_roots = median(counts)

The input is a matrix with one row of eight counts per source in little-endian bit order. The output has the same shape, with positive unit vectors. Square these elementwise to recover probabilities. The optional call `median(counts, diagnostics=True)` returns the same roots plus per-row diagnostics. Use `OPENBLAS_NUM_THREADS=1 python -m extra.validate` for the public synthetic validation.

## Objective and computation

With a true unit square root v and an estimated nonnegative unit root u, H = ‖u − v‖₂ / √2. Minimizing posterior mean H is a constrained geometric median problem on the positive sphere. Minimizing mean H² instead gives the normalized posterior mean of v. The latter is used only as the initial iterate here.

The per-source prior is the same as in classic.bayes. There is prior probability 1/3 on each graph and probability 1/2 for each sign given an edge. The three independent alpha priors use centers (1.50, 1.57, 1.50), half-width 0.20 and cosine-squared shape. The signed angle is centered at ±0.22 with half-width 0.08 and the same shape. The estimator uses no cross-source graph totals.

1. Apply 112-node Gauss–Legendre quadrature in each prior coordinate. The target and edge angle use a joint tensor product. The other angles separate. For each of five graph/sign components, obtain its mass, first two angle moments and posterior mean square-root vector. Components with computed posterior probability below 10⁻¹⁴ are skipped and the retained masses normalized. Their combined discarded mass is below 5 × 10⁻¹⁴ on the quadrature approximation.
2. For each retained component, transform fixed scrambled Sobol points and their antithetic reflections through its moment-matched Gaussian. Use self-normalized importance weights from the original likelihood times prior divided by the proposal. Density outside prior support is identically zero. The default is 4,096 total points per retained component. This is a deterministic numerical integration rule with a fixed seed.
3. Starting at the normalized posterior mean, replace u by the normalized weighted sum of v divided by ‖u−v‖, with a numerical floor of 10⁻¹⁵. Concavity of the square root gives a touching quadratic upper bound on each norm, and minimizing the weighted bound on the unit sphere gives this update. The code checks that approximate risk did not increase and that the update converged. A terminal step near zero demonstrates stationarity to numerical precision. It does not by itself prove global optimality, and numerical integration introduces another approximation.

## Validation and scope

A fixed public synthetic draw of 48 sources, 16 per graph and 30,000 independent measurements per source, tested convergence with three independent scrambles. Using 4,096 versus 65,536 nodes changed the estimates by mean H = 2.92 × 10⁻⁸ and maximum 6.83 × 10⁻⁸. The normalized posterior mean used for initialization agreed with classic.bayes to 1.84 × 10⁻¹⁵ per amplitude. The 4,096-node fit took about 0.14 seconds for 48 sources on a single numerical thread, including setup but excluding package imports, input acquisition and scoring.

For these synthetic cases the direct-H and H² posterior actions differed by only about 9.2 × 10⁻⁷ in Hellinger distance on average. Realized mean H was 0.00372297 for the median and 0.00372293 for the normalized mean. There is no meaningful empirical separation in this draw. The method targets the posterior objective, not a guarantee for each realized source. It assumes the declared strong-source family. Near support boundaries or for substantially different counts, a separate convergence check is advisable. The code stops on severe importance-weight degeneracy or a failed convergence test.
