# Formal proof

A Lean 4 proof of [the note](../../../studies/squared_kernel_theorem.pdf), with Mathlib. It contains no `sorry` and adds no axiom.

~~~sh
lake exe cache get          # download the compiled library
lake build                  # check every proof
lake env lean Audit.lean    # list the axioms each result uses
~~~

The recorded output is in `axioms.txt`. It must list only `propext`, `Classical.choice` and `Quot.sound`, the standard axioms of Lean. The versions are fixed in `lean-toolchain` and `lake-manifest.json`.

## Where each statement is

The definitions are in `SquaredKernel/Defs.lean`. Read them first: a formal proof is only as good as its statements. `hrisk` is the mean of `‖√p̂ - √f‖²`, which is `2 E H²`. `mise` is the mean integrated squared error. Both are extended nonnegative numbers, so a divergent risk counts as infinite. `pert g ε` is `φ(1 + εg)`. `Dir g B` says that `g` is measurable, `|g| ≤ B` and `∫gφ = 0`.

| In the note | In Lean | File |
|---|---|---|
| Lemma 1 | `lemma1`, `gammaSq_eq`, `gammaSq_exp` | Gauss |
| Lemma 2 | `lemma2` | Normalize |
| Theorem 1 (a), (b) | `theorem1a`, `theorem1b` | Upper |
| Theorem 1 (c) | `theorem1c` | Upper1c |
| Theorem 1 (d) | `theorem1d` | Mise |
| Theorem 2 (a) | `theorem2a`, `lowerBound_phi`, `lowerBound_near` | Linear, Rates |
| Theorem 2 (b) | `theorem2b` | Rates |
| Corollary (i), (ii) | `corollary_probability`, `corollary_linear` | Main |
| Theorem 3, limits | `theorem3_known`, `theorem3_estimated` | Const, ConstV |
| Theorem 3, constants | `Cknown_exp`, `Cest_exp`, `Cknown_one`, `Cest_one`, `phase_helps` | Numbers |
| Section 5, at the Gaussian | `quarter_lt_Cest` | Strict |
| Theorem 4 | `theorem4_fitted`, `theorem4_squared` | Fitted, ConstV |
| Section 5, the window | `beats_fitted`, `beats_linear_along` | Window |
| Section 5, skewness and kurtosis | `skew_bias`, `kurt_bias`, `beats_fitted_skew`, `beats_fitted_kurt` | Directions |

Theorems 3 and 4 are limits as `n → ∞`. They follow from `limit_of_linearization` in `Limit.lean`, for any estimator that is linear in the observations to first order, and `kernel_limit` in `Kernel.lean`, for squared amplitudes.

`theorem4_squared` needs only a bounded `g` with `∫gφ = 0`. `beats_fitted` gives an explicit direction, a combination of two sines.

## What is not here

The change of units, dimensions above one, the general formula for `T He_k`, the best phases and the values at them, the squared biases at `θ = 0.8`, the cited minimax theorem, Section 7 and the simulation.
