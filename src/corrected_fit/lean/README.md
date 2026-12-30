# Formal proof of Theorem 1

A Lean 4 proof of Theorem 1 of [the note](../../../studies/corrected_fit.pdf), with Mathlib. It contains no `sorry` and adds no axiom.

~~~sh
lake exe cache get          # download the compiled library
lake build                  # check every proof
lake env lean Audit.lean    # list the axioms each result uses
~~~

The recorded output is in `axioms.txt`. It must list only `propext`, `Classical.choice` and `Quot.sound`, the standard axioms of Lean. The versions are fixed in `lean-toolchain` and `lake-manifest.json`.

## Setting

The definitions are at the top of `CorrectedFit/Main.lean`. Read them first: a formal proof is only as good as its statements.

- `m` is any reference measure on any measurable space `Ω`. For the note it is Lebesgue measure on a subset of `ℝ^d`.
- `Guess m f₀ T` says that `f₀ > 0` is measurable, that `T : Ω → (ι → ℝ)` is a measurable embedding, and that `T` carries the law of `f₀` to the standard normal law. The dimension `d` is the size of `ι`.
- `Density m f` says that `f ≥ 0` is measurable with total mass 1.
- `phat f₀ T l r Z` is the corrected fit with blend `l` and correlation `r`. `misfit f₀ f` is `g = f/f₀ - 1`.
- `err` and `meanErr` are extended nonnegative numbers, so a divergent error counts as infinite.

## Where each statement is

| In the note | In Lean | File |
|---|---|---|
| Properties of Mehler's kernel | `mehler_family` | Mehler |
| `0 ≤ T_ρ ≤ ρ` on functions of mean zero | `MarkovFamily.gap`, `MarkovFamily.norm_op` | Family |
| `p̂` is a density for `0 ≤ λ ≤ 1` | `Guess.phat_density` | Main |
| Theorem 1, the exact formula | `Guess.exact_error` | Main |
| Theorem 1 (a), the value and the bound on `2 E H²` | `Guess.error_at_guess`, `Guess.hellinger_at_guess` | Main |
| The error of the guess is `‖g‖²` | `Guess.guess_error` | Main |
| `⟨g, T_ρ g⟩ > 0` for `f ≠ f₀` | `Guess.overlap_pos` | Main |
| Theorem 1 (b) | `Guess.correction_wins` | Main |
| (b) holds from some `n` on | `Guess.correction_wins_eventually` | Main |

The proof does not use Hermite polynomials. The bound `‖T_ρ g‖ ≤ ρ‖g‖` follows from the semigroup property: with `q(ρ) = ‖T_ρ g‖²/‖g‖²`, Cauchy–Schwarz gives `q(ρ)² ≤ q(ρ²)`, and `q(s)` is at most a constant times `s²`. Repeated squaring then forces `q(ρ) ≤ ρ²`. Strict positivity follows because `T_t h` tends to `h` as `t` tends to 1.

Writing the proof corrected one detail of the note: (b) needs `λ > 0`.

## Compression

The proofs were shortened with the method of Simmy, C. C. Rodríguez's description-length simplifier: shared lemmas first, then a search over single proof steps. A step was kept only if Lean accepted it and it lowered `lines + 0.5 log2(kernel tree) + 0.005 (kernel graph)`, summed over the theorems. The statements were not touched. From the first complete proof to this one:

| | Lines | Kernel tree | Kernel graph | Score |
|---|---|---|---|---|
| First proof | 866 | 11,680,160 | 13,524 | 1410.4 |
| This proof | 753 | 10,284,222 | 13,313 | 1315.5 |

## What is not here

The first-order limit for a fitted family (Section 3), the choice of the blend (Section 4) and the simulations (Section 5).
