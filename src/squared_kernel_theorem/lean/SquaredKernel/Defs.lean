import Mathlib

/-! # Definitions for "Squared complex kernels near a Gaussian" -/

open MeasureTheory ProbabilityTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

/-- `f` is a probability density on the line. -/
structure IsDensity (f : ℝ → ℝ) : Prop where
  measurable : Measurable f
  nonneg : ∀ x, 0 ≤ f x
  integral_eq_one : ∫ x, f x = 1

/-- The probability law with density `f`. -/
def law (f : ℝ → ℝ) : Measure ℝ := volume.withDensity fun x => ENNReal.ofReal (f x)

/-- The law of `n` independent observations with density `f`. -/
def sample (f : ℝ → ℝ) (n : ℕ) : Measure (Fin n → ℝ) := Measure.pi fun _ => law f

/-- The standard normal density. -/
def phi (x : ℝ) : ℝ := (√(2 * Real.pi))⁻¹ * Real.exp (-x ^ 2 / 2)

/-- The kernel `K_s(u) = exp(-u²/2s)`, with complex `s`. -/
def K (s : ℂ) (u : ℝ) : ℂ := cexp (-(u : ℂ) ^ 2 / (2 * s))

/-- The average of the translates of `G` to the observations. -/
def emp (G : ℝ → ℂ) {n : ℕ} (X : Fin n → ℝ) (x : ℝ) : ℂ := (n : ℂ)⁻¹ * ∑ i, G (x - X i)

/-- The expected average, `G * f`. -/
def smooth (G : ℝ → ℂ) (f : ℝ → ℝ) (x : ℝ) : ℂ := ∫ y, G (x - y) ∂law f

/-- The squared `L²` norm. -/
def nsq (g : ℝ → ℂ) : ℝ := ∫ x, ‖g x‖ ^ 2

/-- The squared-kernel estimator `|∑ K_s(x - X_i)|²`, normalized. -/
def phat (s : ℂ) {n : ℕ} (X : Fin n → ℝ) (x : ℝ) : ℝ := ‖emp (K s) X x‖ ^ 2 / nsq (emp (K s) X)

/-- The ordinary (linear) kernel estimator. -/
def linest (G : ℝ → ℝ) {n : ℕ} (X : Fin n → ℝ) (x : ℝ) : ℝ := (n : ℝ)⁻¹ * ∑ i, G (x - X i)

/-- Mean integrated squared error. It is `∞` if the integral diverges. -/
def mise {n : ℕ} (est : (Fin n → ℝ) → ℝ → ℝ) (f : ℝ → ℝ) : ℝ≥0∞ :=
  ∫⁻ X, (∫⁻ x, ENNReal.ofReal ((est X x - f x) ^ 2)) ∂sample f n

/-- Mean squared distance of the square roots, `2 E H²` with `H` the Hellinger distance. -/
def hrisk {n : ℕ} (est : (Fin n → ℝ) → ℝ → ℝ) (f : ℝ → ℝ) : ℝ≥0∞ :=
  ∫⁻ X, (∫⁻ x, ENNReal.ofReal ((√(est X x) - √(f x)) ^ 2)) ∂sample f n

/-- The distance `Δ` of `√f` from `√φ` in `L²`. -/
def Delta (f : ℝ → ℝ) : ℝ := √(∫ x, (√(f x) - √(phi x)) ^ 2)

/-- `γ² = ‖K_s‖² / ‖K_s * φ‖²` for `|s| = 1`. -/
def gammaSq (s : ℂ) : ℝ := ‖1 + s‖ / √(2 * s.re)

end SquaredKernel
