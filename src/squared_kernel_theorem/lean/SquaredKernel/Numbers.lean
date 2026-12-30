import SquaredKernel.ConstV

/-! # Values of the constants: the complex phase lowers the risk at the Gaussian -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

/-- The constant in the variables of the note, `s = e^{iθ}`. -/
theorem Cknown_exp {θ : ℝ} (h : |θ| < Real.pi / 2) : Cknown (cexp (θ * I)) =
    1 / 2 * (Real.cos (θ / 2) / √(2 * Real.cos θ) +
      1 / 2 * ((1 + (starRingEnd ℂ) (cexp (θ * I))) *
        csqrt ((1 + cexp (θ * I)) / (3 + cexp (θ * I)))).re -
      2 * (1 + Real.cos θ) / √((1 + 2 * Real.cos θ) * (3 + 2 * Real.cos θ))) := by
  rw [Cknown, gammaSq_exp h.le, exp_ofReal_mul_I_re]; ring

theorem Cest_exp (θ : ℝ) : Cest (cexp (θ * I)) = Cknown (cexp (θ * I)) +
    4 * (1 / (8 * Real.cos (θ / 2) ^ 2)) ^ 2 * Real.cos θ + 2 * (1 / (8 * Real.cos (θ / 2) ^ 2)) ^ 2 := by
  rw [Cest, kap_exp, exp_ofReal_mul_I_re]

/-- The real kernel, `θ = 0`. -/
theorem Cknown_one : Cknown 1 = 1 / 2 * (√2 - 4 / √15) := by
  have e : csqrt ((1 + 1) / (3 + 1)) = ((√(1 / 2) : ℝ) : ℂ) := by
    rw [← csqrt_real (by norm_num)]; congr 1; push_cast; norm_num
  have h2 : ‖(1 : ℂ) + 1‖ = 2 := by norm_num
  have h3 : (1 + 2 * (1 : ℝ)) * (3 + 2 * 1) = 15 := by norm_num
  have h4 : 2 / √2 = √2 := by rw [div_eq_iff (by positivity)]; exact (Real.mul_self_sqrt (by norm_num)).symm
  have h5 : √(1 / 2 : ℝ) = √2 / 2 := by
    rw [Real.sqrt_div zero_le_one, Real.sqrt_one, ← h4]; field_simp
    rw [Real.sq_sqrt (by norm_num)]
  rw [Cknown, gammaSq, e, h2, one_re, h3, mul_one, h4, map_one, ← ofReal_one, ← ofReal_add,
    ← ofReal_mul, ofReal_re, h5]
  ring

theorem Cest_one : Cest 1 = 1 / 2 * (√2 - 4 / √15) + 3 / 32 := by
  rw [Cest, Cknown_one, kap, one_re]; norm_num; ring

/-- The phase with `cos θ = 4/5`. -/
def s2 : ℂ := ⟨4 / 5, 3 / 5⟩

theorem s2_re : s2.re = 4 / 5 := rfl
theorem s2_im : s2.im = 3 / 5 := rfl

theorem s2_norm : ‖s2‖ = 1 := by
  rw [← sq_eq_sq₀ (norm_nonneg _) zero_le_one, ← normSq_eq_norm_sq, normSq_apply, s2_re, s2_im]; norm_num

theorem Cknown_s2 : Cknown s2 ≤ 0.1783 := by
  set W : ℂ := (1 + (starRingEnd ℂ) s2) * csqrt ((1 + s2) / (3 + s2)) with hW
  have hne : (3 + s2) ≠ 0 := fun h => by have := congrArg re h; simp [s2_re] at this; norm_num at this
  have hsq : W ^ 2 = ⟨1458 / 925, -756 / 925⟩ := by
    rw [hW, mul_pow, csqrt_sq, ← mul_div_assoc, div_eq_iff hne]
    apply Complex.ext
    · simp [s2, sq]; norm_num
    · simp [s2, sq]; norm_num
  have h1 := congrArg re hsq
  have h2 := congrArg im hsq
  rw [sq, mul_re] at h1; rw [sq, mul_im] at h2
  simp only at h1 h2
  have hb : W.re ≤ 1.2947 := by
    by_contra hc
    push Not at hc
    have h3 : W.re * W.im = -378 / 925 := by linarith
    have h4 : (1.676248 : ℝ) < W.re * W.re := by nlinarith
    have h5 : W.im * W.im = W.re * W.re - 1458 / 925 := by linarith
    have h6 : (W.re * W.re) * (W.im * W.im) = (378 / 925) ^ 2 := by
      calc _ = (W.re * W.im) ^ 2 := by ring
        _ = _ := by rw [h3]; norm_num
    rw [h5] at h6
    nlinarith
  have hg : gammaSq s2 = 3 / 2 := by
    have h3 : ‖1 + s2‖ ^ 2 = 18 / 5 := by
      rw [← normSq_eq_norm_sq, normSq_apply]; simp [s2_re, s2_im]; norm_num
    have h4 : ‖1 + s2‖ = √(18 / 5) := by rw [← h3, Real.sqrt_sq (norm_nonneg _)]
    rw [gammaSq, h4, s2_re, ← Real.sqrt_div (by norm_num)]
    rw [show (18 / 5 / (2 * (4 / 5)) : ℝ) = (3 / 2) ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hr : √((1 + 2 * (4 / 5 : ℝ)) * (3 + 2 * (4 / 5))) ≤ 3.4584 := by
    rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have hr0 : 0 < √((1 + 2 * (4 / 5 : ℝ)) * (3 + 2 * (4 / 5))) := Real.sqrt_pos.2 (by norm_num)
  have h7 : (1.0409 : ℝ) ≤ 2 * (1 + 4 / 5) / √((1 + 2 * (4 / 5 : ℝ)) * (3 + 2 * (4 / 5))) := by
    rw [le_div_iff₀ hr0]; nlinarith
  rw [Cknown, ← hW, hg, s2_re]; linarith

theorem Cknown_one_ge : 0.1907 ≤ Cknown 1 := by
  have h1 : (1.41421 : ℝ) ≤ √2 := Real.le_sqrt_of_sq_le (by norm_num)
  have h2 : (3.87298 : ℝ) ≤ √15 := Real.le_sqrt_of_sq_le (by norm_num)
  have h3 : 4 / √15 ≤ 4 / 3.87298 := by gcongr
  rw [Cknown_one]
  have : (4 / 3.87298 : ℝ) ≤ 1.0328 := by norm_num
  linarith

/-- **A complex phase helps at the Gaussian**, whether the width is known or estimated. -/
theorem phase_helps : Cknown s2 < Cknown 1 ∧ Cest s2 < Cest 1 := by
  have h1 := Cknown_s2
  have h2 := Cknown_one_ge
  refine ⟨by linarith, ?_⟩
  rw [Cest, Cest, kap, kap, s2_re, one_re]; norm_num at h1 h2 ⊢; linarith

end SquaredKernel
