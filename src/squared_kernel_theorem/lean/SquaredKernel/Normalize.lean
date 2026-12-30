import SquaredKernel.Moments

/-! # Lemma 2: normalizing and taking moduli is Lipschitz -/

open MeasureTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

theorem nsq_nonneg (g : ℝ → ℂ) : 0 ≤ nsq g := integral_nonneg fun _ => by positivity

theorem sqrt_sq_div (z : ℂ) {c : ℝ} (hc : 0 ≤ c) : √(‖z‖ ^ 2 / c) = ‖z‖ / √c := by
  rw [Real.sqrt_div (by positivity), Real.sqrt_sq (norm_nonneg _)]

theorem sq_int {a : ℝ → ℂ} (ha : MemLp a 2) : Integrable fun x => ‖a x‖ ^ 2 :=
  (memLp_two_iff_integrable_sq_norm ha.aestronglyMeasurable).1 ha

theorem mul_int {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) :
    Integrable fun x => ‖a x‖ * ‖b x‖ := ha.norm.integrable_mul hb.norm

theorem integral_sq_comb {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) (p q : ℝ) :
    Integrable (fun x => (p * ‖a x‖ - q * ‖b x‖) ^ 2) ∧
    ∫ x, (p * ‖a x‖ - q * ‖b x‖) ^ 2 =
      p ^ 2 * nsq a + q ^ 2 * nsq b - 2 * p * q * ∫ x, ‖a x‖ * ‖b x‖ := by
  have h : (fun x => (p * ‖a x‖ - q * ‖b x‖) ^ 2) = fun x =>
      (p ^ 2 * ‖a x‖ ^ 2 + q ^ 2 * ‖b x‖ ^ 2) - 2 * p * q * (‖a x‖ * ‖b x‖) := by ext x; ring
  have i1 : Integrable fun x => p ^ 2 * ‖a x‖ ^ 2 := (sq_int ha).const_mul _
  have i2 : Integrable fun x => q ^ 2 * ‖b x‖ ^ 2 := (sq_int hb).const_mul _
  have i3 : Integrable fun x => 2 * p * q * (‖a x‖ * ‖b x‖) := (mul_int ha hb).const_mul _
  have i4 : Integrable fun x => p ^ 2 * ‖a x‖ ^ 2 + q ^ 2 * ‖b x‖ ^ 2 := i1.add i2
  rw [h]
  refine ⟨i4.sub i3, ?_⟩
  rw [integral_sub i4 i3, integral_add i1 i2, integral_const_mul, integral_const_mul,
    integral_const_mul]
  rfl

/-- **Lemma 2.** With `u = |a|/‖a‖` and `v = |b|/‖b‖`, `‖u - v‖² ≤ 2 ‖a - b‖²/‖b‖²`. -/
theorem lemma2 {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) (hb0 : 0 < nsq b) :
    Integrable (fun x => (√(‖a x‖ ^ 2 / nsq a) - √(‖b x‖ ^ 2 / nsq b)) ^ 2) ∧
    ∫ x, (√(‖a x‖ ^ 2 / nsq a) - √(‖b x‖ ^ 2 / nsq b)) ^ 2 ≤
      2 * nsq (fun x => a x - b x) / nsq b := by
  set A := √(nsq a) with hA
  set B := √(nsq b) with hB
  have hB0 : 0 < B := Real.sqrt_pos.2 hb0
  have hA2 : A ^ 2 = nsq a := Real.sq_sqrt (nsq_nonneg a)
  have hB2 : B ^ 2 = nsq b := Real.sq_sqrt hb0.le
  have hT0 : 0 ≤ ∫ x, ‖a x‖ * ‖b x‖ := integral_nonneg fun x => by positivity
  have hf : (fun x => (√(‖a x‖ ^ 2 / nsq a) - √(‖b x‖ ^ 2 / nsq b)) ^ 2) =
      fun x => (A⁻¹ * ‖a x‖ - B⁻¹ * ‖b x‖) ^ 2 := by
    ext x; rw [sqrt_sq_div _ (nsq_nonneg a), sqrt_sq_div _ hb0.le]; ring
  obtain ⟨hi, he⟩ := integral_sq_comb ha hb A⁻¹ B⁻¹
  rw [hf]
  refine ⟨hi, ?_⟩
  obtain ⟨hi', he'⟩ := integral_sq_comb ha hb 1 1
  have hd := ha.sub hb
  have hD : nsq a + nsq b - 2 * ∫ x, ‖a x‖ * ‖b x‖ ≤ nsq (fun x => a x - b x) := by
    have : ∫ x, (1 * ‖a x‖ - 1 * ‖b x‖) ^ 2 ≤ nsq (fun x => a x - b x) := by
      refine integral_mono hi' (sq_int hd) fun x => ?_
      simp only [one_mul, Pi.sub_apply]
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (abs_norm_sub_norm_le _ _) 2
    rw [he'] at this; linarith
  have h0 : 0 ≤ ∫ x, (A⁻¹ * ‖a x‖ - B⁻¹ * ‖b x‖) ^ 2 := integral_nonneg fun x => by positivity
  rw [he] at h0 ⊢
  set T := ∫ x, ‖a x‖ * ‖b x‖
  rw [le_div_iff₀ hb0]
  rw [← hA2, ← hB2] at hD h0 ⊢
  rcases (Real.sqrt_nonneg (nsq a)).eq_or_lt with hA0 | hA0
  · rw [← hA] at hA0
    have hT : T = 0 := by
      have hz : nsq a = 0 := by rw [← hA2, ← hA0]; ring
      have haz : (fun x => ‖a x‖ ^ 2) =ᵐ[volume] 0 :=
        (integral_eq_zero_iff_of_nonneg (fun x => by positivity) (sq_int ha)).1 hz
      refine integral_eq_zero_of_ae ?_
      filter_upwards [haz] with x hx
      have : ‖a x‖ = 0 := by simpa using hx
      simp [this]
    rw [← hA0, hT] at hD ⊢
    field_simp; nlinarith
  · rw [← hA] at hA0
    have e : ∀ T : ℝ, A⁻¹ ^ 2 * A ^ 2 + B⁻¹ ^ 2 * B ^ 2 - 2 * A⁻¹ * B⁻¹ * T = 2 - 2 * T / (A * B) := by
      intro T; field_simp; ring
    rw [e] at h0 ⊢
    have hAB : 0 < A * B := by positivity
    have hTAB : T ≤ A * B := by
      have : 2 * T / (A * B) ≤ 2 := by linarith
      rw [div_le_iff₀ hAB] at this; linarith
    have key : B * (A * B - T) ≤ A * (A ^ 2 + B ^ 2 - 2 * T) := by
      have : 0 ≤ B * (A ^ 3 - 2 * A * T + B * T) := by
        nlinarith [mul_nonneg hT0 (sq_nonneg (A - B)), mul_le_mul_of_nonneg_left hTAB (sq_nonneg A)]
      have := nonneg_of_mul_nonneg_right this hB0
      nlinarith
    have : (2 - 2 * T / (A * B)) * B ^ 2 = 2 * (B * (A * B - T)) / A := by field_simp
    rw [this, div_le_iff₀ hA0]
    nlinarith

/-- The normalized modulus has unit norm, or vanishes. -/
theorem integral_normalized (a : ℝ → ℂ) : ∫ x, ‖a x‖ ^ 2 / nsq a ≤ 1 := by
  rw [integral_div]; exact div_self_le_one _

end SquaredKernel
