import SquaredKernel.Upper

/-! # Second-order expansion of the normalized modulus -/

open MeasureTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

/-- The error of the linearized normalization, as an identity between numbers:
`N = ‖a‖`, `M = ‖b‖`, `t = ⟨a, b⟩/M`, `D² = ‖a - b‖²`. -/
theorem scalar_expansion {N M t : ℝ} (hN : 0 < N) (hM : 0 < M) (ht0 : 0 ≤ t) (htN : t ≤ N) :
    (M - N) ^ 2 + (t - M) ^ 2 + 2 * (M - N) * (t - M) * t / N ≤
      4 * (N ^ 2 + M ^ 2 - 2 * M * t) ∧
    (M - N) ^ 2 + (t - M) ^ 2 + 2 * (M - N) * (t - M) * t / N ≤
      64 * (N ^ 2 + M ^ 2 - 2 * M * t) ^ 2 / M ^ 2 := by
  set σ := N - t with hσ
  set z := t - M with hz
  have hσ0 : 0 ≤ σ := by linarith
  have hσN : σ ≤ N := by linarith
  have e1 : (M - N) ^ 2 + (t - M) ^ 2 + 2 * (M - N) * (t - M) * t / N =
      σ ^ 2 + 2 * σ * z * (z + σ) / N := by
    have : t = N - σ := by linarith
    have h2 : M = N - σ - z := by linarith
    rw [hz, hσ]; field_simp; ring
  set Q := N ^ 2 + M ^ 2 - 2 * M * t with hQ
  have e2 : Q = z ^ 2 + σ * (N + t) := by rw [hQ, hz, hσ]; ring
  have q1 : z ^ 2 ≤ Q := by rw [e2]; nlinarith [mul_nonneg hσ0 (by linarith : 0 ≤ N + t)]
  have q2 : σ * N ≤ Q := by rw [e2]; nlinarith [sq_nonneg z, mul_nonneg hσ0 ht0]
  have q3 : σ ^ 2 ≤ Q := by nlinarith
  have hQ0 : 0 ≤ Q := (sq_nonneg z).trans q1
  have hr : σ / N ≤ 1 := (div_le_one hN).2 hσN
  have hr0 : 0 ≤ σ / N := by positivity
  have hzσ : |z| * σ ≤ Q := by nlinarith [sq_nonneg (|z| - σ), sq_abs z]
  have e3 : 2 * σ * z * (z + σ) / N = 2 * (σ / N) * (z ^ 2 + z * σ) := by field_simp
  have b1 : z ^ 2 + z * σ ≤ z ^ 2 + |z| * σ := by gcongr; exact le_abs_self z
  have b0 : 0 ≤ z ^ 2 + |z| * σ := by positivity
  have hmain : σ ^ 2 + 2 * σ * z * (z + σ) / N ≤ σ ^ 2 + 2 * (σ / N) * (z ^ 2 + |z| * σ) := by
    rw [e3]; gcongr
  rw [e1]
  constructor
  · refine hmain.trans ?_
    -- a coarse bound
    have h1 : 2 * (σ / N) * (|z| * σ) ≤ Q := by
      have : 2 * (|z| * σ) ≤ z ^ 2 + σ ^ 2 := by nlinarith [sq_nonneg (|z| - σ), sq_abs z]
      have h3 : (σ / N) * σ ^ 2 ≤ σ * (σ * 1) := by
        have := mul_le_mul_of_nonneg_right hr (sq_nonneg σ); nlinarith
      nlinarith [mul_le_mul_of_nonneg_left this hr0, mul_le_mul_of_nonneg_right hr (sq_nonneg z),
        mul_nonneg hσ0 (by linarith : 0 ≤ N + t), mul_nonneg hσ0 ht0]
    have h2 : 2 * (σ / N) * z ^ 2 ≤ 2 * Q := by
      nlinarith [mul_le_mul_of_nonneg_right hr (sq_nonneg z)]
    nlinarith
  · rw [le_div_iff₀ (by positivity)]
    rcases le_or_gt (M / 2) N with h | h
    · have hsN : σ / N * M ^ 2 ≤ 4 * Q := by
        have h1 : σ / N * N ^ 2 = σ * N := by field_simp
        have h2 : M ^ 2 ≤ 4 * N ^ 2 := by nlinarith
        calc _ ≤ σ / N * (4 * N ^ 2) := by gcongr
          _ = 4 * (σ * N) := by rw [← h1]; ring
          _ ≤ _ := by gcongr
      have hs2 : σ ^ 2 * M ^ 2 ≤ 4 * Q ^ 2 := by
        have h1 : (σ * M) ^ 2 ≤ (2 * Q) ^ 2 := by
          refine pow_le_pow_left₀ (by positivity) ?_ 2
          calc σ * M ≤ σ * (2 * N) := by gcongr; linarith
            _ ≤ _ := by linarith
        nlinarith
      have h3 : 2 * (σ / N) * (z ^ 2 + |z| * σ) * M ^ 2 ≤ 16 * Q ^ 2 := by
        calc _ = 2 * (z ^ 2 + |z| * σ) * (σ / N * M ^ 2) := by ring
          _ ≤ 2 * (Q + Q) * (4 * Q) := by gcongr
          _ = _ := by ring
      nlinarith [mul_le_mul_of_nonneg_right hmain (sq_nonneg M), sq_nonneg Q]
    · have hzM : M / 2 ≤ |z| := by
        rw [hz, abs_sub_comm]; exact le_trans (by linarith) (le_abs_self _)
      have hM2 : M ^ 2 ≤ 4 * Q := by nlinarith [sq_abs z, abs_nonneg z]
      have h4 : σ ^ 2 + 2 * (σ / N) * (z ^ 2 + |z| * σ) ≤ 5 * Q := by
        have : (σ / N) * (z ^ 2 + |z| * σ) ≤ 1 * (Q + Q) := by gcongr
        nlinarith
      calc _ ≤ 5 * Q * (4 * Q) := by gcongr; exact hmain.trans h4
        _ ≤ _ := by nlinarith [sq_nonneg Q]

/-! ### Real functions in `L²` -/

theorem int_mul {a b : ℝ → ℝ} (ha : MemLp a 2) (hb : MemLp b 2) : Integrable fun x => a x * b x :=
  ha.integrable_mul hb

theorem int_sq {a : ℝ → ℝ} (ha : MemLp a 2) : Integrable fun x => a x ^ 2 := ha.integrable_sq

theorem integral_lin_sq {a b : ℝ → ℝ} (ha : MemLp a 2) (hb : MemLp b 2) (p q : ℝ) :
    ∫ x, (p * a x + q * b x) ^ 2 =
      p ^ 2 * (∫ x, a x ^ 2) + q ^ 2 * (∫ x, b x ^ 2) + 2 * p * q * ∫ x, a x * b x := by
  have h : (fun x => (p * a x + q * b x) ^ 2) = fun x =>
      (p ^ 2 * a x ^ 2 + q ^ 2 * b x ^ 2) + 2 * p * q * (a x * b x) := by ext x; ring
  have i1 : Integrable fun x => p ^ 2 * a x ^ 2 := (int_sq ha).const_mul _
  have i2 : Integrable fun x => q ^ 2 * b x ^ 2 := (int_sq hb).const_mul _
  have i3 : Integrable fun x => 2 * p * q * (a x * b x) := (int_mul ha hb).const_mul _
  have i4 : Integrable fun x => p ^ 2 * a x ^ 2 + q ^ 2 * b x ^ 2 := i1.add i2
  rw [h, integral_add i4 i3, integral_add i1 i2, integral_const_mul, integral_const_mul,
    integral_const_mul]

/-- The linearization of `a ↦ a/‖a‖` at `b`, applied to `d`. -/
def lin (b d : ℝ → ℝ) (x : ℝ) : ℝ :=
  d x / √(∫ y, b y ^ 2) - b x * (∫ y, b y * d y) / √(∫ y, b y ^ 2) ^ 3

theorem memLp_lin {b d : ℝ → ℝ} (hb : MemLp b 2) (hd : MemLp d 2) : MemLp (lin b d) 2 := by
  have h1 := (hd.const_mul (√(∫ y, b y ^ 2))⁻¹).sub
    (hb.const_mul ((∫ y, b y * d y) / √(∫ y, b y ^ 2) ^ 3))
  refine h1.ae_eq (ae_of_all _ fun x => ?_)
  simp only [Pi.sub_apply, lin]; ring

/-- `‖a/‖a‖ - b/‖b‖ - lin b (a - b)‖² ≤ C min(‖a-b‖²/‖b‖², ‖a-b‖⁴/‖b‖⁴)`. -/
theorem normalize_expansion {a b : ℝ → ℝ} (ha : MemLp a 2) (hb : MemLp b 2) (ha0 : ∀ x, 0 ≤ a x)
    (hb0 : ∀ x, 0 ≤ b x) (hM : 0 < ∫ x, b x ^ 2) :
    ∫ x, (a x / √(∫ y, a y ^ 2) - b x / √(∫ y, b y ^ 2) - lin b (fun x => a x - b x) x) ^ 2 ≤
      64 * min ((∫ x, (a x - b x) ^ 2) / ∫ x, b x ^ 2)
        ((∫ x, (a x - b x) ^ 2) ^ 2 / (∫ x, b x ^ 2) ^ 2) := by
  set M := √(∫ x, b x ^ 2) with hMd
  set N := √(∫ x, a x ^ 2) with hNd
  have hM0 : 0 < M := Real.sqrt_pos.2 hM
  have hM2 : ∫ x, b x ^ 2 = M ^ 2 := (Real.sq_sqrt hM.le).symm
  have hA : 0 ≤ ∫ x, a x ^ 2 := integral_nonneg fun x => sq_nonneg _
  have hN2 : ∫ x, a x ^ 2 = N ^ 2 := (Real.sq_sqrt hA).symm
  set T := ∫ x, a x * b x with hT
  have hT0 : 0 ≤ T := integral_nonneg fun x => mul_nonneg (ha0 x) (hb0 x)
  have hD : ∫ x, (a x - b x) ^ 2 = N ^ 2 + M ^ 2 - 2 * T := by
    have := integral_lin_sq ha hb 1 (-1)
    rw [hM2, hN2, ← hT] at this
    calc _ = ∫ x, (1 * a x + -1 * b x) ^ 2 := by congr 1; ext x; ring
      _ = _ := by rw [this]; ring
  have hbd : ∫ y, b y * (a y - b y) = T - M ^ 2 := by
    have : (fun y => b y * (a y - b y)) = fun y => a y * b y - b y ^ 2 := by ext y; ring
    rw [this, integral_sub (int_mul ha hb) (int_sq hb), hM2]
  have hTle : T ≤ N * M := by
    have h := integral_nonneg (μ := volume) (f := fun x => (M * a x + -N * b x) ^ 2)
      fun x => sq_nonneg _
    rw [integral_lin_sq ha hb, hM2, hN2, ← hT] at h
    rcases (Real.sqrt_nonneg (∫ x, a x ^ 2)).eq_or_lt with h0 | h0
    · have hz : ∫ x, a x ^ 2 = 0 := by rw [hN2, hNd, ← h0]; ring
      have hae := (integral_eq_zero_iff_of_nonneg (fun x => sq_nonneg (a x)) (int_sq ha)).1 hz
      have : T = 0 := by
        refine integral_eq_zero_of_ae ?_
        filter_upwards [hae] with x hx
        have : a x = 0 := by simpa using hx
        simp [this]
      rw [this]; positivity
    · have h0' : 0 < N * M := mul_pos h0 hM0
      have : 0 ≤ (N * M) * (N * M - T) := by nlinarith
      linarith [nonneg_of_mul_nonneg_right this h0']
  have hexp : ∀ x, a x / N - b x / M - lin b (fun x => a x - b x) x =
      (N⁻¹ - M⁻¹) * a x + ((T - M ^ 2) / M ^ 3) * b x := by
    intro x; rw [lin, hbd, ← hMd]; field_simp; ring
  simp_rw [hexp]
  rw [integral_lin_sq ha hb, hD, hM2, hN2, ← hT]
  rcases (Real.sqrt_nonneg (∫ x, a x ^ 2)).eq_or_lt with h0 | h0
  · have hN0 : N = 0 := h0.symm
    have hT' : T = 0 := le_antisymm (by rw [hN0] at hTle; simpa using hTle) hT0
    rw [hN0, hT']
    have e1 : (0 ^ 2 + M ^ 2 - 2 * 0) / M ^ 2 = 1 := by field_simp; ring
    have e2 : (0 ^ 2 + M ^ 2 - 2 * 0) ^ 2 / (M ^ 2) ^ 2 = 1 := by field_simp; ring
    have e3 : ((0 : ℝ)⁻¹ - M⁻¹) ^ 2 * 0 ^ 2 + ((0 - M ^ 2) / M ^ 3) ^ 2 * M ^ 2 +
        2 * ((0 : ℝ)⁻¹ - M⁻¹) * ((0 - M ^ 2) / M ^ 3) * 0 = 1 := by field_simp; ring
    rw [e1, e2, e3]; norm_num
  · have hN0 : 0 < N := h0
    have ht := scalar_expansion (N := N) (M := M) (t := T / M) hN0 hM0 (by positivity)
      ((div_le_iff₀ hM0).2 hTle)
    have eQ : N ^ 2 + M ^ 2 - 2 * M * (T / M) = N ^ 2 + M ^ 2 - 2 * T := by field_simp
    rw [eQ] at ht
    have e : (N⁻¹ - M⁻¹) ^ 2 * N ^ 2 + ((T - M ^ 2) / M ^ 3) ^ 2 * M ^ 2 +
        2 * (N⁻¹ - M⁻¹) * ((T - M ^ 2) / M ^ 3) * T =
        ((M - N) ^ 2 + (T / M - M) ^ 2 + 2 * (M - N) * (T / M - M) * (T / M) / N) / M ^ 2 := by
      field_simp
    rw [e, div_le_iff₀ (by positivity)]
    have hQ0 : 0 ≤ N ^ 2 + M ^ 2 - 2 * T := hD ▸ integral_nonneg fun x => sq_nonneg _
    rw [mul_min_of_nonneg _ _ (by norm_num), min_mul_of_nonneg _ _ (by positivity)]
    refine le_min ?_ ?_
    · have : 64 * ((N ^ 2 + M ^ 2 - 2 * T) / M ^ 2) * M ^ 2 = 64 * (N ^ 2 + M ^ 2 - 2 * T) := by
        field_simp
      rw [this]; linarith [ht.1]
    · have : 64 * ((N ^ 2 + M ^ 2 - 2 * T) ^ 2 / (M ^ 2) ^ 2) * M ^ 2 =
          64 * (N ^ 2 + M ^ 2 - 2 * T) ^ 2 / M ^ 2 := by field_simp
      rw [this]; exact ht.2

theorem lin_sub {b d e : ℝ → ℝ} (hb : MemLp b 2) (hd : MemLp d 2) (he : MemLp e 2) (x : ℝ) :
    lin b d x - lin b e x = lin b (fun x => d x - e x) x := by
  have : ∫ y, b y * (d y - e y) = (∫ y, b y * d y) - ∫ y, b y * e y := by
    simp_rw [mul_sub]; exact integral_sub (int_mul hb hd) (int_mul hb he)
  simp only [lin, this]; ring

/-- `lin b` is a projection divided by `‖b‖`. -/
theorem integral_lin_le {b d : ℝ → ℝ} (hb : MemLp b 2) (hd : MemLp d 2) (hM : 0 < ∫ x, b x ^ 2) :
    ∫ x, lin b d x ^ 2 ≤ (∫ x, d x ^ 2) / ∫ x, b x ^ 2 := by
  set M := √(∫ x, b x ^ 2) with hMd
  have hM0 : 0 < M := Real.sqrt_pos.2 hM
  have hM2 : ∫ x, b x ^ 2 = M ^ 2 := (Real.sq_sqrt hM.le).symm
  set T := ∫ y, b y * d y with hT
  have e : ∀ x, lin b d x = M⁻¹ * d x + (-T / M ^ 3) * b x := fun x => by
    rw [lin, ← hMd]; ring
  have hT' : ∫ x, d x * b x = T := by simp_rw [mul_comm (d _)]; rfl
  simp_rw [e]
  rw [integral_lin_sq hd hb, hM2, hT']
  have : M⁻¹ ^ 2 * (∫ x, d x ^ 2) + (-T / M ^ 3) ^ 2 * M ^ 2 + 2 * M⁻¹ * (-T / M ^ 3) * T =
      (∫ x, d x ^ 2) / M ^ 2 - T ^ 2 / M ^ 4 := by field_simp; ring
  rw [this]
  have : 0 ≤ T ^ 2 / M ^ 4 := by positivity
  linarith

/-- The remainder of the linearized modulus. -/
def modRem (m l : ℂ) : ℝ := ‖m + l‖ - ‖m‖ - (l * (starRingEnd ℂ) m).re / ‖m‖

theorem modRem_bounds {m : ℂ} (hm : m ≠ 0) (l : ℂ) :
    0 ≤ modRem m l ∧ modRem m l ≤ 2 * ‖l‖ ∧ modRem m l ≤ ‖l‖ ^ 2 / (2 * ‖m‖) := by
  have h0 : 0 < ‖m‖ := norm_pos_iff.2 hm
  set p := (l * (starRingEnd ℂ) m).re / ‖m‖ with hp
  have hp1 : p * ‖m‖ = (l * (starRingEnd ℂ) m).re := by rw [hp]; field_simp
  have habs : |p| ≤ ‖l‖ := by
    rw [hp, abs_div, abs_of_pos h0, div_le_iff₀ h0]
    refine (abs_re_le_norm _).trans_eq ?_
    rw [norm_mul, norm_conj]
  have hsq : ‖m + l‖ ^ 2 = ‖m‖ ^ 2 + 2 * p * ‖m‖ + ‖l‖ ^ 2 := by
    have : ‖m + l‖ ^ 2 = ‖m‖ ^ 2 + ‖l‖ ^ 2 + 2 * (l * (starRingEnd ℂ) m).re := by
      simp only [← normSq_eq_norm_sq, normSq_apply]; simp; ring
    rw [this, ← hp1]; ring
  have hn : 0 ≤ ‖m + l‖ := norm_nonneg _
  have hpl : p ^ 2 ≤ ‖l‖ ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) habs 2
  refine ⟨?_, ?_, ?_⟩
  · show 0 ≤ ‖m + l‖ - ‖m‖ - p
    have : ‖m‖ + p ≤ ‖m + l‖ := abs_le_of_sq_le_sq' (by nlinarith) hn |>.2
    linarith
  · show ‖m + l‖ - ‖m‖ - p ≤ _
    have h1 := norm_add_le m l
    have h2 := (abs_le.1 habs).1
    linarith
  · show ‖m + l‖ - ‖m‖ - p ≤ _
    rw [le_div_iff₀ (by positivity)]
    nlinarith [sq_nonneg (‖m + l‖ - ‖m‖)]

end SquaredKernel
