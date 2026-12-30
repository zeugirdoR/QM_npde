import SquaredKernel.Rates
import SquaredKernel.Mise

/-! # The corollary: near a Gaussian the squared kernel beats every kernel average -/

open MeasureTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {s : ℂ}

theorem memLp_of_bounded {f : ℝ → ℝ} (hf : IsDensity f) {M : ℝ} (hM : ∀ x, f x ≤ M) :
    MemLp (fun x => (f x : ℂ)) 2 := by
  rw [memLp_two_iff (measurable_ofReal' hf).aestronglyMeasurable]
  simp_rw [ofReal_norm_sq]
  exact (lint_density hf hM).trans_lt ENNReal.ofReal_lt_top

/-- **Corollary (i).** Fix `s` with `|s| = 1`, `Re s > 0`, and a bound `M`. There are `ε > 0` and
`N` such that for all `n ≥ N` and every density `f ≤ M` with `Δ ≤ ε n^(-2/5)`, the squared kernel
has smaller mean integrated squared error than the average of any probability kernel `G`, with any
bandwidth, even if `G` is chosen knowing `f`. -/
theorem corollary_probability (hs : 0 < s.re) (h1 : ‖s‖ = 1) (M : ℝ) :
    ∃ ε > 0, ∃ N : ℕ, ∀ n ≥ N, ∀ f, IsDensity f → (∀ x, f x ≤ M) →
      Delta f ≤ ε * (n : ℝ) ^ (-(2 / 5) : ℝ) → ∀ G, IsDensity G →
      mise (phat s (n := n)) f < mise (linest G (n := n)) f := by
  obtain ⟨C, hC, D, hD, hup⟩ := theorem1d hs h1 M
  set c := (25600 * Real.pi)⁻¹
  have hc : 0 < c := by have := Real.pi_pos; positivity
  set ε := min (min D (1 / 40)) (c / (4 * C))
  have hε : 0 < ε := by positivity
  have hε1 : ε ≤ D := (min_le_left _ _).trans (min_le_left _ _)
  have hε2 : ε ≤ 1 / 40 := (min_le_left _ _).trans (min_le_right _ _)
  have hε3 : C * ε ^ 2 ≤ c / 4 := by
    have h : ε ≤ c / (4 * C) := min_le_right _ _
    rw [le_div_iff₀ (by positivity)] at h
    have : ε ^ 2 ≤ ε := by nlinarith
    nlinarith
  have hlim := (tendsto_rpow_atTop (y := 1 / 5) (by norm_num)).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.1
    ((hlim.eventually_ge_atTop (4 * C / c)).and (Filter.eventually_ge_atTop 1))
  refine ⟨ε, hε, N, fun n hn f hf hM hDf G hG => ?_⟩
  obtain ⟨h2, h3⟩ := hN n hn
  simp only [Function.comp_apply] at h2
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast h3
  have hn0 : (0 : ℝ) < n := by linarith
  have hr : (n : ℝ) ^ (-(2 / 5) : ℝ) ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos hn1 (by norm_num)
  have hDε : Delta f ≤ ε := hDf.trans (mul_le_of_le_one_right hε.le hr)
  refine (hup f hf hM (hDε.trans hε1) n h3).trans_lt (lt_of_lt_of_le ?_
    (theorem2b hf (memLp_of_bounded hf hM) (hDε.trans hε2) h3 hG))
  set r := (n : ℝ) ^ (-(4 / 5) : ℝ)
  have hr0 : 0 < r := by positivity
  rw [ENNReal.ofReal_lt_ofReal_iff (by positivity)]
  have h4 : Delta f ^ 2 ≤ ε ^ 2 * r := by
    have := pow_le_pow_left₀ (Delta_nonneg f) hDf 2
    have e : ((n : ℝ) ^ (-(2 / 5) : ℝ)) ^ 2 = r := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hn0.le]; norm_num [r]
    rwa [mul_pow, e] at this
  have h5 : C * (1 / n) ≤ c / 4 * r := by
    have e : 1 / (n : ℝ) = r * ((n : ℝ) ^ (1 / 5 : ℝ))⁻¹ := by
      rw [← Real.rpow_neg hn0.le, ← Real.rpow_add hn0]; norm_num [Real.rpow_neg_one]
    rw [div_le_iff₀ hc] at h2
    have hp : 0 < (n : ℝ) ^ (1 / 5 : ℝ) := by positivity
    rw [e, ← mul_assoc, ← div_eq_mul_inv, div_le_iff₀ hp]
    nlinarith
  have h6 : C * Delta f ^ 2 ≤ c / 4 * r := by
    calc _ ≤ C * (ε ^ 2 * r) := by gcongr
      _ = C * ε ^ 2 * r := by ring
      _ ≤ _ := by gcongr
  nlinarith [mul_pos hc hr0]

/-- **Corollary (ii).** The same against every real kernel in `L²`, of any sign, if
`Δ ≤ ε (log n)^(1/4) n^(-1/2)`. -/
theorem corollary_linear (hs : 0 < s.re) (h1 : ‖s‖ = 1) (M : ℝ) :
    ∃ ε > 0, ∃ N : ℕ, ∀ n ≥ N, ∀ f, IsDensity f → (∀ x, f x ≤ M) →
      Delta f ≤ ε * Real.log n ^ (1 / 4 : ℝ) / √n → ∀ G : ℝ → ℝ, Measurable G → MemLp G 2 →
      mise (phat s (n := n)) f < mise (linest G (n := n)) f := by
  obtain ⟨C, hC, D, hD, hup⟩ := theorem1d hs h1 M
  obtain ⟨N₀, hlow⟩ := lowerBound_near
  set c := (32 * Real.pi)⁻¹
  have hc : 0 < c := by have := Real.pi_pos; positivity
  set ε := min 1 (c / (4 * C))
  have hε : 0 < ε := by positivity
  have hε1 : ε ≤ 1 := min_le_left _ _
  have hε3 : C * ε ^ 2 ≤ c / 4 := by
    have h : ε ≤ c / (4 * C) := min_le_right _ _
    rw [le_div_iff₀ (by positivity)] at h
    have : ε ^ 2 ≤ ε := by nlinarith
    nlinarith
  have hl := Real.tendsto_log_atTop.comp (tendsto_natCast_atTop_atTop (R := ℝ))
  have hls := Real.tendsto_sqrt_atTop.comp hl
  have hsmall := ((isLittleO_log_rpow_atTop (r := 1 / 2) (by norm_num)).tendsto_div_nhds_zero).comp
    (tendsto_natCast_atTop_atTop (R := ℝ))
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.1 ((hls.eventually_ge_atTop (4 * C / c)).and
    ((hl.eventually_ge_atTop 1).and ((hsmall.eventually_le_const hD).and
      ((Filter.eventually_ge_atTop 1).and (Filter.eventually_ge_atTop N₀)))))
  refine ⟨ε, hε, N, fun n hn f hf hM hDf G hG hG2 => ?_⟩
  obtain ⟨h2, h3, h4, h5, h6⟩ := hN n hn
  simp only [Function.comp_apply, ← Real.sqrt_eq_rpow] at h2 h3 h4
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast h5
  have hn0 : (0 : ℝ) < n := by linarith
  set L := Real.log n
  have hL4 : L ^ (1 / 4 : ℝ) ≤ L := by
    calc _ ≤ L ^ (1 : ℝ) := Real.rpow_le_rpow_of_exponent_le h3 (by norm_num)
      _ = L := Real.rpow_one L
  have hDL : Delta f ≤ L / √n := by
    refine hDf.trans ?_
    gcongr
    calc _ ≤ 1 * L ^ (1 / 4 : ℝ) := by gcongr
      _ ≤ L := by rw [one_mul]; exact hL4
  refine (hup f hf hM (hDL.trans h4) n h5).trans_lt (lt_of_lt_of_le ?_
    ((hlow n h6 f hf hDL).trans (theorem2a hf h5 hG hG2)))
  have hL0 : 0 < √L := Real.sqrt_pos.2 (by linarith)
  have hp := Real.pi_pos
  rw [ENNReal.ofReal_lt_ofReal_iff (by positivity)]
  have e0 : √L / (32 * Real.pi * n) = c * √L / n := by simp only [c]; field_simp
  rw [e0, lt_div_iff₀ hn0]
  have h7 : Delta f ^ 2 * n ≤ ε ^ 2 * √L := by
    have := pow_le_pow_left₀ (Delta_nonneg f) hDf 2
    have e : (L ^ (1 / 4 : ℝ)) ^ 2 = √L := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by linarith), Real.sqrt_eq_rpow]; norm_num
    rw [div_pow, mul_pow, e, Real.sq_sqrt hn0.le, le_div_iff₀ hn0] at this
    exact this
  have h8 : C ≤ c / 4 * √L := by rw [div_le_iff₀ hc] at h2; linarith
  have h9 : C * (Delta f ^ 2 * n) ≤ c / 4 * √L := by
    calc _ ≤ C * (ε ^ 2 * √L) := by gcongr
      _ = C * ε ^ 2 * √L := by ring
      _ ≤ _ := by gcongr
  have e2 : C * (1 / n + Delta f ^ 2) * n = C + C * (Delta f ^ 2 * n) := by field_simp
  rw [e2]
  nlinarith [mul_pos hc hL0]

end SquaredKernel
