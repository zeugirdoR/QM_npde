import SquaredKernel.ConstV
import SquaredKernel.Main

/-! # A window near the Gaussian where the squared kernel beats the fitted normal density -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {g : ℝ → ℝ} {B β : ℝ}

/-! ### Trigonometric Gaussian integrals -/

theorem int_bdd {h : ℝ → ℝ} (hc : Continuous h) {C : ℝ} (hb : ∀ y, |h y| ≤ C) :
    Integrable h (law phi) := by
  have hP := prob_phi
  exact (integrable_const C).mono' hc.aestronglyMeasurable (ae_of_all _ hb)

theorem int_cos (a : ℝ) : ∫ y, Real.cos (a * y) ∂law phi = Real.exp (-a ^ 2 / 2) := by
  have key := gauss_int (b := 0) (by simp) (a * I) 0
  have hi := gauss_int_integrable (b := 0) (by simp) (a * I) 0
  have h := integral_re hi
  have e : ∀ y : ℝ, (cexp (-0 * (y : ℂ) ^ 2 + a * I * y + 0)).re = Real.cos (a * y) := fun y => by
    rw [← exp_ofReal_mul_I_re]; congr 2; push_cast; ring
  simp only [RCLike.re_eq_complex_re, e] at h
  rw [h, key]
  have e2 : (0 : ℂ) + (a * I) ^ 2 / (2 * (1 + 2 * 0)) = ((-a ^ 2 / 2 : ℝ) : ℂ) := by
    rw [mul_pow, I_sq]; push_cast; ring
  have e3 : csqrt (1 + 2 * 0)⁻¹ = 1 := by simp [csqrt]
  rw [e2, ← ofReal_exp, e3, one_mul, ofReal_re]

theorem int_sin_sin (a b : ℝ) : ∫ y, Real.sin (a * y) * Real.sin (b * y) ∂law phi =
    1 / 2 * (Real.exp (-(a - b) ^ 2 / 2) - Real.exp (-(a + b) ^ 2 / 2)) := by
  have e : ∀ y, Real.sin (a * y) * Real.sin (b * y) =
      1 / 2 * (Real.cos ((a - b) * y) - Real.cos ((a + b) * y)) := fun y => by
    rw [sub_mul, add_mul, Real.cos_sub, Real.cos_add]; ring
  have i : ∀ c : ℝ, Integrable (fun y => Real.cos (c * y)) (law phi) := fun c =>
    int_bdd (by fun_prop) (C := 1) fun y => Real.abs_cos_le_one _
  simp_rw [e]; rw [integral_const_mul, integral_sub (i _) (i _), int_cos, int_cos]

theorem int_sin_y (a : ℝ) : ∫ y, Real.sin (a * y) * y ∂law phi = a * Real.exp (-a ^ 2 / 2) := by
  have iy : Integrable (fun y : ℝ => Real.sin (a * y) * y) (law phi) := by
    have h1 : Integrable (fun y : ℝ => y) (law phi) := by simpa using int_pow 1
    refine h1.norm.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_left (norm_nonneg _) (Real.abs_sin_le_one _)
  have ic : Integrable (fun y : ℝ => Real.cos (a * y)) (law phi) :=
    int_bdd (by fun_prop) (C := 1) fun y => Real.abs_cos_le_one _
  have is : Integrable (fun y : ℝ => Real.sin (a * y)) (law phi) :=
    int_bdd (by fun_prop) (C := 1) fun y => Real.abs_sin_le_one _
  have jy := (integrable_law_iff isDensity_phi _).1 iy
  have jc := (integrable_law_iff isDensity_phi _).1 ic
  have js := (integrable_law_iff isDensity_phi _).1 is
  simp only [smul_eq_mul] at jy jc js
  have h := integral_eq_zero_of_hasDerivAt_of_integrable (f := fun y => phi y * Real.sin (a * y))
    (f' := fun y => a * (phi y * Real.cos (a * y)) - phi y * (Real.sin (a * y) * y)) (fun y => by
      have h1 : HasDerivAt (fun y : ℝ => a * y) a y := by simpa using (hasDerivAt_id y).const_mul a
      exact ((hasDeriv_phi y).mul h1.sin).congr_deriv (by ring))
    ((jc.const_mul a).sub jy) js
  rw [integral_sub (jc.const_mul a) jy, integral_const_mul] at h
  have := int_cos a
  rw [integral_law isDensity_phi] at this ⊢
  simp only [smul_eq_mul] at this ⊢
  rw [← this]; linarith

theorem int_odd {h : ℝ → ℝ} (ho : ∀ y, h (-y) = -h y) : ∫ y, h y ∂law phi = 0 := by
  rw [integral_law isDensity_phi]
  have h1 := integral_neg_eq_self (fun y => phi y • h y) volume
  have h2 : ∀ y, phi (-y) • h (-y) = -(phi y • h y) := fun y => by
    rw [ho, show phi (-y) = phi y by simp [phi]]; simp
  simp_rw [h2] at h1
  rw [integral_neg] at h1; linarith

/-! ### The real kernel acts on `sin` -/

theorem ww_one (x y : ℝ) : ww 1 x y =
    (((√(1 / 2))⁻¹ * Real.exp (x ^ 2 / 4) * Real.exp (-(x - y) ^ 2 / 2) : ℝ) : ℂ) := by
  have h1 : (1 : ℂ) / (1 + 1) = ((1 / 2 : ℝ) : ℂ) := by push_cast; norm_num
  rw [ww, smooth_eq (by simp), K, h1, csqrt_real (by norm_num), div_eq_mul_inv, mul_inv, ← Complex.exp_neg]
  push_cast
  have e1 : -(-(x : ℂ) ^ 2 / (2 * (1 + 1))) = x ^ 2 / 4 := by ring
  have e2 : -((x : ℂ) - y) ^ 2 / (2 * 1) = -(x - y) ^ 2 / 2 := by ring
  rw [e1, e2]; ring

theorem int_sin_ww (a x : ℝ) : ∫ y, Real.sin (a * y) * (ww 1 x y).re ∂law phi =
    Real.exp (-a ^ 2 / 4) * Real.sin (a / 2 * x) := by
  have hb : (1 + 2 * (1 / 2) : ℂ) = 2 := by norm_num
  have hbp : 0 < (1 + 2 * (1 / 2) : ℂ).re := by rw [hb]; norm_num
  have key := gauss_int hbp (x + a * I) (-(x : ℂ) ^ 2 / 2)
  have hi := gauss_int_integrable hbp (x + a * I) (-(x : ℂ) ^ 2 / 2)
  set C : ℝ := (√(1 / 2))⁻¹ * Real.exp (x ^ 2 / 4) with hC
  have h := integral_im (hi.const_mul (C : ℂ))
  have e : ∀ y : ℝ, ((C : ℂ) * cexp (-(1 / 2) * (y : ℂ) ^ 2 + (x + a * I) * y + -(x : ℂ) ^ 2 / 2)).im =
      Real.sin (a * y) * (ww 1 x y).re := fun y => by
    have e1 : -(1 / 2) * (y : ℂ) ^ 2 + (x + a * I) * y + -(x : ℂ) ^ 2 / 2 =
        ((-(x - y) ^ 2 / 2 : ℝ) : ℂ) + ((a * y : ℝ) : ℂ) * I := by push_cast; ring
    rw [e1, Complex.exp_add, ← ofReal_exp, ← mul_assoc, ← ofReal_mul, im_ofReal_mul,
      exp_ofReal_mul_I_im, ww_one, ofReal_re]; ring
  simp only [RCLike.im_eq_complex_im, e] at h
  rw [h, integral_const_mul, key, hb]
  have e2 : (2 : ℂ)⁻¹ = ((1 / 2 : ℝ) : ℂ) := by push_cast; norm_num
  have e3 : -(x : ℂ) ^ 2 / 2 + (x + a * I) ^ 2 / (2 * 2) =
      ((-x ^ 2 / 4 + -a ^ 2 / 4 : ℝ) : ℂ) + ((a / 2 * x : ℝ) : ℂ) * I := by
    have : ((x : ℂ) + a * I) ^ 2 = x ^ 2 + 2 * x * a * I - a ^ 2 := by
      rw [add_sq, mul_pow, I_sq]; ring
    rw [this]; push_cast; ring
  rw [e2, csqrt_real (by norm_num), e3, Complex.exp_add, ← ofReal_exp, ← mul_assoc, ← mul_assoc,
    ← ofReal_mul, ← ofReal_mul, im_ofReal_mul, exp_ofReal_mul_I_im, Real.exp_add, hC]
  have h1 : Real.exp (x ^ 2 / 4) * Real.exp (-x ^ 2 / 4) = 1 := by
    rw [← Real.exp_add, ← Real.exp_zero]; congr 1; ring
  have h2 : (√(1 / 2 : ℝ))⁻¹ * √(1 / 2) = 1 := inv_mul_cancel₀ (Real.sqrt_pos.2 (by norm_num)).ne'
  calc _ = ((√(1 / 2 : ℝ))⁻¹ * √(1 / 2)) * (Real.exp (x ^ 2 / 4) * Real.exp (-x ^ 2 / 4)) *
        (Real.exp (-a ^ 2 / 4) * Real.sin (a / 2 * x)) := by ring
    _ = _ := by rw [h1, h2]; ring

/-! ### The direction -/

/-- `g(y) = sin(ty) - l sin(2ty)`. -/
def dirG (t l y : ℝ) : ℝ := Real.sin (t * y) - l * Real.sin (2 * t * y)

theorem dirG_odd (t l y : ℝ) : dirG t l (-y) = -dirG t l y := by
  simp only [dirG, mul_neg, Real.sin_neg]; ring

theorem dirG_dir (t l : ℝ) : Dir (dirG t l) (1 + |l|) := by
  refine ⟨by unfold dirG; fun_prop, fun y => ?_, int_odd (dirG_odd t l)⟩
  refine (abs_sub _ _).trans (add_le_add (Real.abs_sin_le_one _) ?_)
  rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (Real.abs_sin_le_one _)

theorem dirG_resp (t l x : ℝ) : resp (etaV 1) (dirG t l) x =
    Real.exp (-t ^ 2 / 4) * Real.sin (t / 2 * x) - l * (Real.exp (-t ^ 2) * Real.sin (t * x)) := by
  have hP := prob_phi
  have h1 : (0 : ℝ) < (1 : ℂ).re := by simp
  have hg := dirG_dir t l
  have iw : Integrable (fun y => (ww 1 x y).re) (law phi) := (int_ww_slice h1 x).re
  have is : ∀ a : ℝ, Integrable (fun y => Real.sin (a * y) * (ww 1 x y).re) (law phi) := fun a => by
    refine iw.norm.mono' ((by fun_prop : Continuous fun y : ℝ => Real.sin (a * y)).aestronglyMeasurable.mul
      iw.aestronglyMeasurable) (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_left (norm_nonneg _) (Real.abs_sin_le_one _)
  set h : ℝ → ℝ := fun y => dirG t l y * (-mbar 1 y + kap 1 * (x ^ 2 - 1) * (y ^ 2 - 1)) with hh
  have ih : Integrable h (law phi) := by
    have h2 := (memLp_mbar one_pos).integrable (by norm_num)
    have h3 : Integrable (fun y : ℝ => y ^ 2 - 1) (law phi) := (int_pow 2).sub (integrable_const _)
    have h4 : Integrable (fun y => -mbar 1 y + kap 1 * (x ^ 2 - 1) * (y ^ 2 - 1)) (law phi) :=
      h2.neg.add (h3.const_mul (kap 1 * (x ^ 2 - 1)))
    have h5 := hg.integrable_mul h4
    simpa only [smul_eq_mul] using h5
  have h0 : ∫ y, h y ∂law phi = 0 := int_odd fun y => by
    simp only [hh, dirG_odd, mbar, neg_sq]; ring
  have e : ∀ y, dirG t l y * etaV 1 x y = Real.sin (t * y) * (ww 1 x y).re +
      -l * (Real.sin (2 * t * y) * (ww 1 x y).re) + h y := fun y => by
    simp only [hh, etaV, etaK, dirG, one_re]; ring
  rw [resp]; simp_rw [e]
  rw [integral_add3 (is t) ((is (2 * t)).const_mul _) ih, integral_const_mul, h0, int_sin_ww, int_sin_ww]
  have e1 : -(2 * t) ^ 2 / 4 = -t ^ 2 := by ring
  have e2 : 2 * t / 2 = t := by ring
  rw [e1, e2]; ring

/-- The square of a combination of three sines. -/
theorem quad3 (a b c p q r : ℝ) :
    ∫ y, (p * Real.sin (a * y) + q * Real.sin (b * y) + r * Real.sin (c * y)) ^ 2 ∂law phi =
      p ^ 2 * (∫ y, Real.sin (a * y) * Real.sin (a * y) ∂law phi) +
      q ^ 2 * (∫ y, Real.sin (b * y) * Real.sin (b * y) ∂law phi) +
      r ^ 2 * (∫ y, Real.sin (c * y) * Real.sin (c * y) ∂law phi) +
      2 * p * q * (∫ y, Real.sin (a * y) * Real.sin (b * y) ∂law phi) +
      (2 * p * r * (∫ y, Real.sin (a * y) * Real.sin (c * y) ∂law phi) +
      2 * q * r * (∫ y, Real.sin (b * y) * Real.sin (c * y) ∂law phi)) := by
  have i : ∀ a b : ℝ, Integrable (fun y => Real.sin (a * y) * Real.sin (b * y)) (law phi) := fun a b =>
    int_bdd (by fun_prop) (C := 1) fun y => by
      rw [abs_mul]; exact mul_le_one₀ (Real.abs_sin_le_one _) (abs_nonneg _) (Real.abs_sin_le_one _)
  have e : ∀ y : ℝ, (p * Real.sin (a * y) + q * Real.sin (b * y) + r * Real.sin (c * y)) ^ 2 =
      p ^ 2 * (Real.sin (a * y) * Real.sin (a * y)) + q ^ 2 * (Real.sin (b * y) * Real.sin (b * y)) +
      r ^ 2 * (Real.sin (c * y) * Real.sin (c * y)) + 2 * p * q * (Real.sin (a * y) * Real.sin (b * y)) +
      (2 * p * r * (Real.sin (a * y) * Real.sin (c * y)) +
        2 * q * r * (Real.sin (b * y) * Real.sin (c * y))) := fun y => by ring
  have j : Integrable (fun y : ℝ => 2 * p * r * (Real.sin (a * y) * Real.sin (c * y)) +
        2 * q * r * (Real.sin (b * y) * Real.sin (c * y))) (law phi) :=
    ((i a c).const_mul _).add ((i b c).const_mul _)
  simp_rw [e]
  rw [integral_add5 ((i a a).const_mul _) ((i b b).const_mul _) ((i c c).const_mul _)
    ((i a b).const_mul _) j, integral_add ((i a c).const_mul _) ((i b c).const_mul _)]
  simp only [integral_const_mul]

/-- An explicit bounded direction, orthogonal to `1, x, x²`, that the squared real kernel follows
better than the fitted normal density does. -/
theorem good_direction : ∃ g B, Dir g B ∧ ∫ y, g y * y ∂law phi = 0 ∧
    ∫ y, g y * y ^ 2 ∂law phi = 0 ∧
    ∫ x, (resp (etaV 1) g x - g x / 2) ^ 2 ∂law phi < 1 / 4 * ∫ x, g x ^ 2 ∂law phi := by
  set u : ℝ := 9 / 10 with hu
  have hu0 : 0 < u := by norm_num [hu]
  have hl : Real.log u < 0 := Real.log_neg hu0 (by norm_num [hu])
  set t := √(-8 * Real.log u) with ht
  have ht2 : t ^ 2 = -8 * Real.log u := Real.sq_sqrt (by linarith)
  have hpw : ∀ (m : ℕ) (z : ℝ), z = -(m : ℝ) * t ^ 2 / 8 → Real.exp z = u ^ m := fun m z hz => by
    have : z = m * Real.log u := by rw [hz, ht2]; ring
    rw [this, Real.exp_nat_mul, Real.exp_log hu0]
  set l := 1 / 2 * (u ^ 12)⁻¹ with hl'
  have o1 : ∫ y, dirG t l y * y ∂law phi = 0 := by
    have i : ∀ a : ℝ, Integrable (fun y : ℝ => Real.sin (a * y) * y) (law phi) := fun a => by
      have h1 : Integrable (fun y : ℝ => y) (law phi) := by simpa using int_pow 1
      refine h1.norm.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
      rw [norm_mul]; exact mul_le_of_le_one_left (norm_nonneg _) (Real.abs_sin_le_one _)
    have e : ∀ y, dirG t l y * y = Real.sin (t * y) * y - l * (Real.sin (2 * t * y) * y) := fun y => by
      rw [dirG]; ring
    simp_rw [e]
    rw [integral_sub (i _) ((i _).const_mul _), integral_const_mul, int_sin_y, int_sin_y,
      hpw 4 _ (by push_cast; ring), hpw 16 (-(2 * t) ^ 2 / 2) (by push_cast; ring), hl']
    field_simp; ring
  refine ⟨dirG t l, 1 + |l|, dirG_dir t l, o1, int_odd fun y => by rw [dirG_odd]; ring, ?_⟩
  have e1 : ∀ x, resp (etaV 1) (dirG t l) x - dirG t l x / 2 = u ^ 2 * Real.sin (t / 2 * x) +
      -(l * u ^ 8 + 1 / 2) * Real.sin (t * x) + l / 2 * Real.sin (2 * t * x) := fun x => by
    rw [dirG_resp, dirG, hpw 2 _ (by push_cast; ring), hpw 8 (-t ^ 2) (by push_cast; ring)]; ring
  have e2 : ∀ x, dirG t l x ^ 2 =
      (0 * Real.sin (t / 2 * x) + 1 * Real.sin (t * x) + -l * Real.sin (2 * t * x)) ^ 2 := fun x => by
    rw [dirG]; ring
  simp_rw [e1, e2]
  rw [quad3, quad3]
  simp only [int_sin_sin]
  rw [hpw 0 (-(t / 2 - t / 2) ^ 2 / 2) (by push_cast; ring), hpw 4 (-(t / 2 + t / 2) ^ 2 / 2) (by push_cast; ring),
    hpw 0 (-(t - t) ^ 2 / 2) (by push_cast; ring), hpw 16 (-(t + t) ^ 2 / 2) (by push_cast; ring),
    hpw 0 (-(2 * t - 2 * t) ^ 2 / 2) (by push_cast; ring),
    hpw 64 (-(2 * t + 2 * t) ^ 2 / 2) (by push_cast; ring),
    hpw 1 (-(t / 2 - t) ^ 2 / 2) (by push_cast; ring), hpw 9 (-(t / 2 + t) ^ 2 / 2) (by push_cast; ring),
    hpw 9 (-(t / 2 - 2 * t) ^ 2 / 2) (by push_cast; ring),
    hpw 25 (-(t / 2 + 2 * t) ^ 2 / 2) (by push_cast; ring),
    hpw 4 (-(t - 2 * t) ^ 2 / 2) (by push_cast; ring), hpw 36 (-(t + 2 * t) ^ 2 / 2) (by push_cast; ring)]
  rw [hl', hu]; norm_num

/-! ### The comparison -/

theorem pert_moments {g : ℝ → ℝ} (hg : Dir g B) {ε : ℝ} (hε : |ε| * B ≤ 1 / 2)
    (g1 : ∫ y, g y * y ∂law phi = 0) (g2 : ∫ y, g y * y ^ 2 ∂law phi = 0) :
    ∫ x, pert g ε x * x = 0 ∧ ∫ x, pert g ε x * x ^ 2 = 1 := by
  have hf := hg.isDensity hε
  have i1 : Integrable (fun y : ℝ => y) (law phi) := by simpa using int_pow 1
  have a := (hg.integral hε i1).2
  have b := (hg.integral hε (int_pow 2)).2
  rw [integral_law hf] at a b
  simp only [smul_eq_mul] at a b
  rw [mean_id, g1] at a; rw [mean_sq, g2] at b
  exact ⟨by rw [a]; ring, by rw [b]; ring⟩

/-- **The window.** There are a bounded direction `g`, orthogonal to `1, x, x²` in `L²(φ)`, and
`β₀` such that for every `β ≥ β₀` and all large `n`, the squared real kernel with width set by the sample
variance has smaller Hellinger risk than the fitted normal density at `f_n = φ(1 + βg/√n)`,
a density with mean `0` and variance `1`. -/
theorem beats_fitted : ∃ g B β₀, Dir g B ∧ ∀ β ≥ β₀, ∀ᶠ n : ℕ in atTop,
    IsDensity (pert g (β / √n)) ∧ ∫ x, pert g (β / √n) x * x = 0 ∧
    ∫ x, pert g (β / √n) x * x ^ 2 = 1 ∧
    hrisk (phatV 1 (n := n)) (pert g (β / √n)) < hrisk (fitted (n := n)) (pert g (β / √n)) := by
  obtain ⟨g, B, hg, g1, g2, hlt⟩ := good_direction
  set P := ∫ x, (resp (etaV 1) g x - g x / 2) ^ 2 ∂law phi
  set G := ∫ x, g x ^ 2 ∂law phi
  have hP0 : 0 ≤ P := integral_nonneg fun x => sq_nonneg _
  set D := 1 / 4 * G - P with hD
  have hD0 : 0 < D := by linarith
  have hC := quarter_le_Cest (s := 1) (by simp) (by simp)
  refine ⟨g, B, 1 + 2 * Cest 1 / D, hg, fun β hβ => ?_⟩
  have h0 : 0 ≤ 2 * Cest 1 / D := by positivity
  have hβ1 : 1 ≤ β := by linarith
  have h1 := theorem4_squared (s := 1) (by simp) (by simp) hg β
  have h2 := theorem4_fitted hg g1 g2 β
  have hval : 2 * Cest 1 + β ^ 2 * P < 1 / 2 + β ^ 2 / 4 * G := by
    have h3 : 2 * Cest 1 ≤ β * D := by
      have : 2 * Cest 1 / D ≤ β := by linarith
      rwa [div_le_iff₀ hD0] at this
    have h4 : β * D ≤ β ^ 2 * D := by nlinarith
    have h5 : β ^ 2 * D = β ^ 2 / 4 * G - β ^ 2 * P := by rw [hD]; ring
    linarith
  have h3 := h1.eventually_lt h2 ((ENNReal.ofReal_lt_ofReal_iff (by
    have : 0 ≤ β ^ 2 * P := by positivity
    linarith)).2 hval)
  filter_upwards [h3, eventually_small_eps β B] with n hn he
  obtain ⟨m1, m2⟩ := pert_moments hg he.2 g1 g2
  exact ⟨hg.isDensity he.2, m1, m2, lt_of_mul_lt_mul_left' hn⟩

/-- `Δ(f_n) ≤ |β| B / √n`. -/
theorem Delta_pert (hg : Dir g B) {ε : ℝ} (hε : |ε| * B ≤ 1 / 2) : Delta (pert g ε) ≤ |ε| * B := by
  have hB := hg.nonneg
  have hP := prob_phi
  rw [Delta, Real.sqrt_le_left (by positivity)]
  have hpt : ∀ x, (√(pert g ε x) - √(phi x)) ^ 2 ≤ (|ε| * B) ^ 2 * phi x := fun x => by
    have hb := abs_le.1 (hg.mul_le hε x)
    have h2 : √(pert g ε x) = √(phi x) * √(1 + ε * g x) := by rw [pert, Real.sqrt_mul (phi_pos x).le]
    have h3 : √(phi x) * √(1 + ε * g x) - √(phi x) = √(phi x) * (√(1 + ε * g x) - 1) := by ring
    rw [h2, h3, mul_pow, sqrt_phi_sq, mul_comm]
    refine mul_le_mul_of_nonneg_right ?_ (phi_pos x).le
    have hs := Real.sq_sqrt (by linarith [hb.1] : 0 ≤ 1 + ε * g x)
    have hs0 := Real.sqrt_nonneg (1 + ε * g x)
    have h4 : (√(1 + ε * g x) - 1) ^ 2 ≤ (ε * g x) ^ 2 := by
      have : ε * g x = (√(1 + ε * g x) - 1) * (√(1 + ε * g x) + 1) := by linarith
      nth_rw 2 [this]; rw [mul_pow]
      have : 1 ≤ (√(1 + ε * g x) + 1) ^ 2 := by nlinarith
      nlinarith [sq_nonneg (√(1 + ε * g x) - 1)]
    refine h4.trans ?_
    rw [← sq_abs, abs_mul]
    exact pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left (hg.bound x) (abs_nonneg _)) 2
  calc _ ≤ ∫ x, (|ε| * B) ^ 2 * phi x := by
        refine integral_mono_of_nonneg (ae_of_all _ fun x => sq_nonneg _)
          (isDensity_phi.integrable.const_mul _) (ae_of_all _ hpt)
    _ = _ := by rw [integral_const_mul, isDensity_phi.integral_eq_one, mul_one]

/-- Along the same sequences the squared kernel with known width also beats every linear kernel
estimator, in mean integrated squared error. -/
theorem beats_linear_along {s : ℂ} (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hg : Dir g B) (β : ℝ) :
    ∀ᶠ n : ℕ in atTop, ∀ G : ℝ → ℝ, Measurable G → MemLp G 2 →
      mise (phat s (n := n)) (pert g (β / √n)) < mise (linest G (n := n)) (pert g (β / √n)) := by
  obtain ⟨ε, hε, N, h⟩ := corollary_linear hs h1 2
  have hlog : Tendsto (fun n : ℕ => ε * Real.log n ^ (1 / 4 : ℝ)) atTop atTop :=
    ((tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 4)).comp (Real.tendsto_log_atTop.comp
      (tendsto_natCast_atTop_atTop (R := ℝ)))).const_mul_atTop hε
  filter_upwards [eventually_small_eps β B, eventually_ge_atTop N,
    hlog.eventually_ge_atTop (|β| * B)] with n hn hN hL
  refine h n hN _ (hg.isDensity hn.2) (fun x => ?_) ?_
  · have hb := abs_le.1 (hg.mul_le hn.2 x)
    have hφ : phi x ≤ 1 := by
      rw [phi]
      refine mul_le_one₀ (inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 ?_)) (Real.exp_pos _).le
        (Real.exp_le_one_iff.2 ?_)
      · nlinarith [Real.pi_gt_three]
      · have := sq_nonneg x; linarith
    have := phi_pos x
    rw [pert]; nlinarith [hb.1, hb.2]
  · refine (Delta_pert hg hn.2).trans ?_
    rw [abs_div, abs_of_nonneg (Real.sqrt_nonneg _), div_mul_eq_mul_div]
    gcongr

end SquaredKernel
