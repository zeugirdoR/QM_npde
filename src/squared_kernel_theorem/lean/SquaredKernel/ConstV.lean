import SquaredKernel.Const
import SquaredKernel.Fitted

/-! # The constant with estimated width, and the comparison with `1/4` -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {g : ℝ → ℝ} {B β : ℝ}

/-! ### First and second moments of a complex Gaussian -/

theorem poly_gauss_integrable {b : ℂ} (hb : 0 < (1 + 2 * b).re) (c d : ℂ) {k : ℕ} (hk : k ≤ 2) :
    Integrable (fun y : ℝ => (y : ℂ) ^ k * cexp (-b * y ^ 2 + c * y + d)) (law phi) := by
  have i1 := (gauss_int_integrable hb (c + 1) d).norm
  have i2 := (gauss_int_integrable hb (c - 1) d).norm
  refine ((i1.add i2).const_mul 2).mono' (by fun_prop : Continuous _).aestronglyMeasurable
    (ae_of_all _ fun y => ?_)
  have e1 : ‖cexp (-b * y ^ 2 + (c + 1) * y + d)‖ = ‖cexp (-b * y ^ 2 + c * y + d)‖ * Real.exp y := by
    have : -b * (y : ℂ) ^ 2 + (c + 1) * y + d = (-b * y ^ 2 + c * y + d) + (y : ℝ) := by ring
    rw [this, Complex.exp_add, norm_mul, ← ofReal_exp, norm_real, Real.norm_of_nonneg (Real.exp_pos _).le]
  have e2 : ‖cexp (-b * y ^ 2 + (c - 1) * y + d)‖ =
      ‖cexp (-b * y ^ 2 + c * y + d)‖ * Real.exp (-y) := by
    have : -b * (y : ℂ) ^ 2 + (c - 1) * y + d = (-b * y ^ 2 + c * y + d) + ((-y : ℝ) : ℂ) := by
      push_cast; ring
    rw [this, Complex.exp_add, norm_mul, ← ofReal_exp, norm_real, Real.norm_of_nonneg (Real.exp_pos _).le]
  have h1 : |y| ^ k ≤ 2 * (Real.exp y + Real.exp (-y)) := by
    have h2 : Real.exp |y| ≤ Real.exp y + Real.exp (-y) := by
      rcases abs_choice y with h | h <;> rw [h] <;> linarith [Real.exp_pos y, Real.exp_pos (-y)]
    have h3 := Real.quadratic_le_exp_of_nonneg (abs_nonneg y)
    have h4 := abs_nonneg y
    interval_cases k <;> nlinarith [sq_nonneg |y|]
  simp only [Pi.add_apply]
  rw [e1, e2, norm_mul, norm_pow, norm_real, Real.norm_eq_abs]
  calc _ ≤ 2 * (Real.exp y + Real.exp (-y)) * ‖cexp (-b * y ^ 2 + c * y + d)‖ := by gcongr
    _ = _ := by ring

theorem hasDeriv_phi_cexp (b c d : ℂ) (y : ℝ) :
    HasDerivAt (fun y : ℝ => (phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d))
      ((phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d) * (c - (1 + 2 * b) * y)) y := by
  have h1 : HasDerivAt (fun y : ℝ => ((phi y : ℝ) : ℂ)) ((-y * phi y : ℝ) : ℂ) y :=
    (hasDeriv_phi y).ofReal_comp
  have h0 : HasDerivAt (fun y : ℝ => (y : ℂ)) 1 y := ofRealCLM.hasDerivAt (x := y)
  have h2 : HasDerivAt (fun y : ℝ => -b * (y : ℂ) ^ 2 + c * y + d) (-b * (2 * y) + c) y := by
    have := (((h0.pow 2).const_mul (-b)).add (h0.const_mul c)).add_const d
    refine this.congr_deriv ?_
    push_cast; ring
  refine (h1.mul h2.cexp).congr_deriv ?_
  push_cast; ring

theorem moments_alg {a c I0 I1 I2 : ℂ} (ha : a ≠ 0) (q1 : c * I0 - a * I1 = 0)
    (q2 : I0 + c * I1 + -a * I2 = 0) :
    I1 = c / a * I0 ∧ I2 = (1 / a + (c / a) ^ 2) * I0 := by
  have r1 : I1 = c / a * I0 := by field_simp; linear_combination -q1
  refine ⟨r1, ?_⟩
  have r2 : I2 = (I0 + c * I1) / a := by field_simp; linear_combination -q2
  rw [r2, r1]; field_simp

theorem deriv_one (b c d : ℂ) (y : ℝ) :
    HasDerivAt (fun y : ℝ => (phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d))
      (c * ((phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d)) -
        (1 + 2 * b) * ((phi y : ℂ) * ((y : ℂ) * cexp (-b * y ^ 2 + c * y + d)))) y :=
  (hasDeriv_phi_cexp b c d y).congr_deriv (by ring)

theorem deriv_two (b c d : ℂ) (y : ℝ) :
    HasDerivAt (fun y : ℝ => (phi y : ℂ) * ((y : ℂ) * cexp (-b * y ^ 2 + c * y + d)))
      ((phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d) +
        c * ((phi y : ℂ) * ((y : ℂ) * cexp (-b * y ^ 2 + c * y + d))) +
        -(1 + 2 * b) * ((phi y : ℂ) * ((y : ℂ) ^ 2 * cexp (-b * y ^ 2 + c * y + d)))) y := by
  have h0 : HasDerivAt (fun y : ℝ => (y : ℂ)) 1 y := ofRealCLM.hasDerivAt (x := y)
  have h3 := h0.mul (hasDeriv_phi_cexp b c d y)
  have e : (fun y : ℝ => (phi y : ℂ) * ((y : ℂ) * cexp (-b * y ^ 2 + c * y + d))) =
      fun y : ℝ => (y : ℂ) * ((phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d)) := by
    ext y; ring
  rw [e]
  exact h3.congr_deriv (by ring)

theorem gauss_moments {b : ℂ} (hb : 0 < (1 + 2 * b).re) (c d : ℂ) :
    ∫ y : ℝ, (y : ℂ) * cexp (-b * y ^ 2 + c * y + d) ∂law phi =
      c / (1 + 2 * b) * ∫ y : ℝ, cexp (-b * y ^ 2 + c * y + d) ∂law phi ∧
    ∫ y : ℝ, (y : ℂ) ^ 2 * cexp (-b * y ^ 2 + c * y + d) ∂law phi =
      (1 / (1 + 2 * b) + (c / (1 + 2 * b)) ^ 2) *
        ∫ y : ℝ, cexp (-b * y ^ 2 + c * y + d) ∂law phi := by
  have h0 : (1 + 2 * b) ≠ 0 := fun h => by simp [h] at hb
  have j : ∀ k ≤ 2, Integrable fun y : ℝ =>
      (phi y : ℂ) * ((y : ℂ) ^ k * cexp (-b * y ^ 2 + c * y + d)) := fun k hk => by
    have := (integrable_law_iff isDensity_phi _).1 (poly_gauss_integrable hb c d hk)
    simpa only [real_smul] using this
  have j0 := j 0 (by norm_num)
  have j1 := j 1 (by norm_num)
  have j2 := j 2 le_rfl
  simp only [pow_zero, one_mul, pow_one] at j0 j1
  have q1 := integral_eq_zero_of_hasDerivAt_of_integrable (deriv_one b c d)
    ((j0.const_mul c).sub (j1.const_mul (1 + 2 * b))) j0
  have q2 := integral_eq_zero_of_hasDerivAt_of_integrable (deriv_two b c d)
    ((j0.add (j1.const_mul c)).add (j2.const_mul (-(1 + 2 * b)))) j1
  rw [integral_sub (j0.const_mul c) (j1.const_mul (1 + 2 * b)), integral_const_mul,
    integral_const_mul] at q1
  have j01 : Integrable fun y : ℝ => (phi y : ℂ) * cexp (-b * y ^ 2 + c * y + d) +
      c * ((phi y : ℂ) * ((y : ℂ) * cexp (-b * y ^ 2 + c * y + d))) := j0.add (j1.const_mul c)
  rw [integral_add j01 (j2.const_mul (-(1 + 2 * b))), integral_add j0 (j1.const_mul c),
    integral_const_mul, integral_const_mul] at q2
  simp only [integral_law isDensity_phi, real_smul]
  exact moments_alg h0 q1 q2

/-- The conditional moments of `w(x, ·)`. -/
theorem ww_moments (hs : 0 < s.re) (x : ℝ) :
    ∫ y, ww s x y ∂law phi = 1 ∧ ∫ y, (y : ℂ) * ww s x y ∂law phi = x / (1 + s) ∧
    ∫ y, (y : ℂ) ^ 2 * ww s x y ∂law phi = s / (1 + s) + x ^ 2 / (1 + s) ^ 2 := by
  have h0 := s_ne hs
  have h1 := one_add_ne hs
  have hm := smooth_ne hs x
  have hb : (1 + 2 * (1 / (2 * s)) : ℂ) = (1 + s) / s := by field_simp; ring
  have hbp : 0 < (1 + 2 * (1 / (2 * s)) : ℂ).re := by
    have : (1 + 2 * (1 / (2 * s)) : ℂ) = 1 + s⁻¹ := by field_simp
    rw [this]; have := inv_re_pos hs; simp only [add_re, one_re]; linarith
  have e : ∀ y : ℝ, ww s x y = (smooth (K s) phi x)⁻¹ *
      cexp (-(1 / (2 * s)) * (y : ℂ) ^ 2 + x / s * y + -(x : ℂ) ^ 2 / (2 * s)) := fun y => by
    rw [ww, K, div_eq_inv_mul]; congr 2; push_cast; field_simp; ring
  have a0 : ∫ y, ww s x y ∂law phi = 1 := by
    simp only [ww]; rw [integral_div]; exact div_self hm
  obtain ⟨m1, m2⟩ := gauss_moments hbp (x / s) (-(x : ℂ) ^ 2 / (2 * s))
  have a0' := a0
  simp_rw [e] at a0'; rw [integral_const_mul] at a0'
  refine ⟨a0, ?_, ?_⟩
  · simp_rw [e, mul_left_comm _ (smooth (K s) phi x)⁻¹]
    rw [integral_const_mul, m1, mul_left_comm, a0', hb]; field_simp
  · simp_rw [e, mul_left_comm _ (smooth (K s) phi x)⁻¹]
    rw [integral_const_mul, m2, mul_left_comm, a0', hb]; field_simp

theorem int_y_ww (hs : 0 < s.re) (x : ℝ) {k : ℕ} (hk : k ≤ 2) :
    Integrable (fun y : ℝ => (y : ℂ) ^ k * ww s x y) (law phi) := by
  have h0 := s_ne hs
  have hbp : 0 < (1 + 2 * (1 / (2 * s)) : ℂ).re := by
    have : (1 + 2 * (1 / (2 * s)) : ℂ) = 1 + s⁻¹ := by field_simp
    rw [this]; have := inv_re_pos hs; simp only [add_re, one_re]; linarith
  have e : ∀ y : ℝ, (y : ℂ) ^ k * ww s x y = (smooth (K s) phi x)⁻¹ *
      ((y : ℂ) ^ k * cexp (-(1 / (2 * s)) * (y : ℂ) ^ 2 + x / s * y + -(x : ℂ) ^ 2 / (2 * s))) :=
    fun y => by
      rw [ww, K, div_eq_inv_mul, mul_left_comm]; congr 3; push_cast; field_simp; ring
  simp_rw [e]
  exact (poly_gauss_integrable hbp _ _ hk).const_mul _

/-- `κ = 1/(4(1 + cos θ)) = 1/(8 cos²(θ/2))`. -/
def kap (s : ℂ) : ℝ := 1 / (4 * (1 + s.re))

theorem kap_exp (θ : ℝ) : kap (cexp (θ * I)) = 1 / (8 * Real.cos (θ / 2) ^ 2) := by
  have h : Real.cos θ = 2 * Real.cos (θ / 2) ^ 2 - 1 := by rw [← Real.cos_two_mul]; congr 1; ring
  rw [kap, exp_ofReal_mul_I_re, h]; congr 1; ring

theorem s_div_sq (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    s / (1 + s) ^ 2 = ((2 * kap s : ℝ) : ℂ) ∧ (((1 + s) ^ 2)⁻¹).re = 2 * kap s * s.re := by
  have h0 := s_ne hs
  have h2 := one_add_ne hs
  have hq := unit_quad hs h1
  have hc : (1 + s.re) ≠ 0 := by positivity
  have hcc : (1 + (s.re : ℂ)) ≠ 0 := by exact_mod_cast hc
  have e : s / (1 + s) ^ 2 = ((2 * kap s : ℝ) : ℂ) := by
    rw [kap, div_eq_iff (pow_ne_zero 2 h2)]
    push_cast at hq ⊢
    field_simp; linear_combination -2 * hq
  refine ⟨e, ?_⟩
  have : ((1 + s) ^ 2)⁻¹ = ((2 * kap s : ℝ) : ℂ) * (starRingEnd ℂ) s := by
    rw [← e, ← unit_inv h1]; field_simp
  rw [this, re_ofReal_mul, conj_re]

/-- The derivative of the logarithm of the smoothed kernel in the width. -/
theorem Dphi_div (hs : 0 < s.re) (h1 : ‖s‖ = 1) (x : ℝ) :
    (Dphi s x / smooth (K s) phi x).re = 1 / 4 + kap s * x ^ 2 := by
  have h0 := s_ne hs
  have h2 := one_add_ne hs
  obtain ⟨m0, m1, m2⟩ := ww_moments hs x
  have i0 := int_y_ww hs x (k := 0) (by norm_num)
  have i1 := int_y_ww hs x (k := 1) (by norm_num)
  have i2 := int_y_ww hs x (k := 2) le_rfl
  simp only [pow_zero, one_mul, pow_one] at i0 i1
  have e : Dphi s x / smooth (K s) phi x =
      1 / 2 * (1 + s)⁻¹ + ((1 / 2 * x ^ 2 : ℝ) : ℂ) * (s / (1 + s) ^ 2) := by
    rw [Dphi, smooth, ← integral_div]
    have : ∀ y : ℝ, Kdot s (x - y) / smooth (K s) phi x = (x : ℂ) ^ 2 / (2 * s) * ww s x y +
        -(x / s : ℂ) * ((y : ℂ) * ww s x y) + 1 / (2 * s) * ((y : ℂ) ^ 2 * ww s x y) := fun y => by
      rw [Kdot, ww]; push_cast; field_simp; ring
    simp_rw [this]
    have j01 : Integrable (fun y : ℝ => (x : ℂ) ^ 2 / (2 * s) * ww s x y +
        -(x / s : ℂ) * ((y : ℂ) * ww s x y)) (law phi) := (i0.const_mul _).add (i1.const_mul _)
    rw [integral_add j01 (i2.const_mul _), integral_add (i0.const_mul _) (i1.const_mul _),
      integral_const_mul, integral_const_mul, integral_const_mul, m0, m1, m2]
    push_cast; field_simp; ring
  have h3 : (1 / 2 : ℂ) * (1 + s)⁻¹ = ((1 / 2 : ℝ) : ℂ) * (1 + s)⁻¹ := by push_cast; rfl
  rw [e, (s_div_sq hs h1).1, h3, add_re, re_ofReal_mul, re_inv_half hs h1, ← ofReal_mul, ofReal_re]
  ring

/-- The influence function for estimated width. -/
def etaV (s : ℂ) (x y : ℝ) : ℝ := etaK s x y + kap s * ((x ^ 2 - 1) * (y ^ 2 - 1))

theorem infl_estimated (hs : 0 < s.re) (h1 : ‖s‖ = 1) (x y : ℝ) :
    infl (rhoV s) (smooth (K s) phi) x y = etaV s x y := by
  have hP := prob_phi
  have e : ∀ x, (rhoV s x y / smooth (K s) phi x).re =
      (ww s x y).re + ((y ^ 2 - 1) * (kap s * x ^ 2) + ((y ^ 2 - 1) / 4 - 1)) := fun x => by
    rw [rhoV, add_div, add_re, re_ww hs, mul_div_assoc, re_ofReal_mul, Dphi_div hs h1]; ring
  have hi : Integrable (fun x' => (ww s x' y).re) (law phi) := (int_ww_slice_x hs h1 y).re
  have hj : Integrable (fun x' : ℝ => (y ^ 2 - 1) * (kap s * x' ^ 2)) (law phi) :=
    ((int_pow 2).const_mul _).const_mul _
  have hk : Integrable (fun x' : ℝ => (y ^ 2 - 1) * (kap s * x' ^ 2) + ((y ^ 2 - 1) / 4 - 1))
    (law phi) := hj.add (integrable_const _)
  simp only [infl, e]
  rw [integral_add hi hk, integral_add hj (integrable_const _), integral_const_mul,
    integral_const_mul, mean_sq, re_ww_x hs h1, etaV, etaK]
  simp; ring

/-! ### Pairings of the influence function with low polynomials -/

theorem memLp_etaK (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    MemLp (fun p : ℝ × ℝ => etaK s p.1 p.2) 2 ((law phi).prod (law phi)) :=
  have := prob_phi
  (memLp_ww hs h1).sub ((memLp_mbar hs).comp_measurePreserving measurePreserving_snd)

theorem memLp_id2 : MemLp (fun y : ℝ => y) 2 (law phi) :=
  (memLp_two_iff_integrable_sq (by fun_prop : Continuous _).aestronglyMeasurable).2 (int_pow 2)

theorem memLp_he2 : MemLp (fun y : ℝ => y ^ 2 - 1) 2 (law phi) :=
  (memLp_two_iff_integrable_sq (by fun_prop : Continuous _).aestronglyMeasurable).2 int_he2_sq

theorem memLp_tensor {a b : ℝ → ℝ} (ha : Continuous a) (hb : Continuous b) (ha2 : MemLp a 2 (law phi))
    (hb2 : MemLp b 2 (law phi)) :
    MemLp (fun p : ℝ × ℝ => a p.1 * b p.2) 2 ((law phi).prod (law phi)) := by
  have hP := prob_phi
  rw [memLp_two_iff_integrable_sq (by fun_prop : Continuous _).aestronglyMeasurable]
  simp_rw [mul_pow]
  exact ha2.integrable_sq.mul_prod hb2.integrable_sq

theorem etaK_y (hs : 0 < s.re) (h1 : ‖s‖ = 1) (x : ℝ) :
    ∫ y, etaK s x y * y ∂law phi = x / 2 - ∫ y, mbar s.re y * y ∂law phi := by
  have hP := prob_phi
  have i1 := int_y_ww hs x (k := 1) (by norm_num)
  simp only [pow_one] at i1
  have i1r : Integrable (fun y : ℝ => ((y : ℂ) * ww s x y).re) (law phi) := i1.re
  have i2 : Integrable (fun y => mbar s.re y * y) (law phi) := (memLp_mbar hs).integrable_mul memLp_id2
  have e : ∀ y, etaK s x y * y = ((y : ℂ) * ww s x y).re - mbar s.re y * y := fun y => by
    rw [etaK, re_ofReal_mul]; ring
  simp_rw [e]; rw [integral_sub i1r i2]
  have h2 := integral_re i1
  simp only [RCLike.re_eq_complex_re] at h2
  rw [h2, (ww_moments hs x).2.1, div_eq_mul_inv, re_ofReal_mul, re_inv_half hs h1]; ring

theorem etaK_he2 (hs : 0 < s.re) (h1 : ‖s‖ = 1) (x : ℝ) :
    ∫ y, etaK s x y * (y ^ 2 - 1) ∂law phi = 2 * kap s * s.re * x ^ 2 +
      ((s / (1 + s)).re - 1 - ∫ y, mbar s.re y * (y ^ 2 - 1) ∂law phi) := by
  have hP := prob_phi
  have i0 := int_y_ww hs x (k := 0) (by norm_num)
  have i2 := int_y_ww hs x (k := 2) le_rfl
  simp only [pow_zero, one_mul] at i0
  have i3 : Integrable (fun y : ℝ => (y : ℂ) ^ 2 * ww s x y - ww s x y) (law phi) := i2.sub i0
  have i3r : Integrable (fun y : ℝ => ((y : ℂ) ^ 2 * ww s x y - ww s x y).re) (law phi) := i3.re
  have i4 : Integrable (fun y => mbar s.re y * (y ^ 2 - 1)) (law phi) :=
    (memLp_mbar hs).integrable_mul memLp_he2
  have e : ∀ y : ℝ, etaK s x y * (y ^ 2 - 1) =
      ((y : ℂ) ^ 2 * ww s x y - ww s x y).re - mbar s.re y * (y ^ 2 - 1) := fun y => by
    rw [etaK, ← ofReal_pow, sub_re, re_ofReal_mul]; ring
  simp_rw [e]; rw [integral_sub i3r i4]
  have h2 := integral_re i3
  simp only [RCLike.re_eq_complex_re] at h2
  obtain ⟨m0, -, m2⟩ := ww_moments hs x
  rw [h2, integral_sub i2 i0, m0, m2, sub_re, add_re, one_re]
  have h3 : ((x : ℂ) ^ 2 / (1 + s) ^ 2).re = x ^ 2 * (2 * kap s * s.re) := by
    rw [div_eq_mul_inv, ← ofReal_pow, re_ofReal_mul, (s_div_sq hs h1).2]
  rw [h3]; ring

theorem pair_etaK_he2 (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ p : ℝ × ℝ, etaK s p.1 p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ∂(law phi).prod (law phi) =
      4 * kap s * s.re := by
  have hP := prob_phi
  have hi : Integrable (fun p : ℝ × ℝ => etaK s p.1 p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)))
      ((law phi).prod (law phi)) := (memLp_etaK hs h1).integrable_mul
        (memLp_tensor (by fun_prop) (by fun_prop) memLp_he2 memLp_he2)
  rw [integral_prod _ hi]
  have e : ∀ x : ℝ, ∫ y, etaK s x y * ((x ^ 2 - 1) * (y ^ 2 - 1)) ∂law phi = 2 * kap s * s.re *
      (x ^ 4 - x ^ 2) + ((s / (1 + s)).re - 1 - ∫ y, mbar s.re y * (y ^ 2 - 1) ∂law phi) *
        (x ^ 2 - 1) := fun x => by
    have : ∀ y, etaK s x y * ((x ^ 2 - 1) * (y ^ 2 - 1)) =
      (x ^ 2 - 1) * (etaK s x y * (y ^ 2 - 1)) := fun y => by ring
    simp_rw [this]; rw [integral_const_mul, etaK_he2 hs h1]; ring
  simp only [e]
  have j1 : Integrable (fun x : ℝ => x ^ 4 - x ^ 2) (law phi) := (int_pow 4).sub (int_pow 2)
  have j2 : Integrable (fun x : ℝ => x ^ 2 - 1) (law phi) := (int_pow 2).sub (integrable_const _)
  rw [integral_add (j1.const_mul _) (j2.const_mul _), integral_const_mul, integral_const_mul,
    integral_sub (int_pow 4) (int_pow 2), mean_four, mean_sq, mean_he2]; ring

theorem pair_etaK_id (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ p : ℝ × ℝ, etaK s p.1 p.2 * (p.1 * p.2) ∂(law phi).prod (law phi) = 1 / 2 := by
  have hP := prob_phi
  have hi : Integrable (fun p : ℝ × ℝ => etaK s p.1 p.2 * (p.1 * p.2))
      ((law phi).prod (law phi)) := (memLp_etaK hs h1).integrable_mul
        (memLp_tensor (by fun_prop) (by fun_prop) memLp_id2 memLp_id2)
  rw [integral_prod _ hi]
  have e : ∀ x : ℝ, ∫ y, etaK s x y * (x * y) ∂law phi = 1 / 2 * x ^ 2 +
      -(∫ y, mbar s.re y * y ∂law phi) * x := fun x => by
    have : ∀ y, etaK s x y * (x * y) = x * (etaK s x y * y) := fun y => by ring
    simp_rw [this]; rw [integral_const_mul, etaK_y hs h1]; ring
  simp only [e]
  have j2 : Integrable (fun x : ℝ => x) (law phi) := by simpa using int_pow 1
  rw [integral_add ((int_pow 2).const_mul _) (j2.const_mul _), integral_const_mul, integral_const_mul,
    mean_sq, mean_id]; ring

theorem tensor_int (a b : ℝ → ℝ) :
    ∫ p : ℝ × ℝ, a p.1 * b p.2 ∂(law phi).prod (law phi) =
      (∫ x, a x ∂law phi) * ∫ y, b y ∂law phi := by
  have hP := prob_phi
  exact integral_prod_mul a b

/-- The constant of Theorem 3 for estimated width. -/
def Cest (s : ℂ) : ℝ := Cknown s + 4 * kap s ^ 2 * s.re + 2 * kap s ^ 2

theorem int_etaV_sq (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ p : ℝ × ℝ, etaV s p.1 p.2 ^ 2 ∂(law phi).prod (law phi) = 2 * Cest s := by
  have hP := prob_phi
  have hK := memLp_etaK hs h1
  have hH := memLp_tensor (a := fun x : ℝ => x ^ 2 - 1) (b := fun x : ℝ => x ^ 2 - 1)
    (by fun_prop) (by fun_prop) memLp_he2 memLp_he2
  have j3 : Integrable (fun p : ℝ × ℝ => etaK s p.1 p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)))
      ((law phi).prod (law phi)) := hK.integrable_mul hH
  have e : ∀ p : ℝ × ℝ, etaV s p.1 p.2 ^ 2 = etaK s p.1 p.2 ^ 2 +
      2 * kap s * (etaK s p.1 p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1))) +
      kap s ^ 2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2 := fun p => by rw [etaV]; ring
  have h4 : ∫ p : ℝ × ℝ, ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2 ∂(law phi).prod (law phi) = 4 := by
    have := tensor_int (fun x => (x ^ 2 - 1) ^ 2) (fun x => (x ^ 2 - 1) ^ 2)
    simp_rw [mul_pow]; rw [this, mean_he2_sq]; norm_num
  simp_rw [e]
  rw [integral_add3 hK.integrable_sq (j3.const_mul _) (hH.integrable_sq.const_mul _),
    integral_const_mul, integral_const_mul, pair_etaK_he2 hs h1, h4, integral_prod _ hK.integrable_sq,
    int_etaK_sq hs h1, Cest, Cknown, unit_inv h1]
  ring

theorem memLp_etaV (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    MemLp (fun p : ℝ × ℝ => etaV s p.1 p.2) 2 ((law phi).prod (law phi)) :=
  (memLp_etaK hs h1).add ((memLp_tensor (a := fun x : ℝ => x ^ 2 - 1) (b := fun x : ℝ => x ^ 2 - 1)
    (by fun_prop) (by fun_prop) memLp_he2 memLp_he2).const_mul _)

theorem limitRisk_estimated (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    limitRisk (infl (rhoV s) (smooth (K s) phi)) g β =
      2 * Cest s + β ^ 2 * ∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi := by
  have hP := prob_phi
  have e : infl (rhoV s) (smooth (K s) phi) = etaV s := by
    funext x y; exact infl_estimated hs h1 x y
  rw [e, limitRisk, ← int_etaV_sq hs h1, integral_prod _ (memLp_etaV hs h1).integrable_sq]

/-- **Theorem 4, squared kernel.** Along `f_n = φ(1 + βg/√n)`, `g` bounded with `∫ gφ = 0`:
`2n E H² → 2 C̃(θ) + β² ‖T g - g/2‖²`, where `T g(x) = ∫ η(x,y) g(y) φ(y) dy`. -/
theorem theorem4_squared (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hg : Dir g B) (β : ℝ) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (phatV s (n := n)) (pert g (β / √n))) atTop
      (𝓝 (ENNReal.ofReal (2 * Cest s + β ^ 2 * ∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi))) := by
  rw [← limitRisk_estimated hs h1]; exact limit_estimated hs h1 hg

/-- **Theorem 3, estimated width.** At the Gaussian, `n · 2 E H² → 2 C̃(θ)`. -/
theorem theorem3_estimated (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (phatV s (n := n)) phi) atTop
      (𝓝 (ENNReal.ofReal (2 * Cest s))) := by
  have h0 : Dir (fun _ => 0) 0 := ⟨measurable_const, fun x => by simp, by simp⟩
  have h := theorem4_squared hs h1 h0 0
  have e : ∀ n : ℕ, pert (fun _ => 0) (0 / √n) = phi := fun n => by ext x; simp [pert]
  simp_rw [e] at h
  simpa using h

theorem pair_etaV_etaFit (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ p : ℝ × ℝ, etaV s p.1 p.2 * etaFit p.1 p.2 ∂(law phi).prod (law phi) = 1 / 2 := by
  have hP := prob_phi
  have h11 := memLp_tensor (a := fun x : ℝ => x) (b := fun x : ℝ => x) (by fun_prop) (by fun_prop)
    memLp_id2 memLp_id2
  have h22 := memLp_tensor (a := fun x : ℝ => x ^ 2 - 1) (b := fun x : ℝ => x ^ 2 - 1)
    (by fun_prop) (by fun_prop) memLp_he2 memLp_he2
  have t1 := tensor_int (fun x => x * (x ^ 2 - 1)) (fun x => x * (x ^ 2 - 1))
  have t2 := tensor_int (fun x => (x ^ 2 - 1) ^ 2) (fun x => (x ^ 2 - 1) ^ 2)
  have t3 := tensor_int (fun x => x ^ 2) (fun x => x ^ 2)
  rw [mean_y_he2] at t1; rw [mean_he2_sq] at t2; rw [mean_sq] at t3
  have i11 := h11.integrable_sq
  have i22 := h22.integrable_sq
  have i12 : Integrable (fun p : ℝ × ℝ => p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)))
    ((law phi).prod (law phi)) := h11.integrable_mul h22
  have v12 : ∫ p : ℝ × ℝ, p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ∂(law phi).prod (law phi) = 0 := by
    rw [mul_zero] at t1; rw [← t1]; congr 1; ext p; ring
  have v22 : ∫ p : ℝ × ℝ, ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2 ∂(law phi).prod (law phi) = 4 := by
    simp_rw [mul_pow]; rw [t2]; norm_num
  have v11 : ∫ p : ℝ × ℝ, (p.1 * p.2) ^ 2 ∂(law phi).prod (law phi) = 1 := by
    simp_rw [mul_pow]; rw [t3]; norm_num
  have iK1 : Integrable (fun p : ℝ × ℝ => etaK s p.1 p.2 * (p.1 * p.2)) ((law phi).prod (law phi)) :=
    (memLp_etaK hs h1).integrable_mul h11
  have iK2 : Integrable (fun p : ℝ × ℝ => etaK s p.1 p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)))
    ((law phi).prod (law phi)) := (memLp_etaK hs h1).integrable_mul h22
  have hk : kap s * (1 + s.re) = 1 / 4 := by rw [kap]; field_simp
  have e : ∀ p : ℝ × ℝ, etaV s p.1 p.2 * etaFit p.1 p.2 = 1 / 2 * (etaK s p.1 p.2 * (p.1 * p.2)) +
      1 / 4 * (etaK s p.1 p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1))) +
      (kap s / 2 * (p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1))) +
      kap s / 4 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2) := fun p => by rw [etaV, etaFit]; ring
  have i34 : Integrable (fun p : ℝ × ℝ => kap s / 2 * (p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1))) +
      kap s / 4 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2) ((law phi).prod (law phi)) :=
    (i12.const_mul _).add (i22.const_mul _)
  simp_rw [e]
  rw [integral_add3 (iK1.const_mul _) (iK2.const_mul _) i34, integral_add (i12.const_mul _)
    (i22.const_mul _), integral_const_mul, integral_const_mul, integral_const_mul,
    integral_const_mul, pair_etaK_id hs h1, pair_etaK_he2 hs h1, v12, v22]
  linarith

theorem int_etaFit_sq :
    ∫ p : ℝ × ℝ, etaFit p.1 p.2 ^ 2 ∂(law phi).prod (law phi) = 1 / 2 := by
  have hP := prob_phi
  have h11 := memLp_tensor (a := fun x : ℝ => x) (b := fun x : ℝ => x) (by fun_prop) (by fun_prop)
    memLp_id2 memLp_id2
  have h22 := memLp_tensor (a := fun x : ℝ => x ^ 2 - 1) (b := fun x : ℝ => x ^ 2 - 1)
    (by fun_prop) (by fun_prop) memLp_he2 memLp_he2
  have t1 := tensor_int (fun x => x * (x ^ 2 - 1)) (fun x => x * (x ^ 2 - 1))
  have t2 := tensor_int (fun x => (x ^ 2 - 1) ^ 2) (fun x => (x ^ 2 - 1) ^ 2)
  have t3 := tensor_int (fun x => x ^ 2) (fun x => x ^ 2)
  rw [mean_y_he2] at t1; rw [mean_he2_sq] at t2; rw [mean_sq] at t3
  have i11 := h11.integrable_sq
  have i22 := h22.integrable_sq
  have i12 : Integrable (fun p : ℝ × ℝ => p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)))
    ((law phi).prod (law phi)) := h11.integrable_mul h22
  have v12 : ∫ p : ℝ × ℝ, p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ∂(law phi).prod (law phi) = 0 := by
    rw [mul_zero] at t1; rw [← t1]; congr 1; ext p; ring
  have v22 : ∫ p : ℝ × ℝ, ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2 ∂(law phi).prod (law phi) = 4 := by
    simp_rw [mul_pow]; rw [t2]; norm_num
  have v11 : ∫ p : ℝ × ℝ, (p.1 * p.2) ^ 2 ∂(law phi).prod (law phi) = 1 := by
    simp_rw [mul_pow]; rw [t3]; norm_num
  have e : ∀ p : ℝ × ℝ, etaFit p.1 p.2 ^ 2 = 1 / 4 * (p.1 * p.2) ^ 2 +
    1 / 4 * (p.1 * p.2 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1))) +
    1 / 16 * ((p.1 ^ 2 - 1) * (p.2 ^ 2 - 1)) ^ 2 := fun p => by rw [etaFit]; ring
  simp_rw [e]
  rw [integral_add3 (i11.const_mul _) (i12.const_mul _) (i22.const_mul _), integral_const_mul,
    integral_const_mul, integral_const_mul, v11, v12, v22]; norm_num

/-- At the Gaussian the squared kernel never beats the fitted normal density: `C̃(θ) ≥ 1/4`. -/
theorem quarter_le_Cest (hs : 0 < s.re) (h1 : ‖s‖ = 1) : 1 / 4 ≤ Cest s := by
  have hP := prob_phi
  have hV := memLp_etaV hs h1
  have hF : MemLp (fun p : ℝ × ℝ => etaFit p.1 p.2) 2 ((law phi).prod (law phi)) :=
    (memLp_two_iff_integrable_sq infl_etaFit.meas.aestronglyMeasurable).2 infl_etaFit.sq
  have hpos : 0 ≤ ∫ p : ℝ × ℝ, (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2 ∂(law phi).prod (law phi) :=
    integral_nonneg fun p => sq_nonneg _
  have iVF : Integrable (fun p : ℝ × ℝ => etaV s p.1 p.2 * etaFit p.1 p.2) ((law phi).prod (law phi)) :=
    hV.integrable_mul hF
  have e : ∀ p : ℝ × ℝ, (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2 = etaV s p.1 p.2 ^ 2 +
    -2 * (etaV s p.1 p.2 * etaFit p.1 p.2) + etaFit p.1 p.2 ^ 2 := fun p => by ring
  simp_rw [e] at hpos
  rw [integral_add3 hV.integrable_sq (iVF.const_mul _) hF.integrable_sq, integral_const_mul,
    int_etaV_sq hs h1, pair_etaV_etaFit hs h1, int_etaFit_sq] at hpos
  linarith

end SquaredKernel
