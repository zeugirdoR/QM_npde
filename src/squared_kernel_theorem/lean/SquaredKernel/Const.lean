import SquaredKernel.VarEst

/-! # The constant `C(θ)`: known width -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {g : ℝ → ℝ} {B β : ℝ}

/-- The principal square root. -/
def csqrt (z : ℂ) : ℂ := z ^ (1 / 2 : ℂ)

theorem csqrt_sq (z : ℂ) : csqrt z ^ 2 = z := by
  rw [csqrt, ← cpow_nat_mul]; norm_num

theorem csqrt_ne {z : ℂ} (h : z ≠ 0) : csqrt z ≠ 0 := fun h0 => h (by
  rw [← csqrt_sq z, h0]; norm_num)

theorem csqrt_mul {a b : ℂ} (ha : 0 < a.re) (hb : 0 < b.re) : csqrt (a * b) = csqrt a * csqrt b := by
  have h1 := abs_arg_lt_pi_div_two_iff.2 (Or.inl ha)
  have h2 := abs_arg_lt_pi_div_two_iff.2 (Or.inl hb)
  exact mul_cpow ⟨by linarith [(abs_lt.1 h1).1, (abs_lt.1 h2).1],
    by linarith [(abs_lt.1 h1).2, (abs_lt.1 h2).2]⟩ _

theorem csqrt_real_mul {a : ℝ} (ha : 0 ≤ a) (b : ℂ) : csqrt (a * b) = (√a : ℝ) * csqrt b := by
  rw [csqrt, ofReal_mul_cpow ha, csqrt, Real.sqrt_eq_rpow, ofReal_cpow ha]; norm_num

theorem csqrt_real {a : ℝ} (ha : 0 ≤ a) : csqrt a = (√a : ℝ) := by
  have := csqrt_real_mul ha 1; simpa [csqrt] using this

theorem phi_smul_cexp (b c d : ℂ) (x : ℝ) : phi x • cexp (-b * x ^ 2 + c * x + d) =
    (((√(2 * Real.pi))⁻¹ : ℝ) : ℂ) * cexp (-(1 + 2 * b) / 2 * (x : ℂ) ^ 2 + c * x + d) := by
  rw [phi, real_smul, ofReal_mul, ofReal_exp, mul_assoc, ← Complex.exp_add]
  congr 2; push_cast; ring

/-- Gaussian integrals with complex parameters. -/
theorem gauss_int {b : ℂ} (hb : 0 < (1 + 2 * b).re) (c d : ℂ) :
    ∫ x : ℝ, cexp (-b * x ^ 2 + c * x + d) ∂law phi =
      csqrt (1 + 2 * b)⁻¹ * cexp (d + c ^ 2 / (2 * (1 + 2 * b))) := by
  have h0 : (1 + 2 * b) ≠ 0 := fun h => by simp [h] at hb
  have hb' : (-(1 + 2 * b) / 2 : ℂ).re < 0 := by
    have : (-(1 + 2 * b) / 2 : ℂ) = ((-1 / 2 : ℝ) : ℂ) * (1 + 2 * b) := by push_cast; ring
    rw [this, re_ofReal_mul]; linarith
  rw [integral_law isDensity_phi]
  simp_rw [phi_smul_cexp]
  rw [integral_const_mul, integral_cexp_quadratic hb']
  have e1 : (Real.pi : ℂ) / -(-(1 + 2 * b) / 2) = ((2 * Real.pi : ℝ) : ℂ) * (1 + 2 * b)⁻¹ := by
    push_cast; field_simp
  have e2 : d - c ^ 2 / (4 * (-(1 + 2 * b) / 2)) = d + c ^ 2 / (2 * (1 + 2 * b)) := by
    field_simp; ring
  have h3 := csqrt_real_mul (a := 2 * Real.pi) (by positivity) (1 + 2 * b)⁻¹
  rw [csqrt] at h3
  rw [e1, e2, h3, ← mul_assoc, ← mul_assoc, ← ofReal_mul, inv_mul_cancel₀ (by positivity)]
  simp

theorem gauss_int_integrable {b : ℂ} (hb : 0 < (1 + 2 * b).re) (c d : ℂ) :
    Integrable (fun x : ℝ => cexp (-b * x ^ 2 + c * x + d)) (law phi) := by
  have hb' : (-(1 + 2 * b) / 2 : ℂ).re < 0 := by
    have : (-(1 + 2 * b) / 2 : ℂ) = ((-1 / 2 : ℝ) : ℂ) * (1 + 2 * b) := by push_cast; ring
    rw [this, re_ofReal_mul]; linarith
  rw [integrable_law_iff isDensity_phi]
  simp_rw [phi_smul_cexp]
  exact (integrable_cexp_quadratic' hb' c d).const_mul _

/-! ### Algebra on the unit circle -/

theorem s_ne (hs : 0 < s.re) : s ≠ 0 := fun h => by simp [h] at hs

theorem unit_inv (h1 : ‖s‖ = 1) : s⁻¹ = (starRingEnd ℂ) s := by
  rw [inv_def, normSq_eq_norm_sq, h1]; simp

theorem unit_quad (hs : 0 < s.re) (h1 : ‖s‖ = 1) : s ^ 2 + 1 = s * (2 * s.re : ℝ) := by
  have h0 := s_ne hs
  have h2 : s + s⁻¹ = ((2 * s.re : ℝ) : ℂ) := by rw [unit_inv h1, add_conj]
  rw [← h2, mul_add, mul_inv_cancel₀ h0]; ring

/-- `K_s * φ`. -/
theorem smooth_eq (hs : 0 < s.re) (x : ℝ) : smooth (K s) phi x =
    csqrt (s / (1 + s)) * cexp (-(x : ℂ) ^ 2 / (2 * (1 + s))) := by
  have h0 := s_ne hs
  have h1 := one_add_ne hs
  have hb : (1 + 2 * (1 / (2 * s)) : ℂ) = 1 + s⁻¹ := by field_simp
  have := gauss_int (b := 1 / (2 * s)) (by rw [hb]; have := inv_re_pos hs; simp only [add_re, one_re]; linarith)
    (x / s) (-(x : ℂ) ^ 2 / (2 * s))
  rw [hb] at this
  rw [smooth]
  have e : ∀ y : ℝ, K s (x - y) = cexp (-(1 / (2 * s)) * (y : ℂ) ^ 2 + x / s * y + -(x : ℂ) ^ 2 / (2 * s)) :=
    fun y => by rw [K]; congr 1; push_cast; field_simp; ring
  simp_rw [e]; rw [this]
  have h2 : 1 + s⁻¹ = (1 + s) / s := by field_simp; ring
  rw [h2, inv_div]; congr 2
  field_simp; ring

/-- The normalized kernel `w(x,y) = K_s(x-y)/(K_s*φ)(x)`. -/
def ww (s : ℂ) (x y : ℝ) : ℂ := K s (x - y) / smooth (K s) phi x

theorem smooth_ne (hs : 0 < s.re) (x : ℝ) : smooth (K s) phi x ≠ 0 := by
  rw [smooth_eq hs]
  exact mul_ne_zero (csqrt_ne (div_ne_zero (s_ne hs) (one_add_ne hs))) (Complex.exp_ne_zero _)

theorem measurable_ww (s : ℂ) : Measurable (Function.uncurry (ww s)) := by
  have h1 := measurable_smooth isDensity_phi (continuous_K s).measurable
  have h2 := (continuous_K s).measurable
  unfold ww; simp only [Function.uncurry_def]; fun_prop

/-- `∫ w(x,y)² φ(y) dy`. -/
theorem int_ww_sq_y (hs : 0 < s.re) (x : ℝ) : ∫ y, ww s x y ^ 2 ∂law phi =
    csqrt (s / (2 + s)) * ((1 + s) / s) * cexp (-(-1 / ((1 + s) * (2 + s))) * (x : ℂ) ^ 2 + 0 * x + 0) := by
  have h0 := s_ne hs
  have h1 := one_add_ne hs
  have h2 : (2 + s) ≠ 0 := fun h => by have := congrArg re h; simp at this; linarith
  have hb : (1 + 2 * (1 / s) : ℂ) = 1 + 2 * s⁻¹ := by rw [one_div]
  have hbp : 0 < (1 + 2 * (1 / s) : ℂ).re := by
    rw [hb]; have := inv_re_pos hs
    have e : (2 * s⁻¹ : ℂ) = ((2 : ℝ) : ℂ) * s⁻¹ := by push_cast; rfl
    rw [add_re, one_re, e, re_ofReal_mul]; linarith
  have key := gauss_int hbp (2 * x / s) (-(x : ℂ) ^ 2 / s)
  have e : ∀ y : ℝ, ww s x y ^ 2 = (smooth (K s) phi x ^ 2)⁻¹ *
      cexp (-(1 / s) * (y : ℂ) ^ 2 + 2 * x / s * y + -(x : ℂ) ^ 2 / s) := fun y => by
    rw [ww, div_pow, K, ← Complex.exp_nat_mul, div_eq_inv_mul]; congr 2
    push_cast; field_simp; ring
  simp_rw [e]; rw [integral_const_mul, key, smooth_eq hs, mul_pow, csqrt_sq, ← Complex.exp_nat_mul]
  have e1 : (1 + 2 * (1 / s))⁻¹ = s / (2 + s) := by
    have : 1 + 2 * (1 / s) = (2 + s) / s := by field_simp; ring
    rw [this, inv_div]
  rw [e1, mul_inv, ← Complex.exp_neg]
  have e2 : (s / (1 + s))⁻¹ = (1 + s) / s := inv_div _ _
  rw [e2]
  calc _ = csqrt (s / (2 + s)) * ((1 + s) / s) *
        (cexp (-((2 : ℕ) * (-(x : ℂ) ^ 2 / (2 * (1 + s))))) *
          cexp (-(x : ℂ) ^ 2 / s + (2 * x / s) ^ 2 / (2 * (1 + 2 * (1 / s))))) := by ring
    _ = _ := by
        rw [← Complex.exp_add]; congr 2
        have e3 : (1 + 2 * (1 / s)) = (2 + s) / s := by field_simp; ring
        rw [e3]; push_cast; field_simp; ring

theorem re_inv_half (hs : 0 < s.re) (h1 : ‖s‖ = 1) : ((1 + s)⁻¹).re = 1 / 2 := (re_one_add_inv hs).2 h1

theorem denom_re (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    0 < (1 + 2 * (-1 / ((1 + s) * (2 + s))) : ℂ).re := by
  have h2 := one_add_ne hs
  have h3 : (2 + s) ≠ 0 := fun h => by have := congrArg re h; simp at this; linarith
  have e : (1 + 2 * (-1 / ((1 + s) * (2 + s))) : ℂ) =
      1 - ((2 : ℝ) : ℂ) * (1 + s)⁻¹ + ((2 : ℝ) : ℂ) * (2 + s)⁻¹ := by push_cast; field_simp; ring
  have h4 : 0 < ((2 + s)⁻¹).re := inv_re_pos (by simp; linarith)
  rw [e, add_re, sub_re, one_re, re_ofReal_mul, re_ofReal_mul, re_inv_half hs h1]; linarith

/-- `E w² = (1 + s⁻¹) √((1+s)/(3+s))`. -/
theorem int_ww_sq (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ x, (∫ y, ww s x y ^ 2 ∂law phi) ∂law phi = (1 + s⁻¹) * csqrt ((1 + s) / (3 + s)) := by
  have h0 := s_ne hs
  have h2 := one_add_ne hs
  have h3 : (2 + s) ≠ 0 := fun h => by have := congrArg re h; simp at this; linarith
  have h4 : (3 + s) ≠ 0 := fun h => by have := congrArg re h; simp at this; linarith
  have hd := denom_re hs h1
  simp_rw [int_ww_sq_y hs]
  rw [integral_const_mul, gauss_int hd]
  have a1 : 0 < (s / (2 + s)).re := by
    have : s / (2 + s) = (1 + ((2 : ℝ) : ℂ) * s⁻¹)⁻¹ := by
      have : 1 + ((2 : ℝ) : ℂ) * s⁻¹ = (2 + s) / s := by push_cast; field_simp; ring
      rw [this, inv_div]
    rw [this]; refine inv_re_pos ?_
    rw [add_re, one_re, re_ofReal_mul]; have := inv_re_pos hs; linarith
  have e : (1 + s) / (3 + s) = s / (2 + s) * (1 + 2 * (-1 / ((1 + s) * (2 + s))))⁻¹ := by
    have : (1 + 2 * (-1 / ((1 + s) * (2 + s))) : ℂ) = s * (3 + s) / ((1 + s) * (2 + s)) := by
      field_simp; ring
    rw [this]; field_simp
  rw [e, csqrt_mul a1 (inv_re_pos hd)]
  have e2 : (1 + s) / s = 1 + s⁻¹ := by field_simp; ring
  rw [e2]; simp; ring

/-- `m(y) = ∫ φ(x) w(x,y) dx` is real. -/
theorem int_ww_x (hs : 0 < s.re) (h1 : ‖s‖ = 1) (y : ℝ) : ∫ x, ww s x y ∂law phi =
    ((√((2 + 2 * s.re) / (1 + 2 * s.re)) * Real.exp (-y ^ 2 / (2 * (1 + 2 * s.re))) : ℝ) : ℂ) := by
  have h0 := s_ne hs
  have h2 := one_add_ne hs
  have hq := unit_quad hs h1
  set c := s.re with hc
  have hcp : 0 < 1 + 2 * c := by linarith
  have hcc : ((1 + 2 * c : ℝ) : ℂ) ≠ 0 := by exact_mod_cast hcp.ne'
  have hb : (1 + 2 * (1 / (2 * s * (1 + s))) : ℂ) = ((1 + 2 * c : ℝ) : ℂ) / (1 + s) := by
    have : (1 + 2 * (1 / (2 * s * (1 + s))) : ℂ) = (s ^ 2 + 1 + s) / (s * (1 + s)) := by
      field_simp; ring
    rw [this, hq]; push_cast; field_simp; ring
  have hbp : 0 < (1 + 2 * (1 / (2 * s * (1 + s))) : ℂ).re := by
    rw [hb, div_eq_mul_inv, re_ofReal_mul, re_inv_half hs h1]; positivity
  have key := gauss_int hbp (y / s) (-(y : ℂ) ^ 2 / (2 * s))
  have e : ∀ x : ℝ, ww s x y = (csqrt (s / (1 + s)))⁻¹ *
      cexp (-(1 / (2 * s * (1 + s))) * (x : ℂ) ^ 2 + y / s * x + -(y : ℂ) ^ 2 / (2 * s)) := fun x => by
    rw [ww, smooth_eq hs, K, div_eq_mul_inv, mul_inv, ← Complex.exp_neg, mul_left_comm, ← Complex.exp_add]
    congr 2; push_cast; field_simp; ring
  simp_rw [e]; rw [integral_const_mul, key, hb, inv_div]
  have hr : csqrt ((1 + s) / ((1 + 2 * c : ℝ) : ℂ)) =
      ((√((2 + 2 * c) / (1 + 2 * c)) : ℝ) : ℂ) * csqrt (s / (1 + s)) := by
    rw [← csqrt_real_mul (by positivity)]; congr 1
    have h5 : (1 + s) ^ 2 = s * ((2 + 2 * c : ℝ) : ℂ) := by
      have : (1 + s) ^ 2 = s ^ 2 + 1 + 2 * s := by ring
      rw [this, hq]; push_cast; ring
    push_cast at h5 hcc ⊢
    field_simp; linear_combination h5
  have hx : -(y : ℂ) ^ 2 / (2 * s) + (y / s) ^ 2 / (2 * (((1 + 2 * c : ℝ) : ℂ) / (1 + s))) =
      ((-y ^ 2 / (2 * (1 + 2 * c)) : ℝ) : ℂ) := by
    have h7 : 1 + s = s * ((1 + 2 * c : ℝ) : ℂ) - s ^ 2 := by
      push_cast at hq ⊢; linear_combination hq
    have h8 : (y / s : ℂ) ^ 2 / (2 * (((1 + 2 * c : ℝ) : ℂ) / (1 + s))) =
        (y / s : ℂ) ^ 2 * (1 + s) / (2 * ((1 + 2 * c : ℝ) : ℂ)) := by field_simp
    have h9 : ((-y ^ 2 / (2 * (1 + 2 * c)) : ℝ) : ℂ) =
        -(y : ℂ) ^ 2 / (2 * ((1 + 2 * c : ℝ) : ℂ)) := by push_cast; rfl
    rw [h8, h9, h7]
    generalize ((1 + 2 * c : ℝ) : ℂ) = C at hcc
    field_simp; ring
  rw [hr, hx, ofReal_mul, ofReal_exp]
  have h6 := csqrt_ne (div_ne_zero h0 h2)
  field_simp

/-- The mean of `Re w` over `x`. -/
def mbar (c y : ℝ) : ℝ := √((2 + 2 * c) / (1 + 2 * c)) * Real.exp (-y ^ 2 / (2 * (1 + 2 * c)))

theorem int_mbar_sq {c : ℝ} (hc : 0 < c) :
    ∫ y, mbar c y ^ 2 ∂law phi = 2 * (1 + c) / √((1 + 2 * c) * (3 + 2 * c)) := by
  have e : ∀ y : ℝ, ((mbar c y ^ 2 : ℝ) : ℂ) = (((2 + 2 * c) / (1 + 2 * c) : ℝ) : ℂ) *
      cexp (-((1 / (1 + 2 * c) : ℝ) : ℂ) * (y : ℂ) ^ 2 + 0 * y + 0) := fun y => by
    rw [mbar, mul_pow, Real.sq_sqrt (by positivity), ← Real.exp_nat_mul, ofReal_mul, ofReal_exp]
    congr 2; push_cast; field_simp; ring
  have hb : (1 + 2 * ((1 / (1 + 2 * c) : ℝ) : ℂ)) = (((3 + 2 * c) / (1 + 2 * c) : ℝ) : ℂ) := by
    rw [← ofReal_ofNat, ← ofReal_mul, ← ofReal_one, ← ofReal_add]; congr 1; field_simp; ring
  have key := gauss_int (b := ((1 / (1 + 2 * c) : ℝ) : ℂ)) (by rw [hb, ofReal_re]; positivity) 0 0
  have h : ((∫ y, mbar c y ^ 2 ∂law phi : ℝ) : ℂ) =
      ((2 * (1 + c) / √((1 + 2 * c) * (3 + 2 * c)) : ℝ) : ℂ) := by
    rw [← integral_complex_ofReal]; simp_rw [e]
    rw [integral_const_mul, key, hb, ← ofReal_inv, csqrt_real (by positivity)]
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, add_zero,
      Complex.exp_zero, mul_one]
    rw [← ofReal_mul]; congr 1
    have p1 : 0 < 1 + 2 * c := by positivity
    have p2 : 0 < 3 + 2 * c := by positivity
    rw [inv_div, Real.sqrt_div p1.le, Real.sqrt_mul p1.le]
    have q1 := Real.sq_sqrt p1.le
    have q2 := Real.sqrt_pos.2 p1
    have q3 := Real.sqrt_pos.2 p2
    rw [div_mul_div_comm, div_eq_div_iff (by positivity) (by positivity)]
    linear_combination (2 + 2 * c) * √(3 + 2 * c) * q1
  exact_mod_cast h

/-! ### The integral of the squared influence function -/

theorem linK_known (hs : 0 < s.re) : LinK fun x y => K s (x - y) - smooth (K s) phi x := (decay_K hs).linK

theorem re_ww (hs : 0 < s.re) (x y : ℝ) :
    ((K s (x - y) - smooth (K s) phi x) / smooth (K s) phi x).re = (ww s x y).re - 1 := by
  rw [sub_div, div_self (smooth_ne hs x), sub_re, one_re]; rfl

/-- `Re w` is square integrable. -/
theorem memLp_ww (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    MemLp (fun p : ℝ × ℝ => (ww s p.1 p.2).re) 2 ((law phi).prod (law phi)) := by
  have hP := prob_phi
  have h := (linK_known hs).sq_int (amp_smooth hs h1)
  simp_rw [re_ww hs] at h
  have mw : Measurable fun p : ℝ × ℝ => (ww s p.1 p.2).re := (measurable_ww s).re
  have := ((memLp_two_iff_integrable_sq (mw.sub_const 1).aestronglyMeasurable).2 h).add
    (memLp_const (1 : ℝ))
  refine this.ae_eq (ae_of_all _ fun p => ?_)
  simp

theorem int_ww_slice (hs : 0 < s.re) (x : ℝ) : Integrable (ww s x) (law phi) := by
  have hP := prob_phi
  refine Integrable.div_const ?_ _
  exact (integrable_const (1 : ℝ)).mono' (by fun_prop : Continuous _).aestronglyMeasurable
    (ae_of_all _ fun y => norm_K_le hs _)

theorem int_ww_slice_x (hs : 0 < s.re) (h1 : ‖s‖ = 1) (y : ℝ) :
    Integrable (fun x => ww s x y) (law phi) := by
  by_contra h
  have := int_ww_x hs h1 y
  rw [integral_undef h] at this
  have h2 : (0 : ℝ) < √((2 + 2 * s.re) / (1 + 2 * s.re)) * Real.exp (-y ^ 2 / (2 * (1 + 2 * s.re))) := by
    positivity
  exact h2.ne (by exact_mod_cast this)

theorem re_ww_x (hs : 0 < s.re) (h1 : ‖s‖ = 1) (y : ℝ) : ∫ x, (ww s x y).re ∂law phi = mbar s.re y := by
  have := integral_re (int_ww_slice_x hs h1 y)
  simp only [RCLike.re_eq_complex_re] at this
  rw [this, int_ww_x hs h1, ofReal_re]; rfl

/-- The influence function for known width. -/
def etaK (s : ℂ) (x y : ℝ) : ℝ := (ww s x y).re - mbar s.re y

theorem infl_known (hs : 0 < s.re) (h1 : ‖s‖ = 1) (x y : ℝ) :
    infl (fun x y => K s (x - y) - smooth (K s) phi x) (smooth (K s) phi) x y = etaK s x y := by
  have hP := prob_phi
  simp only [infl, re_ww hs]
  have hi : Integrable (fun x' => (ww s x' y).re) (law phi) := (int_ww_slice_x hs h1 y).re
  rw [integral_sub hi (integrable_const _), re_ww_x hs h1, etaK]
  simp

/-- `E |w|² = γ²`. -/
theorem int_norm_ww (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    Integrable (fun x => ∫ y, ‖ww s x y‖ ^ 2 ∂law phi) (law phi) ∧
    ∫ x, (∫ y, ‖ww s x y‖ ^ 2 ∂law phi) ∂law phi = gammaSq s := by
  have hp := nsq_smooth_pos hs
  obtain ⟨hi, he⟩ := integrable_translate_sq isDensity_phi (continuous_K s).measurable (memLp_K hs)
  have e : ∀ x, phi x • ∫ y, ‖ww s x y‖ ^ 2 ∂law phi =
      (nsq (smooth (K s) phi))⁻¹ * ∫ y, ‖K s (x - y)‖ ^ 2 ∂law phi := fun x => by
    have h0 := norm_pos_iff.2 (smooth_ne hs x)
    simp only [ww, norm_div, div_pow]
    rw [integral_div, smul_eq_mul, ← norm_smooth_unit hs h1 x]; field_simp
  constructor
  · rw [integrable_law_iff isDensity_phi]; simp_rw [e]; exact hi.const_mul _
  · rw [integral_law isDensity_phi]; simp_rw [e]
    rw [integral_const_mul, he, ← gammaSq_eq hs h1]; ring

theorem re_sq (z : ℂ) : z.re ^ 2 = 1 / 2 * ‖z‖ ^ 2 + 1 / 2 * (z ^ 2).re := by
  rw [← normSq_eq_norm_sq, normSq_apply, sq z, mul_re]; ring

theorem int_re_ww_sq (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ x, (∫ y, (ww s x y).re ^ 2 ∂law phi) ∂law phi =
      gammaSq s / 2 + ((1 + s⁻¹) * csqrt ((1 + s) / (3 + s))).re / 2 := by
  have hP := prob_phi
  have hbd : ∀ x y, ‖ww s x y‖ ≤ ‖smooth (K s) phi x‖⁻¹ := fun x y => by
    rw [ww, norm_div, div_eq_mul_inv]; exact mul_le_of_le_one_left (by positivity) (norm_K_le hs _)
  have mx : ∀ x, Continuous (ww s x) := fun x => by unfold ww; fun_prop
  have i1 : ∀ x, Integrable (fun y => ‖ww s x y‖ ^ 2) (law phi) := fun x =>
    (integrable_const ((‖smooth (K s) phi x‖⁻¹) ^ 2)).mono' (by have := mx x; fun_prop :
      Continuous _).aestronglyMeasurable (ae_of_all _ fun y => by
        rw [Real.norm_of_nonneg (by positivity)]; exact pow_le_pow_left₀ (norm_nonneg _) (hbd x y) 2)
  have i2 : ∀ x, Integrable (fun y => ww s x y ^ 2) (law phi) := fun x =>
    (i1 x).mono' (by have := mx x; fun_prop : Continuous _).aestronglyMeasurable
      (ae_of_all _ fun y => by rw [norm_pow])
  have e : ∀ x, ∫ y, (ww s x y).re ^ 2 ∂law phi = 1 / 2 * (∫ y, ‖ww s x y‖ ^ 2 ∂law phi) +
      1 / 2 * (∫ y, ww s x y ^ 2 ∂law phi).re := fun x => by
    simp_rw [re_sq]
    have i2r : Integrable (fun y => (ww s x y ^ 2).re) (law phi) := (i2 x).re
    rw [integral_add ((i1 x).const_mul _) (i2r.const_mul _), integral_const_mul,
      integral_const_mul]
    congr 2; exact integral_re (i2 x)
  have i3 : Integrable (fun x => ∫ y, ww s x y ^ 2 ∂law phi) (law phi) := by
    simp_rw [int_ww_sq_y hs]
    exact (gauss_int_integrable (denom_re hs h1) 0 0).const_mul _
  simp_rw [e]
  have i3r : Integrable (fun x => (∫ y, ww s x y ^ 2 ∂law phi).re) (law phi) := i3.re
  rw [integral_add ((int_norm_ww hs h1).1.const_mul _) (i3r.const_mul _), integral_const_mul,
    integral_const_mul, (int_norm_ww hs h1).2]
  have := integral_re i3
  simp only [RCLike.re_eq_complex_re] at this
  rw [this, int_ww_sq hs h1]; ring

theorem measurable_mbar (c : ℝ) : Measurable (mbar c) := by unfold mbar; fun_prop

theorem mbar_nonneg (c y : ℝ) : 0 ≤ mbar c y := by unfold mbar; positivity

theorem mbar_le {c : ℝ} (hc : 0 < c) (y : ℝ) : mbar c y ≤ √((2 + 2 * c) / (1 + 2 * c)) := by
  refine mul_le_of_le_one_right (Real.sqrt_nonneg _) (Real.exp_le_one_iff.2 ?_)
  rw [neg_div]; have : 0 ≤ y ^ 2 / (2 * (1 + 2 * c)) := by positivity
  linarith

theorem memLp_mbar {c : ℝ} (hc : 0 < c) : MemLp (mbar c) 2 (law phi) := by
  have hP := prob_phi
  exact MemLp.of_bound (measurable_mbar c).aestronglyMeasurable _ (ae_of_all _ fun y => by
    rw [Real.norm_of_nonneg (mbar_nonneg c y)]; exact mbar_le hc y)

/-- `∬ η² φ φ = E (Re w)² - E m(Y)²`. -/
theorem int_etaK_sq (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    ∫ x, (∫ y, etaK s x y ^ 2 ∂law phi) ∂law phi =
      gammaSq s / 2 + ((1 + s⁻¹) * csqrt ((1 + s) / (3 + s))).re / 2 -
        2 * (1 + s.re) / √((1 + 2 * s.re) * (3 + 2 * s.re)) := by
  have hP := prob_phi
  have hW := memLp_ww hs h1
  have hM : MemLp (fun p : ℝ × ℝ => mbar s.re p.2) 2 ((law phi).prod (law phi)) :=
    (memLp_mbar hs).comp_measurePreserving measurePreserving_snd
  have j1 := hW.integrable_sq
  have j2 := hM.integrable_sq
  have j3 : Integrable (fun p : ℝ × ℝ => (ww s p.1 p.2).re * mbar s.re p.2)
      ((law phi).prod (law phi)) := hW.integrable_mul hM
  have e : ∀ p : ℝ × ℝ, etaK s p.1 p.2 ^ 2 = (ww s p.1 p.2).re ^ 2 +
      -2 * ((ww s p.1 p.2).re * mbar s.re p.2) + mbar s.re p.2 ^ 2 := fun p => by rw [etaK]; ring
  have j0 : Integrable (fun p : ℝ × ℝ => etaK s p.1 p.2 ^ 2) ((law phi).prod (law phi)) := by
    simp_rw [e]; exact (j1.add (j3.const_mul _)).add j2
  rw [← integral_prod _ j0]; simp_rw [e]
  rw [integral_add3 j1 (j3.const_mul _) j2, integral_const_mul, integral_prod _ j1,
    int_re_ww_sq hs h1, integral_prod_symm _ j3, integral_prod_symm _ j2]
  have e2 : ∀ y, ∫ x, (ww s x y).re * mbar s.re y ∂law phi = mbar s.re y ^ 2 := fun y => by
    rw [integral_mul_const, re_ww_x hs h1]; ring
  simp only [e2]
  simp only [integral_const, probReal_univ, one_smul]
  rw [int_mbar_sq hs]; ring

/-- The constant of Theorem 3 for known width. -/
def Cknown (s : ℂ) : ℝ := 1 / 2 * (gammaSq s / 2 +
  1 / 2 * ((1 + (starRingEnd ℂ) s) * csqrt ((1 + s) / (3 + s))).re -
  2 * (1 + s.re) / √((1 + 2 * s.re) * (3 + 2 * s.re)))

/-- **Theorem 3, known width.** At the Gaussian, `n · 2 E H² → 2 C(θ)`. -/
theorem theorem3_known (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (phat s (n := n)) phi) atTop
      (𝓝 (ENNReal.ofReal (2 * Cknown s))) := by
  have h0 : Dir (fun _ => 0) 0 := ⟨measurable_const, fun x => by simp, by simp⟩
  have h := limit_known (β := 0) hs h1 h0
  have e : ∀ n : ℕ, pert (fun _ => 0) (0 / √n) = phi := fun n => by ext x; simp [pert]
  simp_rw [e] at h
  convert h using 3
  rw [limitRisk]
  simp_rw [infl_known hs h1]
  rw [int_etaK_sq hs h1, Cknown, unit_inv h1]; ring

end SquaredKernel
