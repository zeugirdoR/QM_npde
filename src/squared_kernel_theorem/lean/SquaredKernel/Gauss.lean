import SquaredKernel.Normalize

/-! # Lemma 1: smoothing and squaring cancel at the Gaussian -/

open MeasureTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {s : ℂ}

theorem phi_eq : phi = ProbabilityTheory.gaussianPDFReal 0 1 := by
  ext x; simp [phi, ProbabilityTheory.gaussianPDFReal]

theorem isDensity_phi : IsDensity phi := by
  rw [phi_eq]
  exact ⟨ProbabilityTheory.measurable_gaussianPDFReal 0 1,
    ProbabilityTheory.gaussianPDFReal_nonneg 0 1,
    ProbabilityTheory.integral_gaussianPDFReal_eq_one 0 one_ne_zero⟩

theorem law_phi' : law phi = ProbabilityTheory.gaussianReal 0 1 := by
  rw [ProbabilityTheory.gaussianReal_of_var_ne_zero _ one_ne_zero, law, phi_eq]; rfl

theorem phi_pos (x : ℝ) : 0 < phi x := by unfold phi; positivity

@[fun_prop] theorem continuous_K (s : ℂ) : Continuous (K s) := by unfold K; fun_prop

theorem norm_K_sq (s : ℂ) (u : ℝ) : ‖K s u‖ ^ 2 = Real.exp (-(s⁻¹).re * u ^ 2) := by
  have h : (-(u : ℂ) ^ 2 / (2 * s)).re = -(s⁻¹).re * u ^ 2 / 2 := by
    have : -(u : ℂ) ^ 2 / (2 * s) = ((-u ^ 2 / 2 : ℝ) : ℂ) * s⁻¹ := by push_cast; ring
    rw [this, re_ofReal_mul]; ring
  rw [K, norm_exp, h, ← Real.exp_nat_mul]; congr 1; push_cast; ring

theorem inv_re_pos (hs : 0 < s.re) : 0 < (s⁻¹).re := by
  rw [inv_re]; exact div_pos hs (normSq_pos.2 fun h => by simp [h] at hs)

theorem norm_K_le (hs : 0 < s.re) (u : ℝ) : ‖K s u‖ ≤ 1 := by
  have h := norm_K_sq s u
  have : Real.exp (-(s⁻¹).re * u ^ 2) ≤ 1 :=
    Real.exp_le_one_iff.2 (by nlinarith [inv_re_pos hs, sq_nonneg u])
  nlinarith [norm_nonneg (K s u)]

theorem memLp_K (hs : 0 < s.re) : MemLp (K s) 2 := by
  rw [memLp_two_iff_integrable_sq_norm (continuous_K s).aestronglyMeasurable]
  simp_rw [norm_K_sq]
  exact integrable_exp_neg_mul_sq (inv_re_pos hs)

theorem nsq_K (s : ℂ) : nsq (K s) = √(Real.pi / (s⁻¹).re) := by
  simp_rw [nsq, norm_K_sq]; exact integral_gaussian _

theorem one_add_ne (hs : 0 < s.re) : 1 + s ≠ 0 := fun h => by
  have := congrArg re h; simp at this; linarith

theorem exponent_split (hs0 : s ≠ 0) (x y : ℂ) : -y ^ 2 / 2 + -(x - y) ^ 2 / (2 * s) =
    -(1 / (2 * s) + 1 / 2) * y ^ 2 + (x / s) * y + -x ^ 2 / (2 * s) := by
  field_simp; ring

theorem exponent_square (hs0 : s ≠ 0) (h1 : 1 + s ≠ 0) (x : ℂ) :
    -x ^ 2 / (2 * s) - (x / s) ^ 2 / (4 * -(1 / (2 * s) + 1 / 2)) = -x ^ 2 / (2 * (1 + s)) := by
  have h3 : (1 / (2 * s) + 1 / 2 : ℂ) = (1 + s) / (2 * s) := by field_simp
  rw [h3]; field_simp; ring

theorem root_arg (hs0 : s ≠ 0) (h1 : 1 + s ≠ 0) (p : ℂ) :
    p / - -(1 / (2 * s) + 1 / 2) = 2 * p * s / (1 + s) := by
  have h3 : (1 / (2 * s) + 1 / 2 : ℂ) = (1 + s) / (2 * s) := by field_simp
  rw [neg_neg, h3]; field_simp

/-- The smoothed Gaussian, `K_s * φ = √(s/(1+s)) exp(-x²/2(1+s))`. -/
theorem smooth_K_phi (hs : 0 < s.re) (x : ℝ) : smooth (K s) phi x =
    ((√(2 * Real.pi))⁻¹ : ℝ) * ((2 * Real.pi * s / (1 + s) : ℂ) ^ (1 / 2 : ℂ) *
      cexp (-(x : ℂ) ^ 2 / (2 * (1 + s)))) := by
  have hs0 : s ≠ 0 := fun h => by simp [h] at hs
  have h1 := one_add_ne hs
  have hb : (-(1 / (2 * s) + 1 / 2) : ℂ).re < 0 := by
    have : (-(1 / (2 * s) + 1 / 2) : ℂ) = ((-1 / 2 : ℝ) : ℂ) * (s⁻¹ + 1) := by
      push_cast; rw [one_div, mul_inv]; ring
    rw [this, re_ofReal_mul]
    have := inv_re_pos hs
    simp only [add_re, one_re]; nlinarith
  rw [smooth, integral_law isDensity_phi]
  have : ∀ y : ℝ, phi y • K s (x - y) = (((√(2 * Real.pi))⁻¹ : ℝ) : ℂ) *
      cexp (-(1 / (2 * s) + 1 / 2) * (y : ℂ) ^ 2 + (x / s) * y + -(x : ℂ) ^ 2 / (2 * s)) := by
    intro y
    rw [phi, K, real_smul, ofReal_mul, ofReal_exp, mul_assoc, ← Complex.exp_add,
      ← exponent_split hs0]
    push_cast; rfl
  simp_rw [this]
  rw [integral_const_mul, integral_cexp_quadratic hb, exponent_square hs0 h1, root_arg hs0 h1]

theorem norm_smooth_sq (hs : 0 < s.re) (x : ℝ) : ‖smooth (K s) phi x‖ ^ 2 =
    ‖s‖ / ‖1 + s‖ * Real.exp (-((1 + s)⁻¹).re * x ^ 2) := by
  have h1 := one_add_ne hs
  have hc : ‖(2 * Real.pi * s / (1 + s) : ℂ) ^ (1 / 2 : ℂ)‖ ^ 2 =
      2 * Real.pi * (‖s‖ / ‖1 + s‖) := by
    rw [← norm_pow, ← cpow_nat_mul]
    have : ((2 : ℕ) : ℂ) * (1 / 2) = 1 := by norm_num
    rw [this, cpow_one]
    simp [abs_of_pos Real.pi_pos]; ring
  have he : ‖cexp (-(x : ℂ) ^ 2 / (2 * (1 + s)))‖ ^ 2 = Real.exp (-((1 + s)⁻¹).re * x ^ 2) :=
    norm_K_sq (1 + s) x
  rw [smooth_K_phi hs, norm_mul, norm_mul, mul_pow, mul_pow, hc, he, norm_real, Real.norm_eq_abs,
    sq_abs, inv_pow, Real.sq_sqrt (by positivity)]
  field_simp

theorem nsq_smooth (hs : 0 < s.re) : nsq (smooth (K s) phi) =
    ‖s‖ / ‖1 + s‖ * √(Real.pi / ((1 + s)⁻¹).re) := by
  simp_rw [nsq, norm_smooth_sq hs]
  rw [integral_const_mul, integral_gaussian]

theorem re_one_add_inv (hs : 0 < s.re) : ((1 + s)⁻¹).re = 1 / 2 ↔ ‖s‖ = 1 := by
  have hp : 0 < normSq (1 + s) := normSq_pos.2 (one_add_ne hs)
  have h1 : normSq (1 + s) = 1 + 2 * s.re + ‖s‖ ^ 2 := by
    rw [← normSq_eq_norm_sq, normSq_apply, normSq_apply]; simp; ring
  rw [inv_re, div_eq_div_iff hp.ne' two_ne_zero, h1]
  simp only [add_re, one_re]
  constructor
  · intro h
    have : ‖s‖ ^ 2 = 1 := by linarith
    nlinarith [norm_nonneg s]
  · intro h; rw [h]; ring

theorem nsq_smooth_pos (hs : 0 < s.re) : 0 < nsq (smooth (K s) phi) := by
  have hs0 : s ≠ 0 := fun h => by simp [h] at hs
  have h2 : 0 < ((1 + s)⁻¹).re := inv_re_pos (by simp; linarith)
  have := Real.pi_pos
  have := norm_pos_iff.2 hs0
  have := norm_pos_iff.2 (one_add_ne hs)
  rw [nsq_smooth hs]; positivity

/-- **Lemma 1.** The normalized square of the smoothed Gaussian is the Gaussian again if and only
if `|s| = 1`. -/
theorem lemma1 (hs : 0 < s.re) :
    (∀ x, ‖smooth (K s) phi x‖ ^ 2 / nsq (smooth (K s) phi) = phi x) ↔ ‖s‖ = 1 := by
  have hs0 : s ≠ 0 := fun h => by simp [h] at hs
  have hr : 0 < ((1 + s)⁻¹).re := inv_re_pos (by simp; linarith)
  have hpi := Real.pi_pos
  have h1 := norm_pos_iff.2 hs0
  have h2 := norm_pos_iff.2 (one_add_ne hs)
  have e : ∀ x, ‖smooth (K s) phi x‖ ^ 2 / nsq (smooth (K s) phi) =
      (√(Real.pi / ((1 + s)⁻¹).re))⁻¹ * Real.exp (-((1 + s)⁻¹).re * x ^ 2) := by
    intro x; rw [norm_smooth_sq hs, nsq_smooth hs]; field_simp
  rw [← re_one_add_inv hs]
  constructor
  · intro h
    have h0 := h 0
    rw [e, phi] at h0
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, Real.exp_zero,
      mul_one, neg_zero, zero_div, inv_inj] at h0
    have := (Real.sqrt_inj (by positivity) (by positivity)).1 h0
    rw [div_eq_iff hr.ne'] at this
    have h5 : Real.pi * (2 * ((1 + s)⁻¹).re) = Real.pi * 1 := by linarith
    linarith [mul_left_cancel₀ hpi.ne' h5]
  · intro h x
    rw [e, h, phi]
    congr 2
    · congr 1; field_simp
    · ring

theorem norm_smooth_unit (hs : 0 < s.re) (h1 : ‖s‖ = 1) (x : ℝ) :
    ‖smooth (K s) phi x‖ ^ 2 / nsq (smooth (K s) phi) = phi x := (lemma1 hs).2 h1 x

/-- `γ² = ‖K_s‖²/‖K_s * φ‖²`. -/
theorem gammaSq_eq (hs : 0 < s.re) (h1 : ‖s‖ = 1) :
    nsq (K s) / nsq (smooth (K s) phi) = gammaSq s := by
  have hpi := Real.pi_pos
  have h2 := norm_pos_iff.2 (one_add_ne hs)
  have hi : (s⁻¹).re = s.re := by rw [inv_re, normSq_eq_norm_sq, h1]; simp
  rw [nsq_K, nsq_smooth hs, (re_one_add_inv hs).2 h1, hi, h1, gammaSq]
  rw [Real.sqrt_div hpi.le, Real.sqrt_div hpi.le, Real.sqrt_mul (by norm_num),
    Real.sqrt_div (by norm_num), Real.sqrt_one]
  have : 0 < √s.re := Real.sqrt_pos.2 hs
  field_simp

/-- `γ² = 2 cos(θ/2) / √(2 cos θ)` for `s = e^{iθ}`. -/
theorem gammaSq_exp {θ : ℝ} (h : |θ| ≤ Real.pi / 2) :
    gammaSq (cexp (θ * I)) = 2 * Real.cos (θ / 2) / √(2 * Real.cos θ) := by
  have hc : 0 ≤ Real.cos (θ / 2) := by
    obtain ⟨h1, h2⟩ := abs_le.1 h
    exact Real.cos_nonneg_of_neg_pi_div_two_le_of_le (by linarith) (by linarith)
  have hn : ‖1 + cexp (θ * I)‖ = 2 * Real.cos (θ / 2) := by
    have : ‖1 + cexp (θ * I)‖ ^ 2 = (2 * Real.cos (θ / 2)) ^ 2 := by
      rw [← normSq_eq_norm_sq, normSq_apply]
      simp only [add_re, one_re, exp_ofReal_mul_I_re, add_im, one_im, exp_ofReal_mul_I_im]
      have h2 := Real.cos_sq (θ / 2)
      rw [show 2 * (θ / 2) = θ by ring] at h2
      nlinarith [Real.sin_sq_add_cos_sq θ]
    exact (pow_left_inj₀ (norm_nonneg _) (by positivity) two_ne_zero).1 this
  rw [gammaSq, hn, exp_ofReal_mul_I_re]

end SquaredKernel
