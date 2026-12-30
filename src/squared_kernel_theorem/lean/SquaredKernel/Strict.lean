import SquaredKernel.ConstV

/-! # At the Gaussian the fitted normal density is strictly better, for every phase -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ}

theorem continuous_etaV (hs : 0 < s.re) : Continuous fun p : ℝ × ℝ => etaV s p.1 p.2 := by
  have h1 : Continuous (smooth (K s) phi) := by
    have : smooth (K s) phi = fun x : ℝ =>
      csqrt (s / (1 + s)) * cexp (-(x : ℂ) ^ 2 / (2 * (1 + s))) := by ext x; exact smooth_eq hs x
    rw [this]; fun_prop
  have h2 : Continuous fun p : ℝ × ℝ => ww s p.1 p.2 := by
    unfold ww
    exact (by fun_prop : Continuous fun p : ℝ × ℝ => K s (p.1 - p.2)).div (h1.comp continuous_fst)
      fun p => smooth_ne hs p.1
  have h3 : Continuous (mbar s.re) := by unfold mbar; fun_prop
  unfold etaV etaK
  fun_prop

theorem etaFit_memLp : MemLp (fun p : ℝ × ℝ => etaFit p.1 p.2) 2 ((law phi).prod (law phi)) := by
  have hP := prob_phi
  exact (memLp_two_iff_integrable_sq infl_etaFit.meas.aestronglyMeasurable).2 infl_etaFit.sq

/-- The two influence functions differ. -/
theorem etaV_ne_etaFit (hs : 0 < s.re) :
    0 < ∫ p : ℝ × ℝ, (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2 ∂(law phi).prod (law phi) ∨
    ¬ Integrable (fun p : ℝ × ℝ => (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2) ((law phi).prod (law phi)) := by
  have hP := prob_phi
  by_cases hi : Integrable (fun p : ℝ × ℝ => (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2)
      ((law phi).prod (law phi))
  swap
  · exact Or.inr hi
  left
  refine lt_of_le_of_ne (integral_nonneg fun p => sq_nonneg _) fun h0 => ?_
  have h1 := (integral_eq_zero_iff_of_nonneg (fun p => sq_nonneg _) hi).1 h0.symm
  have hac : (volume : Measure ℝ) ≪ law phi :=
    withDensity_absolutelyContinuous' measurable_phi.ennreal_ofReal.aemeasurable
      (ae_of_all _ fun x => (ENNReal.ofReal_pos.2 (phi_pos x)).ne')
  have h2 := (hac.prod hac).ae_le h1
  have hF : Continuous fun p : ℝ × ℝ => etaFit p.1 p.2 := by unfold etaFit; fun_prop
  have h3 : (fun p : ℝ × ℝ => (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2) = fun _ => 0 :=
    Continuous.ae_eq_iff_eq (μ := (volume : Measure ℝ).prod volume)
      (((continuous_etaV hs).sub hF).pow 2) continuous_const |>.1 h2
  -- at `x = 1` one side is bounded in `y`, the other is `y/2`
  set A := ‖smooth (K s) phi 1‖⁻¹ + √((2 + 2 * s.re) / (1 + 2 * s.re))
  have hA : 0 ≤ A := by positivity
  have h4 := congrFun h3 (1, 2 * A + 2)
  have h5 : etaV s 1 (2 * A + 2) = etaFit 1 (2 * A + 2) :=
    sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h4)
  have h6 : etaK s 1 (2 * A + 2) = A + 1 := by
    have : etaV s 1 (2 * A + 2) = etaK s 1 (2 * A + 2) := by rw [etaV]; ring
    rw [← this, h5, etaFit]; ring
  have h7 : etaK s 1 (2 * A + 2) ≤ A := by
    have h8 : (ww s 1 (2 * A + 2)).re ≤ ‖smooth (K s) phi 1‖⁻¹ := by
      refine (re_le_norm _).trans ?_
      rw [ww, norm_div, div_eq_mul_inv]
      exact mul_le_of_le_one_left (by positivity) (norm_K_le hs _)
    have h9 := mbar_nonneg s.re (2 * A + 2)
    have h10 : 0 ≤ √((2 + 2 * s.re) / (1 + 2 * s.re)) := Real.sqrt_nonneg _
    rw [etaK]; simp only [A] at h8 h9 ⊢; linarith
  linarith

/-- At the Gaussian the fitted normal density is strictly better for every phase: `C̃(θ) > 1/4`. -/
theorem quarter_lt_Cest (hs : 0 < s.re) (h1 : ‖s‖ = 1) : 1 / 4 < Cest s := by
  have hP := prob_phi
  have hV := memLp_etaV hs h1
  have hF := etaFit_memLp
  have hpos := (etaV_ne_etaFit hs).resolve_right fun h => h (hV.sub hF).integrable_sq
  have iVF : Integrable (fun p : ℝ × ℝ => etaV s p.1 p.2 * etaFit p.1 p.2) ((law phi).prod (law phi)) :=
    hV.integrable_mul hF
  have e : ∀ p : ℝ × ℝ, (etaV s p.1 p.2 - etaFit p.1 p.2) ^ 2 = etaV s p.1 p.2 ^ 2 +
    -2 * (etaV s p.1 p.2 * etaFit p.1 p.2) + etaFit p.1 p.2 ^ 2 := fun p => by ring
  simp_rw [e] at hpos
  rw [integral_add3 hV.integrable_sq (iVF.const_mul _) hF.integrable_sq, integral_const_mul,
    int_etaV_sq hs h1, pair_etaV_etaFit hs h1, int_etaFit_sq] at hpos
  linarith

end SquaredKernel
