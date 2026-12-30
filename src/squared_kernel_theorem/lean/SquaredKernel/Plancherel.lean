import SquaredKernel.Normalize

/-! # Plancherel's theorem for functions in `L¹ ∩ L²`, and the Fourier transform of a smoothing -/

open MeasureTheory Complex FourierTransform
open scoped ENNReal NNReal SchwartzMap ContDiff

noncomputable section
namespace SquaredKernel

theorem self_adjoint {a b : ℝ → ℂ} (ha : Integrable a) (hb : Integrable b) :
    ∫ x, 𝓕 a x • b x = ∫ x, a x • 𝓕 b x := by
  have := VectorFourier.integral_fourierIntegral_smul_eq_flip (e := Real.fourierChar)
    (L := innerₗ ℝ) (μ := volume) (ν := volume) Real.continuous_fourierChar continuous_inner ha hb
  rw [flip_innerₗ] at this
  exact this

/-- The `L²` Fourier transform of an integrable function is given by the Fourier integral. -/
theorem fourier_toLp_ae {g : ℝ → ℂ} (h1 : Integrable g) (h2 : MemLp g 2) :
    (𝓕 (h2.toLp g) : Lp ℂ 2 (volume : Measure ℝ)) =ᵐ[volume] 𝓕 g := by
  have hc : Continuous (𝓕 g) := VectorFourier.fourierIntegral_continuous
    Real.continuous_fourierChar continuous_inner h1
  refine ae_eq_of_integral_contDiff_smul_eq
    ((Lp.memLp _).locallyIntegrable (by norm_num)) hc.locallyIntegrable fun w hw hcw => ?_
  have hw' : HasCompactSupport fun x => (w x : ℂ) := hcw.comp_left (g := ((↑) : ℝ → ℂ)) rfl
  let W : 𝓢(ℝ, ℂ) := hw'.toSchwartzMap (Complex.ofRealCLM.contDiff.comp hw)
  have hW : ∀ x, W x = (w x : ℂ) := fun x => rfl
  have e := congrArg (fun T : 𝓢'(ℝ, ℂ) => T W) (Lp.fourier_toTemperedDistribution_eq (h2.toLp g))
  simp only [TemperedDistribution.fourier_apply, Lp.toTemperedDistribution_apply] at e
  have e1 : ∫ x, w x • (𝓕 (h2.toLp g) : Lp ℂ 2 (volume : Measure ℝ)) x =
      ∫ x, W x • (𝓕 (h2.toLp g) : Lp ℂ 2 (volume : Measure ℝ)) x := by
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    simp [hW]
  have e2 : ∫ x, w x • 𝓕 g x = ∫ x, W x • 𝓕 g x := by
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    simp [hW]
  rw [e1, e2, ← e, ← self_adjoint W.integrable h1]
  refine integral_congr_ae ?_
  filter_upwards [h2.coeFn_toLp] with x hx
  rw [hx, SchwartzMap.fourier_coe]

theorem norm_toLp_sq {g : ℝ → ℂ} (h2 : MemLp g 2) : ‖h2.toLp g‖ ^ 2 = nsq g := by
  have : ‖h2.toLp g‖ ^ 2 = (inner ℂ (h2.toLp g) (h2.toLp g)).re := by
    rw [inner_self_eq_norm_sq_to_K]; norm_cast
  rw [this, L2.inner_def, nsq, ← RCLike.re_eq_complex_re, ← integral_re (L2.integrable_inner _ _)]
  refine integral_congr_ae ?_
  filter_upwards [h2.coeFn_toLp] with x hx
  rw [hx, inner_self_eq_norm_sq_to_K]; norm_cast

/-- **Plancherel** for functions in `L¹ ∩ L²`. -/
theorem plancherel {g : ℝ → ℂ} (h1 : Integrable g) (h2 : MemLp g 2) :
    MemLp (𝓕 g) 2 ∧ nsq (𝓕 g) = nsq g := by
  have hae := fourier_toLp_ae h1 h2
  have hm : MemLp (𝓕 g) 2 := (memLp_congr_ae hae).1 (Lp.memLp _)
  refine ⟨hm, ?_⟩
  have : hm.toLp (𝓕 g) = 𝓕 (h2.toLp g) := by
    apply Lp.ext; exact hm.coeFn_toLp.trans hae.symm
  rw [← norm_toLp_sq hm, ← norm_toLp_sq h2, this, Lp.norm_fourier_eq]

end SquaredKernel
