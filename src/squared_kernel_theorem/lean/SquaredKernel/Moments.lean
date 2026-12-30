import SquaredKernel.Defs

/-! # Laws, moments of averages, and the exact risk of a kernel average -/

open MeasureTheory ProbabilityTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {f : ℝ → ℝ} {n : ℕ}

theorem IsDensity.integrable (hf : IsDensity f) : Integrable f := by
  by_contra h
  have := hf.integral_eq_one
  rw [integral_undef h] at this
  norm_num at this

theorem IsDensity.isProb (hf : IsDensity f) : IsProbabilityMeasure (law f) := ⟨by
  rw [law, withDensity_apply _ .univ, setLIntegral_univ,
    ← ofReal_integral_eq_lintegral_ofReal hf.integrable (ae_of_all _ hf.nonneg),
    hf.integral_eq_one]; simp⟩

theorem lintegral_law (hf : IsDensity f) {g : ℝ → ℝ≥0∞} (hg : Measurable g) :
    ∫⁻ y, g y ∂law f = ∫⁻ y, ENNReal.ofReal (f y) * g y := by
  rw [law, lintegral_withDensity_eq_lintegral_mul _ hf.measurable.ennreal_ofReal hg]; rfl

theorem integral_law {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hf : IsDensity f) (g : ℝ → E) : ∫ y, g y ∂law f = ∫ y, f y • g y := by
  rw [law, integral_withDensity_eq_integral_toReal_smul hf.measurable.ennreal_ofReal
    (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  simp [ENNReal.toReal_ofReal (hf.nonneg _)]

theorem integrable_law_iff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (hf : IsDensity f) (g : ℝ → E) : Integrable g (law f) ↔ Integrable fun y => f y • g y := by
  rw [law, integrable_withDensity_iff_integrable_smul' hf.measurable.ennreal_ofReal
    (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  simp [ENNReal.toReal_ofReal (hf.nonneg _)]

/-- Mean squared error of an average of independent real terms. -/
theorem real_mean_sq {μ : Measure ℝ} [IsProbabilityMeasure μ] (hn : 0 < n) {g : ℝ → ℝ}
    (hg : MemLp g 2 μ) (c : ℝ) :
    Integrable (fun X : Fin n → ℝ => ((n : ℝ)⁻¹ * ∑ i, g (X i) - c) ^ 2) (.pi fun _ => μ) ∧
    ∫ X, ((n : ℝ)⁻¹ * ∑ i, g (X i) - c) ^ 2 ∂(Measure.pi fun _ : Fin n => μ) =
      (∫ y, g y ^ 2 ∂μ - (∫ y, g y ∂μ) ^ 2) / n + (∫ y, g y ∂μ - c) ^ 2 := by
  set P : Measure (Fin n → ℝ) := Measure.pi fun _ => μ
  have hn' : (n : ℝ) ≠ 0 := by positivity
  have hgi : ∀ i : Fin n, MemLp (fun X : Fin n → ℝ => g (X i)) 2 P := fun i =>
    hg.comp_measurePreserving (measurePreserving_eval (fun _ => μ) i)
  have hZ : MemLp (fun X : Fin n → ℝ => ∑ i, g (X i)) 2 P := memLp_finsetSum _ fun i _ => hgi i
  have hE : ∫ X, ∑ i, g (X i) ∂P = n * ∫ y, g y ∂μ := by
    rw [integral_finsetSum _ fun i _ => (hgi i).integrable (by norm_num)]
    simp_rw [P, integral_comp_eval (μ := fun _ : Fin n => μ) hg.aestronglyMeasurable]
    simp
  have hV : Var[fun X : Fin n → ℝ => ∑ i, g (X i); P] = n * Var[g; μ] := by
    have := variance_sum_pi (μ := fun _ : Fin n => μ) (X := fun _ => g) fun _ => hg
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at this
    rw [← this]; congr 1; ext X; simp
  have hE2 : ∫ X, (∑ i, g (X i)) ^ 2 ∂P =
      n * (∫ y, g y ^ 2 ∂μ - (∫ y, g y ∂μ) ^ 2) + (n * ∫ y, g y ∂μ) ^ 2 := by
    have h1 := variance_eq_sub hZ
    have h2 := variance_eq_sub hg
    simp only [Pi.pow_apply] at h1 h2
    rw [hV, h2, hE] at h1; linarith
  have hexp : (fun X : Fin n → ℝ => ((n : ℝ)⁻¹ * ∑ i, g (X i) - c) ^ 2) = fun X =>
      ((n : ℝ)⁻¹ ^ 2 * (∑ i, g (X i)) ^ 2 - 2 * c * (n : ℝ)⁻¹ * ∑ i, g (X i)) + c ^ 2 := by
    ext X; ring
  have i1 : Integrable (fun X : Fin n → ℝ => (n : ℝ)⁻¹ ^ 2 * (∑ i, g (X i)) ^ 2) P :=
    hZ.integrable_sq.const_mul _
  have i2 : Integrable (fun X : Fin n → ℝ => 2 * c * (n : ℝ)⁻¹ * ∑ i, g (X i)) P :=
    (hZ.integrable (by norm_num)).const_mul _
  rw [hexp]
  have i3 : Integrable (fun X : Fin n → ℝ => (n : ℝ)⁻¹ ^ 2 * (∑ i, g (X i)) ^ 2 -
      2 * c * (n : ℝ)⁻¹ * ∑ i, g (X i)) P := i1.sub i2
  refine ⟨i3.add (integrable_const _), ?_⟩
  rw [integral_add i3 (integrable_const _), integral_sub i1 i2, integral_const_mul,
    integral_const_mul, hE, hE2]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
  field_simp; ring

/-- Mean squared error of an average of independent complex terms. -/
theorem complex_mean_sq {μ : Measure ℝ} [IsProbabilityMeasure μ] (hn : 0 < n) {g : ℝ → ℂ}
    (hg : MemLp g 2 μ) (c : ℂ) :
    ∫⁻ X, ENNReal.ofReal (‖(n : ℂ)⁻¹ * ∑ i, g (X i) - c‖ ^ 2) ∂(Measure.pi fun _ : Fin n => μ) =
      ENNReal.ofReal ((∫ y, ‖g y‖ ^ 2 ∂μ - ‖∫ y, g y ∂μ‖ ^ 2) / n + ‖∫ y, g y ∂μ - c‖ ^ 2) := by
  have hr : MemLp (fun y => (g y).re) 2 μ := hg.re
  have hi : MemLp (fun y => (g y).im) 2 μ := hg.im
  have hgint : Integrable g μ := hg.integrable (by norm_num)
  obtain ⟨r1, r2⟩ := real_mean_sq hn hr c.re
  obtain ⟨i1, i2⟩ := real_mean_sq hn hi c.im
  have hns : ∀ z : ℂ, ‖z‖ ^ 2 = z.re ^ 2 + z.im ^ 2 := fun z => by
    rw [← normSq_eq_norm_sq, normSq_apply]; ring
  have hre : (∫ y, g y ∂μ).re = ∫ y, (g y).re ∂μ := (integral_re hgint).symm
  have him : (∫ y, g y ∂μ).im = ∫ y, (g y).im ∂μ := (integral_im hgint).symm
  have key : ∀ X : Fin n → ℝ, ‖(n : ℂ)⁻¹ * ∑ i, g (X i) - c‖ ^ 2 =
      ((n : ℝ)⁻¹ * ∑ i, (g (X i)).re - c.re) ^ 2 + ((n : ℝ)⁻¹ * ∑ i, (g (X i)).im - c.im) ^ 2 := by
    intro X
    have : (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) := by push_cast; rfl
    rw [hns, this]; simp
  simp_rw [key]
  have hadd : Integrable (fun X : Fin n → ℝ => ((n : ℝ)⁻¹ * ∑ i, (g (X i)).re - c.re) ^ 2 +
      ((n : ℝ)⁻¹ * ∑ i, (g (X i)).im - c.im) ^ 2) (.pi fun _ => μ) := r1.add i1
  rw [← ofReal_integral_eq_lintegral_ofReal hadd (ae_of_all _ fun X => by positivity),
    integral_add r1 i1, r2, i2]
  congr 1
  simp_rw [hns]
  rw [integral_add hr.integrable_sq hi.integrable_sq, sub_re, sub_im, hre, him]
  ring

/-- For almost every `x`, `y ↦ G (x - y)` is square integrable under `f`. -/
theorem lintegral_translate (hf : IsDensity f) {G : ℝ → ℂ} (hG : Measurable G) :
    ∫⁻ x, (∫⁻ y, ENNReal.ofReal (‖G (x - y)‖ ^ 2) ∂law f) = ∫⁻ x, ENNReal.ofReal (‖G x‖ ^ 2) := by
  have := hf.isProb
  rw [lintegral_lintegral_swap (by fun_prop)]
  have : ∀ y : ℝ, ∫⁻ x, ENNReal.ofReal (‖G (x - y)‖ ^ 2) = ∫⁻ x, ENNReal.ofReal (‖G x‖ ^ 2) :=
    fun y => lintegral_sub_right_eq_self (fun x => ENNReal.ofReal (‖G x‖ ^ 2)) y
  simp_rw [this]
  rw [lintegral_const, measure_univ, mul_one]

theorem memLp_two_iff {μ : Measure ℝ} {g : ℝ → ℂ} (hg : AEStronglyMeasurable g μ) :
    MemLp g 2 μ ↔ ∫⁻ x, ENNReal.ofReal (‖g x‖ ^ 2) ∂μ < ∞ := by
  rw [memLp_two_iff_integrable_sq_norm hg, Integrable, hasFiniteIntegral_iff_ofReal
    (ae_of_all _ fun x => by positivity)]
  exact and_iff_right (by fun_prop)

theorem lintegral_nsq {g : ℝ → ℂ} (hg : MemLp g 2) :
    ∫⁻ x, ENNReal.ofReal (‖g x‖ ^ 2) = ENNReal.ofReal (nsq g) := by
  rw [nsq, ofReal_integral_eq_lintegral_ofReal ((memLp_two_iff_integrable_sq_norm hg.aestronglyMeasurable).1 hg)
    (ae_of_all _ fun x => by positivity)]

theorem ae_memLp_translate (hf : IsDensity f) {G : ℝ → ℂ} (hG : Measurable G) (h2 : MemLp G 2) :
    ∀ᵐ x, MemLp (fun y => G (x - y)) 2 (law f) := by
  have := hf.isProb
  have h := lintegral_translate hf hG
  rw [lintegral_nsq h2] at h
  have := ae_lt_top' (by fun_prop : AEMeasurable (fun x => ∫⁻ y, ENNReal.ofReal (‖G (x - y)‖ ^ 2)
    ∂law f) volume) (h ▸ ENNReal.ofReal_ne_top)
  filter_upwards [this] with x hx
  exact (memLp_two_iff (hG.comp (measurable_const.sub measurable_id)).aestronglyMeasurable).2 hx

theorem measurable_smooth (hf : IsDensity f) {G : ℝ → ℂ} (hG : Measurable G) :
    Measurable (smooth G f) := by
  have := hf.isProb
  have h : Measurable fun p : ℝ × ℝ => G (p.1 - p.2) := by fun_prop
  exact (h.stronglyMeasurable.integral_prod_right' (ν := law f)).measurable

/-- Jensen: `|G * f|² ≤ |G|² * f` pointwise. -/
theorem norm_integral_sq_le {μ : Measure ℝ} [IsProbabilityMeasure μ] {g : ℝ → ℂ}
    (hg : MemLp g 2 μ) : ‖∫ y, g y ∂μ‖ ^ 2 ≤ ∫ y, ‖g y‖ ^ 2 ∂μ := by
  have h1 := norm_integral_le_integral_norm (μ := μ) g
  have h2 := variance_nonneg (fun y => ‖g y‖) μ
  rw [variance_eq_sub hg.norm] at h2
  simp only [Pi.pow_apply] at h2
  nlinarith [norm_nonneg (∫ y, g y ∂μ)]

theorem integrable_translate_sq (hf : IsDensity f) {G : ℝ → ℂ} (hG : Measurable G)
    (h2 : MemLp G 2) : Integrable (fun x => ∫ y, ‖G (x - y)‖ ^ 2 ∂law f) ∧
    ∫ x, (∫ y, ‖G (x - y)‖ ^ 2 ∂law f) = nsq G := by
  have := hf.isProb
  have hae := ae_memLp_translate hf hG h2
  have heq : ∀ᵐ x, ENNReal.ofReal (∫ y, ‖G (x - y)‖ ^ 2 ∂law f) =
      ∫⁻ y, ENNReal.ofReal (‖G (x - y)‖ ^ 2) ∂law f := by
    filter_upwards [hae] with x hx
    exact ofReal_integral_eq_lintegral_ofReal ((memLp_two_iff_integrable_sq_norm hx.aestronglyMeasurable).1 hx)
      (ae_of_all _ fun y => by positivity)
  have hjm : Measurable fun p : ℝ × ℝ => ‖G (p.1 - p.2)‖ ^ 2 := by fun_prop
  have hm : AEStronglyMeasurable (fun x => ∫ y, ‖G (x - y)‖ ^ 2 ∂law f) volume :=
    (hjm.stronglyMeasurable.integral_prod_right' (ν := law f)).aestronglyMeasurable
  have h0 : ∀ x, 0 ≤ ∫ y, ‖G (x - y)‖ ^ 2 ∂law f := fun x => integral_nonneg fun y => by positivity
  have hl : ∫⁻ x, ENNReal.ofReal (∫ y, ‖G (x - y)‖ ^ 2 ∂law f) = ENNReal.ofReal (nsq G) := by
    rw [lintegral_congr_ae heq, lintegral_translate hf hG, lintegral_nsq h2]
  have hi : Integrable (fun x => ∫ y, ‖G (x - y)‖ ^ 2 ∂law f) :=
    ⟨hm, (hasFiniteIntegral_iff_ofReal (ae_of_all _ h0)).2 (hl ▸ ENNReal.ofReal_lt_top)⟩
  refine ⟨hi, ?_⟩
  rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ h0)] at hl
  exact (ENNReal.ofReal_eq_ofReal_iff (integral_nonneg h0)
    (integral_nonneg fun x => by positivity)).1 hl

/-- Smoothing by a density does not increase the `L²` norm. -/
theorem memLp_smooth (hf : IsDensity f) {G : ℝ → ℂ} (hG : Measurable G) (h2 : MemLp G 2) :
    MemLp (smooth G f) 2 ∧ nsq (smooth G f) ≤ nsq G := by
  have := hf.isProb
  obtain ⟨hi, he⟩ := integrable_translate_sq hf hG h2
  have hle : ∀ᵐ x, ‖smooth G f x‖ ^ 2 ≤ ∫ y, ‖G (x - y)‖ ^ 2 ∂law f := by
    filter_upwards [ae_memLp_translate hf hG h2] with x hx using norm_integral_sq_le hx
  have hm := (measurable_smooth hf hG).aestronglyMeasurable (μ := volume)
  have hI : Integrable fun x => ‖smooth G f x‖ ^ 2 :=
    hi.mono' (by fun_prop) (by filter_upwards [hle] with x hx; simpa using hx)
  exact ⟨(memLp_two_iff_integrable_sq_norm hm).2 hI, he ▸ integral_mono_ae hI hi hle⟩

/-- The exact risk of an average of translates as an estimator of `t`. -/
theorem risk_identity (hf : IsDensity f) (hn : 0 < n) {G t : ℝ → ℂ} (hG : Measurable G)
    (h2 : MemLp G 2) (ht : Measurable t) (ht2 : MemLp t 2) :
    ∫⁻ X, (∫⁻ x, ENNReal.ofReal (‖emp G X x - t x‖ ^ 2)) ∂sample f n =
      ENNReal.ofReal ((nsq G - nsq (smooth G f)) / n + nsq (fun x => smooth G f x - t x)) := by
  have := hf.isProb
  have : IsProbabilityMeasure (sample f n) := by unfold sample; infer_instance
  rw [lintegral_lintegral_swap (by unfold emp; fun_prop)]
  obtain ⟨hi, he⟩ := integrable_translate_sq hf hG h2
  obtain ⟨hs, -⟩ := memLp_smooth hf hG h2
  have hsi := (memLp_two_iff_integrable_sq_norm hs.aestronglyMeasurable).1 hs
  have hd : MemLp (fun x => smooth G f x - t x) 2 := hs.sub ht2
  have hdi := (memLp_two_iff_integrable_sq_norm hd.aestronglyMeasurable).1 hd
  have hae := ae_memLp_translate hf hG h2
  have : ∀ᵐ x, ∫⁻ X, ENNReal.ofReal (‖emp G X x - t x‖ ^ 2) ∂sample f n = ENNReal.ofReal
      ((∫ y, ‖G (x - y)‖ ^ 2 ∂law f - ‖smooth G f x‖ ^ 2) / n + ‖smooth G f x - t x‖ ^ 2) := by
    filter_upwards [hae] with x hx
    exact complex_mean_sq hn hx (t x)
  have i1 : Integrable fun x => (∫ y, ‖G (x - y)‖ ^ 2 ∂law f - ‖smooth G f x‖ ^ 2) / n :=
    (hi.sub hsi).div_const _
  have i2 : Integrable fun x => (∫ y, ‖G (x - y)‖ ^ 2 ∂law f - ‖smooth G f x‖ ^ 2) / n +
      ‖smooth G f x - t x‖ ^ 2 := i1.add hdi
  rw [lintegral_congr_ae this, ← ofReal_integral_eq_lintegral_ofReal i2]
  · rw [integral_add i1 hdi, integral_div, integral_sub hi hsi, he]; rfl
  · filter_upwards [hae] with x hx
    have := norm_integral_sq_le hx
    have h3 : 0 ≤ ∫ y, ‖G (x - y)‖ ^ 2 ∂law f - ‖smooth G f x‖ ^ 2 := sub_nonneg.2 this
    show 0 ≤ _ / _ + _
    positivity

end SquaredKernel
