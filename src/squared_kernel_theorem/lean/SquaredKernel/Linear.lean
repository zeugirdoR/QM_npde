import SquaredKernel.Plancherel

/-! # Theorem 2 (a): a lower bound for every linear kernel estimator -/

open MeasureTheory Complex FourierTransform ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {f : ℝ → ℝ} {n : ℕ}

/-- The characteristic function of the density `f`. -/
def cf (f : ℝ → ℝ) (t : ℝ) : ℂ := charFun (law f) t

/-- `|f̂|²`. -/
def q (f : ℝ → ℝ) (t : ℝ) : ℝ := ‖cf f t‖ ^ 2

theorem cf_eq (hf : IsDensity f) (t : ℝ) : cf f t = ∫ y, f y • cexp (t * y * I) := by
  rw [cf, charFun_apply_real, integral_law hf]

theorem fourier_law (hf : IsDensity f) (ξ : ℝ) :
    ∫ y, cexp (↑(-2 * Real.pi * y * ξ) * I) ∂law f = cf f (-2 * Real.pi * ξ) := by
  rw [cf, charFun_apply_real]; congr 1; ext y; push_cast; congr 1; ring

theorem fourier_density (hf : IsDensity f) (ξ : ℝ) :
    𝓕 (fun x => (f x : ℂ)) ξ = cf f (-2 * Real.pi * ξ) := by
  rw [Real.fourier_real_eq_integral_exp_smul, ← fourier_law hf, integral_law hf]
  congr 1; ext y; simp [mul_comm]

theorem q_le_one (hf : IsDensity f) (t : ℝ) : q f t ≤ 1 := by
  have := hf.isProb
  have h : ‖cf f t‖ ≤ 1 := norm_charFun_le_one t
  unfold q; nlinarith [norm_nonneg (cf f t)]

theorem q_nonneg (f : ℝ → ℝ) (t : ℝ) : 0 ≤ q f t := by unfold q; positivity

theorem continuous_cf (hf : IsDensity f) : Continuous (cf f) := by
  have := hf.isProb; unfold cf; exact continuous_charFun

theorem continuous_q (hf : IsDensity f) : Continuous (q f) := by
  have := continuous_cf hf; unfold q; fun_prop

/-- Smoothing is a convolution, so it is integrable and its transform is a product. -/
theorem fourier_smooth (hf : IsDensity f) {G : ℝ → ℂ} (hG : Integrable G) :
    Integrable (smooth G f) ∧ ∀ ξ, 𝓕 (smooth G f) ξ = 𝓕 G ξ * cf f (-2 * Real.pi * ξ) := by
  have hfc : Integrable fun x => (f x : ℂ) := hf.integrable.ofReal
  have h : smooth G f = convolution (fun x => (f x : ℂ)) G (ContinuousLinearMap.mul ℂ ℂ) volume := by
    ext x; rw [smooth, integral_law hf, convolution]; congr 1
  rw [h]
  refine ⟨hfc.integrable_convolution _ hG, fun ξ => ?_⟩
  rw [Real.fourier_mul_convolution_eq hfc hG, fourier_density hf, mul_comm]

theorem integrable_exp_smul {g : ℝ → ℂ} (hg : Integrable g) (ξ : ℝ) :
    Integrable fun v : ℝ => cexp (↑(-2 * Real.pi * v * ξ) * I) • g v := by
  refine hg.norm.mono' (AEStronglyMeasurable.smul
    (by fun_prop : Continuous fun v : ℝ => cexp (↑(-2 * Real.pi * v * ξ) * I)).aestronglyMeasurable
    hg.aestronglyMeasurable) (ae_of_all _ fun v => ?_)
  rw [norm_smul, norm_exp_ofReal_mul_I, one_mul]

/-- The two competing terms, minimized over the value `z` of the transform of the kernel. -/
theorem pointwise_min (z w : ℂ) (hw : ‖w‖ ^ 2 ≤ 1) (hn : 0 < n) :
    ‖w‖ ^ 2 * (1 - ‖w‖ ^ 2) / (1 + (n - 1) * ‖w‖ ^ 2) ≤
      (‖z‖ ^ 2 - ‖z * w‖ ^ 2) / n + ‖z * w - w‖ ^ 2 := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have e1 : ‖z * w - w‖ ^ 2 = ‖w‖ ^ 2 * ‖z - 1‖ ^ 2 := by
    rw [← mul_pow, ← norm_mul]; congr 2; ring
  rw [e1, norm_mul, mul_pow]
  set r := ‖w‖ ^ 2
  have hr : 0 ≤ r := by positivity
  have e2 : ‖z - 1‖ ^ 2 = ‖z‖ ^ 2 - 2 * z.re + 1 := by
    rw [← normSq_eq_norm_sq, ← normSq_eq_norm_sq, normSq_apply, normSq_apply]; simp; ring
  have e3 : z.re ^ 2 ≤ ‖z‖ ^ 2 := by
    rw [← normSq_eq_norm_sq, normSq_apply]; nlinarith [sq_nonneg z.im]
  rw [e2]
  have hd : 0 < 1 + (n - 1) * r := by nlinarith
  rw [div_le_iff₀ hd]
  have : ((‖z‖ ^ 2 - ‖z‖ ^ 2 * r) / n + r * (‖z‖ ^ 2 - 2 * z.re + 1)) * (1 + (n - 1) * r) =
      ((‖z‖ ^ 2 * (1 - r) + n * r * (‖z‖ ^ 2 - 2 * z.re + 1)) * (1 + (n - 1) * r)) / n := by
    field_simp
  rw [this, le_div_iff₀ (by linarith)]
  set a := ‖z‖ ^ 2
  have h1 : 0 ≤ (1 + (n - 1) * r) ^ 2 * (a - z.re ^ 2) := by
    have := sub_nonneg.2 e3; positivity
  nlinarith [sq_nonneg ((1 + (n - 1) * r) * z.re - n * r)]

/-- The lower bound, as a function of the density. -/
def lowerBound (f : ℝ → ℝ) (n : ℕ) : ℝ≥0∞ :=
  ENNReal.ofReal (2 * Real.pi)⁻¹ *
    ∫⁻ t, ENNReal.ofReal (q f t * (1 - q f t) / (1 + (n - 1) * q f t))

theorem lowerBound_eq (hf : IsDensity f) (n : ℕ) : lowerBound f n = ∫⁻ ξ : ℝ,
    ENNReal.ofReal (q f (-2 * Real.pi * ξ) * (1 - q f (-2 * Real.pi * ξ)) /
      (1 + (n - 1) * q f (-2 * Real.pi * ξ))) := by
  have hq := (continuous_q hf).measurable
  have hm : Measurable fun t => ENNReal.ofReal (q f t * (1 - q f t) / (1 + (n - 1) * q f t)) := by
    fun_prop
  have hne : (-2 * Real.pi : ℝ) ≠ 0 := by simp [Real.pi_ne_zero]
  have := lintegral_map (μ := volume) hm (measurable_const_mul (-2 * Real.pi))
  rw [Real.map_volume_mul_left hne, lintegral_smul_measure] at this
  rw [← this, lowerBound, smul_eq_mul]; congr 2
  rw [abs_inv, abs_mul, abs_neg, abs_two, abs_of_pos Real.pi_pos]

/-- The risk functional: variance plus squared bias. -/
def R (f : ℝ → ℝ) (n : ℕ) (G : ℝ → ℂ) : ℝ :=
  (nsq G - nsq (smooth G f)) / n + nsq fun x => smooth G f x - (f x : ℂ)

theorem measurable_ofReal' (hf : IsDensity f) : Measurable fun x => (f x : ℂ) := by
  have := hf.measurable; fun_prop

/-- The bound for integrable kernels. -/
theorem R_lower (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) (hn : 0 < n)
    {G : ℝ → ℂ} (hG : Measurable G) (h1 : Integrable G) (h2 : MemLp G 2) :
    lowerBound f n ≤ ENNReal.ofReal (R f n G) := by
  have hfc : Integrable fun x => (f x : ℂ) := hf.integrable.ofReal
  obtain ⟨si, sf⟩ := fourier_smooth hf h1
  have s2 := (memLp_smooth hf hG h2).1
  obtain ⟨g2, ge⟩ := plancherel h1 h2
  obtain ⟨m2, me⟩ := plancherel si s2
  have di : Integrable fun x => smooth G f x - (f x : ℂ) := si.sub hfc
  have d2 : MemLp (fun x => smooth G f x - (f x : ℂ)) 2 := s2.sub hf2
  obtain ⟨b2, be⟩ := plancherel di d2
  have hsub : ∀ ξ, 𝓕 (fun x => smooth G f x - (f x : ℂ)) ξ =
      𝓕 G ξ * cf f (-2 * Real.pi * ξ) - cf f (-2 * Real.pi * ξ) := by
    intro ξ
    rw [← sf, ← fourier_density hf]
    simp only [Real.fourier_real_eq_integral_exp_smul, smul_sub]
    exact integral_sub (integrable_exp_smul si ξ) (integrable_exp_smul hfc ξ)
  have i1 : Integrable fun ξ => (‖𝓕 G ξ‖ ^ 2 - ‖𝓕 (smooth G f) ξ‖ ^ 2) / n :=
    ((sq_int g2).sub (sq_int m2)).div_const _
  have hR : R f n G = ∫ ξ, ((‖𝓕 G ξ‖ ^ 2 - ‖𝓕 (smooth G f) ξ‖ ^ 2) / n +
      ‖𝓕 (fun x => smooth G f x - (f x : ℂ)) ξ‖ ^ 2) := by
    rw [integral_add i1 (sq_int b2), integral_div, integral_sub (sq_int g2) (sq_int m2), R,
      ← ge, ← me, ← be]; rfl
  have hle : ∀ ξ : ℝ, q f (-2 * Real.pi * ξ) * (1 - q f (-2 * Real.pi * ξ)) /
      (1 + (n - 1) * q f (-2 * Real.pi * ξ)) ≤ (‖𝓕 G ξ‖ ^ 2 - ‖𝓕 (smooth G f) ξ‖ ^ 2) / n +
      ‖𝓕 (fun x => smooth G f x - (f x : ℂ)) ξ‖ ^ 2 := by
    intro ξ
    rw [sf, hsub]
    exact pointwise_min _ _ (q_le_one hf _) hn
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have i2 : Integrable fun ξ => (‖𝓕 G ξ‖ ^ 2 - ‖𝓕 (smooth G f) ξ‖ ^ 2) / n +
      ‖𝓕 (fun x => smooth G f x - (f x : ℂ)) ξ‖ ^ 2 := i1.add (sq_int b2)
  rw [lowerBound_eq hf, hR, ofReal_integral_eq_lintegral_ofReal i2]
  · exact lintegral_mono fun ξ => ENNReal.ofReal_le_ofReal (hle ξ)
  · refine ae_of_all _ fun ξ => le_trans ?_ (hle ξ)
    have h0 := q_nonneg f (-2 * Real.pi * ξ)
    have h3 := sub_nonneg.2 (q_le_one hf (-2 * Real.pi * ξ))
    have h4 : 0 ≤ (n - 1 : ℝ) := by linarith
    show (0 : ℝ) ≤ _
    positivity

/-! ### All kernels in `L²`, by truncation -/

theorem sqrt_nsq_sub {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) :
    |√(nsq a) - √(nsq b)| ≤ √(nsq fun x => a x - b x) := by
  have e : ∀ {g : ℝ → ℂ} (hg : MemLp g 2), √(nsq g) = ‖hg.toLp g‖ := fun hg => by
    rw [← norm_toLp_sq hg, Real.sqrt_sq (norm_nonneg _)]
  have hd : MemLp (fun x => a x - b x) 2 := ha.sub hb
  have : hd.toLp _ = ha.toLp a - hb.toLp b := MemLp.toLp_sub ha hb
  rw [e ha, e hb, e hd, this]
  exact abs_norm_sub_norm_le _ _

/-- The kernel cut off outside `[-k, k]`. -/
def cut (G : ℝ → ℂ) (k : ℕ) : ℝ → ℂ := (Set.Icc (-k : ℝ) k).indicator G

theorem cut_props {G : ℝ → ℂ} (hG : Measurable G) (h2 : MemLp G 2) (k : ℕ) :
    Measurable (cut G k) ∧ MemLp (cut G k) 2 ∧ Integrable (cut G k) := by
  refine ⟨hG.indicator measurableSet_Icc, h2.indicator measurableSet_Icc.nullMeasurableSet, ?_⟩
  rw [cut, integrable_indicator_iff measurableSet_Icc]
  have : IsFiniteMeasure (volume.restrict (Set.Icc (-k : ℝ) k)) := ⟨by simp⟩
  exact (h2.restrict _).integrable (by norm_num)

theorem tendsto_cut {G : ℝ → ℂ} (h2 : MemLp G 2) :
    Filter.Tendsto (fun k => nsq fun x => cut G k x - G x) .atTop (nhds 0) := by
  have h0 : (0 : ℝ) = ∫ _ : ℝ, (0 : ℝ) := by simp
  rw [h0]
  refine tendsto_integral_of_dominated_convergence (fun x => ‖G x‖ ^ 2) (fun k => ?_) (sq_int h2)
    (fun k => ae_of_all _ fun x => ?_) (ae_of_all _ fun x => ?_)
  · exact (((h2.indicator measurableSet_Icc.nullMeasurableSet).sub h2).aestronglyMeasurable.norm.pow 2)
  · by_cases hx : x ∈ Set.Icc (-k : ℝ) k
    · simp [cut, Set.indicator_of_mem hx]
    · simp [cut, Set.indicator_of_notMem hx]
  · refine tendsto_const_nhds.congr' ?_
    obtain ⟨N, hN⟩ := exists_nat_ge |x|
    filter_upwards [Filter.eventually_ge_atTop N] with k hk
    have hx : x ∈ Set.Icc (-k : ℝ) k := by
      have : (N : ℝ) ≤ k := by exact_mod_cast hk
      exact abs_le.1 (hN.trans this)
    simp [cut, Set.indicator_of_mem hx]

theorem smooth_sub_ae (hf : IsDensity f) {G H : ℝ → ℂ} (hG : Measurable G) (hH : Measurable H)
    (g2 : MemLp G 2) (h2 : MemLp H 2) :
    ∀ᵐ x, smooth G f x - smooth H f x = smooth (fun u => G u - H u) f x := by
  have := hf.isProb
  filter_upwards [ae_memLp_translate hf hG g2, ae_memLp_translate hf hH h2] with x hx hy
  exact (integral_sub (hx.integrable (by norm_num)) (hy.integrable (by norm_num))).symm

theorem nsq_congr {a b : ℝ → ℂ} (h : ∀ᵐ x, a x = b x) : nsq a = nsq b :=
  integral_congr_ae (by filter_upwards [h] with x hx; simp only [hx])

theorem tendsto_nsq {a : ℕ → ℝ → ℂ} {b : ℝ → ℂ} (ha : ∀ k, MemLp (a k) 2) (hb : MemLp b 2)
    (h : Filter.Tendsto (fun k => nsq fun x => a k x - b x) .atTop (nhds 0)) :
    Filter.Tendsto (fun k => nsq (a k)) .atTop (nhds (nsq b)) := by
  have h1 : Filter.Tendsto (fun k => √(nsq (a k))) .atTop (nhds √(nsq b)) := by
    rw [tendsto_iff_dist_tendsto_zero]
    have h2 := (Real.continuous_sqrt.tendsto 0).comp h
    rw [Real.sqrt_zero] at h2
    exact squeeze_zero (fun _ => dist_nonneg) (fun k => sqrt_nsq_sub (ha k) hb) h2
  have h3 := h1.pow 2
  simpa only [Real.sq_sqrt (nsq_nonneg _)] using h3

theorem tendsto_R (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) {G : ℝ → ℂ}
    (hG : Measurable G) (h2 : MemLp G 2) :
    Filter.Tendsto (fun k => R f n (cut G k)) .atTop (nhds (R f n G)) := by
  have hc := cut_props hG h2
  have hs := fun k => (memLp_smooth hf (hc k).1 (hc k).2.1).1
  have hs' := (memLp_smooth hf hG h2).1
  have h0 := tendsto_cut h2
  have h1 : Filter.Tendsto (fun k => nsq fun x => smooth (cut G k) f x - smooth G f x)
      .atTop (nhds 0) := by
    refine squeeze_zero (fun k => nsq_nonneg _) (fun k => ?_) h0
    rw [nsq_congr (smooth_sub_ae hf (hc k).1 hG (hc k).2.1 h2)]
    exact (memLp_smooth hf ((hc k).1.sub hG) ((hc k).2.1.sub h2)).2
  refine (((tendsto_nsq (fun k => (hc k).2.1) h2 h0).sub (tendsto_nsq hs hs' h1)).div_const _).add
    (tendsto_nsq (fun k => (hs k).sub hf2) (hs'.sub hf2) ?_)
  simpa using! h1

/-- The bound for every kernel in `L²`. -/
theorem R_lower' (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) (hn : 0 < n)
    {G : ℝ → ℂ} (hG : Measurable G) (h2 : MemLp G 2) :
    lowerBound f n ≤ ENNReal.ofReal (R f n G) := by
  have h := (ENNReal.continuous_ofReal.tendsto _).comp (tendsto_R (n := n) hf hf2 hG h2)
  refine ge_of_tendsto' h fun k => ?_
  obtain ⟨c1, c2, c3⟩ := cut_props hG h2 k
  exact R_lower hf hf2 hn c1 c3 c2

/-! ### Back to the estimator -/

theorem memLp_ofReal {G : ℝ → ℝ} (h : MemLp G 2) : MemLp (fun u => ((G u : ℝ) : ℂ)) 2 := h.ofReal

theorem linest_eq (G : ℝ → ℝ) (X : Fin n → ℝ) (x : ℝ) :
    ((linest G X x : ℝ) : ℂ) = emp (fun u => (G u : ℂ)) X x := by
  simp [linest, emp]

theorem mise_eq (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) (hn : 0 < n) {G : ℝ → ℝ}
    (hG : Measurable G) (h2 : MemLp G 2) :
    mise (linest G (n := n)) f = ENNReal.ofReal (R f n fun u => (G u : ℂ)) := by
  rw [R, ← risk_identity hf hn (by fun_prop) (memLp_ofReal h2) (measurable_ofReal' hf) hf2, mise]
  refine lintegral_congr fun X => lintegral_congr fun x => ?_
  rw [← linest_eq, ← ofReal_sub, norm_real, Real.norm_eq_abs, sq_abs]

/-- If the density is not square integrable, every linear estimator with a kernel in `L²` has
infinite risk. -/
theorem mise_top (hf : IsDensity f) (hf2 : ¬ MemLp (fun x => (f x : ℂ)) 2) {G : ℝ → ℝ}
    (h2 : MemLp G 2) : mise (linest G (n := n)) f = ∞ := by
  have := hf.isProb
  have hp : IsProbabilityMeasure (sample f n) := by unfold sample; infer_instance
  have h : ∀ X : Fin n → ℝ, ∫⁻ x, ENNReal.ofReal ((linest G X x - f x) ^ 2) = ∞ := by
    intro X
    by_contra hX
    have he : MemLp (emp (fun u => (G u : ℂ)) X) 2 :=
      (memLp_finsetSum _ fun i _ => (memLp_ofReal h2).comp_measurePreserving
        (measurePreserving_sub_right volume (X i))).const_mul _
    have hd : MemLp (fun x => emp (fun u => (G u : ℂ)) X x - (f x : ℂ)) 2 := by
      have hm : AEStronglyMeasurable (fun x => emp (fun u => (G u : ℂ)) X x - (f x : ℂ)) volume :=
        he.aestronglyMeasurable.sub (measurable_ofReal' hf).aestronglyMeasurable
      rw [memLp_two_iff hm]
      refine lt_top_iff_ne_top.2 fun h => hX ?_
      rw [← h]; refine lintegral_congr fun x => ?_
      rw [← linest_eq, ← ofReal_sub, norm_real, Real.norm_eq_abs, sq_abs]
    refine hf2 ((he.sub hd).ae_eq (ae_of_all _ fun x => ?_))
    simp
  simp [mise, h]

/-- **Theorem 2 (a).** Every linear kernel estimator, with any real kernel in `L²`, even one chosen
with knowledge of `f`, has risk at least `(1/2π) ∫ q(1-q)/(1+(n-1)q) dt`. -/
theorem theorem2a (hf : IsDensity f) (hn : 0 < n) {G : ℝ → ℝ} (hG : Measurable G)
    (h2 : MemLp G 2) : lowerBound f n ≤ mise (linest G (n := n)) f := by
  by_cases hf2 : MemLp (fun x => (f x : ℂ)) 2
  · rw [mise_eq hf hf2 hn hG h2]
    exact R_lower' hf hf2 hn (by fun_prop) (memLp_ofReal h2)
  · rw [mise_top hf hf2 h2]; exact le_top

end SquaredKernel
