import SquaredKernel.Linear
import SquaredKernel.Upper

/-! # Theorem 2: explicit rates, for all kernels and for probability kernels -/

open MeasureTheory Complex FourierTransform ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {f : ℝ → ℝ} {n : ℕ}

theorem law_phi : law phi = gaussianReal 0 1 := by
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero, law, phi_eq]; rfl

theorem cf_phi (t : ℝ) : cf phi t = ((Real.exp (-t ^ 2 / 2) : ℝ) : ℂ) := by
  rw [cf, law_phi, charFun_gaussianReal, ofReal_exp]; congr 1; push_cast; ring

theorem q_phi (t : ℝ) : q phi t = Real.exp (-t ^ 2) := by
  rw [q, cf_phi, ofReal_norm_sq, ← Real.exp_nat_mul]; congr 1; push_cast; ring

/-- `|f̂ - φ̂| ≤ 2Δ`. -/
theorem cf_sub_le (hf : IsDensity f) (t : ℝ) : ‖cf f t - cf phi t‖ ≤ 2 * Delta f := by
  have hi : ∀ g : ℝ → ℝ, Integrable g → Integrable fun y : ℝ => g y • cexp (t * y * I) := by
    intro g hg
    refine hg.norm.mono' (hg.aestronglyMeasurable.smul
      (by fun_prop : Continuous fun y : ℝ => cexp (t * y * I)).aestronglyMeasurable)
      (ae_of_all _ fun y => ?_)
    rw [norm_smul, ← ofReal_mul, norm_exp_ofReal_mul_I, mul_one]
  rw [cf_eq hf, cf_eq isDensity_phi, ← integral_sub (hi _ hf.integrable)
    (hi _ isDensity_phi.integrable)]
  refine (norm_integral_le_integral_norm _).trans (le_trans (le_of_eq ?_) (l1_le hf))
  congr 1; ext y
  rw [← sub_smul, norm_smul, ← ofReal_mul, norm_exp_ofReal_mul_I, mul_one, Real.norm_eq_abs]

theorem cf_bounds (hf : IsDensity f) (t : ℝ) : Real.exp (-t ^ 2 / 2) - 2 * Delta f ≤ ‖cf f t‖ ∧
    ‖cf f t‖ ≤ Real.exp (-t ^ 2 / 2) + 2 * Delta f := by
  have h := cf_sub_le hf t
  have h2 : ‖cf phi t‖ = Real.exp (-t ^ 2 / 2) := by
    rw [cf_phi, norm_real, Real.norm_eq_abs, Real.abs_exp]
  have h3 := abs_norm_sub_norm_le (cf f t) (cf phi t)
  rw [h2] at h3
  obtain ⟨h4, h5⟩ := abs_le.1 (h3.trans h)
  constructor <;> linarith

/-- Where `q ≥ 1/n` the integrand of the lower bound is at least `(1-q)/2n`. -/
theorem integrand_ge {r N : ℝ} (hN : 0 < N) (h1 : 1 ≤ N * r) (h2 : r ≤ 1) :
    (1 - r) / (2 * N) ≤ r * (1 - r) / (1 + (N - 1) * r) := by
  have hr : 0 < r := by by_contra h; push Not at h; nlinarith
  have hd : 0 < 1 + (N - 1) * r := by nlinarith
  rw [div_le_div_iff₀ (by positivity) hd]
  have : 0 ≤ (1 - r) * (2 * N * r - (1 + (N - 1) * r)) :=
    mul_nonneg (by linarith) (by nlinarith)
  nlinarith

theorem lowerBound_ge_of_Icc (hf : IsDensity f) {a b : ℝ} {h : ℝ → ℝ} (hab : a ≤ b)
    (hc : Continuous h) (h0 : ∀ t ∈ Set.Icc a b, 0 ≤ h t)
    (hle : ∀ t ∈ Set.Icc a b, h t ≤ q f t * (1 - q f t) / (1 + (n - 1) * q f t)) :
    ENNReal.ofReal ((2 * Real.pi)⁻¹ * ∫ t in a..b, h t) ≤ lowerBound f n := by
  rw [ENNReal.ofReal_mul (by positivity), lowerBound]
  gcongr
  rw [intervalIntegral.integral_of_le hab, ← integral_Icc_eq_integral_Ioc,
    ofReal_integral_eq_lintegral_ofReal (hc.integrableOn_Icc)
      ((ae_restrict_iff' measurableSet_Icc).2 (ae_of_all _ h0))]
  exact (setLIntegral_mono_ae' measurableSet_Icc (ae_of_all _ fun t ht =>
    ENNReal.ofReal_le_ofReal (hle t ht))).trans (setLIntegral_le_lintegral _ _)

/-- **Theorem 2 (a) at the Gaussian**, for every `n ≥ 1`. -/
theorem lowerBound_phi (hn : 0 < n) :
    ENNReal.ofReal ((√(Real.log n) - √Real.pi / 2) / (2 * Real.pi * n)) ≤ lowerBound phi n := by
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  set T := √(Real.log n)
  have hT : 0 ≤ T := Real.sqrt_nonneg _
  have hT2 : T ^ 2 = Real.log n := Real.sq_sqrt (Real.log_nonneg hn')
  have hc : Continuous fun t : ℝ => Real.exp (-t ^ 2) := by fun_prop
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (lowerBound_ge_of_Icc (n := n) isDensity_phi
    (a := -T) (b := T) (h := fun t => (1 - Real.exp (-t ^ 2)) / (2 * n)) (by linarith)
    (by fun_prop) (fun t _ => ?_) (fun t ht => ?_))
  · rw [intervalIntegral.integral_div, intervalIntegral.integral_sub (by simp)
      (hc.intervalIntegrable _ _)]
    have h1 : ∫ t in (-T)..T, Real.exp (-t ^ 2) ≤ √Real.pi := by
      rw [intervalIntegral.integral_of_le (by linarith)]
      have hg := integral_gaussian 1
      have hi := integrable_exp_neg_mul_sq (b := 1) one_pos
      simp only [neg_mul, one_mul, div_one] at hg hi
      rw [← hg]
      exact setIntegral_le_integral hi (ae_of_all _ fun t => (Real.exp_pos _).le)
    have h2 : ∫ _ in (-T)..T, (1 : ℝ) = 2 * T := by simp; ring
    rw [h2]
    have hp := Real.pi_pos
    have : (T - √Real.pi / 2) / (2 * Real.pi * n) =
        (2 * Real.pi)⁻¹ * ((2 * T - √Real.pi) / (2 * n)) := by field_simp
    rw [this]; gcongr
  · have : Real.exp (-t ^ 2) ≤ 1 := Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg t])
    exact div_nonneg (by linarith) (by positivity)
  · rw [q_phi]
    refine integrand_ge hn0 ?_ (Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg t]))
    have h1 : t ^ 2 ≤ Real.log n := by rw [← hT2]; exact sq_le_sq' ht.1 ht.2
    have h2 : Real.exp (-Real.log n) ≤ Real.exp (-t ^ 2) := Real.exp_le_exp.2 (by linarith)
    rw [Real.exp_neg, Real.exp_log hn0] at h2
    calc (1 : ℝ) = n * (n : ℝ)⁻¹ := by field_simp
      _ ≤ _ := by gcongr

theorem eventually_small : ∀ᶠ n : ℕ in .atTop, (1 : ℝ) ≤ n ∧ 64 ≤ Real.log n ∧
    2 * (Real.log n / √n) + 1 / √n ≤ Real.exp (-(Real.log n / 8)) ∧ Real.log n / √n ≤ 1 / 8 := by
  have hc : Filter.Tendsto (fun n : ℕ => (n : ℝ)) .atTop .atTop := tendsto_natCast_atTop_atTop
  have hl := Real.tendsto_log_atTop.comp hc
  have ho := (isLittleO_log_rpow_atTop (r := 3 / 8) (by norm_num)).def (c := 1 / 8) (by norm_num)
  filter_upwards [hc.eventually_ge_atTop 1, hl.eventually_ge_atTop 64, hc.eventually ho]
    with n h1 h2 h3
  simp only [Function.comp_apply] at h2
  have h0 : (0 : ℝ) < n := by linarith
  have hs : √(n : ℝ) = (n : ℝ) ^ (1 / 2 : ℝ) := Real.sqrt_eq_rpow _
  have hs0 : 0 < √(n : ℝ) := Real.sqrt_pos.2 h0
  have hp : (0 : ℝ) < (n : ℝ) ^ (3 / 8 : ℝ) := by positivity
  rw [Real.norm_of_nonneg (by linarith), Real.norm_of_nonneg hp.le] at h3
  have he : Real.exp (-(Real.log n / 8)) = (n : ℝ) ^ (3 / 8 : ℝ) / √n := by
    rw [hs, ← Real.rpow_sub h0, Real.rpow_def_of_pos h0]; congr 1; ring
  refine ⟨h1, h2, ?_, ?_⟩
  · rw [he, ← mul_div_assoc, ← add_div]; gcongr; linarith
  · rw [div_le_iff₀ hs0]
    refine h3.trans ?_
    gcongr
    rw [hs]; exact Real.rpow_le_rpow_of_exponent_le h1 (by norm_num)

/-- **Theorem 2 (a) near the Gaussian.** If `Δ ≤ log n/√n`, the risk of every linear kernel
estimator is at least of order `√(log n)/n`. -/
theorem lowerBound_near : ∃ N : ℕ, ∀ n ≥ N, ∀ f, IsDensity f → Delta f ≤ Real.log n / √n →
    ENNReal.ofReal (√(Real.log n) / (32 * Real.pi * n)) ≤ lowerBound f n := by
  obtain ⟨N, hN⟩ := Filter.eventually_atTop.1 eventually_small
  refine ⟨N, fun n hn f hf hD => ?_⟩
  obtain ⟨h1, h2, h3, h4⟩ := hN n hn
  have h0 : (0 : ℝ) < n := by linarith
  have hs0 : 0 < √(n : ℝ) := Real.sqrt_pos.2 h0
  set T := √(Real.log n) with hT
  have hT2 : T ^ 2 = Real.log n := Real.sq_sqrt (by linarith)
  have hT8 : 8 ≤ T := Real.le_sqrt_of_sq_le (by linarith)
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (lowerBound_ge_of_Icc (n := n) hf
    (a := 2) (b := T / 2) (h := fun _ => 1 / (4 * n)) (by linarith)
    (by fun_prop) (fun t _ => by positivity) (fun t ht => ?_))
  · rw [intervalIntegral.integral_const, smul_eq_mul]
    have hp := Real.pi_pos
    have : (2 * Real.pi)⁻¹ * ((T / 2 - 2) * (1 / (4 * n))) =
        (4 * T - 16) / (64 * Real.pi * n) := by field_simp; ring
    rw [this]
    have : T / (32 * Real.pi * n) = 2 * T / (64 * Real.pi * n) := by field_simp; norm_num
    rw [this]; gcongr; linarith
  · obtain ⟨b1, b2⟩ := cf_bounds hf t
    have e1 : Real.exp (-t ^ 2 / 2) ≤ 1 / 4 := by
      have : Real.exp (-t ^ 2 / 2) ≤ Real.exp (-2) :=
        Real.exp_le_exp.2 (by nlinarith [ht.1])
      have h5 : Real.exp (-2) ≤ 1 / 4 := by
        rw [Real.exp_neg, inv_eq_one_div]
        have := Real.add_one_le_exp (1 : ℝ)
        have e : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
        have : (4 : ℝ) ≤ Real.exp 2 := by rw [e]; nlinarith
        gcongr
      linarith
    have e2 : Real.exp (-(Real.log n / 8)) ≤ Real.exp (-t ^ 2 / 2) := by
      refine Real.exp_le_exp.2 ?_
      have : t ^ 2 ≤ (T / 2) ^ 2 := pow_le_pow_left₀ (by linarith [ht.1]) ht.2 2
      nlinarith
    have q1 : q f t ≤ 1 / 2 := by
      have : ‖cf f t‖ ≤ 1 / 2 := by linarith
      unfold q; nlinarith [norm_nonneg (cf f t)]
    have q2 : 1 ≤ n * q f t := by
      have : 1 / √n ≤ ‖cf f t‖ := by linarith
      have := pow_le_pow_left₀ (by positivity) this 2
      rw [div_pow, Real.sq_sqrt h0.le, one_pow] at this
      rw [q]; rwa [div_le_iff₀' h0] at this
    refine le_trans ?_ (integrand_ge h0 q2 (by linarith))
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith

/-! ### Probability kernels -/

theorem abs_sin_mul_le (k : ℕ) (y : ℝ) : |Real.sin (k * y)| ≤ k * |Real.sin y| := by
  induction k with
  | zero => simp
  | succ k ih =>
    push_cast
    rw [add_mul, one_mul, Real.sin_add]
    calc _ ≤ |Real.sin (k * y)| * |Real.cos y| + |Real.cos (k * y)| * |Real.sin y| := by
          rw [← abs_mul, ← abs_mul]; exact abs_add_le _ _
      _ ≤ |Real.sin (k * y)| * 1 + 1 * |Real.sin y| := by
          gcongr <;> exact Real.abs_cos_le_one _
      _ ≤ _ := by linarith

theorem one_sub_cos_mul_le (k : ℕ) (y : ℝ) :
    1 - Real.cos (k * y) ≤ k ^ 2 * (1 - Real.cos y) := by
  have h : ∀ z : ℝ, 1 - Real.cos z = 2 * Real.sin (z / 2) ^ 2 := fun z => by
    have := Real.cos_sq (z / 2)
    rw [show 2 * (z / 2) = z by ring] at this
    nlinarith [Real.sin_sq_add_cos_sq (z / 2)]
  rw [h, h, mul_div_assoc]
  have := pow_le_pow_left₀ (abs_nonneg _) (abs_sin_mul_le k (y / 2)) 2
  rw [mul_pow, sq_abs, sq_abs] at this
  linarith

/-- `1 - Re Ĝ`. -/
def gap (G : ℝ → ℝ) (t : ℝ) : ℝ := 1 - (cf G t).re

theorem gap_eq {G : ℝ → ℝ} (hG : IsDensity G) (t : ℝ) :
    Integrable (fun y => G y * (1 - Real.cos (t * y))) ∧
    gap G t = ∫ y, G y * (1 - Real.cos (t * y)) := by
  have hi : Integrable fun y => G y * Real.cos (t * y) := by
    refine hG.integrable.norm.mono' (hG.integrable.aestronglyMeasurable.mul
      (by fun_prop : Continuous fun y => Real.cos (t * y)).aestronglyMeasurable)
      (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_right (norm_nonneg _) (Real.abs_cos_le_one _)
  have hc : Integrable fun y : ℝ => G y • cexp (t * y * I) := by
    refine hG.integrable.norm.mono' (hG.integrable.aestronglyMeasurable.smul
      (by fun_prop : Continuous fun y : ℝ => cexp (t * y * I)).aestronglyMeasurable)
      (ae_of_all _ fun y => ?_)
    rw [norm_smul, ← ofReal_mul, norm_exp_ofReal_mul_I, mul_one]
  have e : ∀ y, G y * (1 - Real.cos (t * y)) = G y - G y * Real.cos (t * y) := fun y => by ring
  simp_rw [e]
  refine ⟨hG.integrable.sub hi, ?_⟩
  rw [integral_sub hG.integrable hi, hG.integral_eq_one, gap, cf_eq hG]
  congr 1
  have := integral_re hc
  simp only [RCLike.re_eq_complex_re] at this
  rw [← this]; congr 1; ext y
  rw [real_smul, re_ofReal_mul, ← ofReal_mul, exp_ofReal_mul_I_re]

theorem gap_nonneg {G : ℝ → ℝ} (hG : IsDensity G) (t : ℝ) : 0 ≤ gap G t := by
  rw [(gap_eq hG t).2]
  exact integral_nonneg fun y => mul_nonneg (hG.nonneg y) (by linarith [Real.cos_le_one (t * y)])

theorem gap_mul_le {G : ℝ → ℝ} (hG : IsDensity G) (k : ℕ) (t : ℝ) :
    gap G (k * t) ≤ k ^ 2 * gap G t := by
  rw [(gap_eq hG _).2, (gap_eq hG t).2, ← integral_const_mul]
  refine integral_mono (gap_eq hG _).1 ((gap_eq hG t).1.const_mul _) fun y => ?_
  have := mul_le_mul_of_nonneg_left (one_sub_cos_mul_le k (t * y)) (hG.nonneg y)
  simp only [mul_assoc] at this ⊢
  nlinarith

theorem continuous_gap {G : ℝ → ℝ} (hG : IsDensity G) : Continuous (gap G) := by
  have := continuous_cf hG; unfold gap; fun_prop

/-- The risk in the frequency domain, for an integrable kernel. -/
theorem R_fourier (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) {G : ℝ → ℝ}
    (hG : IsDensity G) (h2 : MemLp (fun x => (G x : ℂ)) 2) :
    Integrable (fun t => ‖cf G t‖ ^ 2 * (1 - q f t)) ∧
    Integrable (fun t => q f t * ‖cf G t - 1‖ ^ 2) ∧
    R f n (fun x => (G x : ℂ)) = (2 * Real.pi)⁻¹ * ((∫ t, ‖cf G t‖ ^ 2 * (1 - q f t)) / n +
      ∫ t, q f t * ‖cf G t - 1‖ ^ 2) := by
  have h1 : Integrable fun x => (G x : ℂ) := hG.integrable.ofReal
  have hGm : Measurable fun x => (G x : ℂ) := measurable_ofReal' hG
  have hfc : Integrable fun x => (f x : ℂ) := hf.integrable.ofReal
  obtain ⟨si, sf⟩ := fourier_smooth hf h1
  have s2 := (memLp_smooth hf hGm h2).1
  obtain ⟨g2, ge⟩ := plancherel h1 h2
  obtain ⟨m2, me⟩ := plancherel si s2
  have di : Integrable fun x => smooth (fun x => (G x : ℂ)) f x - (f x : ℂ) := si.sub hfc
  have d2 : MemLp (fun x => smooth (fun x => (G x : ℂ)) f x - (f x : ℂ)) 2 := s2.sub hf2
  obtain ⟨b2, be⟩ := plancherel di d2
  have hne : (-2 * Real.pi : ℝ) ≠ 0 := by simp [Real.pi_ne_zero]
  have ha : |(-2 * Real.pi : ℝ)⁻¹| = (2 * Real.pi)⁻¹ := by
    rw [abs_inv, abs_mul, abs_neg, abs_two, abs_of_pos Real.pi_pos]
  have e1 : (fun ξ => ‖𝓕 (fun x => (G x : ℂ)) ξ‖ ^ 2 -
      ‖𝓕 (smooth (fun x => (G x : ℂ)) f) ξ‖ ^ 2) = fun ξ =>
      (fun t => ‖cf G t‖ ^ 2 * (1 - q f t)) (-2 * Real.pi * ξ) := by
    ext ξ; simp only [sf, fourier_density hG, norm_mul, mul_pow, q]; ring
  have e2 : (fun ξ => ‖𝓕 (fun x => smooth (fun x => (G x : ℂ)) f x - (f x : ℂ)) ξ‖ ^ 2) =
      fun ξ => (fun t => q f t * ‖cf G t - 1‖ ^ 2) (-2 * Real.pi * ξ) := by
    ext ξ
    have : 𝓕 (fun x => smooth (fun x => (G x : ℂ)) f x - (f x : ℂ)) ξ =
        cf f (-2 * Real.pi * ξ) * (cf G (-2 * Real.pi * ξ) - 1) := by
      rw [mul_sub, mul_one, mul_comm, ← fourier_density hG, ← sf, ← fourier_density hf]
      simp only [Real.fourier_real_eq_integral_exp_smul, smul_sub]
      exact integral_sub (integrable_exp_smul si ξ) (integrable_exp_smul hfc ξ)
    simp only [this, norm_mul, mul_pow, q]
  have i1 := (sq_int g2).sub (sq_int m2)
  have i2 := sq_int b2
  have i1' : Integrable (fun ξ => ‖𝓕 (fun x => (G x : ℂ)) ξ‖ ^ 2 -
      ‖𝓕 (smooth (fun x => (G x : ℂ)) f) ξ‖ ^ 2) := i1
  have v1 : nsq (fun x => (G x : ℂ)) - nsq (smooth (fun x => (G x : ℂ)) f) =
      (2 * Real.pi)⁻¹ * ∫ t, ‖cf G t‖ ^ 2 * (1 - q f t) := by
    rw [← ge, ← me, nsq, nsq, ← integral_sub (sq_int g2) (sq_int m2), e1,
      Measure.integral_comp_mul_left (fun t => ‖cf G t‖ ^ 2 * (1 - q f t)), ha, smul_eq_mul]
  have v2 : nsq (fun x => smooth (fun x => (G x : ℂ)) f x - (f x : ℂ)) =
      (2 * Real.pi)⁻¹ * ∫ t, q f t * ‖cf G t - 1‖ ^ 2 := by
    rw [← be, nsq, e2, Measure.integral_comp_mul_left (fun t => q f t * ‖cf G t - 1‖ ^ 2), ha,
      smul_eq_mul]
  rw [e1] at i1'
  rw [e2] at i2
  refine ⟨(integrable_comp_mul_left_iff _ hne).1 i1', (integrable_comp_mul_left_iff _ hne).1 i2, ?_⟩
  rw [R, v1, v2]; ring

/-- A probability kernel that is not square integrable has infinite risk. -/
theorem mise_top_of_density (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) (hn : 0 < n)
    {G : ℝ → ℝ} (hG : IsDensity G) (h2 : ¬ MemLp (fun x => (G x : ℂ)) 2) :
    mise (linest G (n := n)) f = ∞ := by
  have hp := isProb_sample (n := n) hf
  have hGm := hG.measurable
  have h : ∀ X : Fin n → ℝ, ∫⁻ x, ENNReal.ofReal ((linest G X x - f x) ^ 2) = ∞ := by
    intro X
    by_contra hX
    have hd : MemLp (fun x => ((linest G X x - f x : ℝ) : ℂ)) 2 := by
      have := hf.measurable
      rw [memLp_two_iff (by unfold linest; fun_prop)]
      simp_rw [ofReal_norm_sq]; exact lt_top_iff_ne_top.2 hX
    have hl : MemLp (fun x => ((linest G X x : ℝ) : ℂ)) 2 :=
      (hd.add hf2).ae_eq (ae_of_all _ fun x => by simp)
    let i : Fin n := ⟨0, hn⟩
    have hs : MemLp (fun x => ((G (x - X i) : ℝ) : ℂ)) 2 := by
      refine (hl.const_mul (n : ℂ)).of_le ((measurable_ofReal' hG).comp
        (measurable_id.sub_const (X i))).aestronglyMeasurable (ae_of_all _ fun x => ?_)
      have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
      have h1 : G (x - X i) ≤ n * linest G X x := by
        rw [linest, ← mul_assoc, mul_inv_cancel₀ hn0.ne', one_mul]
        exact Finset.single_le_sum (f := fun j => G (x - X j)) (fun j _ => hG.nonneg _)
          (Finset.mem_univ i)
      rw [norm_mul, norm_real, norm_real, Complex.norm_natCast, Real.norm_of_nonneg (hG.nonneg _)]
      exact h1.trans (mul_le_mul_of_nonneg_left (le_abs_self _) hn0.le)
    refine h2 ?_
    have := memLp_translate (G := fun x => ((G (x - X i) : ℝ) : ℂ)) hs (-X i)
    simpa using this
  simp [mise, h]

theorem kernel_terms (z : ℂ) : (1 - z.re) ^ 2 ≤ ‖z - 1‖ ^ 2 ∧ 1 / 2 - (1 - z.re) ^ 2 ≤ ‖z‖ ^ 2 := by
  rw [← normSq_eq_norm_sq, ← normSq_eq_norm_sq, normSq_apply, normSq_apply]
  simp only [sub_re, one_re, sub_im, one_im, sub_zero]
  constructor
  · nlinarith [mul_self_nonneg z.im]
  · nlinarith [mul_self_nonneg z.im, sq_nonneg (2 * z.re - 1)]

theorem q_near (hf : IsDensity f) (hD : Delta f ≤ 1 / 40) (t : ℝ) (h1 : 1 ≤ t) :
    q f t ≤ 1 / 2 ∧ (t ≤ 2 → 1 / 200 ≤ q f t) := by
  obtain ⟨b1, b2⟩ := cf_bounds hf t
  have he := Real.exp_one_gt_d9
  have he' := Real.exp_one_lt_d9
  constructor
  · have h2 : Real.exp (-t ^ 2 / 2) ≤ 13 / 20 := by
      have h3 : Real.exp (-t ^ 2 / 2) ≤ Real.exp (-(1 / 2)) := Real.exp_le_exp.2 (by nlinarith)
      have h4 : Real.exp (-(1 / 2)) ^ 2 = (Real.exp 1)⁻¹ := by
        rw [← Real.exp_nat_mul, ← Real.exp_neg]; norm_num
      have h5 : (Real.exp 1)⁻¹ ≤ (13 / 20) ^ 2 := by
        rw [inv_le_comm₀ (by positivity) (by positivity)]; norm_num; linarith
      have := (pow_le_pow_iff_left₀ (Real.exp_pos _).le (by norm_num) two_ne_zero).1 (h4 ▸ h5)
      linarith
    have : ‖cf f t‖ ≤ 7 / 10 := by linarith
    unfold q; nlinarith [norm_nonneg (cf f t)]
  · intro h2
    have h3 : (13 / 100 : ℝ) ≤ Real.exp (-t ^ 2 / 2) := by
      have h3 : Real.exp (-2) ≤ Real.exp (-t ^ 2 / 2) := Real.exp_le_exp.2 (by nlinarith)
      have h4 : (13 / 100 : ℝ) ≤ Real.exp (-2) := by
        have e : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
        rw [Real.exp_neg, le_inv_comm₀ (by norm_num) (by positivity), e]; norm_num; nlinarith
      linarith
    have : (8 / 100 : ℝ) ≤ ‖cf f t‖ := by linarith
    unfold q; nlinarith

/-- **Theorem 2 (b).** If `Δ ≤ 1/40`, the risk of the average of any probability kernel, with any
bandwidth, is at least of order `n^(-4/5)`. -/
theorem theorem2b (hf : IsDensity f) (hf2 : MemLp (fun x => (f x : ℂ)) 2) (hD : Delta f ≤ 1 / 40)
    (hn : 0 < n) {G : ℝ → ℝ} (hG : IsDensity G) :
    ENNReal.ofReal ((25600 * Real.pi)⁻¹ * (n : ℝ) ^ (-(4 / 5) : ℝ)) ≤
      mise (linest G (n := n)) f := by
  by_cases h2 : MemLp (fun x => (G x : ℂ)) 2
  swap
  · rw [mise_top_of_density hf hf2 hn hG h2]; exact le_top
  have hG2 : MemLp G 2 := by simpa using! h2.re
  rw [mise_eq hf hf2 hn hG.measurable hG2]
  refine ENNReal.ofReal_le_ofReal ?_
  obtain ⟨i1, i2, hR⟩ := R_fourier (n := n) hf hf2 hG h2
  rw [hR]
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hn0 : (0 : ℝ) < n := by linarith
  have hgc := continuous_gap hG
  set b := ∫ t in (1 : ℝ)..2, gap G t ^ 2 with hb
  -- the integer frequency scale
  set k := ⌈(n : ℝ) ^ (1 / 5 : ℝ)⌉₊ with hk
  have hr1 : (1 : ℝ) ≤ (n : ℝ) ^ (1 / 5 : ℝ) := Real.one_le_rpow hn1 (by norm_num)
  have hkl : (n : ℝ) ^ (1 / 5 : ℝ) ≤ k := Nat.le_ceil _
  have hku : (k : ℝ) ≤ 2 * (n : ℝ) ^ (1 / 5 : ℝ) := by
    have := Nat.ceil_lt_add_one (a := (n : ℝ) ^ (1 / 5 : ℝ)) (by positivity)
    linarith
  have hk1 : (1 : ℝ) ≤ k := hr1.trans hkl
  have hk5 : (k : ℝ) ^ 5 ≤ 32 * n := by
    have h := pow_le_pow_left₀ (by positivity) hku 5
    rw [mul_pow, ← Real.rpow_natCast ((n : ℝ) ^ (1 / 5 : ℝ)), ← Real.rpow_mul hn0.le] at h
    norm_num at h; linarith
  -- squared bias on `[1, 2]`
  have hbias : 1 / 200 * b ≤ ∫ t, q f t * ‖cf G t - 1‖ ^ 2 := by
    rw [hb, intervalIntegral.integral_of_le (by norm_num), ← integral_Icc_eq_integral_Ioc,
      ← integral_const_mul]
    refine le_trans (setIntegral_mono_on ((hgc.pow 2).const_mul _).integrableOn_Icc
      i2.integrableOn measurableSet_Icc fun t ht => ?_)
      (setIntegral_le_integral i2 (ae_of_all _ fun t => mul_nonneg (q_nonneg f t) (by positivity)))
    exact mul_le_mul ((q_near hf hD t ht.1).2 ht.2) (kernel_terms _).1 (sq_nonneg _) (q_nonneg f t)
  -- variance on `[k, 2k]`
  have hvar : k / 4 - k ^ 5 * b / 2 ≤ ∫ t, ‖cf G t‖ ^ 2 * (1 - q f t) := by
    have hle : (k : ℝ) ≤ 2 * k := by linarith
    have hscale : ∫ t in (k : ℝ)..(2 * k), gap G t ^ 2 ≤ k ^ 5 * b := by
      have h := intervalIntegral.mul_integral_comp_mul_left (a := 1) (b := 2)
        (f := fun t => gap G t ^ 2) (k : ℝ)
      rw [mul_one, mul_comm (k : ℝ) 2] at h
      rw [← h]
      have : ∫ x in (1 : ℝ)..2, gap G (k * x) ^ 2 ≤ ∫ x in (1 : ℝ)..2, k ^ 4 * gap G x ^ 2 := by
        refine intervalIntegral.integral_mono_on (by norm_num)
          (Continuous.intervalIntegrable (by fun_prop) _ _)
          (Continuous.intervalIntegrable (by fun_prop) _ _) fun x _ => ?_
        have := pow_le_pow_left₀ (gap_nonneg hG _) (gap_mul_le hG k x) 2
        calc _ ≤ _ := this
          _ = _ := by ring
      rw [intervalIntegral.integral_const_mul] at this
      calc _ ≤ (k : ℝ) * (k ^ 4 * b) := by gcongr
        _ = _ := by ring
    have hi : IntervalIntegrable (fun t => gap G t ^ 2) volume (k : ℝ) (2 * k) :=
      (hgc.pow 2).intervalIntegrable _ _
    have hle2 : ∫ t in (k : ℝ)..(2 * k), 1 / 2 * (1 / 2 - gap G t ^ 2) ≤
        ∫ t, ‖cf G t‖ ^ 2 * (1 - q f t) := by
      rw [intervalIntegral.integral_of_le hle, ← integral_Icc_eq_integral_Ioc]
      refine le_trans (setIntegral_mono_on (Continuous.integrableOn_Icc (by fun_prop))
        i1.integrableOn measurableSet_Icc fun t ht => ?_)
        (setIntegral_le_integral i1 (ae_of_all _ fun t => mul_nonneg (by positivity)
          (sub_nonneg.2 (q_le_one hf t))))
      have h3 := (q_near hf hD t (hk1.trans ht.1)).1
      have h4 := (kernel_terms (cf G t)).2
      have h5 : 0 ≤ ‖cf G t‖ ^ 2 := by positivity
      unfold gap; nlinarith
    rw [intervalIntegral.integral_const_mul, intervalIntegral.integral_sub (by simp) hi,
      intervalIntegral.integral_const, smul_eq_mul] at hle2
    nlinarith
  have hvar0 : 0 ≤ ∫ t, ‖cf G t‖ ^ 2 * (1 - q f t) := integral_nonneg fun t =>
    mul_nonneg (by positivity) (sub_nonneg.2 (q_le_one hf t))
  have hb0 : 0 ≤ b := intervalIntegral.integral_nonneg (by norm_num) fun t _ => sq_nonneg _
  set V := ∫ t, ‖cf G t‖ ^ 2 * (1 - q f t)
  set B := ∫ t, q f t * ‖cf G t - 1‖ ^ 2
  -- combine, using only the fraction `1/3200` of the variance
  have hcomb : 1 / 12800 * (k / n) ≤ V / n + B := by
    have h3 : 1 / 3200 * ((k / 4 - k ^ 5 * b / 2) / n) ≤ V / n := by
      have h4 : (k / 4 - k ^ 5 * b / 2) / n ≤ V / n := by gcongr
      have h5 : 0 ≤ V / n := by positivity
      linarith
    have h6 : k ^ 5 * b / n ≤ 32 * b := by
      rw [div_le_iff₀ hn0]; nlinarith
    have h7 : (k / 4 - k ^ 5 * b / 2) / n = 1 / 4 * (k / n) - 1 / 2 * (k ^ 5 * b / n) := by ring
    rw [h7] at h3; linarith
  have hpow : (n : ℝ) ^ (-(4 / 5) : ℝ) ≤ k / n := by
    rw [le_div_iff₀ hn0]
    calc _ = (n : ℝ) ^ (1 / 5 : ℝ) := by
          nth_rw 2 [← Real.rpow_one (n : ℝ)]
          rw [← Real.rpow_add hn0]; norm_num
      _ ≤ _ := hkl
  have hp := Real.pi_pos
  calc _ = (2 * Real.pi)⁻¹ * (1 / 12800 * (n : ℝ) ^ (-(4 / 5) : ℝ)) := by
        rw [mul_inv, mul_inv]; ring
    _ ≤ (2 * Real.pi)⁻¹ * (1 / 12800 * (k / n)) := by gcongr
    _ ≤ _ := by gcongr

end SquaredKernel
