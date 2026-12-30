import SquaredKernel.Upper

/-! # Theorem 1 (d): integrated squared error of the squared kernel -/

open MeasureTheory Complex ProbabilityTheory
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {f : ℝ → ℝ} {n : ℕ}

/-! ### Translates of `K_s` have positive inner products -/

theorem pair_exponent (hs : s ≠ 0) (a b x : ℝ) :
    ((K s (x - a)) * (starRingEnd ℂ) (K s (x - b))).re = ((cexp
      (-(((s⁻¹).re : ℝ) : ℂ) * (x : ℂ) ^ 2 + ((a : ℂ) * s⁻¹ + b * (starRingEnd ℂ) s⁻¹) * x +
        -((a : ℂ) ^ 2 * s⁻¹ + b ^ 2 * (starRingEnd ℂ) s⁻¹) / 2))).re := by
  have hc : (starRingEnd ℂ) (K s (x - b)) = cexp (-((x : ℂ) - b) ^ 2 * (starRingEnd ℂ) s⁻¹ / 2) := by
    rw [K, ← exp_conj]; congr 1
    simp only [map_div₀, map_neg, map_pow, map_mul, conj_ofReal, map_ofNat, map_inv₀, ofReal_sub,
      map_sub]
    rw [div_eq_mul_inv, mul_inv]; ring
  have hk : K s (x - a) = cexp (-((x : ℂ) - a) ^ 2 * s⁻¹ / 2) := by
    rw [K]; congr 1; push_cast; rw [div_eq_mul_inv, mul_inv]; ring
  have hr : (((s⁻¹).re : ℝ) : ℂ) = (s⁻¹ + (starRingEnd ℂ) s⁻¹) / 2 := re_eq_add_conj _
  rw [hc, hk, ← Complex.exp_add, hr]; congr 2; ring

theorem pair_nonneg (hs : 0 < s.re) (a b : ℝ) :
    0 ≤ ∫ x, (K s (x - a) * (starRingEnd ℂ) (K s (x - b))).re := by
  have hs0 : s ≠ 0 := fun h => by simp [h] at hs
  have hp := inv_re_pos hs
  simp_rw [pair_exponent hs0]
  set p := (s⁻¹).re with hpd
  set w := (s⁻¹).im with hw
  have hin : s⁻¹ = p + w * I := (re_add_im _).symm
  have hcn : (starRingEnd ℂ) s⁻¹ = p - w * I := by
    rw [hin]; simp [sub_eq_add_neg]
  have hb : (-(p : ℂ)).re < 0 := by simp [hp]
  have hb' : 0 < ((p : ℂ)).re := by simpa using hp
  have hint := integrable_cexp_quadratic hb' ((a : ℂ) * s⁻¹ + b * (starRingEnd ℂ) s⁻¹)
    (-((a : ℂ) ^ 2 * s⁻¹ + b ^ 2 * (starRingEnd ℂ) s⁻¹) / 2)
  have h1 := integral_re hint
  simp only [RCLike.re_eq_complex_re] at h1
  rw [h1, integral_cexp_quadratic hb]
  have e1 : -((a : ℂ) ^ 2 * s⁻¹ + b ^ 2 * (starRingEnd ℂ) s⁻¹) / 2 -
      ((a : ℂ) * s⁻¹ + b * (starRingEnd ℂ) s⁻¹) ^ 2 / (4 * -(p : ℂ)) =
      ((-(a - b) ^ 2 * p / 4 - (a - b) ^ 2 * w ^ 2 / (4 * p) : ℝ) : ℂ) := by
    have hp0 : (p : ℂ) ≠ 0 := by exact_mod_cast hp.ne'
    rw [hcn, hin]; push_cast; field_simp; ring_nf; simp only [I_sq]; ring
  have e2 : (Real.pi / - -(p : ℂ)) ^ (1 / 2 : ℂ) = (((Real.pi / p) ^ (1 / 2 : ℝ) : ℝ) : ℂ) := by
    rw [neg_neg, ofReal_cpow (by positivity)]; push_cast; rfl
  rw [e1, e2, ← ofReal_exp, ← ofReal_mul, ofReal_re]
  positivity

theorem re_mul_conj_int {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) :
    Integrable fun x => (a x * (starRingEnd ℂ) (b x)).re := by
  have hm : AEStronglyMeasurable (fun x => (a x * (starRingEnd ℂ) (b x)).re) volume :=
    continuous_re.comp_aestronglyMeasurable
      (ha.aestronglyMeasurable.mul (continuous_conj.comp_aestronglyMeasurable hb.aestronglyMeasurable))
  refine (mul_int ha hb).mono' hm (ae_of_all _ fun x => ?_)
  refine (abs_re_le_norm _).trans_eq ?_
  rw [norm_mul, norm_conj]

/-- The numerator is never small: `‖ψ̂‖² ≥ ‖K_s‖²/n`. -/
theorem nsq_emp_ge (hs : 0 < s.re) (hn : 0 < n) (X : Fin n → ℝ) :
    nsq (K s) / n ≤ nsq (emp (K s) X) := by
  have hK := memLp_K hs
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have e : ∀ x, ‖emp (K s) X x‖ ^ 2 = ((n : ℝ)⁻¹) ^ 2 *
      ∑ i, ∑ j, (K s (x - X i) * (starRingEnd ℂ) (K s (x - X j))).re := by
    intro x
    rw [emp, norm_mul, mul_pow, norm_inv, Complex.norm_natCast]; congr 1
    rw [← normSq_eq_norm_sq, ← ofReal_re (normSq _), ← mul_conj, map_sum, Finset.sum_mul_sum]
    simp only [re_sum]
  have hi : ∀ i j, Integrable fun x => (K s (x - X i) * (starRingEnd ℂ) (K s (x - X j))).re :=
    fun i j => re_mul_conj_int (memLp_translate hK _) (memLp_translate hK _)
  simp_rw [nsq, e]
  rw [integral_const_mul, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hi i j]
  simp_rw [integral_finsetSum _ fun j (_ : j ∈ Finset.univ) => hi _ j]
  have hd : ∀ i, ∫ x, (K s (x - X i) * (starRingEnd ℂ) (K s (x - X i))).re = nsq (K s) := by
    intro i
    rw [← nsq_translate (K s) (X i), nsq]; congr 1; ext x
    rw [mul_conj, ofReal_re, normSq_eq_norm_sq]
  have h1 : ∀ i, nsq (K s) ≤ ∑ j, ∫ x, (K s (x - X i) * (starRingEnd ℂ) (K s (x - X j))).re := by
    intro i
    rw [← hd i]
    exact Finset.single_le_sum
      (f := fun j => ∫ x, (K s (x - X i) * (starRingEnd ℂ) (K s (x - X j))).re)
      (fun j _ => pair_nonneg hs _ _) (Finset.mem_univ i)
  have h2 : (n : ℝ) * nsq (K s) ≤
      ∑ i, ∑ j, ∫ x, (K s (x - X i) * (starRingEnd ℂ) (K s (x - X j))).re := by
    calc _ = ∑ _i : Fin n, nsq (K s) := by simp
      _ ≤ _ := Finset.sum_le_sum fun i _ => h1 i
  have h3 : ∫ x, ‖K s x‖ ^ 2 = nsq (K s) := rfl
  rw [h3]
  calc _ = ((n : ℝ)⁻¹) ^ 2 * (n * nsq (K s)) := by field_simp
    _ ≤ _ := by gcongr

/-! ### The numerator is of order one with overwhelming probability -/

theorem norm_emp_le (hs : 0 < s.re) (hn : 0 < n) (X : Fin n → ℝ) (x : ℝ) : ‖emp (K s) X x‖ ≤ 1 := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  rw [emp, norm_mul, norm_inv, Complex.norm_natCast]
  calc _ ≤ (n : ℝ)⁻¹ * ∑ i, ‖K s (x - X i)‖ := by gcongr; exact norm_sum_le _ _
    _ ≤ (n : ℝ)⁻¹ * ∑ _i : Fin n, 1 := by gcongr; exact norm_K_le hs _
    _ = 1 := by simp [hn0.ne']

/-- The projection of a translate on the smoothed Gaussian. -/
def proj (s : ℂ) (y : ℝ) : ℝ := ∫ x, (K s (x - y) * (starRingEnd ℂ) (smooth (K s) phi x)).re

theorem inner_le {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) :
    |∫ x, (a x * (starRingEnd ℂ) (b x)).re| ≤ √(nsq a) * √(nsq b) := by
  refine le_trans (abs_integral_le_integral_abs) (le_trans ?_ (cauchy_schwarz ha hb))
  refine integral_mono (re_mul_conj_int ha hb).abs (mul_int ha hb) fun x => ?_
  refine (abs_re_le_norm _).trans_eq ?_
  rw [norm_mul, norm_conj]

theorem abs_proj_le (hs : 0 < s.re) (y : ℝ) :
    |proj s y| ≤ √(nsq (K s)) * √(nsq (smooth (K s) phi)) := by
  have := inner_le (memLp_translate (memLp_K hs) y) (memLp_smooth_K hs isDensity_phi)
  rwa [nsq_translate] at this

theorem measurable_smooth_K (hf : IsDensity f) : Measurable (smooth (K s) f) :=
  measurable_smooth hf (continuous_K s).measurable

theorem measurable_proj : Measurable (proj s) := by
  have hm := measurable_smooth_K (s := s) isDensity_phi
  have h : Measurable fun p : ℝ × ℝ =>
      (K s (p.2 - p.1) * (starRingEnd ℂ) (smooth (K s) phi p.2)).re := by
    have := (continuous_K s).measurable
    have h2 := continuous_conj.measurable
    fun_prop
  exact (h.stronglyMeasurable.integral_prod_right' (ν := volume)).measurable

theorem mean_proj (hs : 0 < s.re) (hn : 0 < n) (X : Fin n → ℝ) :
    (n : ℝ)⁻¹ * ∑ i, proj s (X i) =
      ∫ x, (emp (K s) X x * (starRingEnd ℂ) (smooth (K s) phi x)).re := by
  have hm := memLp_smooth_K hs isDensity_phi
  simp only [proj]
  rw [← integral_finsetSum _ fun i _ => re_mul_conj_int (memLp_translate (memLp_K hs) _) hm,
    ← integral_const_mul]
  congr 1; ext x
  have : (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) := by push_cast; rfl
  rw [emp, this, mul_assoc, re_ofReal_mul, Finset.sum_mul, re_sum]

theorem integrable_smooth_phi (hs : 0 < s.re) : Integrable (smooth (K s) phi) := by
  have hr : 0 < ((1 + s)⁻¹).re := inv_re_pos (by simp; linarith)
  have h : ∀ x, ‖smooth (K s) phi x‖ =
      √(‖s‖ / ‖1 + s‖) * Real.exp (-(((1 + s)⁻¹).re / 2) * x ^ 2) := by
    intro x
    rw [← Real.sqrt_sq (norm_nonneg _), norm_smooth_sq hs, Real.sqrt_mul (by positivity)]
    congr 1
    rw [← Real.exp_half]; congr 1; ring
  refine (integrable_norm_iff (measurable_smooth_K isDensity_phi).aestronglyMeasurable).1 ?_
  simp_rw [h]
  exact (integrable_exp_neg_mul_sq (by positivity)).const_mul _

theorem expect_proj (hs : 0 < s.re) (hf : IsDensity f) :
    ∫ y, proj s y ∂law f =
      ∫ x, (smooth (K s) f x * (starRingEnd ℂ) (smooth (K s) phi x)).re := by
  have := hf.isProb
  have hm := measurable_smooth_K (s := s) isDensity_phi
  have hi := integrable_smooth_phi hs
  have hmeas : Measurable fun p : ℝ × ℝ =>
      (K s (p.2 - p.1) * (starRingEnd ℂ) (smooth (K s) phi p.2)) := by
    have := (continuous_K s).measurable
    have h2 := continuous_conj.measurable
    fun_prop
  have hint : Integrable (fun p : ℝ × ℝ => (K s (p.2 - p.1) *
      (starRingEnd ℂ) (smooth (K s) phi p.2))) ((law f).prod volume) := by
    refine Integrable.mono' (hi.norm.comp_snd (law f)) hmeas.aestronglyMeasurable
      (ae_of_all _ fun p => ?_)
    rw [norm_mul, norm_conj]
    exact mul_le_of_le_one_left (norm_nonneg _) (norm_K_le hs _)
  simp only [proj]
  rw [integral_integral_swap (f := fun y x =>
    (K s (x - y) * (starRingEnd ℂ) (smooth (K s) phi x)).re) hint.re]
  congr 1; ext x
  have hk : Integrable (fun y => K s (x - y)) (law f) :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop : Continuous _).aestronglyMeasurable
      (ae_of_all _ fun y => norm_K_le hs _)
  have := integral_re (hk.mul_const ((starRingEnd ℂ) (smooth (K s) phi x)))
  simp only [RCLike.re_eq_complex_re] at this
  rw [this, integral_mul_const]; rfl

theorem expect_proj_ge (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hf : IsDensity f)
    (hD : 8 * √(gammaSq s) * Delta f ≤ 1) :
    3 / 4 * nsq (smooth (K s) phi) ≤ ∫ y, proj s y ∂law f := by
  have hm := memLp_smooth_K hs isDensity_phi
  have hmf := memLp_smooth_K hs hf
  have hd : MemLp (fun x => smooth (K s) f x - smooth (K s) phi x) 2 := hmf.sub hm
  set μ := nsq (smooth (K s) phi) with hμ
  have hp : 0 < μ := nsq_smooth_pos hs
  have hg : nsq (K s) = gammaSq s * μ := by
    rw [← gammaSq_eq hs h1, ← hμ, div_mul_cancel₀ _ hp.ne']
  rw [expect_proj hs hf]
  have e : (fun x => (smooth (K s) f x * (starRingEnd ℂ) (smooth (K s) phi x)).re) = fun x =>
      ((smooth (K s) f x - smooth (K s) phi x) * (starRingEnd ℂ) (smooth (K s) phi x)).re +
      ‖smooth (K s) phi x‖ ^ 2 := by
    ext x
    rw [sub_mul, sub_re, mul_conj, ofReal_re, normSq_eq_norm_sq]; ring
  rw [e, integral_add (re_mul_conj_int hd hm) (sq_int hm)]
  have h2 := (abs_le.1 (inner_le hd hm)).1
  have h3 : √(nsq fun x => smooth (K s) f x - smooth (K s) phi x) ≤
      2 * Delta f * (√(gammaSq s) * √μ) := by
    rw [Real.sqrt_le_left (by have := Delta_nonneg f; positivity), mul_pow, mul_pow, mul_pow,
      Real.sq_sqrt (gammaSq_pos hs).le, Real.sq_sqrt hp.le, ← hg]
    refine (nsq_smooth_sub hs hf).trans_eq (by ring)
  have h4 : √(nsq fun x => smooth (K s) f x - smooth (K s) phi x) * √μ ≤ 1 / 4 * μ := by
    calc _ ≤ 2 * Delta f * (√(gammaSq s) * √μ) * √μ := by gcongr
      _ = 2 * Delta f * √(gammaSq s) * (√μ * √μ) := by ring
      _ = 2 * Delta f * √(gammaSq s) * μ := by rw [Real.mul_self_sqrt hp.le]
      _ ≤ _ := by gcongr; linarith
  have h5 : ∫ x, ‖smooth (K s) phi x‖ ^ 2 = μ := rfl
  rw [h5]; linarith

/-- If the average projection is at least half its Gaussian value, so is the numerator. -/
theorem nsq_emp_good (hs : 0 < s.re) (hn : 0 < n) (X : Fin n → ℝ)
    (h : nsq (smooth (K s) phi) / 2 ≤ (n : ℝ)⁻¹ * ∑ i, proj s (X i)) :
    nsq (smooth (K s) phi) / 4 ≤ nsq (emp (K s) X) := by
  have hp := nsq_smooth_pos hs
  have h1 := (abs_le.1 (inner_le (memLp_emp (memLp_K hs) X) (memLp_smooth_K hs isDensity_phi))).2
  rw [← mean_proj hs hn] at h1
  set μ := nsq (smooth (K s) phi)
  have h2 : √μ / 2 ≤ √(nsq (emp (K s) X)) := by
    have h3 : 0 < √μ := Real.sqrt_pos.2 hp
    have h4 : μ = √μ * √μ := (Real.mul_self_sqrt hp.le).symm
    have : √μ / 2 * √μ ≤ √(nsq (emp (K s) X)) * √μ := by
      calc _ = μ / 2 := by nth_rw 3 [h4]; ring
        _ ≤ _ := h.trans h1
    exact le_of_mul_le_mul_right this h3
  have h5 := pow_le_pow_left₀ (by positivity) h2 2
  rw [div_pow, Real.sq_sqrt hp.le, Real.sq_sqrt (nsq_nonneg _)] at h5
  linarith

/-- Hoeffding's inequality for the average projection. -/
theorem prob_bad (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hf : IsDensity f) (hn : 0 < n)
    (hD : 8 * √(gammaSq s) * Delta f ≤ 1) :
    (sample f n) {X | (n : ℝ)⁻¹ * ∑ i, proj s (X i) < nsq (smooth (K s) phi) / 2} ≤
      ENNReal.ofReal (Real.exp (-(n / (32 * gammaSq s)))) := by
  have := hf.isProb
  have hP := isProb_sample (n := n) hf
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  set μ := nsq (smooth (K s) phi) with hμ
  have hp : 0 < μ := nsq_smooth_pos hs
  have hg : nsq (K s) = gammaSq s * μ := by
    rw [← gammaSq_eq hs h1, ← hμ, div_mul_cancel₀ _ hp.ne']
  have hg0 := gammaSq_pos hs
  set B := √(nsq (K s)) * √μ with hB
  have hB0 : 0 < B := by rw [hB, hg]; positivity
  have hB2 : B ^ 2 = gammaSq s * μ ^ 2 := by
    rw [hB, mul_pow, Real.sq_sqrt (nsq_nonneg _), Real.sq_sqrt hp.le, hg]; ring
  have hsub : HasSubgaussianMGF (fun y => -proj s y - ∫ y, -proj s y ∂law f)
      ((‖B - -B‖₊ / 2) ^ 2) (law f) := by
    refine hasSubgaussianMGF_of_mem_Icc measurable_proj.neg.aemeasurable (ae_of_all _ fun y => ?_)
    obtain ⟨h2, h3⟩ := abs_le.1 (abs_proj_le hs y)
    exact ⟨by linarith, by linarith⟩
  set Y : ℝ → ℝ := fun y => -proj s y - ∫ y, -proj s y ∂law f
  have hYm : Measurable Y := measurable_proj.neg.sub_const _
  have hind : iIndepFun (fun (i : Fin n) (X : Fin n → ℝ) => Y (X i)) (sample f n) :=
    iIndepFun_pi (X := fun _ => Y) fun i => hYm.aemeasurable
  have hsubi : ∀ i ∈ (Finset.univ : Finset (Fin n)),
      HasSubgaussianMGF (fun X : Fin n → ℝ => Y (X i)) ((‖B - -B‖₊ / 2) ^ 2) (sample f n) := by
    intro i _
    have hmp := measurePreserving_eval (fun _ : Fin n => law f) i
    refine HasSubgaussianMGF.of_map (X := Y) hmp.measurable.aemeasurable ?_
    rw [show Measure.map (fun X : Fin n → ℝ => X i) (sample f n) = law f from hmp.map_eq]
    exact hsub
  have hE := expect_proj_ge hs h1 hf hD
  have hε : (0 : ℝ) ≤ n * μ / 4 := by positivity
  have hH := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun hind hsubi hε
  have hc : ((∑ _i : Fin n, (‖B - -B‖₊ / 2) ^ 2 : ℝ≥0) : ℝ) = n * (gammaSq s * μ ^ 2) := by
    rw [← hB2]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, NNReal.coe_mul,
      NNReal.coe_natCast, NNReal.coe_pow, NNReal.coe_div, coe_nnnorm, NNReal.coe_ofNat]
    rw [Real.norm_of_nonneg (by linarith)]; ring
  have hsubset : {X : Fin n → ℝ | (n : ℝ)⁻¹ * ∑ i, proj s (X i) < μ / 2} ⊆
      {X | n * μ / 4 ≤ ∑ i, Y (X i)} := by
    intro X hX
    simp only [Set.mem_setOf_eq] at hX ⊢
    have h2 : ∑ i, Y (X i) = n * (∫ y, proj s y ∂law f) - ∑ i, proj s (X i) := by
      simp only [Y, integral_neg, sub_neg_eq_add, Finset.sum_add_distrib, Finset.sum_neg_distrib]
      simp; ring
    rw [inv_mul_lt_iff₀ hn0] at hX
    rw [h2]; nlinarith
  refine (measure_mono hsubset).trans ?_
  rw [← ofReal_measureReal]
  refine ENNReal.ofReal_le_ofReal (hH.trans_eq ?_)
  rw [hc]; congr 1; field_simp; ring

/-! ### Theorem 1 (d) -/

theorem lint_density (hf : IsDensity f) {M : ℝ} (hM : ∀ x, f x ≤ M) :
    ∫⁻ x, ENNReal.ofReal (f x ^ 2) ≤ ENNReal.ofReal M := by
  have hM0 : 0 ≤ M := (hf.nonneg 0).trans (hM 0)
  calc _ ≤ ∫⁻ x, ENNReal.ofReal M * ENNReal.ofReal (f x) := by
        refine lintegral_mono fun x => ?_
        rw [← ENNReal.ofReal_mul hM0]
        exact ENNReal.ofReal_le_ofReal (by nlinarith [hf.nonneg x, hM x])
    _ = _ := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
          ← ofReal_integral_eq_lintegral_ofReal hf.integrable (ae_of_all _ hf.nonneg),
          hf.integral_eq_one]; simp

theorem phat_nonneg (X : Fin n → ℝ) (x : ℝ) : 0 ≤ phat s X x :=
  div_nonneg (by positivity) (nsq_nonneg _)

theorem phat_le (hs : 0 < s.re) (hn : 0 < n) (X : Fin n → ℝ) {c : ℝ} (hc : 0 < c)
    (h : c ≤ nsq (emp (K s) X)) (x : ℝ) : phat s X x ≤ 1 / c := by
  have h1 := norm_emp_le hs hn X x
  have h2 : ‖emp (K s) X x‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg (emp (K s) X x)]
  exact div_le_div₀ zero_le_one h2 hc h

theorem lint_phat (hs : 0 < s.re) (X : Fin n → ℝ) : ∫⁻ x, ENNReal.ofReal (phat s X x) ≤ 1 := by
  have hi : Integrable (phat s X) := (sq_int (memLp_emp (memLp_K hs) X)).div_const _
  rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ (phat_nonneg X))]
  refine (ENNReal.ofReal_le_ofReal (integral_normalized _)).trans (by simp)

/-- On the bad event the integrated squared error is at most of order `n`. -/
theorem ise_bad (hs : 0 < s.re) (hf : IsDensity f) (hn : 0 < n) {M : ℝ} (hM : ∀ x, f x ≤ M)
    (X : Fin n → ℝ) : ∫⁻ x, ENNReal.ofReal ((phat s X x - f x) ^ 2) ≤
      ENNReal.ofReal (n / nsq (K s) + M) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hK : 0 < nsq (K s) := by
    rw [nsq_K]; have := inv_re_pos hs; have := Real.pi_pos; positivity
  have hM0 : 0 ≤ M := (hf.nonneg 0).trans (hM 0)
  have hb : ∀ x, phat s X x ≤ n / nsq (K s) := fun x => by
    have := phat_le hs hn X (by positivity) (nsq_emp_ge hs hn X) x
    rwa [one_div_div] at this
  have hfm := hf.measurable
  calc _ ≤ ∫⁻ x, (ENNReal.ofReal (n / nsq (K s)) * ENNReal.ofReal (phat s X x) +
        ENNReal.ofReal (f x ^ 2)) := by
        refine lintegral_mono fun x => ?_
        have h0 := phat_nonneg (s := s) X x
        rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity)
          (by positivity)]
        exact ENNReal.ofReal_le_ofReal (by nlinarith [hb x, hf.nonneg x, mul_nonneg h0 (hf.nonneg x)])
    _ ≤ ENNReal.ofReal (n / nsq (K s)) * 1 + ENNReal.ofReal M := by
        rw [lintegral_add_right _ (by fun_prop), lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        gcongr
        · exact lint_phat hs X
        · exact lint_density hf hM
    _ = _ := by rw [mul_one, ENNReal.ofReal_add (by positivity) hM0]

/-- On the good event the integrated squared error is controlled by the Hellinger distance. -/
theorem ise_good (hs : 0 < s.re) (hf : IsDensity f) (hn : 0 < n) {M : ℝ} (hM : ∀ x, f x ≤ M)
    (X : Fin n → ℝ) (h : nsq (smooth (K s) phi) / 4 ≤ nsq (emp (K s) X)) :
    ∫⁻ x, ENNReal.ofReal ((phat s X x - f x) ^ 2) ≤
      ENNReal.ofReal (2 * (4 / nsq (smooth (K s) phi) + M)) *
        ∫⁻ x, ENNReal.ofReal ((√(phat s X x) - √(f x)) ^ 2) := by
  have hp := nsq_smooth_pos hs
  have hM0 : 0 ≤ M := (hf.nonneg 0).trans (hM 0)
  rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun x => ?_
  rw [← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  have hb := phat_le hs hn X (by positivity) h x
  rw [one_div_div] at hb
  have e1 := Real.sq_sqrt (phat_nonneg (s := s) X x)
  have e2 := Real.sq_sqrt (hf.nonneg x)
  set u := √(phat s X x)
  set v := √(f x)
  have : (phat s X x - f x) ^ 2 = (u + v) ^ 2 * (u - v) ^ 2 := by rw [← e1, ← e2]; ring
  rw [this]
  gcongr
  nlinarith [sq_nonneg (u - v), hM x]

theorem exp_tail {a : ℝ} (ha : 0 < a) (hn : 0 < n) :
    Real.exp (-(n / a)) ≤ 2 * a ^ 2 / (n : ℝ) ^ 2 := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have h := Real.quadratic_le_exp_of_nonneg (x := n / a) (by positivity)
  have h2 : (n / a) ^ 2 / 2 ≤ Real.exp (n / a) := by
    have : (0 : ℝ) ≤ n / a := by positivity
    linarith
  rw [Real.exp_neg]
  calc _ ≤ ((n / a) ^ 2 / 2)⁻¹ := by gcongr
    _ = _ := by field_simp

/-- **Theorem 1 (d).** For densities bounded by `M` and close enough to the Gaussian, the mean
integrated squared error of the squared kernel is at most `C (1/n + Δ²)`. -/
theorem theorem1d (hs : 0 < s.re) (h1 : ‖s‖ = 1) (M : ℝ) : ∃ C > 0, ∃ D > 0, ∀ f, IsDensity f →
    (∀ x, f x ≤ M) → Delta f ≤ D → ∀ n : ℕ, 0 < n →
    mise (phat s (n := n)) f ≤ ENNReal.ofReal (C * (1 / n + Delta f ^ 2)) := by
  have hg := gammaSq_pos hs
  have hp := nsq_smooth_pos hs
  have hK : 0 < nsq (K s) := by
    rw [nsq_K]; have := inv_re_pos hs; have := Real.pi_pos; positivity
  set γ := √(gammaSq s)
  have hγ : 0 < γ := Real.sqrt_pos.2 hg
  set A := 2 * (4 / nsq (smooth (K s) phi) + |M|) with hA
  set a := 32 * gammaSq s with ha
  have hA0 : 0 < A := by positivity
  have ha0 : 0 < a := by positivity
  set C1 := A * (8 * γ ^ 2 + 2 * (1 + 4 * γ) ^ 2)
  set C2 := (1 / nsq (K s) + |M|) * (2 * a ^ 2)
  refine ⟨C1 + C2, by positivity, 1 / (8 * γ), by positivity, fun f hf hM hD n hn => ?_⟩
  have hP := isProb_sample (n := n) hf
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hD0 := Delta_nonneg f
  have hM0 : 0 ≤ M := (hf.nonneg 0).trans (hM 0)
  have hMa : |M| = M := abs_of_nonneg hM0
  have hD' : 8 * γ * Delta f ≤ 1 := by rw [le_div_iff₀ (by positivity)] at hD; linarith
  set Bad : Set (Fin n → ℝ) :=
    {X | (n : ℝ)⁻¹ * ∑ i, proj s (X i) < nsq (smooth (K s) phi) / 2}
  have hBm : MeasurableSet Bad := by
    have := measurable_proj (s := s)
    exact measurableSet_lt (by fun_prop) measurable_const
  have hgood : ∫⁻ X in Badᶜ, (∫⁻ x, ENNReal.ofReal ((phat s X x - f x) ^ 2)) ∂sample f n ≤
      ENNReal.ofReal (C1 * (1 / n + Delta f ^ 2)) := by
    calc _ ≤ ∫⁻ X in Badᶜ, ENNReal.ofReal A *
          (∫⁻ x, ENNReal.ofReal ((√(phat s X x) - √(f x)) ^ 2)) ∂sample f n := by
          refine setLIntegral_mono_ae' hBm.compl (ae_of_all _ fun X hX => ?_)
          rw [hA, hMa]
          exact ise_good hs hf hn hM X (nsq_emp_good hs hn X (not_lt.1 hX))
      _ ≤ ∫⁻ X, ENNReal.ofReal A *
          (∫⁻ x, ENNReal.ofReal ((√(phat s X x) - √(f x)) ^ 2)) ∂sample f n :=
          setLIntegral_le_lintegral _ _
      _ = ENNReal.ofReal A * hrisk (phat s (n := n)) f := by
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]; rfl
      _ ≤ ENNReal.ofReal A * ENNReal.ofReal ((2 * γ / √n + (1 + 4 * γ) * Delta f) ^ 2) := by
          gcongr; exact theorem1b hs h1 hf hn
      _ ≤ _ := by
          rw [← ENNReal.ofReal_mul hA0.le]
          refine ENNReal.ofReal_le_ofReal ?_
          have e0 : C1 * (1 / n + Delta f ^ 2) =
              A * ((8 * γ ^ 2 + 2 * (1 + 4 * γ) ^ 2) * (1 / n + Delta f ^ 2)) := by
            simp only [C1]; ring
          rw [e0]
          refine mul_le_mul_of_nonneg_left ?_ hA0.le
          have e1 : (2 * γ / √n) ^ 2 = 4 * γ ^ 2 * (1 / n) := by
            rw [div_pow, mul_pow, Real.sq_sqrt hn0.le]; ring
          have e2 : ((1 + 4 * γ) * Delta f) ^ 2 = (1 + 4 * γ) ^ 2 * Delta f ^ 2 := by ring
          have h3 : 0 ≤ 8 * γ ^ 2 * Delta f ^ 2 := by positivity
          have h4 : 0 ≤ 2 * (1 + 4 * γ) ^ 2 * (1 / (n : ℝ)) := by positivity
          nlinarith [sq_nonneg (2 * γ / √n - (1 + 4 * γ) * Delta f)]
  have hbad : ∫⁻ X in Bad, (∫⁻ x, ENNReal.ofReal ((phat s X x - f x) ^ 2)) ∂sample f n ≤
      ENNReal.ofReal (C2 * (1 / n + Delta f ^ 2)) := by
    calc _ ≤ ∫⁻ _ in Bad, ENNReal.ofReal (n / nsq (K s) + M) ∂sample f n :=
          lintegral_mono fun X => ise_bad hs hf hn hM X
      _ = ENNReal.ofReal (n / nsq (K s) + M) * sample f n Bad := setLIntegral_const _ _
      _ ≤ ENNReal.ofReal (n / nsq (K s) + M) * ENNReal.ofReal (2 * a ^ 2 / (n : ℝ) ^ 2) := by
          gcongr
          exact (prob_bad hs h1 hf hn hD').trans (ENNReal.ofReal_le_ofReal (exp_tail ha0 hn))
      _ ≤ _ := by
          rw [← ENNReal.ofReal_mul (by positivity)]
          refine ENNReal.ofReal_le_ofReal ?_
          have h3 : n / nsq (K s) + M ≤ n * (1 / nsq (K s) + |M|) := by
            rw [hMa, mul_add, mul_one_div]; gcongr; nlinarith
          calc _ ≤ n * (1 / nsq (K s) + |M|) * (2 * a ^ 2 / (n : ℝ) ^ 2) := by gcongr
            _ = C2 * (1 / n) := by simp only [C2]; field_simp
            _ ≤ _ := by gcongr; nlinarith [sq_nonneg (Delta f)]
  rw [mise, ← lintegral_add_compl _ hBm, add_mul, add_comm (C1 * _),
    ENNReal.ofReal_add (by positivity) (by positivity)]
  exact add_le_add hbad hgood

end SquaredKernel
