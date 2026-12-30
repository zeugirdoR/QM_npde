import SquaredKernel.Gauss

/-! # Theorem 1 (a), (b): the squared kernel has risk of order `1/n` -/

open MeasureTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {f : ℝ → ℝ} {n : ℕ}

/-- Cauchy–Schwarz. -/
theorem cauchy_schwarz {a b : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) :
    ∫ x, ‖a x‖ * ‖b x‖ ≤ √(nsq a) * √(nsq b) := by
  set T := ∫ x, ‖a x‖ * ‖b x‖
  have hT : 0 ≤ T := integral_nonneg fun x => by positivity
  have h : ∀ p q : ℝ, 0 ≤ p ^ 2 * nsq a + q ^ 2 * nsq b - 2 * p * q * T := fun p q => by
    rw [← (integral_sq_comb ha hb p q).2]; exact integral_nonneg fun x => by positivity
  rw [← Real.sqrt_mul (nsq_nonneg a)]
  refine Real.le_sqrt_of_sq_le ?_
  rcases (nsq_nonneg b).eq_or_lt with h0 | h0
  · have h1 := h 1 ((nsq a + 1) / (2 * T))
    rcases hT.eq_or_lt with hT0 | hT0
    · rw [← hT0, ← h0]; simp
    · rw [← h0] at h1
      have : 2 * 1 * ((nsq a + 1) / (2 * T)) * T = nsq a + 1 := by field_simp
      rw [this] at h1; linarith
  · have h1 := h (nsq b) T
    have : 0 ≤ nsq b * (nsq a * nsq b - T ^ 2) := by nlinarith
    linarith [nonneg_of_mul_nonneg_right this h0]

theorem memLp_translate {G : ℝ → ℂ} (h : MemLp G 2) (a : ℝ) : MemLp (fun x => G (x - a)) 2 :=
  h.comp_measurePreserving (measurePreserving_sub_right volume a)

theorem nsq_translate (G : ℝ → ℂ) (a : ℝ) : nsq (fun x => G (x - a)) = nsq G :=
  integral_sub_right_eq_self (fun x => ‖G x‖ ^ 2) a

theorem memLp_emp {G : ℝ → ℂ} (h : MemLp G 2) (X : Fin n → ℝ) : MemLp (emp G X) 2 :=
  (memLp_finsetSum _ fun i _ => memLp_translate h (X i)).const_mul _

theorem memLp_smooth_K (hs : 0 < s.re) (hf : IsDensity f) : MemLp (smooth (K s) f) 2 :=
  (memLp_smooth hf (continuous_K s).measurable (memLp_K hs)).1

/-! ### The distance `Δ` -/

theorem ofReal_norm_sq (x : ℝ) : ‖(x : ℂ)‖ ^ 2 = x ^ 2 := by
  rw [norm_real, Real.norm_eq_abs, sq_abs]

theorem memLp_sqrt (hf : IsDensity f) : MemLp (fun x => ((√(f x) : ℝ) : ℂ)) 2 := by
  have := hf.measurable
  rw [memLp_two_iff_integrable_sq_norm (by fun_prop)]
  simp_rw [ofReal_norm_sq, Real.sq_sqrt (hf.nonneg _)]
  exact hf.integrable

theorem Delta_nonneg (f : ℝ → ℝ) : 0 ≤ Delta f := Real.sqrt_nonneg _

theorem Delta_sq (f : ℝ → ℝ) : Delta f ^ 2 = ∫ x, (√(f x) - √(phi x)) ^ 2 :=
  Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)

theorem memLp_sqrt_sub (hf : IsDensity f) :
    MemLp (fun x => ((√(f x) - √(phi x) : ℝ) : ℂ)) 2 := by
  simpa using! (memLp_sqrt hf).sub (memLp_sqrt isDensity_phi)

theorem Delta_eq (f : ℝ → ℝ) : Delta f = √(nsq fun x => ((√(f x) - √(phi x) : ℝ) : ℂ)) := by
  simp_rw [Delta, nsq, ofReal_norm_sq]

/-- `‖f - φ‖₁ ≤ 2Δ`. -/
theorem l1_le (hf : IsDensity f) : ∫ x, |f x - phi x| ≤ 2 * Delta f := by
  have h1 := memLp_sqrt_sub hf
  have h2 : MemLp (fun x => ((√(f x) + √(phi x) : ℝ) : ℂ)) 2 := by
    simpa using! (memLp_sqrt hf).add (memLp_sqrt isDensity_phi)
  have h3 := cauchy_schwarz h1 h2
  rw [← Delta_eq] at h3
  have h4 : nsq (fun x => ((√(f x) + √(phi x) : ℝ) : ℂ)) ≤ 2 ^ 2 := by
    have hi : Integrable fun x => 2 * f x + 2 * phi x :=
      (hf.integrable.const_mul 2).add (isDensity_phi.integrable.const_mul 2)
    calc _ ≤ ∫ x, (2 * f x + 2 * phi x) := by
          refine integral_mono (sq_int h2) hi fun x => ?_
          simp only [ofReal_norm_sq]
          nlinarith [Real.sq_sqrt (hf.nonneg x), Real.sq_sqrt (phi_pos x).le,
            sq_nonneg (√(f x) - √(phi x))]
      _ = 2 ^ 2 := by
          rw [integral_add (hf.integrable.const_mul 2) (isDensity_phi.integrable.const_mul 2),
            integral_const_mul, integral_const_mul, hf.integral_eq_one,
            isDensity_phi.integral_eq_one]; norm_num
  have h5 : √(nsq fun x => ((√(f x) + √(phi x) : ℝ) : ℂ)) ≤ 2 :=
    (Real.sqrt_le_sqrt h4).trans_eq (Real.sqrt_sq (by norm_num))
  have h6 : ∀ x, ‖((√(f x) - √(phi x) : ℝ) : ℂ)‖ * ‖((√(f x) + √(phi x) : ℝ) : ℂ)‖ =
      |f x - phi x| := by
    intro x
    rw [← norm_mul, ← ofReal_mul, norm_real, Real.norm_eq_abs]; congr 1
    nlinarith [Real.sq_sqrt (hf.nonneg x), Real.sq_sqrt (phi_pos x).le]
  simp_rw [h6] at h3
  nlinarith [Delta_nonneg f]

theorem smooth_sub (hs : 0 < s.re) (hf : IsDensity f) (x : ℝ) :
    ‖smooth (K s) f x - smooth (K s) phi x‖ ≤ ∫ y, |f y - phi y| * ‖K s (x - y)‖ := by
  have hb : ∀ g : ℝ → ℝ, Integrable g → Integrable fun y => g y • K s (x - y) := fun g hg => by
    refine hg.norm.mono' (hg.aestronglyMeasurable.smul
      (by fun_prop : Continuous fun y => K s (x - y)).aestronglyMeasurable)
      (ae_of_all _ fun y => ?_)
    rw [norm_smul]; exact mul_le_of_le_one_right (norm_nonneg _) (norm_K_le hs _)
  rw [smooth, smooth, integral_law hf, integral_law isDensity_phi,
    ← integral_sub (hb _ hf.integrable) (hb _ isDensity_phi.integrable)]
  refine (norm_integral_le_integral_norm _).trans_eq ?_
  congr 1; ext y; rw [← sub_smul, norm_smul, Real.norm_eq_abs]

/-- `‖K * (f - φ)‖² ≤ 4Δ²‖K‖²`. -/
theorem nsq_smooth_sub (hs : 0 < s.re) (hf : IsDensity f) :
    nsq (fun x => smooth (K s) f x - smooth (K s) phi x) ≤ 4 * Delta f ^ 2 * nsq (K s) := by
  set I := ∫ x, |f x - phi x| with hI
  have hdi : Integrable fun x => |f x - phi x| := (hf.integrable.sub isDensity_phi.integrable).abs
  have hI0 : 0 ≤ I := integral_nonneg fun x => abs_nonneg _
  have hI2 : I ≤ 2 * Delta f := l1_le hf
  have hd := (memLp_smooth_K hs hf).sub (memLp_smooth_K hs isDensity_phi)
  rcases hI0.eq_or_lt with h0 | h0
  · have hz : ∀ᵐ y, |f y - phi y| = 0 :=
      (integral_eq_zero_iff_of_nonneg (fun y => abs_nonneg _) hdi).1 h0.symm
    have : ∀ x, ‖smooth (K s) f x - smooth (K s) phi x‖ ^ 2 = 0 := by
      intro x
      have h1 := smooth_sub hs hf x
      have h2 : ∫ y, |f y - phi y| * ‖K s (x - y)‖ = 0 := by
        refine integral_eq_zero_of_ae ?_
        filter_upwards [hz] with y hy; simp [hy]
      rw [h2] at h1
      have := le_antisymm h1 (norm_nonneg _)
      rw [this]; ring
    simp_rw [nsq, this, integral_zero]
    have := integral_nonneg (μ := volume) (f := fun x => ‖K s x‖ ^ 2) fun x => by positivity
    positivity
  · set h : ℝ → ℝ := fun x => |f x - phi x| / I
    have hh : IsDensity h := by
      refine ⟨?_, fun x => by positivity, ?_⟩
      · have := hf.measurable; have := isDensity_phi.measurable; fun_prop
      · rw [integral_div, ← hI, div_self h0.ne']
    let G : ℝ → ℂ := fun u => ((‖K s u‖ : ℝ) : ℂ)
    have hG : Continuous G := by fun_prop
    have hGn : ∀ u, ‖G u‖ = ‖K s u‖ := fun u => by simp [G]
    have hG2 : MemLp G 2 := by
      refine (memLp_K hs).of_le hG.aestronglyMeasurable (ae_of_all _ fun u => (hGn u).le)
    obtain ⟨m1, m2⟩ := memLp_smooth hh hG.measurable hG2
    have hGK : nsq G = nsq (K s) := by simp_rw [nsq, hGn]
    have hle : ∀ x, ‖smooth (K s) f x - smooth (K s) phi x‖ ^ 2 ≤ I ^ 2 * ‖smooth G h x‖ ^ 2 := by
      intro x
      have h1 := smooth_sub hs hf x
      have h2 : smooth G h x = ((∫ y, h y * ‖K s (x - y)‖ : ℝ) : ℂ) := by
        rw [smooth, integral_law hh, ← integral_complex_ofReal]; congr 1; ext y; simp [G]
      have h3 : ∫ y, |f y - phi y| * ‖K s (x - y)‖ = I * ∫ y, h y * ‖K s (x - y)‖ := by
        rw [← integral_const_mul]; congr 1; ext y; simp only [h]; field_simp
      have h4 : 0 ≤ ∫ y, h y * ‖K s (x - y)‖ :=
        integral_nonneg fun y => mul_nonneg (hh.nonneg y) (norm_nonneg _)
      rw [h2, ofReal_norm_sq, ← mul_pow, ← h3]
      exact pow_le_pow_left₀ (norm_nonneg _) h1 2
    calc _ ≤ ∫ x, I ^ 2 * ‖smooth G h x‖ ^ 2 :=
          integral_mono (sq_int hd) ((sq_int m1).const_mul _) hle
      _ = I ^ 2 * nsq (smooth G h) := by rw [integral_const_mul]; rfl
      _ ≤ (2 * Delta f) ^ 2 * nsq (K s) := by
          rw [← hGK]
          exact mul_le_mul (pow_le_pow_left₀ hI0 hI2 2) m2 (nsq_nonneg _) (by positivity)
      _ = _ := by ring

/-! ### Theorem 1 (a), (b) -/

theorem gammaSq_pos (hs : 0 < s.re) : 0 < gammaSq s := by
  have := norm_pos_iff.2 (one_add_ne hs); unfold gammaSq; positivity

/-- For each sample, the squared distance of `√p̂` from `√φ` is controlled by the numerator. -/
theorem sample_bound (hs : 0 < s.re) (h1 : ‖s‖ = 1) {g : ℝ → ℂ} (hg : MemLp g 2) :
    ∫⁻ x, ENNReal.ofReal ((√(‖g x‖ ^ 2 / nsq g) - √(phi x)) ^ 2) ≤
      ENNReal.ofReal (2 / nsq (smooth (K s) phi)) *
        ∫⁻ x, ENNReal.ofReal (‖g x - smooth (K s) phi x‖ ^ 2) := by
  have hm := memLp_smooth_K hs isDensity_phi
  have hp := nsq_smooth_pos hs
  obtain ⟨hi, hle⟩ := lemma2 hg hm hp
  simp_rw [norm_smooth_unit hs h1] at hi hle
  have hdl : ∫⁻ x, ENNReal.ofReal (‖g x - smooth (K s) phi x‖ ^ 2) =
      ENNReal.ofReal (nsq fun x => g x - smooth (K s) phi x) := lintegral_nsq (hg.sub hm)
  rw [hdl, ← ofReal_integral_eq_lintegral_ofReal hi
    (ae_of_all _ fun x => sq_nonneg _), ← ENNReal.ofReal_mul (by positivity)]
  refine ENNReal.ofReal_le_ofReal (hle.trans_eq ?_)
  ring

theorem risk_to_phi (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hf : IsDensity f) (hn : 0 < n) :
    ∫⁻ X, (∫⁻ x, ENNReal.ofReal ((√(phat s X x) - √(phi x)) ^ 2)) ∂sample f n ≤
      ENNReal.ofReal (2 / nsq (smooth (K s) phi) * ((nsq (K s) - nsq (smooth (K s) f)) / n +
        nsq (fun x => smooth (K s) f x - smooth (K s) phi x))) := by
  have hm := memLp_smooth_K hs isDensity_phi
  have hp := nsq_smooth_pos hs
  rw [ENNReal.ofReal_mul (by positivity), ← risk_identity hf hn (continuous_K s).measurable
    (memLp_K hs) (measurable_smooth isDensity_phi (continuous_K s).measurable) hm,
    ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  exact lintegral_mono fun X => sample_bound hs h1 (memLp_emp (memLp_K hs) X)

/-- **Theorem 1 (a).** At the Gaussian, for every `n ≥ 1`. -/
theorem theorem1a (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hn : 0 < n) :
    hrisk (phat s (n := n)) phi ≤ ENNReal.ofReal (2 * (gammaSq s - 1) / n) := by
  refine (risk_to_phi hs h1 isDensity_phi hn).trans_eq ?_
  have hp := nsq_smooth_pos hs
  rw [← gammaSq_eq hs h1]; congr 1
  have : nsq (fun x => smooth (K s) phi x - smooth (K s) phi x) = 0 := by simp [nsq]
  rw [this]; field_simp; ring

theorem risk_to_phi' (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hf : IsDensity f) (hn : 0 < n) :
    ∫⁻ X, (∫⁻ x, ENNReal.ofReal ((√(phat s X x) - √(phi x)) ^ 2)) ∂sample f n ≤
      ENNReal.ofReal (2 * gammaSq s / n + 8 * gammaSq s * Delta f ^ 2) := by
  refine (risk_to_phi hs h1 hf hn).trans (ENNReal.ofReal_le_ofReal ?_)
  have hp := nsq_smooth_pos hs
  have h2 := nsq_smooth_sub hs hf
  have h3 := nsq_nonneg (smooth (K s) f)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← gammaSq_eq hs h1]
  calc _ ≤ 2 / nsq (smooth (K s) phi) * (nsq (K s) / n + 4 * Delta f ^ 2 * nsq (K s)) := by
        gcongr; linarith
    _ = _ := by field_simp; ring

/-- Passing from `√φ` to `√f` costs `Δ`. -/
theorem add_Delta (hf : IsDensity f) [IsProbabilityMeasure (sample f n)]
    {est : (Fin n → ℝ) → ℝ → ℝ} {A : ℝ} (hA : 0 < A)
    (h : ∫⁻ X, (∫⁻ x, ENNReal.ofReal ((√(est X x) - √(phi x)) ^ 2)) ∂sample f n ≤
      ENNReal.ofReal A) :
    hrisk est f ≤ ENNReal.ofReal ((√A + Delta f) ^ 2) := by
  have hdi : Integrable fun x => (√(f x) - √(phi x)) ^ 2 := by
    simpa [ofReal_norm_sq, ← ofReal_sub] using! sq_int (memLp_sqrt_sub hf)
  rcases (Delta_nonneg f).eq_or_lt with h0 | h0
  · have hz : ∀ᵐ x, (√(f x) - √(phi x)) ^ 2 = 0 :=
      (integral_eq_zero_iff_of_nonneg (fun y => sq_nonneg _) hdi).1 (by rw [← Delta_sq, ← h0]; ring)
    rw [← h0, add_zero, Real.sq_sqrt hA.le]
    refine le_trans (le_of_eq ?_) h
    refine lintegral_congr fun X => lintegral_congr_ae ?_
    filter_upwards [hz] with x hx
    rw [sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 hx)]
  · have ha : 0 < √A := Real.sqrt_pos.2 hA
    set t := Delta f / √A
    have ht : 0 < t := by positivity
    have hpt : ∀ u v w : ℝ, (u - v) ^ 2 ≤ (1 + t) * (u - w) ^ 2 + (1 + t⁻¹) * (v - w) ^ 2 := by
      intro u v w
      have : 0 ≤ t⁻¹ * (t * (u - w) + (v - w)) ^ 2 := by positivity
      have e : t⁻¹ * (t * (u - w) + (v - w)) ^ 2 =
        t * (u - w) ^ 2 + 2 * (u - w) * (v - w) + t⁻¹ * (v - w) ^ 2 := by field_simp; ring
      nlinarith
    have hV : ∫⁻ x, ENNReal.ofReal ((1 + t⁻¹) * (√(f x) - √(phi x)) ^ 2) =
        ENNReal.ofReal ((1 + t⁻¹) * Delta f ^ 2) := by
      rw [← ofReal_integral_eq_lintegral_ofReal (hdi.const_mul _)
        (ae_of_all _ fun x => by positivity), integral_const_mul, Delta_sq]
    have hm : Measurable fun x => ENNReal.ofReal ((1 + t⁻¹) * (√(f x) - √(phi x)) ^ 2) := by
      have := hf.measurable; have := isDensity_phi.measurable; fun_prop
    calc hrisk est f ≤ ∫⁻ X, (ENNReal.ofReal (1 + t) *
          (∫⁻ x, ENNReal.ofReal ((√(est X x) - √(phi x)) ^ 2)) +
          ENNReal.ofReal ((1 + t⁻¹) * Delta f ^ 2)) ∂sample f n := by
          refine lintegral_mono fun X => ?_
          rw [← hV, ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, ← lintegral_add_right _ hm]
          refine lintegral_mono fun x => ?_
          rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity)
            (by positivity)]
          exact ENNReal.ofReal_le_ofReal (hpt _ _ _)
      _ ≤ ENNReal.ofReal (1 + t) * ENNReal.ofReal A + ENNReal.ofReal ((1 + t⁻¹) * Delta f ^ 2) := by
          rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
            lintegral_const, measure_univ, mul_one]
          gcongr
      _ = ENNReal.ofReal ((√A + Delta f) ^ 2) := by
          rw [← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add (by positivity)
            (by positivity)]
          congr 1
          have : A = √A ^ 2 := (Real.sq_sqrt hA.le).symm
          rw [this, Real.sqrt_sq ha.le]; simp only [t]; field_simp; ring

theorem isProb_sample (hf : IsDensity f) : IsProbabilityMeasure (sample f n) := by
  have := hf.isProb; unfold sample; infer_instance

/-- **Theorem 1 (b).** For every density `f` and every `n ≥ 1`. -/
theorem theorem1b (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hf : IsDensity f) (hn : 0 < n) :
    hrisk (phat s (n := n)) f ≤
      ENNReal.ofReal ((2 * √(gammaSq s) / √n + (1 + 4 * √(gammaSq s)) * Delta f) ^ 2) := by
  have := isProb_sample (n := n) hf
  have hg := gammaSq_pos hs
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hD := Delta_nonneg f
  have hA : 0 < 2 * gammaSq s / n + 8 * gammaSq s * Delta f ^ 2 := by positivity
  refine (add_Delta hf hA (risk_to_phi' hs h1 hf hn)).trans (ENNReal.ofReal_le_ofReal ?_)
  refine pow_le_pow_left₀ (by positivity) ?_ 2
  have : √(2 * gammaSq s / n + 8 * gammaSq s * Delta f ^ 2) ≤
      2 * √(gammaSq s) / √n + 4 * √(gammaSq s) * Delta f := by
    rw [Real.sqrt_le_left (by positivity)]
    have e1 : (2 * √(gammaSq s) / √n) ^ 2 = 4 * gammaSq s / n := by
      rw [div_pow, mul_pow, Real.sq_sqrt hg.le, Real.sq_sqrt hn'.le]; ring
    have e2 : (4 * √(gammaSq s) * Delta f) ^ 2 = 16 * gammaSq s * Delta f ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt hg.le]; ring
    have e3 : 0 ≤ 2 * (2 * √(gammaSq s) / √n) * (4 * √(gammaSq s) * Delta f) := by positivity
    have e4 : 0 ≤ gammaSq s / n := by positivity
    have e5 : 0 ≤ gammaSq s * Delta f ^ 2 := by positivity
    rw [add_sq, e1, e2]
    have : 2 * gammaSq s / n = 2 * (gammaSq s / n) := by ring
    have : 4 * gammaSq s / n = 4 * (gammaSq s / n) := by ring
    nlinarith
  linarith

end SquaredKernel
