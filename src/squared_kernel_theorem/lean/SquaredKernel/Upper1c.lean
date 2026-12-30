import SquaredKernel.VarEst

/-! # Theorem 1 (c): the squared kernel with estimated width -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {f : ℝ → ℝ} {n : ℕ}

theorem sqEst_mass {a : ℝ → ℂ} : ∫⁻ x, ENNReal.ofReal (‖a x‖ ^ 2 / nsq a) ≤ 1 := by
  by_cases h0 : nsq a = 0
  · simp [h0]
  · have hi : Integrable fun x => ‖a x‖ ^ 2 := by
      by_contra h; exact h0 (integral_undef h)
    have hp : 0 < nsq a := (nsq_nonneg a).lt_of_ne' h0
    rw [← ofReal_integral_eq_lintegral_ofReal (hi.div_const _) (ae_of_all _ fun x => by positivity),
      integral_div]
    rw [show ∫ x, ‖a x‖ ^ 2 = nsq a from rfl, div_self h0, ENNReal.ofReal_one]

/-- The risk is never more than `2`. -/
theorem hrisk_le_two (hf : IsDensity f) (Θ : (Fin n → ℝ) → ℝ → ℂ) : hrisk (sqEst Θ) f ≤ 2 := by
  have hP := isProb_sample (n := n) hf
  have h1 : ∀ X, ∫⁻ x, ENNReal.ofReal ((√(sqEst Θ X x) - √(f x)) ^ 2) ≤ 2 := fun X => by
    calc _ ≤ ∫⁻ x, (ENNReal.ofReal (‖Θ X x‖ ^ 2 / nsq (Θ X)) + ENNReal.ofReal (f x)) := by
          refine lintegral_mono fun x => ?_
          have hp : 0 ≤ ‖Θ X x‖ ^ 2 / nsq (Θ X) := div_nonneg (by positivity) (nsq_nonneg _)
          rw [← ENNReal.ofReal_add hp (hf.nonneg x)]
          refine ENNReal.ofReal_le_ofReal ?_
          have a1 := Real.sq_sqrt hp
          have a2 := Real.sq_sqrt (hf.nonneg x)
          have a3 := mul_nonneg (Real.sqrt_nonneg (‖Θ X x‖ ^ 2 / nsq (Θ X))) (Real.sqrt_nonneg (f x))
          rw [sqEst]; nlinarith
      _ ≤ 1 + 1 := by
          rw [lintegral_add_right _ hf.measurable.ennreal_ofReal]
          refine add_le_add sqEst_mass (le_of_eq ?_)
          rw [← ofReal_integral_eq_lintegral_ofReal hf.integrable (ae_of_all _ hf.nonneg),
            hf.integral_eq_one, ENNReal.ofReal_one]
      _ = 2 := one_add_one_eq_two
  calc _ ≤ ∫⁻ _, 2 ∂sample f n := lintegral_mono h1
    _ = 2 := by simp

/-- The change of the kernel is linear in the change of the width, for every width. -/
theorem K_change (hs : 0 < s.re) : ∃ L ≥ 0, ∀ v : ℝ, 0 < v →
    nsq (fun u => K (v * s) u - K s u) ≤ L * (v - 1) ^ 2 := by
  obtain ⟨L, hL, h⟩ := Krem_global hs
  have hd := nsq_nonneg (Kdot s)
  refine ⟨3 * L + 3 * nsq (Kdot s), by positivity, fun v hv => ?_⟩
  obtain ⟨m1, b1⟩ := h v hv
  have m2 := (decay_Kdot hs).memLp.const_mul ((v : ℂ) - 1)
  have m3 : MemLp (fun _ : ℝ => (0 : ℂ)) 2 := MemLp.zero'
  have e : (fun u => K (v * s) u - K s u) = fun u => Krem s v u + ((v : ℂ) - 1) * Kdot s u + 0 := by
    ext u; rw [Krem]; ring
  have h3 := nsq_add3 m1 m2 m3
  have e2 : nsq (fun u => ((v : ℂ) - 1) * Kdot s u) = (v - 1) ^ 2 * nsq (Kdot s) := by
    have : ‖(v : ℂ) - 1‖ ^ 2 = (v - 1) ^ 2 := by rw [← ofReal_one, ← ofReal_sub, ofReal_norm_sq]
    simp only [nsq, norm_mul, mul_pow, this]; rw [integral_const_mul]
  have e3 : nsq (fun _ : ℝ => (0 : ℂ)) = 0 := by simp [nsq]
  rw [← e, e2, e3] at h3
  have hm : mm v ≤ (v - 1) ^ 2 := min_le_right _ _
  have := mul_le_mul_of_nonneg_left hm hL
  linarith

/-- `E (σ̂² - 1)² ≤ 8 M / n`. -/
theorem vhat_risk (hf : IsDensity f) (hn : 0 < n) {M : ℝ} (h4 : Integrable fun x => f x * x ^ 4)
    (hM : ∫ x, f x * x ^ 4 ≤ M) (m1 : ∫ x, f x * x = 0) (m2 : ∫ x, f x * x ^ 2 = 1) :
    ∫⁻ X : Fin n → ℝ, ENNReal.ofReal ((vhat X - 1) ^ 2) ∂sample f n ≤ ENNReal.ofReal (8 * M / n) := by
  have hP := hf.isProb
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have i4 : Integrable (fun y : ℝ => y ^ 4) (law f) := (integrable_law_iff hf _).2 (by simpa using h4)
  have v4 : ∫ y, y ^ 4 ∂law f ≤ M := by rw [integral_law hf]; simpa using hM
  have v1 : ∫ y, y ∂law f = 0 := by rw [integral_law hf]; simpa using m1
  have v2 : ∫ y, y ^ 2 ∂law f = 1 := by rw [integral_law hf]; simpa using m2
  have hM0 : 0 ≤ M := (integral_nonneg fun y => by positivity).trans v4
  obtain ⟨i1, i2, -, -⟩ := jensen4 (μ := law f) (g := fun y => y) measurable_id i4
  have i5 : Integrable (fun y : ℝ => (y ^ 2 - 1) ^ 2) (law f) := by
    have : (fun y : ℝ => (y ^ 2 - 1) ^ 2) = fun y => y ^ 4 - 2 * y ^ 2 + 1 := by ext y; ring
    rw [this]; exact (i4.sub (i2.const_mul 2)).add (integrable_const _)
  have hr : MemLp (fun y : ℝ => y ^ 2 - 1) 2 (law f) :=
    (memLp_two_iff_integrable_sq (by fun_prop : Continuous _).aestronglyMeasurable).2 i5
  have w1 : ∫ y, (y ^ 2 - 1) ∂law f = 0 := by rw [integral_sub i2 (integrable_const _), v2]; simp
  have w2 : ∫ y, (y ^ 2 - 1) ^ 2 ∂law f ≤ M := by
    have : (fun y : ℝ => (y ^ 2 - 1) ^ 2) = fun y => y ^ 4 - 2 * y ^ 2 + 1 := by ext y; ring
    have h1 : Integrable (fun y : ℝ => y ^ 4 - 2 * y ^ 2) (law f) := i4.sub (i2.const_mul 2)
    rw [this, integral_add h1 (integrable_const _), integral_sub i4 (i2.const_mul 2),
      integral_const_mul, v2]
    simp; linarith
  obtain ⟨r1, r2⟩ := real_mean_sq (n := n) hn hr 0
  simp only [sub_zero, w1] at r1 r2
  obtain ⟨q1, -, -, q4⟩ := fourth_sum (n := n) (μ := law f) (g := fun y => y) measurable_id i4 v1 Finset.univ
  rw [Finset.card_univ, Fintype.card_fin] at q4
  have a1 : ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (m2c X ^ 2) ∂sample f n ≤ ENNReal.ofReal (M / n) := by
    have : ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (m2c X ^ 2) ∂sample f n =
        ENNReal.ofReal (∫ X : Fin n → ℝ, m2c X ^ 2 ∂sample f n) :=
      (ofReal_integral_eq_lintegral_ofReal r1 (ae_of_all _ fun X => sq_nonneg _)).symm
    rw [this]
    refine ENNReal.ofReal_le_ofReal ?_
    show ∫ X : Fin n → ℝ, m2c X ^ 2 ∂(Measure.pi fun _ : Fin n => law f) ≤ _
    simp only [m2c]; rw [r2]
    have e0 : ∀ a : ℝ, (a - 0 ^ 2) / n + 0 ^ 2 = a / n := fun a => by ring
    rw [e0]; gcongr
  have a2 : ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (xbar X ^ 4) ∂sample f n ≤ ENNReal.ofReal (3 * M / n) := by
    have e : ∀ X : Fin n → ℝ, xbar X ^ 4 = (n : ℝ)⁻¹ ^ 4 * (∑ i, X i) ^ 4 := fun X => by
      rw [xbar, mul_pow]
    simp_rw [e]
    have q1' : Integrable (fun X : Fin n → ℝ => (n : ℝ)⁻¹ ^ 4 * (∑ i, X i) ^ 4) (sample f n) :=
      q1.const_mul _
    rw [← ofReal_integral_eq_lintegral_ofReal q1' (ae_of_all _ fun X => by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [integral_const_mul]
    calc _ ≤ (n : ℝ)⁻¹ ^ 4 * (3 * (n : ℝ) ^ 2 * ∫ y, y ^ 4 ∂law f) := by gcongr; exact q4
      _ ≤ (n : ℝ)⁻¹ ^ 4 * (3 * (n : ℝ) ^ 2 * M) := by gcongr
      _ = 3 * M / (n : ℝ) ^ 2 := by field_simp
      _ ≤ _ := by
          refine div_le_div_of_nonneg_left (by positivity) hn0 ?_
          nlinarith
  calc _ ≤ ∫⁻ X : Fin n → ℝ, (ENNReal.ofReal 2 * ENNReal.ofReal (m2c X ^ 2) +
        ENNReal.ofReal 2 * ENNReal.ofReal (xbar X ^ 4)) ∂sample f n := by
        refine lintegral_mono fun X => ?_
        rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
          ← ENNReal.ofReal_add (by positivity) (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        rw [vhat_eq hn X]; nlinarith [sq_nonneg (m2c X + xbar X ^ 2)]
    _ ≤ ENNReal.ofReal 2 * ENNReal.ofReal (M / n) + ENNReal.ofReal 2 * ENNReal.ofReal (3 * M / n) := by
        rw [lintegral_add_left ((measurable_m2c.pow_const 2).ennreal_ofReal.const_mul _),
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
        gcongr
    _ = _ := by
        rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
          ← ENNReal.ofReal_add (by positivity) (by positivity)]
        congr 1; ring

/-- **Theorem 1 (c).** The width is the sample variance times `s`. The density `f` has mean `0`,
variance `1` and fourth moment at most `M`. -/
theorem theorem1c (hs : 0 < s.re) (h1 : ‖s‖ = 1) (M : ℝ) : ∃ C > 0, ∀ f, IsDensity f →
    Integrable (fun x => f x * x ^ 4) → ∫ x, f x * x ^ 4 ≤ M → ∫ x, f x * x = 0 →
    ∫ x, f x * x ^ 2 = 1 → ∀ n : ℕ, 0 < n →
    hrisk (phatV s (n := n)) f ≤ ENNReal.ofReal (C * (1 / n + Delta f ^ 2)) := by
  obtain ⟨L, hL, hK⟩ := K_change hs
  have hμ := nsq_smooth_pos hs
  have hk := nsq_nonneg (K s)
  set μ := nsq (smooth (K s) phi)
  set M' := max M 0
  have hM' : 0 ≤ M' := le_max_right _ _
  set A := 4 / μ * (nsq (K s) + 8 * L * M' + 4 * nsq (K s)) + 1 with hA
  have hA0 : 0 < A := by positivity
  refine ⟨2 * A + 4, by positivity, fun f hf h4 hM m1 m2 n hn => ?_⟩
  have hP := isProb_sample (n := n) hf
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hD := Delta_nonneg f
  rcases Nat.lt_or_ge n 2 with h2 | h2
  · have hn1 : n = 1 := by omega
    subst hn1
    have : hrisk (phatV s (n := 1)) f ≤ 2 := hrisk_le_two hf (ampV s 1)
    refine this.trans ?_
    rw [show (2 : ℝ≥0∞) = ENNReal.ofReal 2 by simp]
    refine ENNReal.ofReal_le_ofReal ?_
    have h0 : 0 ≤ Delta f ^ 2 := sq_nonneg _
    push_cast; nlinarith
  · have hv := ae_vhat_pos hf h2
    have hsm := memLp_smooth_K hs isDensity_phi
    have hsf := memLp_smooth_K hs hf
    have hKm := memLp_K hs
    -- the numerator with known width
    have hrisk0 : ∫⁻ X : Fin n → ℝ, (∫⁻ x, ENNReal.ofReal (‖emp (K s) X x - smooth (K s) phi x‖ ^ 2))
        ∂sample f n ≤ ENNReal.ofReal (nsq (K s) / n + 4 * Delta f ^ 2 * nsq (K s)) := by
      rw [risk_identity hf hn (continuous_K s).measurable hKm
        (measurable_smooth isDensity_phi (continuous_K s).measurable) hsm]
      refine ENNReal.ofReal_le_ofReal (add_le_add ?_ (nsq_smooth_sub hs hf))
      have := nsq_nonneg (smooth (K s) f)
      gcongr; linarith
    have hvr := vhat_risk hf hn h4 (hM.trans (le_max_left M 0)) m1 m2
    have mv : Measurable fun X : Fin n → ℝ => ENNReal.ofReal ((vhat X - 1) ^ 2) := by
      have := measurable_vhat (n := n); fun_prop
    have key : ∫⁻ X : Fin n → ℝ, (∫⁻ x, ENNReal.ofReal ((√(phatV s X x) - √(phi x)) ^ 2)) ∂sample f n ≤
        ENNReal.ofReal (A * (1 / n + Delta f ^ 2)) := by
      calc _ ≤ ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (2 / μ) * (ENNReal.ofReal 2 *
            (∫⁻ x, ENNReal.ofReal (‖emp (K s) X x - smooth (K s) phi x‖ ^ 2)) +
            ENNReal.ofReal (2 * L) * ENNReal.ofReal ((vhat X - 1) ^ 2)) ∂sample f n := by
            refine lintegral_mono_ae ?_
            filter_upwards [hv] with X hX
            have hmV := memLp_emp (memLp_K (re_scale hX hs)) X
            refine (sample_bound hs h1 hmV).trans ?_
            gcongr
            have d1 : MemLp (fun x => emp (K s) X x - smooth (K s) phi x) 2 := (memLp_emp hKm X).sub hsm
            have hdK : MemLp (fun u => K (vhat X * s) u - K s u) 2 := (memLp_K (re_scale hX hs)).sub hKm
            have d2 := memLp_emp hdK X
            have hle := (nsq_emp_le hdK hn X).trans (hK _ hX)
            have i1 := (sq_int d1).const_mul 2
            have i2 := (sq_int d2).const_mul 2
            have hd : MemLp (fun x => emp (K (vhat X * s)) X x - smooth (K s) phi x) 2 := hmV.sub hsm
            rw [lintegral_nsq hd, lintegral_nsq d1, ← ENNReal.ofReal_mul (by norm_num),
              ← ENNReal.ofReal_mul (by positivity),
              ← ENNReal.ofReal_add (mul_nonneg (by norm_num) (nsq_nonneg _)) (by positivity)]
            refine ENNReal.ofReal_le_ofReal ?_
            calc _ ≤ ∫ x, (2 * ‖emp (K s) X x - smooth (K s) phi x‖ ^ 2 +
                  2 * ‖emp (fun u => K (vhat X * s) u - K s u) X x‖ ^ 2) := by
                  refine integral_mono (sq_int hd) (i1.add i2) fun x => ?_
                  have e : emp (K (vhat X * s)) X x - smooth (K s) phi x =
                    (emp (K s) X x - smooth (K s) phi x) + emp (fun u => K (vhat X * s) u - K s u) X x := by
                    simp only [emp, Finset.sum_sub_distrib]; ring
                  have h5 := pow_le_pow_left₀ (norm_nonneg _) (norm_add_le
                    (emp (K s) X x - smooth (K s) phi x) (emp (fun u => K (vhat X * s) u - K s u) X x)) 2
                  simp only [e]
                  nlinarith [sq_nonneg (‖emp (K s) X x - smooth (K s) phi x‖ -
                    ‖emp (fun u => K (vhat X * s) u - K s u) X x‖)]
              _ = 2 * nsq (fun x => emp (K s) X x - smooth (K s) phi x) +
                  2 * nsq (emp (fun u => K (vhat X * s) u - K s u) X) := by
                  rw [integral_add i1 i2, integral_const_mul, integral_const_mul]; rfl
              _ ≤ _ := by linarith
        _ ≤ ENNReal.ofReal (2 / μ) * (ENNReal.ofReal 2 *
              ENNReal.ofReal (nsq (K s) / n + 4 * Delta f ^ 2 * nsq (K s)) +
              ENNReal.ofReal (2 * L) * ENNReal.ofReal (8 * M' / n)) := by
            rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_right _ (mv.const_mul _),
              lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
              lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
            gcongr
        _ ≤ _ := by
            rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by positivity),
              ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul (by positivity)]
            refine ENNReal.ofReal_le_ofReal ?_
            have t0 : 0 ≤ 1 / (n : ℝ) := by positivity
            have t1 : 0 ≤ Delta f ^ 2 := sq_nonneg _
            have e : 2 / μ * (2 * (nsq (K s) / n + 4 * Delta f ^ 2 * nsq (K s)) + 2 * L * (8 * M' / n)) =
              4 / μ * (nsq (K s) + 8 * L * M') * (1 / n) + 4 / μ * (4 * nsq (K s)) * Delta f ^ 2 := by ring
            rw [e]
            have p1 : 4 / μ * (nsq (K s) + 8 * L * M') ≤ A := by
              have : 0 ≤ 4 / μ * (4 * nsq (K s)) := by positivity
              rw [hA]; nlinarith
            have p2 : 4 / μ * (4 * nsq (K s)) ≤ A := by
              have : 0 ≤ 4 / μ * (nsq (K s) + 8 * L * M') := by positivity
              rw [hA]; nlinarith
            rw [mul_add A]
            exact add_le_add (mul_le_mul_of_nonneg_right p1 t0) (mul_le_mul_of_nonneg_right p2 t1)
    have hB : 0 < A * (1 / n + Delta f ^ 2) := by positivity
    refine (add_Delta hf hB key).trans (ENNReal.ofReal_le_ofReal ?_)
    have h6 := Real.sq_sqrt hB.le
    have h7 : 0 ≤ 1 / (n : ℝ) := by positivity
    nlinarith [sq_nonneg (√(A * (1 / n + Delta f ^ 2)) - Delta f), sq_nonneg (Delta f)]

end SquaredKernel
