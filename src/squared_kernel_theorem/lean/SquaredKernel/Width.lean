import SquaredKernel.Kernel

/-! # The width set by the sample variance -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {g : ℝ → ℝ} {B β : ℝ}

/-! ### Kernels with Gaussian decay give admissible linear statistics -/

theorem gauss_smooth {c : ℝ} (hc : 0 < c) : ∃ a > 0, ∃ r > 0, ∀ x,
    ∫ y, Real.exp (-c * (x - y) ^ 2) ∂law phi = a * Real.exp (-r * x ^ 2) := by
  set s' : ℂ := (((2 * c)⁻¹ : ℝ) : ℂ) with hs'
  have hs : 0 < s'.re := by rw [hs', ofReal_re]; positivity
  have hs0 : s' ≠ 0 := fun h => by simp [h] at hs
  have hK : ∀ u : ℝ, K s' u = ((Real.exp (-c * u ^ 2) : ℝ) : ℂ) := fun u => by
    rw [K, hs', ofReal_exp]; congr 1; push_cast; field_simp
  have hr : 0 < ((1 + s')⁻¹).re := inv_re_pos (by simp; linarith)
  have h1 := norm_pos_iff.2 hs0
  have h2 := norm_pos_iff.2 (one_add_ne hs)
  refine ⟨√(‖s'‖ / ‖1 + s'‖), by positivity, ((1 + s')⁻¹).re / 2, by positivity, fun x => ?_⟩
  have h3 : smooth (K s') phi x = ((∫ y, Real.exp (-c * (x - y) ^ 2) ∂law phi : ℝ) : ℂ) := by
    rw [smooth, ← integral_complex_ofReal]; congr 1; ext y; rw [hK]
  have h4 := norm_smooth_sq hs x
  rw [h3, ofReal_norm_sq] at h4
  have h5 : 0 ≤ ∫ y, Real.exp (-c * (x - y) ^ 2) ∂law phi := integral_nonneg fun y => (Real.exp_pos _).le
  rw [← Real.sqrt_sq h5, h4, Real.sqrt_mul (by positivity), ← Real.exp_half]
  congr 2; ring

/-- Gaussian decay of a kernel. -/
structure Decay (G : ℝ → ℂ) : Prop where
  cont : Continuous G
  bound : ∃ C ≥ 0, ∃ c > 0, ∀ u, ‖G u‖ ^ 4 ≤ C * Real.exp (-c * u ^ 2)

theorem Decay.memLp {G : ℝ → ℂ} (h : Decay G) : MemLp G 2 := by
  obtain ⟨C, hC, c, hc, hb⟩ := h.bound
  rw [memLp_two_iff_integrable_sq_norm h.cont.aestronglyMeasurable]
  refine ((integrable_exp_neg_mul_sq (b := c / 2) (by positivity)).const_mul √C).mono'
    (by have := h.cont; fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun u => ?_)
  rw [Real.norm_of_nonneg (by positivity)]
  refine (Real.le_sqrt_of_sq_le ((by ring_nf : (‖G u‖ ^ 2) ^ 2 = ‖G u‖ ^ 4).trans_le (hb u))).trans_eq ?_
  rw [Real.sqrt_mul hC, ← Real.exp_half]; congr 2; ring

theorem Decay.memLp_smooth {G : ℝ → ℂ} (h : Decay G) : MemLp (smooth G phi) 2 :=
  (SquaredKernel.memLp_smooth isDensity_phi h.cont.measurable h.memLp).1

theorem four_add_norm (a b : ℂ) : ‖a + b‖ ^ 4 ≤ 8 * ‖a‖ ^ 4 + 8 * ‖b‖ ^ 4 :=
  (pow_le_pow_left₀ (norm_nonneg _) (norm_add_le a b) 4).trans (four_add _ _)

theorem sqrt_add_le' {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b) : √(8 * a + 8 * b) ≤ 3 * (√a + √b) := by
  rw [Real.sqrt_le_left (by positivity)]
  nlinarith [Real.sq_sqrt ha, Real.sq_sqrt hb, mul_nonneg (Real.sqrt_nonneg a) (Real.sqrt_nonneg b)]

theorem LinK.add {ρ σ : ℝ → ℝ → ℂ} (h : LinK ρ) (k : LinK σ) : LinK fun x y => ρ x y + σ x y := by
  have hP := prob_phi
  have mρ : ∀ x, Measurable (ρ x) := fun x => h.meas.comp (measurable_const.prodMk measurable_id)
  have mσ : ∀ x, Measurable (σ x) := fun x => k.meas.comp (measurable_const.prodMk measurable_id)
  have int1 : ∀ {τ : ℝ → ℝ → ℂ}, LinK τ → ∀ x, Integrable (τ x) (law phi) := fun {τ} ht x => by
    refine ((integrable_const (1 : ℝ)).add (ht.int4 x)).mono'
      (ht.meas.comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable
      (ae_of_all _ fun y => ?_)
    simpa using pow_dom ‖τ x y‖ 0 (i := 1) (j := 0) (by norm_num)
  have hdom : ∀ x, Integrable (fun y => 8 * ‖ρ x y‖ ^ 4 + 8 * ‖σ x y‖ ^ 4) (law phi) := fun x =>
    ((h.int4 x).const_mul 8).add ((k.int4 x).const_mul 8)
  have i4 : ∀ x, Integrable (fun y => ‖ρ x y + σ x y‖ ^ 4) (law phi) := fun x => by
    refine (hdom x).mono' (by have := mρ x; have := mσ x; fun_prop) (ae_of_all _ fun y => ?_)
    rw [Real.norm_of_nonneg (by positivity)]; exact four_add_norm _ _
  have hm : Measurable (Function.uncurry fun x y => ρ x y + σ x y) := h.meas.add k.meas
  refine ⟨hm, fun x => ?_, i4, ?_, fun y => (h.slice y).add (k.slice y)⟩
  · rw [integral_add (int1 h x) (int1 k x), h.mean, k.mean, add_zero]
  · have hm4 : Measurable fun x => ∫ y, ‖ρ x y + σ x y‖ ^ 4 ∂law phi := by
      have h0 : Measurable fun p : ℝ × ℝ => ρ p.1 p.2 + σ p.1 p.2 := hm
      have : Measurable fun p : ℝ × ℝ => ‖ρ p.1 p.2 + σ p.1 p.2‖ ^ 4 := by fun_prop
      exact (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).measurable
    refine ((h.wint.add k.wint).const_mul 3).mono' hm4.sqrt.aestronglyMeasurable
      (ae_of_all _ fun x => ?_)
    rw [Real.norm_of_nonneg (Real.sqrt_nonneg _)]
    refine le_trans (Real.sqrt_le_sqrt ?_) (sqrt_add_le' (a := ∫ y, ‖ρ x y‖ ^ 4 ∂law phi)
      (b := ∫ y, ‖σ x y‖ ^ 4 ∂law phi) (integral_nonneg fun y => by positivity)
      (integral_nonneg fun y => by positivity))
    rw [← integral_const_mul, ← integral_const_mul,
      ← integral_add ((h.int4 x).const_mul 8) ((k.int4 x).const_mul 8)]
    exact integral_mono (i4 x) (hdom x) fun y => four_add_norm _ _

theorem Decay.linK {G : ℝ → ℂ} (h : Decay G) : LinK fun x y => G (x - y) - smooth G phi x := by
  have hP := prob_phi
  have hG := h.cont.measurable
  obtain ⟨C, hC, c, hc, hb⟩ := h.bound
  have hsm := measurable_smooth isDensity_phi hG
  have hbd : ∀ u, ‖G u‖ ^ 4 ≤ C := fun u => (hb u).trans (mul_le_of_le_one_right hC
    (Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg u])))
  have hbd1 : ∀ u, ‖G u‖ ≤ 1 + C := fun u => by
    have := pow_dom ‖G u‖ 0 (i := 1) (j := 0) (by norm_num)
    have h2 := hbd u
    simp at this; linarith
  have iG : ∀ x, Integrable (fun y => G (x - y)) (law phi) := fun x =>
    (integrable_const (1 + C)).mono' (by have := h.cont; fun_prop : Continuous _).aestronglyMeasurable
      (ae_of_all _ fun y => hbd1 _)
  have iG4 : ∀ x, Integrable (fun y => ‖G (x - y)‖ ^ 4) (law phi) := fun x =>
    (integrable_const C).mono' (by have := h.cont; fun_prop : Continuous _).aestronglyMeasurable
      (ae_of_all _ fun y => by rw [Real.norm_of_nonneg (by positivity)]; exact hbd _)
  have h4 : ∀ x y, ‖G (x - y) - smooth G phi x‖ ^ 4 ≤ 8 * ‖G (x - y)‖ ^ 4 + 8 * ‖smooth G phi x‖ ^ 4 :=
    fun x y => by
      have := four_add_norm (G (x - y)) (-smooth G phi x)
      rwa [← sub_eq_add_neg, norm_neg] at this
  have hdom : ∀ x, Integrable (fun y => 8 * ‖G (x - y)‖ ^ 4 + 8 * ‖smooth G phi x‖ ^ 4) (law phi) :=
    fun x => ((iG4 x).const_mul 8).add (integrable_const _)
  have hm : Measurable fun p : ℝ × ℝ => G (p.1 - p.2) - smooth G phi p.1 := by fun_prop
  have i4 : ∀ x, Integrable (fun y => ‖G (x - y) - smooth G phi x‖ ^ 4) (law phi) := fun x =>
    (hdom x).mono' (((hm.comp (measurable_const.prodMk measurable_id)).norm.pow_const
      4).aestronglyMeasurable) (ae_of_all _ fun y => by
      rw [Real.norm_of_nonneg (by positivity)]; exact h4 x y)
  refine ⟨hm, fun x => ?_, i4, ?_, fun y => (memLp_translate h.memLp y).sub h.memLp_smooth⟩
  · rw [integral_sub (iG x) (integrable_const _)]; simp [smooth]
  · obtain ⟨a, ha, r, hr, hE⟩ := gauss_smooth hc
    have hm4 : Measurable fun x => ∫ y, ‖G (x - y) - smooth G phi x‖ ^ 4 ∂law phi := by
      have : Measurable fun p : ℝ × ℝ => ‖G (p.1 - p.2) - smooth G phi p.1‖ ^ 4 := by fun_prop
      exact (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).measurable
    have i1 : Integrable fun x : ℝ => √(C * a) * Real.exp (-(r / 2) * x ^ 2) :=
      (integrable_exp_neg_mul_sq (by positivity)).const_mul _
    refine ((i1.add (sq_int h.memLp_smooth)).const_mul 3).mono' hm4.sqrt.aestronglyMeasurable
      (ae_of_all _ fun x => ?_)
    rw [Real.norm_of_nonneg (Real.sqrt_nonneg _)]
    have e1 : ∫ y, ‖G (x - y)‖ ^ 4 ∂law phi ≤ C * (a * Real.exp (-r * x ^ 2)) := by
      rw [← hE x, ← integral_const_mul]
      refine integral_mono (iG4 x) ?_ fun y => hb _
      refine ((integrable_const (1 : ℝ)).mono' (by fun_prop : Continuous _).aestronglyMeasurable
        (ae_of_all _ fun y => ?_)).const_mul C
      rw [Real.norm_of_nonneg (Real.exp_pos _).le]
      exact Real.exp_le_one_iff.2 (by nlinarith [sq_nonneg (x - y)])
    have e2 : ∫ y, ‖G (x - y) - smooth G phi x‖ ^ 4 ∂law phi ≤
        8 * (C * (a * Real.exp (-r * x ^ 2))) + 8 * (‖smooth G phi x‖ ^ 2) ^ 2 := by
      calc _ ≤ ∫ y, (8 * ‖G (x - y)‖ ^ 4 + 8 * ‖smooth G phi x‖ ^ 4) ∂law phi :=
            integral_mono (i4 x) (hdom x) fun y => h4 x y
        _ = 8 * (∫ y, ‖G (x - y)‖ ^ 4 ∂law phi) + 8 * ‖smooth G phi x‖ ^ 4 := by
            rw [integral_add ((iG4 x).const_mul 8) (integrable_const _), integral_const_mul]; simp
        _ ≤ _ := by rw [← pow_mul]; gcongr
    refine (Real.sqrt_le_sqrt e2).trans ((sqrt_add_le' (by positivity) (by positivity)).trans_eq ?_)
    rw [Real.sqrt_sq (by positivity), ← mul_assoc, Real.sqrt_mul (by positivity), ← Real.exp_half]
    simp only [Pi.add_apply]; congr 4; ring

/-! ### Moments of the Gaussian -/

theorem int_pow (k : ℕ) : Integrable (fun y : ℝ => y ^ k) (law phi) := by
  rw [law_phi']
  have := (memLp_id_gaussianReal' (μ := 0) (v := 1) (k : ℝ≥0∞) (by simp)).integrable_norm_pow'
  refine this.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
  simp

theorem mean_id : ∫ y, y ∂law phi = 0 := by rw [law_phi']; exact integral_id_gaussianReal

theorem mean_sq : ∫ y, y ^ 2 ∂law phi = 1 := by
  have h := variance_fun_id_gaussianReal (μ := 0) (v := 1)
  rw [← law_phi'] at h
  have hP := prob_phi
  have hm : MemLp (fun y : ℝ => y) 2 (law phi) :=
    (memLp_two_iff_integrable_sq (by fun_prop : Continuous _).aestronglyMeasurable).2 (int_pow 2)
  rw [variance_eq_sub hm] at h
  simp only [Pi.pow_apply, mean_id] at h
  simpa using h

theorem mean_he2 : ∫ y, (y ^ 2 - 1) ∂law phi = 0 := by
  have hP := prob_phi
  rw [integral_sub (int_pow 2) (integrable_const _), mean_sq]; simp

theorem int_he2_4 : Integrable (fun y : ℝ => (y ^ 2 - 1) ^ 4) (law phi) := by
  have hP := prob_phi
  have : (fun y : ℝ => (y ^ 2 - 1) ^ 4) = fun y => y ^ 8 - 4 * y ^ 6 + 6 * y ^ 4 - 4 * y ^ 2 + 1 := by
    ext y; ring
  rw [this]
  exact ((((int_pow 8).sub ((int_pow 6).const_mul 4)).add ((int_pow 4).const_mul 6)).sub
    ((int_pow 2).const_mul 4)).add (integrable_const _)

/-- The statistic `(y² - 1) D(x)`. -/
theorem linK_var {D : ℝ → ℂ} (hD : Measurable D) (h2 : MemLp D 2) :
    LinK fun x y => ((y ^ 2 - 1 : ℝ) : ℂ) * D x := by
  have hP := prob_phi
  have e : ∀ x y, ‖((y ^ 2 - 1 : ℝ) : ℂ) * D x‖ ^ 4 = ‖D x‖ ^ 4 * (y ^ 2 - 1) ^ 4 := fun x y => by
    rw [norm_mul, mul_pow, norm_real, Real.norm_eq_abs, (by decide : Even 4).pow_abs]; ring
  refine ⟨?_, fun x => ?_, fun x => ?_, ?_, fun y => h2.const_mul _⟩
  · have : Measurable fun p : ℝ × ℝ => ((p.2 ^ 2 - 1 : ℝ) : ℂ) * D p.1 := by fun_prop
    exact this
  · rw [integral_mul_const, integral_complex_ofReal, mean_he2]; simp
  · simp_rw [e]; exact int_he2_4.const_mul _
  · simp_rw [e, integral_const_mul]
    refine ((sq_int h2).const_mul √(∫ y, (y ^ 2 - 1) ^ 4 ∂law phi)).congr (ae_of_all _ fun x => ?_)
    show √(∫ y, (y ^ 2 - 1) ^ 4 ∂law phi) * ‖D x‖ ^ 2 = √(‖D x‖ ^ 4 * ∫ y, (y ^ 2 - 1) ^ 4 ∂law phi)
    rw [Real.sqrt_mul (by positivity : (0 : ℝ) ≤ ‖D x‖ ^ 4), show ‖D x‖ ^ 4 = (‖D x‖ ^ 2) ^ 2 by ring,
      Real.sqrt_sq (by positivity)]; ring

/-! ### Expansion of the kernel in its width -/

/-- `∂K_{vs}/∂v` at `v = 1`. -/
def Kdot (s : ℂ) (u : ℝ) : ℂ := (u : ℂ) ^ 2 / (2 * s) * K s u

theorem re_z (s : ℂ) (u : ℝ) : (-(u : ℂ) ^ 2 / (2 * s)).re = -((s⁻¹).re / 2) * u ^ 2 := by
  have : -(u : ℂ) ^ 2 / (2 * s) = ((-u ^ 2 / 2 : ℝ) : ℂ) * s⁻¹ := by push_cast; ring
  rw [this, re_ofReal_mul]; ring

theorem norm_z (s : ℂ) (u : ℝ) : ‖-(u : ℂ) ^ 2 / (2 * s)‖ = ‖s⁻¹‖ / 2 * u ^ 2 := by
  have : -(u : ℂ) ^ 2 / (2 * s) = ((-u ^ 2 / 2 : ℝ) : ℂ) * s⁻¹ := by push_cast; ring
  rw [this, norm_mul, norm_real, Real.norm_eq_abs, neg_div, abs_neg, abs_of_nonneg (by positivity)]
  ring

/-- A power of `u²` is absorbed by a Gaussian. -/
theorem pow_absorb {a p : ℝ} (ha : 0 ≤ a) (hp : 0 < p) : ∃ C ≥ 0, ∀ u : ℝ,
    1 + (a * u ^ 2) ^ 4 ≤ C * Real.exp (p * u ^ 2) := by
  refine ⟨1 + a ^ 4 * (24 / p ^ 4), by positivity, fun u => ?_⟩
  have h := Real.pow_div_factorial_le_exp (p * u ^ 2) (by positivity) 4
  have h1 : (1 : ℝ) ≤ Real.exp (p * u ^ 2) := Real.one_le_exp (by positivity)
  have h2 : (a * u ^ 2) ^ 4 = a ^ 4 * (24 / p ^ 4) * ((p * u ^ 2) ^ 4 / (Nat.factorial 4 : ℕ)) := by
    have : ((Nat.factorial 4 : ℕ) : ℝ) = 24 := by norm_num [Nat.factorial]
    rw [this]; field_simp
  rw [h2, add_mul, one_mul]; gcongr

theorem decay_K (hs : 0 < s.re) : Decay (K s) := by
  refine ⟨continuous_K s, 1, zero_le_one, 2 * (s⁻¹).re, by have := inv_re_pos hs; positivity, fun u => ?_⟩
  rw [show ‖K s u‖ ^ 4 = (‖K s u‖ ^ 2) ^ 2 by ring, norm_K_sq, ← Real.exp_nat_mul, one_mul]
  apply le_of_eq; congr 1; push_cast; ring

theorem decay_Kdot (hs : 0 < s.re) : Decay (Kdot s) := by
  have hp := inv_re_pos hs
  obtain ⟨C, hC, h⟩ := pow_absorb (a := ‖s⁻¹‖ / 2) (p := (s⁻¹).re) (by positivity) hp
  refine ⟨by have := continuous_K s; unfold Kdot; fun_prop, C, hC, (s⁻¹).re, hp, fun u => ?_⟩
  have e : ‖Kdot s u‖ = ‖s⁻¹‖ / 2 * u ^ 2 * ‖K s u‖ := by
    rw [Kdot, norm_mul, ← norm_z, neg_div, norm_neg]
  rw [e, mul_pow, show ‖K s u‖ ^ 4 = (‖K s u‖ ^ 2) ^ 2 by ring, norm_K_sq]
  calc _ ≤ C * Real.exp ((s⁻¹).re * u ^ 2) * Real.exp (-(s⁻¹).re * u ^ 2) ^ 2 := by
        gcongr; linarith [h u]
    _ = _ := by rw [mul_assoc, ← Real.exp_nat_mul, ← Real.exp_add]; congr 2; push_cast; ring

theorem hasDeriv_exp (z : ℂ) (t : ℝ) : HasDerivAt (fun t : ℝ => cexp (t * z)) (z * cexp (t * z)) t := by
  have h1 : HasDerivAt (fun t : ℝ => (t : ℂ) * z) (1 * z) t := (ofRealCLM.hasDerivAt (x := t)).mul_const z
  convert h1.cexp using 1; ring

/-- Second-order expansion of `t ↦ exp(tz)` at `1`, for `Re z ≤ 0` and `t ≥ 2/3`. -/
theorem exp_expand {z : ℂ} (hz : z.re ≤ 0) {t : ℝ} (ht : 2 / 3 ≤ t) :
    ‖cexp (t * z) - cexp z - (t - 1) * (z * cexp z)‖ ≤
      ‖z‖ ^ 2 * Real.exp (2 / 3 * z.re) * (t - 1) ^ 2 := by
  have hS : ∀ ξ ∈ Set.uIcc 1 t, 2 / 3 ≤ ξ ∧ |ξ - 1| ≤ |t - 1| := by
    intro ξ hξ
    have h1 := Set.abs_sub_left_of_mem_uIcc hξ
    rcases Set.mem_uIcc.1 hξ with h | h
    · exact ⟨by linarith [h.1], h1⟩
    · exact ⟨by linarith [h.1], h1⟩
  have hn : ∀ ξ : ℝ, 2 / 3 ≤ ξ → ‖cexp (ξ * z)‖ ≤ Real.exp (2 / 3 * z.re) := fun ξ hξ => by
    rw [norm_exp, re_ofReal_mul]; exact Real.exp_le_exp.2 (by nlinarith)
  have h1 : ∀ ξ ∈ Set.uIcc 1 t, ‖cexp (ξ * z) - cexp z‖ ≤
      ‖z‖ * Real.exp (2 / 3 * z.re) * |t - 1| := by
    intro ξ hξ
    have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ)
      (f := fun t : ℝ => cexp (t * z)) (f' := fun t : ℝ => z * cexp (t * z)) (s := Set.uIcc 1 t)
      (C := ‖z‖ * Real.exp (2 / 3 * z.re)) (fun x _ => (hasDeriv_exp z x).hasDerivWithinAt)
      (fun x hx => by rw [norm_mul]; gcongr; exact hn x (hS x hx).1) (convex_uIcc 1 t)
      Set.left_mem_uIcc hξ
    simp only [ofReal_one, one_mul, Real.norm_eq_abs] at h
    exact h.trans (mul_le_mul_of_nonneg_left (hS ξ hξ).2 (by positivity))
  have h2 := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (𝕜 := ℝ)
    (f := fun t : ℝ => cexp (t * z) - ((t : ℂ) - 1) * (z * cexp z))
    (f' := fun t : ℝ => z * (cexp (t * z) - cexp z)) (s := Set.uIcc 1 t)
    (C := ‖z‖ * (‖z‖ * Real.exp (2 / 3 * z.re) * |t - 1|)) (fun x _ => by
      have h3 : HasDerivAt (fun t : ℝ => ((t : ℂ) - 1) * (z * cexp z)) (1 * (z * cexp z)) x :=
        ((ofRealCLM.hasDerivAt (x := x)).sub_const 1).mul_const _
      convert ((hasDeriv_exp z x).sub h3).hasDerivWithinAt using 1; ring)
    (fun x hx => by rw [norm_mul]; gcongr; exact h1 x hx) (convex_uIcc 1 t)
    Set.left_mem_uIcc Set.right_mem_uIcc
  simp only [ofReal_one, one_mul, sub_self, zero_mul, sub_zero, Real.norm_eq_abs] at h2
  calc _ = ‖cexp (t * z) - ((t : ℂ) - 1) * (z * cexp z) - cexp z‖ := by congr 1; ring
    _ ≤ _ := h2
    _ = _ := by rw [← sq_abs (t - 1)]; ring

/-- The remainder of the expansion of the kernel in its width. -/
def Krem (s : ℂ) (v : ℝ) (u : ℝ) : ℂ := K (v * s) u - K s u - (v - 1) * Kdot s u

theorem Krem_bound (hs : 0 < s.re) : ∃ L ≥ 0, ∀ v : ℝ, |v - 1| ≤ 1 / 2 →
    MemLp (Krem s v) 2 ∧ nsq (Krem s v) ≤ L * (v - 1) ^ 4 := by
  have hp := inv_re_pos hs
  have hs0 : s ≠ 0 := fun h => by simp [h] at hs
  set p := (s⁻¹).re
  obtain ⟨C, hC, h⟩ := pow_absorb (a := ‖s⁻¹‖ / 2) (p := p / 3) (by positivity) (by positivity)
  have hi := (integrable_exp_neg_mul_sq (b := p / 3) (by positivity)).const_mul (40 * C)
  refine ⟨∫ u, 40 * C * Real.exp (-(p / 3) * u ^ 2), integral_nonneg fun u => by positivity,
    fun v hv => ?_⟩
  obtain ⟨hv1, hv2⟩ := abs_le.1 hv
  have hv0 : 0 < v := by linarith
  have hvc : (v : ℂ) ≠ 0 := by exact_mod_cast hv0.ne'
  have hpt : ∀ u : ℝ, ‖Krem s v u‖ ^ 2 ≤ (v - 1) ^ 4 * (40 * C * Real.exp (-(p / 3) * u ^ 2)) := by
    intro u
    set z : ℂ := -(u : ℂ) ^ 2 / (2 * s) with hz
    have hzr : z.re = -(p / 2) * u ^ 2 := re_z s u
    have hzn : ‖z‖ = ‖s⁻¹‖ / 2 * u ^ 2 := norm_z s u
    have hz0 : z.re ≤ 0 := by rw [hzr]; nlinarith [sq_nonneg u]
    set t := v⁻¹
    have ht : 2 / 3 ≤ t := by rw [le_inv_comm₀ (by norm_num) hv0]; norm_num; linarith
    have ht2 : t ≤ 2 := by rw [inv_le_comm₀ hv0 (by norm_num)]; norm_num; linarith
    have htv : t * v = 1 := inv_mul_cancel₀ hv0.ne'
    have e1 : K (v * s) u = cexp (t * z) := by
      rw [K, hz]; congr 1; simp only [t]; push_cast; field_simp
    have e2 : Kdot s u = -(z * cexp z) := by rw [Kdot, K, ← hz]; rw [hz]; ring
    have e3 : Krem s v u = (cexp (t * z) - cexp z - (t - 1) * (z * cexp z)) +
        ((t - 1 + (v - 1) : ℝ) : ℂ) * (z * cexp z) := by
      rw [Krem, e1, e2, K, ← hz]; push_cast; ring
    have b1 := exp_expand hz0 ht
    have t1 : (t - 1) ^ 2 ≤ 4 * (v - 1) ^ 2 := by
      have : t - 1 = -(t * (v - 1)) := by linarith [htv, mul_sub t v 1, mul_one t]
      rw [this, neg_sq, mul_pow]; gcongr; nlinarith
    have t2 : |t - 1 + (v - 1)| ≤ 2 * (v - 1) ^ 2 := by
      have : t - 1 + (v - 1) = t * (v - 1) ^ 2 := by
        have : t * (v - 1) ^ 2 = (t * v) * v - 2 * (t * v) + t := by ring
        rw [this, htv]; ring
      rw [this, abs_of_nonneg (by positivity)]; gcongr
    have b2 : ‖z * cexp z‖ ≤ ‖z‖ * Real.exp (2 / 3 * z.re) := by
      rw [norm_mul, norm_exp]; gcongr; nlinarith
    set E := Real.exp (2 / 3 * z.re)
    have hE : 0 < E := Real.exp_pos _
    have b3 : ‖Krem s v u‖ ≤ (v - 1) ^ 2 * ((4 * ‖z‖ ^ 2 + 2 * ‖z‖) * E) := by
      rw [e3]
      refine (norm_add_le _ _).trans ?_
      rw [norm_mul, norm_real, Real.norm_eq_abs]
      calc _ ≤ ‖z‖ ^ 2 * E * (4 * (v - 1) ^ 2) + 2 * (v - 1) ^ 2 * (‖z‖ * E) := by
            gcongr; exact b1.trans (by gcongr)
        _ = _ := by ring
    have b4 : (4 * ‖z‖ ^ 2 + 2 * ‖z‖) ^ 2 ≤ 40 * (1 + ‖z‖ ^ 4) := by
      nlinarith [sq_nonneg (‖z‖ ^ 2 - 1), sq_nonneg (2 * ‖z‖ ^ 2 - 2 * ‖z‖), norm_nonneg z,
        sq_nonneg (‖z‖ ^ 2)]
    calc _ ≤ ((v - 1) ^ 2 * ((4 * ‖z‖ ^ 2 + 2 * ‖z‖) * E)) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) b3 2
      _ = (v - 1) ^ 4 * ((4 * ‖z‖ ^ 2 + 2 * ‖z‖) ^ 2 * E ^ 2) := by ring
      _ ≤ (v - 1) ^ 4 * (40 * (C * Real.exp (p / 3 * u ^ 2)) * E ^ 2) := by
          gcongr
          exact b4.trans (by rw [hzn]; gcongr; exact h u)
      _ = _ := by
          have : E ^ 2 = Real.exp (-(2 * p / 3) * u ^ 2) := by
            simp only [E]; rw [← Real.exp_nat_mul, hzr]; congr 1; push_cast; ring
          have h' : Real.exp (-(p / 3) * u ^ 2) =
              Real.exp (p / 3 * u ^ 2) * Real.exp (-(2 * p / 3) * u ^ 2) := by
            rw [← Real.exp_add]; congr 1; ring
          rw [this, h']; ring
  have hcont : Continuous (Krem s v) := by
    have h1 := continuous_K s; have h2 := continuous_K (v * s); have h3 := (decay_Kdot hs).cont
    unfold Krem; fun_prop
  have hm : MemLp (Krem s v) 2 := by
    rw [memLp_two_iff_integrable_sq_norm hcont.aestronglyMeasurable]
    exact (hi.const_mul ((v - 1) ^ 4)).mono' (by fun_prop : Continuous _).aestronglyMeasurable
      (ae_of_all _ fun u => by rw [Real.norm_of_nonneg (by positivity)]; exact hpt u)
  refine ⟨hm, ?_⟩
  calc _ ≤ ∫ u, (v - 1) ^ 4 * (40 * C * Real.exp (-(p / 3) * u ^ 2)) :=
        integral_mono (sq_int hm) (hi.const_mul _) hpt
    _ = _ := by rw [integral_const_mul]; ring

/-- Averaging translates does not increase the norm. -/
theorem nsq_emp_le {G : ℝ → ℂ} (hG : MemLp G 2) {n : ℕ} (hn : 0 < n) (X : Fin n → ℝ) :
    nsq (emp G X) ≤ nsq G := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hi : ∀ i, Integrable fun x => ‖G (x - X i)‖ ^ 2 := fun i => sq_int (memLp_translate hG _)
  calc nsq (emp G X) ≤ ∫ x, (n : ℝ)⁻¹ * ∑ i, ‖G (x - X i)‖ ^ 2 := by
        refine integral_mono (sq_int (memLp_emp hG X))
          ((integrable_finsetSum _ fun i _ => hi i).const_mul _) fun x => ?_
        simp only [emp]
        rw [norm_mul, mul_pow, norm_inv, Complex.norm_natCast]
        have h1 := pow_le_pow_left₀ (norm_nonneg _) (norm_sum_le Finset.univ fun i => G (x - X i)) 2
        have h2 := sq_sum_le_card_mul_sum_sq (s := Finset.univ) (f := fun i => ‖G (x - X i)‖)
        rw [Finset.card_univ, Fintype.card_fin] at h2
        calc _ ≤ (n : ℝ)⁻¹ ^ 2 * (n * ∑ i, ‖G (x - X i)‖ ^ 2) := by gcongr; exact h1.trans h2
          _ = _ := by field_simp
    _ = _ := by
        rw [integral_const_mul, integral_finsetSum _ fun i _ => hi i]
        have : ∀ i, ∫ x, ‖G (x - X i)‖ ^ 2 = nsq G := fun i => nsq_translate G (X i)
        simp_rw [this]; simp; field_simp

end SquaredKernel
