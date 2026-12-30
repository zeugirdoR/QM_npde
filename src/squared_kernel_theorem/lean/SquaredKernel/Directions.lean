import SquaredKernel.Window
import SquaredKernel.Numbers

/-! # The skewness and kurtosis directions -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {g G : ℝ → ℝ} {B β : ℝ}

/-! ### Bounded directions are dense -/

theorem cs_law {μ : Measure ℝ} {a b : ℝ → ℝ} (ha : MemLp a 2 μ) (hb : MemLp b 2 μ) :
    (∫ y, a y * b y ∂μ) ^ 2 ≤ (∫ y, a y ^ 2 ∂μ) * ∫ y, b y ^ 2 ∂μ := by
  have i1 := ha.integrable_sq
  have i2 := hb.integrable_sq
  have i3 : Integrable (fun y => a y * b y) μ := ha.integrable_mul hb
  have h : ∀ x : ℝ, 0 ≤ (∫ y, b y ^ 2 ∂μ) * (x * x) + (2 * ∫ y, a y * b y ∂μ) * x + ∫ y, a y ^ 2 ∂μ := by
    intro x
    have e : ∀ y, (a y + x * b y) ^ 2 = a y ^ 2 + 2 * x * (a y * b y) + x ^ 2 * b y ^ 2 := fun y => by ring
    have h0 : 0 ≤ ∫ y, (a y + x * b y) ^ 2 ∂μ := integral_nonneg fun y => sq_nonneg _
    simp_rw [e] at h0
    rw [integral_add3 i1 (i3.const_mul _) (i2.const_mul _), integral_const_mul, integral_const_mul] at h0
    linarith
  have := discrim_le_zero h
  rw [discrim] at this; linarith

/-- `∫(A+B)² ≤ (1+r)∫A² + (1+1/r)∫B²`. -/
theorem sq_close {μ : Measure ℝ} {a b : ℝ → ℝ} (ha : MemLp a 2 μ) (hb : MemLp b 2 μ) {r : ℝ} (hr : 0 < r) :
    ∫ y, (a y + b y) ^ 2 ∂μ ≤ (1 + r) * (∫ y, a y ^ 2 ∂μ) + (1 + r⁻¹) * ∫ y, b y ^ 2 ∂μ := by
  have i1 := ha.integrable_sq
  have i2 := hb.integrable_sq
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add (i1.const_mul _) (i2.const_mul _)]
  refine integral_mono (ha.add hb).integrable_sq ((i1.const_mul _).add (i2.const_mul _)) fun y => ?_
  have h : 0 ≤ r⁻¹ * (r * a y - b y) ^ 2 := by positivity
  have e : r⁻¹ * (r * a y - b y) ^ 2 = r * a y ^ 2 - 2 * (a y * b y) + r⁻¹ * b y ^ 2 := by field_simp; ring
  simp only [Pi.add_apply]; nlinarith

theorem deriv_y_cos (y : ℝ) : HasDerivAt (fun y => phi y * (y * Real.cos y))
    (phi y * Real.cos y + -1 * (phi y * (y ^ 2 * Real.cos y)) + -1 * (phi y * (y * Real.sin y))) y := by
  have h1 : HasDerivAt (fun y : ℝ => y * Real.cos y) (1 * Real.cos y + y * -Real.sin y) y :=
    (hasDerivAt_id' y).fun_mul (Real.hasDerivAt_cos y)
  have h2 : HasDerivAt (fun y : ℝ => phi y * (y * Real.cos y))
      (-y * phi y * (y * Real.cos y) + phi y * (1 * Real.cos y + y * -Real.sin y)) y :=
    (hasDeriv_phi y).fun_mul h1
  exact h2.congr_deriv (by ring)

theorem sq4 (w0 w1 w2 w3 : ℝ) :
    (w0 - w1 - w2 - w3) ^ 2 ≤ 4 * w0 ^ 2 + 4 * w1 ^ 2 + 4 * w2 ^ 2 + 4 * w3 ^ 2 := by
  have e : 4 * w0 ^ 2 + 4 * w1 ^ 2 + 4 * w2 ^ 2 + 4 * w3 ^ 2 - (w0 - w1 - w2 - w3) ^ 2 =
    (w0 + w1) ^ 2 + (w0 + w2) ^ 2 + (w0 + w3) ^ 2 + (w1 - w2) ^ 2 + (w1 - w3) ^ 2 + (w2 - w3) ^ 2 := by
    ring
  have : 0 ≤ 4 * w0 ^ 2 + 4 * w1 ^ 2 + 4 * w2 ^ 2 + 4 * w3 ^ 2 - (w0 - w1 - w2 - w3) ^ 2 := by
    rw [e]; positivity
  linarith

theorem trunc_alg {w c0 c1 c2 e x0 x1 : ℝ} (he : 0 ≤ e) (q0 : c0 ^ 2 ≤ e) (q1 : c1 ^ 2 ≤ e)
    (q2 : c2 ^ 2 ≤ 3 * e) (s0 : x0 ^ 2 ≤ 3) (s1 : x1 ^ 2 ≤ 3) :
    (w - c0 * x0 - c1 * x1 - c2 * (1 - x0)) ^ 2 ≤ 4 * w ^ 2 + 120 * e := by
  have s2 : (1 - x0) ^ 2 ≤ 8 := by nlinarith [sq_nonneg (1 + x0)]
  have p0 : (c0 * x0) ^ 2 ≤ e * 3 := by
    rw [mul_pow]; exact mul_le_mul q0 s0 (sq_nonneg _) he
  have p1 : (c1 * x1) ^ 2 ≤ e * 3 := by
    rw [mul_pow]; exact mul_le_mul q1 s1 (sq_nonneg _) he
  have p2 : (c2 * (1 - x0)) ^ 2 ≤ 3 * e * 8 := by
    rw [mul_pow]; exact mul_le_mul q2 s2 (sq_nonneg _) (by positivity)
  have := sq4 w (c0 * x0) (c1 * x1) (c2 * (1 - x0))
  linarith

theorem int_y2_cos : ∫ y, y ^ 2 * Real.cos y ∂law phi = 0 := by
  have ic : ∀ k : ℕ, Integrable (fun y : ℝ => y ^ k * Real.cos y) (law phi) := fun k => by
    refine (int_pow k).norm.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_right (norm_nonneg _) (Real.abs_cos_le_one _)
  have is : ∀ k : ℕ, Integrable (fun y : ℝ => y ^ k * Real.sin y) (law phi) := fun k => by
    refine (int_pow k).norm.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_right (norm_nonneg _) (Real.abs_sin_le_one _)
  have j0 := (integrable_law_iff isDensity_phi _).1 (ic 0)
  have j1 := (integrable_law_iff isDensity_phi _).1 (ic 1)
  have j2 := (integrable_law_iff isDensity_phi _).1 (ic 2)
  have k1 := (integrable_law_iff isDensity_phi _).1 (is 1)
  simp only [smul_eq_mul, pow_zero, one_mul, pow_one] at j0 j1 j2 k1
  have h := integral_eq_zero_of_hasDerivAt_of_integrable deriv_y_cos
    ((j0.add (j2.const_mul _)).add (k1.const_mul _)) j1
  rw [integral_add3 j0 (j2.const_mul _) (k1.const_mul _), integral_const_mul, integral_const_mul] at h
  have h1 := int_cos 1
  have h2 := int_sin_y 1
  rw [integral_law isDensity_phi] at h1 h2 ⊢
  simp only [smul_eq_mul, one_mul] at h1 h2 ⊢
  have h3 : ∫ y, phi y * (y * Real.sin y) = ∫ y, phi y * (Real.sin y * y) := by
    congr 1; ext y; ring
  rw [h3, h1, h2] at h; linarith

set_option maxHeartbeats 1000000 in
/-- Every direction in `L²(φ)` orthogonal to `1, x, x²` is a limit of bounded ones. -/
theorem dense_directions (hG : Measurable G) (hG2 : MemLp G 2 (law phi)) (G0 : ∫ y, G y ∂law phi = 0)
    (G1 : ∫ y, G y * y ∂law phi = 0) (G2 : ∫ y, G y * y ^ 2 ∂law phi = 0) {δ : ℝ} (hδ : 0 < δ) :
    ∃ g B, Dir g B ∧ ∫ y, g y * y ∂law phi = 0 ∧ ∫ y, g y * y ^ 2 ∂law phi = 0 ∧
      ∫ y, (g y - G y) ^ 2 ∂law phi ≤ δ := by
  have hP := prob_phi
  set h : ℕ → ℝ → ℝ := fun k y => if |G y| ≤ k then G y else 0 with hh
  have mh : ∀ k, Measurable (h k) := fun k =>
    Measurable.ite (measurableSet_le hG.abs measurable_const) hG measurable_const
  have bh : ∀ k y, |h k y| ≤ k := fun k y => by
    simp only [hh]; split_ifs with h1
    · exact h1
    · simp
  have hd : ∀ k y, (h k y - G y) ^ 2 ≤ G y ^ 2 := fun k y => by
    simp only [hh]; split_ifs with h1 <;> simp [sq_nonneg]
  have hlim : Tendsto (fun k => ∫ y, (h k y - G y) ^ 2 ∂law phi) atTop (𝓝 0) := by
    have := tendsto_integral_of_dominated_convergence (μ := law phi)
      (F := fun k y => (h k y - G y) ^ 2) (f := fun _ => 0) (fun y => G y ^ 2)
      (fun k => (((mh k).sub hG).pow_const 2).aestronglyMeasurable) hG2.integrable_sq
      (fun k => ae_of_all _ fun y => by rw [Real.norm_of_nonneg (sq_nonneg _)]; exact hd k y)
      (ae_of_all _ fun y => by
        refine tendsto_const_nhds.congr' ?_
        obtain ⟨N, hN⟩ := exists_nat_ge |G y|
        filter_upwards [eventually_ge_atTop N] with k hk
        have : |G y| ≤ k := hN.trans (by exact_mod_cast hk)
        simp [hh, this])
    simpa using this
  obtain ⟨k, hk⟩ := (hlim.eventually_lt_const (show (0 : ℝ) < δ / 124 by positivity)).exists
  set e := ∫ y, (h k y - G y) ^ 2 ∂law phi with he
  have h2 : MemLp (h k) 2 (law phi) := MemLp.of_bound (mh k).aestronglyMeasurable _ (ae_of_all _ (bh k))
  have hE : MemLp (fun y => h k y - G y) 2 (law phi) := h2.sub hG2
  have one2 : MemLp (fun _ : ℝ => (1 : ℝ)) 2 (law phi) := memLp_const 1
  have sq2 : MemLp (fun y : ℝ => y ^ 2) 2 (law phi) :=
    (memLp_two_iff_integrable_sq (by fun_prop : Continuous _).aestronglyMeasurable).2
      ((int_pow 4).congr (ae_of_all _ fun y => by simp only; ring))
  -- the three moments of the truncation
  have mom : ∀ {p : ℝ → ℝ}, MemLp p 2 (law phi) → ∫ y, G y * p y ∂law phi = 0 →
      (∫ y, h k y * p y ∂law phi) ^ 2 ≤ e * ∫ y, p y ^ 2 ∂law phi := fun {p} hp h0 => by
    have h3 : ∫ y, h k y * p y ∂law phi = ∫ y, (h k y - G y) * p y ∂law phi := by
      have i1 : Integrable (fun y => h k y * p y) (law phi) := h2.integrable_mul hp
      have i2 : Integrable (fun y => G y * p y) (law phi) := hG2.integrable_mul hp
      simp_rw [sub_mul]; rw [integral_sub i1 i2, h0, sub_zero]
    rw [h3]; exact cs_law hE hp
  set c0 := ∫ y, h k y ∂law phi
  set c1 := ∫ y, h k y * y ∂law phi
  set c2 := ∫ y, h k y * y ^ 2 ∂law phi
  have q0 : c0 ^ 2 ≤ e := by simpa using mom one2 (by simpa using G0)
  have q1 : c1 ^ 2 ≤ e := by have := mom memLp_id2 G1; rwa [mean_sq, mul_one] at this
  have q2 : c2 ^ 2 ≤ 3 * e := by
    have := mom sq2 G2
    have e4 : ∀ y : ℝ, (y ^ 2) ^ 2 = y ^ 4 := fun y => by ring
    simp_rw [e4] at this; rw [mean_four] at this; linarith
  have he0 : 0 ≤ e := (sq_nonneg _).trans q0
  -- dual functions
  set a := Real.exp (1 / 2)
  have ha0 : 0 < a := Real.exp_pos _
  have ha2 : a ^ 2 ≤ 3 := by
    have : a ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; congr 1; norm_num
    rw [this]; linarith [Real.exp_one_lt_d9]
  have haa : a * Real.exp (-1 ^ 2 / 2) = 1 := by
    rw [← Real.exp_add, ← Real.exp_zero]; congr 1; norm_num
  set b0 : ℝ → ℝ := fun y => a * Real.cos y
  set b1 : ℝ → ℝ := fun y => a * Real.sin y
  have ic : ∀ j : ℕ, Integrable (fun y : ℝ => y ^ j * Real.cos y) (law phi) := fun j => by
    refine (int_pow j).norm.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_right (norm_nonneg _) (Real.abs_cos_le_one _)
  have is : ∀ j : ℕ, Integrable (fun y : ℝ => y ^ j * Real.sin y) (law phi) := fun j => by
    refine (int_pow j).norm.mono' (by fun_prop : Continuous _).aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_of_le_one_right (norm_nonneg _) (Real.abs_sin_le_one _)
  have hk2 : ∀ j ≤ 2, Integrable (fun y => h k y * y ^ j) (law phi) := fun j _ => by
    refine ((int_pow j).norm.const_mul (k : ℝ)).mono' ((mh k).mul (by fun_prop)).aestronglyMeasurable
      (ae_of_all _ fun y => ?_)
    rw [norm_mul]; exact mul_le_mul_of_nonneg_right (bh k y) (norm_nonneg _)
  have vc0 : ∫ y, Real.cos y ∂law phi = Real.exp (-1 ^ 2 / 2) := by simpa using int_cos 1
  have vc1 : ∫ y, y ^ 1 * Real.cos y ∂law phi = 0 := int_odd fun y => by simp
  have vs0 : ∫ y, Real.sin y ∂law phi = 0 := int_odd fun y => by simp
  have vs1 : ∫ y, y ^ 1 * Real.sin y ∂law phi = Real.exp (-1 ^ 2 / 2) := by
    have := int_sin_y 1; simp only [one_mul] at this; rw [← this]; congr 1; ext y; ring
  have vs2 : ∫ y, y ^ 2 * Real.sin y ∂law phi = 0 := int_odd fun y => by simp
  -- the corrected truncation
  set g : ℝ → ℝ := fun y => h k y - c0 * b0 y - c1 * b1 y - c2 * (1 - b0 y) with hg
  have gint : ∀ j ≤ 2, ∫ y, g y * y ^ j ∂law phi = (∫ y, h k y * y ^ j ∂law phi) +
      (c2 - c0) * a * (∫ y, y ^ j * Real.cos y ∂law phi) + -c1 * a * (∫ y, y ^ j * Real.sin y ∂law phi) +
      -c2 * ∫ y, y ^ j ∂law phi := fun j hj => by
    have e1 : ∀ y, g y * y ^ j = h k y * y ^ j + (c2 - c0) * a * (y ^ j * Real.cos y) +
        -c1 * a * (y ^ j * Real.sin y) + -c2 * y ^ j := fun y => by simp only [hg, b0, b1]; ring
    simp_rw [e1]
    have i3 : Integrable (fun y => h k y * y ^ j + (c2 - c0) * a * (y ^ j * Real.cos y) +
        -c1 * a * (y ^ j * Real.sin y)) (law phi) :=
      ((hk2 j hj).add ((ic j).const_mul _)).add ((is j).const_mul _)
    rw [integral_add i3 ((int_pow j).const_mul _), integral_add3 (hk2 j hj) ((ic j).const_mul _)
      ((is j).const_mul _), integral_const_mul, integral_const_mul, integral_const_mul]
  have g0 : ∫ y, g y ∂law phi = 0 := by
    have := gint 0 (by norm_num)
    simp only [pow_zero, mul_one, one_mul, vc0, vs0, integral_const, probReal_univ, smul_eq_mul] at this
    rw [this]; linear_combination (c2 - c0) * haa
  have g1 : ∫ y, g y * y ∂law phi = 0 := by
    have := gint 1 (by norm_num)
    rw [vc1, vs1] at this
    simp only [pow_one, mean_id] at this
    rw [this]; show c1 + _ + _ + _ = 0; linear_combination -c1 * haa
  have g2 : ∫ y, g y * y ^ 2 ∂law phi = 0 := by
    have := gint 2 le_rfl
    rw [int_y2_cos, vs2, mean_sq] at this
    rw [this]; show c2 + _ + _ + _ = 0; ring
  have cb : ∀ y, |b0 y| ≤ a := fun y => by
    simp only [b0]; rw [abs_mul, abs_of_pos ha0]
    exact mul_le_of_le_one_right ha0.le (Real.abs_cos_le_one _)
  have sb : ∀ y, |b1 y| ≤ a := fun y => by
    simp only [b1]; rw [abs_mul, abs_of_pos ha0]
    exact mul_le_of_le_one_right ha0.le (Real.abs_sin_le_one _)
  refine ⟨g, k + |c0| * a + |c1| * a + |c2| * (1 + a), ⟨?_, fun y => ?_, g0⟩, g1, g2, ?_⟩
  · have := mh k; simp only [hg, b0, b1]; fun_prop
  · have t1 : |c0 * b0 y| ≤ |c0| * a := by rw [abs_mul]; gcongr; exact cb y
    have t2 : |c1 * b1 y| ≤ |c1| * a := by rw [abs_mul]; gcongr; exact sb y
    have t3 : |c2 * (1 - b0 y)| ≤ |c2| * (1 + a) := by
      rw [abs_mul]; gcongr
      exact (abs_sub _ _).trans (by rw [abs_one]; gcongr; exact cb y)
    calc |g y| ≤ |h k y - c0 * b0 y - c1 * b1 y| + |c2 * (1 - b0 y)| := abs_sub _ _
      _ ≤ |h k y - c0 * b0 y| + |c1 * b1 y| + |c2 * (1 - b0 y)| := by gcongr; exact abs_sub _ _
      _ ≤ |h k y| + |c0 * b0 y| + |c1 * b1 y| + |c2 * (1 - b0 y)| := by gcongr; exact abs_sub _ _
      _ ≤ _ := by gcongr; exact bh k y
  · have hpt : ∀ y, (g y - G y) ^ 2 ≤ 4 * (h k y - G y) ^ 2 + 120 * e := fun y => by
      have s0 : b0 y ^ 2 ≤ 3 := by
        rw [← sq_abs]; exact (pow_le_pow_left₀ (abs_nonneg _) (cb y) 2).trans ha2
      have s1 : b1 y ^ 2 ≤ 3 := by
        rw [← sq_abs]; exact (pow_le_pow_left₀ (abs_nonneg _) (sb y) 2).trans ha2
      have e1 : g y - G y = (h k y - G y) - c0 * b0 y - c1 * b1 y - c2 * (1 - b0 y) := by
        simp only [hg]; ring
      rw [e1]; exact trunc_alg he0 q0 q1 q2 s0 s1
    have hi := hE.integrable_sq
    calc _ ≤ ∫ y, (4 * (h k y - G y) ^ 2 + 120 * e) ∂law phi :=
          integral_mono_of_nonneg (ae_of_all _ fun y => sq_nonneg _)
            ((hi.const_mul _).add (integrable_const _)) (ae_of_all _ hpt)
      _ = 124 * e := by
          rw [integral_add (hi.const_mul _) (integrable_const _), integral_const_mul]; simp; ring
      _ ≤ δ := by rw [lt_div_iff₀ (by norm_num)] at hk; linarith

/-! ### Continuity of the bias -/

theorem ae_slice {η : ℝ → ℝ → ℝ} (h : Infl η) : ∀ᵐ x ∂law phi, MemLp (η x) 2 (law phi) := by
  have hP := prob_phi
  have h1 : ∀ᵐ x ∂law phi, Integrable (fun y => η x y ^ 2) (law phi) := h.sq.prod_right_ae
  filter_upwards [h1] with x hx
  exact (memLp_two_iff_integrable_sq (h.meas.comp (measurable_const.prodMk
    measurable_id)).aestronglyMeasurable).2 hx

theorem resp_memLp {η : ℝ → ℝ → ℝ} (h : Infl η) (hg : Measurable g) (hg2 : MemLp g 2 (law phi)) :
    MemLp (resp η g) 2 (law phi) ∧ ∫ x, resp η g x ^ 2 ∂law phi ≤
      (∫ x, (∫ y, η x y ^ 2 ∂law phi) ∂law phi) * ∫ y, g y ^ 2 ∂law phi := by
  have hP := prob_phi
  have ia : Integrable (fun x => ∫ y, η x y ^ 2 ∂law phi) (law phi) := h.sq.integral_prod_left
  have mT : AEStronglyMeasurable (resp η g) (law phi) := by
    have : Measurable fun p : ℝ × ℝ => g p.2 * η p.1 p.2 := by
      have h1 : Measurable fun p : ℝ × ℝ => η p.1 p.2 := h.meas
      fun_prop
    exact (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).aestronglyMeasurable
  have hle : ∀ᵐ x ∂law phi, resp η g x ^ 2 ≤ (∫ y, g y ^ 2 ∂law phi) * ∫ y, η x y ^ 2 ∂law phi := by
    filter_upwards [ae_slice h] with x hx using cs_law hg2 hx
  have i : Integrable (fun x => resp η g x ^ 2) (law phi) :=
    (ia.const_mul _).mono' (mT.pow 2) (by
      filter_upwards [hle] with x hx; rwa [Real.norm_of_nonneg (sq_nonneg _)])
  refine ⟨(memLp_two_iff_integrable_sq mT).2 i, ?_⟩
  refine (integral_mono_ae i (ia.const_mul _) hle).trans_eq ?_
  rw [integral_const_mul]; ring

theorem infl_etaV (hs : 0 < s.re) (h1 : ‖s‖ = 1) : Infl (etaV s) := by
  have : infl (rhoV s) (smooth (K s) phi) = etaV s := by funext x y; exact infl_estimated hs h1 x y
  rw [← this]; exact (linK_rhoV hs).infl_ok (amp_smooth hs h1)

/-- If the comparison is favourable for a direction `G` in `L²(φ)`, the squared kernel beats the fitted
normal density along bounded directions as close to `G` as desired. -/
theorem beats_near (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hG : Measurable G) (hG2 : MemLp G 2 (law phi))
    (G0 : ∫ y, G y ∂law phi = 0) (G1 : ∫ y, G y * y ∂law phi = 0) (G2 : ∫ y, G y * y ^ 2 ∂law phi = 0)
    (hlt : 2 * Cest s + β ^ 2 * ∫ x, (resp (etaV s) G x - G x / 2) ^ 2 ∂law phi <
      1 / 2 + β ^ 2 / 4 * ∫ x, G x ^ 2 ∂law phi) {δ : ℝ} (hδ : 0 < δ) :
    ∃ g B, Dir g B ∧ ∫ y, (g y - G y) ^ 2 ∂law phi ≤ δ ∧ ∀ᶠ n : ℕ in atTop,
      IsDensity (pert g (β / √n)) ∧ ∫ x, pert g (β / √n) x * x = 0 ∧
      ∫ x, pert g (β / √n) x * x ^ 2 = 1 ∧
      hrisk (phatV s (n := n)) (pert g (β / √n)) < hrisk (fitted (n := n)) (pert g (β / √n)) := by
  have hP := prob_phi
  have hη := infl_etaV hs h1
  set q := ∫ x, (resp (etaV s) G x - G x / 2) ^ 2 ∂law phi
  set N := ∫ x, G x ^ 2 ∂law phi
  set Q := ∫ x, (∫ y, etaV s x y ^ 2 ∂law phi) ∂law phi
  have hQ : 0 ≤ Q := integral_nonneg fun x => integral_nonneg fun y => sq_nonneg _
  -- choose the closeness
  have hcont : Tendsto (fun r : ℝ => (2 * Cest s + β ^ 2 * ((1 + r) * q + (r ^ 2 + r) * (2 * Q + 1 / 2))) * (1 + r))
      (𝓝[>] 0) (𝓝 (2 * Cest s + β ^ 2 * q)) := by
    have : Continuous fun r : ℝ =>
      (2 * Cest s + β ^ 2 * ((1 + r) * q + (r ^ 2 + r) * (2 * Q + 1 / 2))) * (1 + r) := by fun_prop
    have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    simpa using this
  have hcont2 : Tendsto (fun r : ℝ => 1 / 2 * (1 + r) + β ^ 2 / 4 * (N - (r ^ 2 + r)))
      (𝓝[>] 0) (𝓝 (1 / 2 + β ^ 2 / 4 * N)) := by
    have : Continuous fun r : ℝ => 1 / 2 * (1 + r) + β ^ 2 / 4 * (N - (r ^ 2 + r)) := by fun_prop
    have := (this.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    simpa using this
  have hsmall : ∀ᶠ r : ℝ in 𝓝[>] 0, r ^ 2 ≤ δ := by
    have : Tendsto (fun r : ℝ => r ^ 2) (𝓝[>] 0) (𝓝 0) := by
      have := ((continuous_pow 2).tendsto (0 : ℝ)).mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
      simpa using this
    exact this.eventually_le_const hδ
  obtain ⟨r, ⟨hr1, hr2⟩, hr0⟩ :=
    (((hcont.eventually_lt hcont2 hlt).and hsmall).and self_mem_nhdsWithin).exists
  have hr0 : 0 < r := hr0
  obtain ⟨g, B, hg, g1, g2, hgG⟩ := dense_directions hG hG2 G0 G1 G2 (δ := r ^ 2) (by positivity)
  refine ⟨g, B, hg, hgG.trans hr2, ?_⟩
  have hgm := hg.measurable
  have hg2 : MemLp g 2 (law phi) := MemLp.of_bound hgm.aestronglyMeasurable _ (ae_of_all _ hg.bound)
  have hd2 : MemLp (fun y => g y - G y) 2 (law phi) := hg2.sub hG2
  have hdm : Measurable fun y => g y - G y := hgm.sub hG
  have hrinv : (1 + r⁻¹) * r ^ 2 = r ^ 2 + r := by field_simp
  -- the norm of `g`
  have hN : N ≤ (1 + r) * (∫ x, g x ^ 2 ∂law phi) + (r ^ 2 + r) := by
    have h3 := sq_close hg2 hd2.neg hr0
    have e1 : ∀ y, (g y + (-fun y => g y - G y) y) ^ 2 = G y ^ 2 := fun y => by simp
    have e2 : ∀ y, ((-fun y => g y - G y) y) ^ 2 = (g y - G y) ^ 2 := fun y => by
      rw [Pi.neg_apply, neg_sq]
    simp_rw [e1, e2] at h3
    refine h3.trans ?_
    rw [← hrinv]; gcongr
  -- the bias of `g`
  obtain ⟨T1, -⟩ := resp_memLp hη hG hG2
  obtain ⟨T2, T3⟩ := resp_memLp hη hdm hd2
  have hA : MemLp (fun x => resp (etaV s) G x - G x / 2) 2 (law phi) := by
    refine (T1.sub (hG2.const_mul (1 / 2))).ae_eq (ae_of_all _ fun x => ?_)
    simp only [Pi.sub_apply]; ring
  have hB : MemLp (fun x => resp (etaV s) (fun y => g y - G y) x - (g x - G x) / 2) 2 (law phi) := by
    refine (T2.sub (hd2.const_mul (1 / 2))).ae_eq (ae_of_all _ fun x => ?_)
    simp only [Pi.sub_apply]; ring
  have hBb : ∫ x, (resp (etaV s) (fun y => g y - G y) x - (g x - G x) / 2) ^ 2 ∂law phi ≤
      (2 * Q + 1 / 2) * r ^ 2 := by
    have i1 := T2.integrable_sq
    have i2 := hd2.integrable_sq
    calc _ ≤ ∫ x, (2 * resp (etaV s) (fun y => g y - G y) x ^ 2 + 1 / 2 * (g x - G x) ^ 2) ∂law phi := by
          refine integral_mono hB.integrable_sq ((i1.const_mul _).add (i2.const_mul _)) fun x => ?_
          simp only
          nlinarith [sq_nonneg (resp (etaV s) (fun y => g y - G y) x + (g x - G x) / 2)]
      _ = 2 * (∫ x, resp (etaV s) (fun y => g y - G y) x ^ 2 ∂law phi) +
            1 / 2 * ∫ x, (g x - G x) ^ 2 ∂law phi := by
          rw [integral_add (i1.const_mul _) (i2.const_mul _), integral_const_mul, integral_const_mul]
      _ ≤ 2 * (Q * r ^ 2) + 1 / 2 * r ^ 2 := by gcongr; exact T3.trans (by gcongr)
      _ = _ := by ring
  have hq : ∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi ≤
      (1 + r) * q + (r ^ 2 + r) * (2 * Q + 1 / 2) := by
    have h3 := sq_close hA hB hr0
    have e1 : ∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi =
        ∫ x, ((resp (etaV s) G x - G x / 2) +
          (resp (etaV s) (fun y => g y - G y) x - (g x - G x) / 2)) ^ 2 ∂law phi := by
      refine integral_congr_ae ?_
      filter_upwards [ae_slice hη] with x hx
      have j1 : Integrable (fun y => G y * etaV s x y) (law phi) := hG2.integrable_mul hx
      have j2 : Integrable (fun y => (g y - G y) * etaV s x y) (law phi) := hd2.integrable_mul hx
      have : resp (etaV s) g x = resp (etaV s) G x + resp (etaV s) (fun y => g y - G y) x := by
        rw [resp, resp, resp, ← integral_add j1 j2]; congr 1; ext y; ring
      rw [this]; ring
    rw [e1]
    refine h3.trans ?_
    have h4 : (1 + r⁻¹) * ∫ x, (resp (etaV s) (fun y => g y - G y) x - (g x - G x) / 2) ^ 2 ∂law phi ≤
        (1 + r⁻¹) * ((2 * Q + 1 / 2) * r ^ 2) := by gcongr
    have h5 : (1 + r⁻¹) * ((2 * Q + 1 / 2) * r ^ 2) = (r ^ 2 + r) * (2 * Q + 1 / 2) := by
      rw [← hrinv]; ring
    linarith
  -- the comparison for `g`
  have hval : 2 * Cest s + β ^ 2 * (∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi) <
      1 / 2 + β ^ 2 / 4 * ∫ x, g x ^ 2 ∂law phi := by
    have hb : 0 ≤ β ^ 2 := sq_nonneg β
    have h3 : 2 * Cest s + β ^ 2 * (∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi) ≤
        2 * Cest s + β ^ 2 * ((1 + r) * q + (r ^ 2 + r) * (2 * Q + 1 / 2)) := by gcongr
    have h4 : 1 / 2 * (1 + r) + β ^ 2 / 4 * (N - (r ^ 2 + r)) ≤
        (1 / 2 + β ^ 2 / 4 * ∫ x, g x ^ 2 ∂law phi) * (1 + r) := by
      have := mul_le_mul_of_nonneg_left (sub_le_iff_le_add.2 hN) (by positivity : 0 ≤ β ^ 2 / 4)
      nlinarith
    exact h3.trans_lt (lt_of_mul_lt_mul_right (hr1.trans_le h4) (by positivity))
  have hC := quarter_le_Cest hs h1
  have t1 := theorem4_squared hs h1 hg β
  have t2 := theorem4_fitted hg g1 g2 β
  have h3 := t1.eventually_lt t2 ((ENNReal.ofReal_lt_ofReal_iff (by
    have : 0 ≤ β ^ 2 * ∫ x, (resp (etaV s) g x - g x / 2) ^ 2 ∂law phi :=
      mul_nonneg (sq_nonneg _) (integral_nonneg fun x => sq_nonneg _)
    linarith)).2 hval)
  filter_upwards [h3, eventually_small_eps β B] with n hn hε
  obtain ⟨m1, m2⟩ := pert_moments hg hε.2 g1 g2
  exact ⟨hg.isDensity hε.2, m1, m2, lt_of_mul_lt_mul_left' hn⟩

/-! ### The Hermite polynomials of degree 3 and 4 -/

theorem mean_six : ∫ y, y ^ 6 ∂law phi = 15 := by
  have := moment_rec 4; rw [mean_four] at this; norm_num at this; exact this

theorem mean_eight : ∫ y, y ^ 8 ∂law phi = 105 := by
  have := moment_rec 6; rw [mean_six] at this; norm_num at this; exact this

theorem poly_even (a0 a2 a4 a6 a8 : ℝ) :
    ∫ y, (a0 * y ^ 0 + a2 * y ^ 2 + a4 * y ^ 4 + a6 * y ^ 6 + a8 * y ^ 8) ∂law phi =
      a0 + a2 + 3 * a4 + 15 * a6 + 105 * a8 := by
  have hP := prob_phi
  rw [integral_add5 ((int_pow 0).const_mul _) ((int_pow 2).const_mul _) ((int_pow 4).const_mul _)
    ((int_pow 6).const_mul _) ((int_pow 8).const_mul _)]
  simp only [integral_const_mul, mean_sq, mean_four, mean_six, mean_eight]
  simp; ring

theorem poly_low (a0 a1 a2 a3 a4 : ℝ) :
    ∫ y, (a0 * y ^ 0 + a1 * y ^ 1 + a2 * y ^ 2 + a3 * y ^ 3 + a4 * y ^ 4) ∂law phi =
      a0 + a2 + 3 * a4 := by
  have hP := prob_phi
  rw [integral_add5 ((int_pow 0).const_mul _) ((int_pow 1).const_mul _) ((int_pow 2).const_mul _)
    ((int_pow 3).const_mul _) ((int_pow 4).const_mul _)]
  have m1 : ∫ y : ℝ, y ^ 1 ∂law phi = 0 := by simpa using mean_id
  simp only [integral_const_mul, mean_sq, mean_four, mean_cube, m1]
  simp; ring

/-- `w(x,·)φ` is the normal density with mean `x/2` and variance `1/2`. -/
theorem int_ww_one (h : ℝ → ℝ) (x : ℝ) : ∫ y, h y * (ww 1 x y).re ∂law phi =
    ∫ z, h (x / 2 + √(1 / 2) * z) ∂law phi := by
  set w := √(1 / 2 : ℝ) with hw
  have hw0 : 0 < w := Real.sqrt_pos.2 (by norm_num)
  have hw2 : w ^ 2 = 1 / 2 := Real.sq_sqrt (by norm_num)
  rw [integral_law isDensity_phi, integral_law isDensity_phi]
  set F : ℝ → ℝ := fun y => phi y • (h y * (ww 1 x y).re)
  have h1 : ∫ z, F (x / 2 + w * z) = w⁻¹ * ∫ y, F y := by
    have := Measure.integral_comp_mul_left (fun z => F (x / 2 + z)) w
    rw [this, integral_add_left_eq_self F (x / 2), abs_of_pos (inv_pos.2 hw0), smul_eq_mul]
  have h2 : ∀ z, F (x / 2 + w * z) = w⁻¹ * (phi z • h (x / 2 + w * z)) := fun z => by
    simp only [F, smul_eq_mul]
    rw [ww_one, ofReal_re, ← hw, phi, phi]
    have h3 : Real.exp (-(x / 2 + w * z) ^ 2 / 2) * (Real.exp (x ^ 2 / 4) *
        Real.exp (-(x - (x / 2 + w * z)) ^ 2 / 2)) = Real.exp (-z ^ 2 / 2) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1
      linear_combination (-z ^ 2) * hw2
    rw [← h3]; ring
  simp_rw [h2] at h1
  rw [integral_const_mul] at h1
  exact (mul_left_cancel₀ (inv_ne_zero hw0.ne') h1).symm

theorem one_re_pos : (0 : ℝ) < (1 : ℂ).re := by simp

/-- `T g` for a polynomial `g` orthogonal to `x² - 1`. -/
theorem resp_poly {g : ℝ → ℝ} (hg : Continuous g) (hg2 : MemLp g 2 (law phi))
    (h2 : ∫ y, g y * (y ^ 2 - 1) ∂law phi = 0) (x : ℝ) : resp (etaV 1) g x =
      (∫ z, g (x / 2 + √(1 / 2) * z) ∂law phi) - ∫ y, g y * mbar 1 y ∂law phi := by
  have hP := prob_phi
  have hw : MemLp (fun y => (ww 1 x y).re) 2 (law phi) := by
    have hc : Continuous fun y => (ww 1 x y).re := by unfold ww; fun_prop
    refine MemLp.of_bound hc.aestronglyMeasurable (‖smooth (K 1) phi x‖⁻¹) (ae_of_all _ fun y => ?_)
    refine (abs_re_le_norm _).trans ?_
    rw [ww, norm_div, div_eq_mul_inv]
    exact mul_le_of_le_one_left (by positivity) (norm_K_le one_re_pos _)
  have i1 : Integrable (fun y => g y * (ww 1 x y).re) (law phi) := hg2.integrable_mul hw
  have i2 : Integrable (fun y => g y * mbar 1 y) (law phi) := hg2.integrable_mul (memLp_mbar one_pos)
  have i3 : Integrable (fun y => g y * (y ^ 2 - 1)) (law phi) := hg2.integrable_mul memLp_he2
  have e : ∀ y, g y * etaV 1 x y = g y * (ww 1 x y).re + -1 * (g y * mbar 1 y) +
      kap 1 * (x ^ 2 - 1) * (g y * (y ^ 2 - 1)) := fun y => by
    rw [etaV, etaK, one_re]; ring
  rw [resp]; simp_rw [e]
  rw [integral_add3 i1 (i2.const_mul _) (i3.const_mul _), integral_const_mul, integral_const_mul, h2,
    int_ww_one]; ring

theorem memLp_cont {g : ℝ → ℝ} (hg : Continuous g) (h : Integrable (fun y => g y ^ 2) (law phi)) :
    MemLp g 2 (law phi) := (memLp_two_iff_integrable_sq hg.aestronglyMeasurable).2 h

/-- The skewness direction, `He₃/√6`. -/
def skew (y : ℝ) : ℝ := (√6)⁻¹ * (y ^ 3 - 3 * y)

/-- The kurtosis direction, `He₄/√24`. -/
def kurt (y : ℝ) : ℝ := (√24)⁻¹ * (y ^ 4 - 6 * y ^ 2 + 3)

theorem c6 : ((√6 : ℝ)⁻¹) ^ 2 = 1 / 6 := by rw [inv_pow, Real.sq_sqrt (by norm_num)]; norm_num
theorem c24 : ((√24 : ℝ)⁻¹) ^ 2 = 1 / 24 := by rw [inv_pow, Real.sq_sqrt (by norm_num)]; norm_num

theorem poly_int (a0 a2 a4 a6 a8 : ℝ) : Integrable (fun y : ℝ =>
    a0 * y ^ 0 + a2 * y ^ 2 + a4 * y ^ 4 + a6 * y ^ 6 + a8 * y ^ 8) (law phi) :=
  ((((int_pow 0).const_mul _).add ((int_pow 2).const_mul _)).add ((int_pow 4).const_mul _)).add
    ((int_pow 6).const_mul _) |>.add ((int_pow 8).const_mul _)

theorem skew_facts : MemLp skew 2 (law phi) ∧ ∫ y, skew y ∂law phi = 0 ∧
    ∫ y, skew y * y ∂law phi = 0 ∧ ∫ y, skew y * y ^ 2 ∂law phi = 0 ∧ ∫ y, skew y ^ 2 ∂law phi = 1 := by
  have e : ∀ y, skew y ^ 2 = 0 * y ^ 0 + 9 / 6 * y ^ 2 + -1 * y ^ 4 + 1 / 6 * y ^ 6 + 0 * y ^ 8 := fun y => by
    rw [skew, mul_pow, c6]; ring
  have e1 : ∀ y, skew y * y = 0 * y ^ 0 + (√6)⁻¹ * -3 * y ^ 2 + (√6)⁻¹ * y ^ 4 + 0 * y ^ 6 + 0 * y ^ 8 :=
    fun y => by rw [skew]; ring
  refine ⟨memLp_cont (by unfold skew; fun_prop) ?_, int_odd fun y => by simp only [skew]; ring, ?_,
    int_odd fun y => by simp only [skew]; ring, ?_⟩
  · simp_rw [e]; exact poly_int _ _ _ _ _
  · simp_rw [e1]; rw [poly_even]; ring
  · simp_rw [e]; rw [poly_even]; norm_num

/-- `T He₃ = He₃/8 - 3 He₁/8`, and the squared bias is `63/384`. -/
theorem skew_bias : (∀ x, resp (etaV 1) skew x = (√6)⁻¹ * ((x ^ 3 - 3 * x) / 8 - 3 / 8 * x)) ∧
    ∫ x, (resp (etaV 1) skew x - skew x / 2) ^ 2 ∂law phi = 63 / 384 := by
  have hP := prob_phi
  obtain ⟨h2, h0, -, hsq, -⟩ := skew_facts
  have hc : Continuous skew := by unfold skew; fun_prop
  have hw2 : √(1 / 2 : ℝ) ^ 2 = 1 / 2 := Real.sq_sqrt (by norm_num)
  have hhe : ∫ y, skew y * (y ^ 2 - 1) ∂law phi = 0 := int_odd fun y => by simp only [skew]; ring
  have hmb : ∫ y, skew y * mbar 1 y ∂law phi = 0 := int_odd fun y => by
    simp only [skew, mbar, neg_sq]; ring
  have hr : ∀ x, resp (etaV 1) skew x = (√6)⁻¹ * ((x ^ 3 - 3 * x) / 8 - 3 / 8 * x) := fun x => by
    rw [resp_poly hc h2 hhe, hmb]
    set w := √(1 / 2 : ℝ)
    have e : ∀ z, skew (x / 2 + w * z) = (√6)⁻¹ * (x ^ 3 / 8 - 3 * x / 2) * z ^ 0 +
        (√6)⁻¹ * (3 * (x / 2) ^ 2 * w - 3 * w) * z ^ 1 + (√6)⁻¹ * (3 * (x / 2) * w ^ 2) * z ^ 2 +
        (√6)⁻¹ * w ^ 3 * z ^ 3 + 0 * z ^ 4 := fun z => by rw [skew]; ring
    simp_rw [e]; rw [poly_low, hw2]; ring
  refine ⟨hr, ?_⟩
  have e : ∀ x, (resp (etaV 1) skew x - skew x / 2) ^ 2 = 0 * x ^ 0 + 9 / 96 * x ^ 2 + -(9 / 96) * x ^ 4 +
      9 / 384 * x ^ 6 + 0 * x ^ 8 := fun x => by
    have : resp (etaV 1) skew x - skew x / 2 = (√6)⁻¹ * (-(3 / 8) * x ^ 3 + 3 / 4 * x) := by
      rw [hr, skew]; ring
    rw [this, mul_pow, c6]; ring
  simp_rw [e]; rw [poly_even]; norm_num

theorem kurt_facts : MemLp kurt 2 (law phi) ∧ ∫ y, kurt y ∂law phi = 0 ∧
    ∫ y, kurt y * y ∂law phi = 0 ∧ ∫ y, kurt y * y ^ 2 ∂law phi = 0 ∧ ∫ y, kurt y ^ 2 ∂law phi = 1 := by
  have e : ∀ y, kurt y ^ 2 = 9 / 24 * y ^ 0 + -(36 / 24) * y ^ 2 + 42 / 24 * y ^ 4 + -(12 / 24) * y ^ 6 +
      1 / 24 * y ^ 8 := fun y => by rw [kurt, mul_pow, c24]; ring
  have e0 : ∀ y, kurt y = (√24)⁻¹ * 3 * y ^ 0 + (√24)⁻¹ * -6 * y ^ 2 + (√24)⁻¹ * y ^ 4 + 0 * y ^ 6 +
      0 * y ^ 8 := fun y => by rw [kurt]; ring
  have e2 : ∀ y, kurt y * y ^ 2 = 0 * y ^ 0 + (√24)⁻¹ * 3 * y ^ 2 + (√24)⁻¹ * -6 * y ^ 4 +
      (√24)⁻¹ * y ^ 6 + 0 * y ^ 8 := fun y => by rw [kurt]; ring
  refine ⟨memLp_cont (by unfold kurt; fun_prop) ?_, ?_, int_odd fun y => by simp only [kurt]; ring, ?_, ?_⟩
  · simp_rw [e]; exact poly_int _ _ _ _ _
  · simp_rw [e0]; rw [poly_even]; ring
  · simp_rw [e2]; rw [poly_even]; ring
  · simp_rw [e]; rw [poly_even]; norm_num

/-- `T He₄ = He₄/16 - 3 He₂/8`, and the squared bias is `13/64`. -/
theorem kurt_bias : (∀ x, resp (etaV 1) kurt x =
      (√24)⁻¹ * ((x ^ 4 - 6 * x ^ 2 + 3) / 16 - 3 / 8 * (x ^ 2 - 1))) ∧
    ∫ x, (resp (etaV 1) kurt x - kurt x / 2) ^ 2 ∂law phi = 13 / 64 := by
  have hP := prob_phi
  obtain ⟨h2, h0, -, hsq, -⟩ := kurt_facts
  have hc : Continuous kurt := by unfold kurt; fun_prop
  have hw2 : √(1 / 2 : ℝ) ^ 2 = 1 / 2 := Real.sq_sqrt (by norm_num)
  have hw4 : √(1 / 2 : ℝ) ^ 4 = 1 / 4 := by
    rw [show √(1 / 2 : ℝ) ^ 4 = (√(1 / 2 : ℝ) ^ 2) ^ 2 by ring, hw2]; norm_num
  have hhe : ∫ y, kurt y * (y ^ 2 - 1) ∂law phi = 0 := by
    have i1 : Integrable (fun y => kurt y * y ^ 2) (law phi) := by
      have e2 : ∀ y, kurt y * y ^ 2 = 0 * y ^ 0 + (√24)⁻¹ * 3 * y ^ 2 + (√24)⁻¹ * -6 * y ^ 4 +
        (√24)⁻¹ * y ^ 6 + 0 * y ^ 8 := fun y => by rw [kurt]; ring
      simp_rw [e2]; exact poly_int _ _ _ _ _
    simp_rw [mul_sub, mul_one]
    rw [integral_sub i1 (h2.integrable (by norm_num)), hsq, h0, sub_zero]
  set K4 := ∫ y, kurt y * mbar 1 y ∂law phi with hK4
  have hA : ∀ x, ∫ z, kurt (x / 2 + √(1 / 2) * z) ∂law phi =
      (√24)⁻¹ * (x ^ 4 / 16 - 3 / 4 * x ^ 2 + 3 / 4) := fun x => by
    set w := √(1 / 2 : ℝ)
    have e : ∀ z, kurt (x / 2 + w * z) = (√24)⁻¹ * (x ^ 4 / 16 - 3 / 2 * x ^ 2 + 3) * z ^ 0 +
        (√24)⁻¹ * (4 * (x / 2) ^ 3 * w - 6 * x * w) * z ^ 1 +
        (√24)⁻¹ * (6 * (x / 2) ^ 2 * w ^ 2 - 6 * w ^ 2) * z ^ 2 +
        (√24)⁻¹ * (4 * (x / 2) * w ^ 3) * z ^ 3 + (√24)⁻¹ * w ^ 4 * z ^ 4 := fun z => by rw [kurt]; ring
    simp_rw [e]; rw [poly_low, hw2, hw4]; ring
  -- the constant, by Fubini
  have hK : K4 = (√24)⁻¹ * (3 / 16) := by
    have hW := memLp_ww one_re_pos (by simp : ‖(1 : ℂ)‖ = 1)
    have hG : MemLp (fun p : ℝ × ℝ => kurt p.2) 2 ((law phi).prod (law phi)) :=
      h2.comp_measurePreserving measurePreserving_snd
    have hi : Integrable (fun p : ℝ × ℝ => kurt p.2 * (ww 1 p.1 p.2).re) ((law phi).prod (law phi)) :=
      hG.integrable_mul hW
    have f1 := integral_prod _ hi
    have f2 := integral_prod_symm _ hi
    simp only [integral_const_mul, re_ww_x one_re_pos (by simp : ‖(1 : ℂ)‖ = 1), one_re, int_ww_one, hA] at f1 f2
    rw [f1] at f2
    rw [hK4, ← f2]
    have e : ∀ x : ℝ, x ^ 4 / 16 - 3 / 4 * x ^ 2 + 3 / 4 = 3 / 4 * x ^ 0 + -(3 / 4) * x ^ 2 + 1 / 16 * x ^ 4 +
      0 * x ^ 6 + 0 * x ^ 8 := fun x => by ring
    simp_rw [e]; rw [poly_even]; norm_num
  have hr : ∀ x, resp (etaV 1) kurt x =
      (√24)⁻¹ * ((x ^ 4 - 6 * x ^ 2 + 3) / 16 - 3 / 8 * (x ^ 2 - 1)) := fun x => by
    rw [resp_poly hc h2 hhe, hA, ← hK4, hK]; ring
  refine ⟨hr, ?_⟩
  have e : ∀ x, (resp (etaV 1) kurt x - kurt x / 2) ^ 2 = 1 / 24 * (15 / 16) ^ 2 * x ^ 0 +
      1 / 24 * -(2 * (15 / 16) * (9 / 4)) * x ^ 2 + 1 / 24 * ((9 / 4) ^ 2 + 2 * (15 / 16) * (7 / 16)) * x ^ 4 +
      1 / 24 * -(2 * (9 / 4) * (7 / 16)) * x ^ 6 + 1 / 24 * (7 / 16) ^ 2 * x ^ 8 := fun x => by
    have : resp (etaV 1) kurt x - kurt x / 2 =
        (√24)⁻¹ * -(7 / 16 * x ^ 4 - 9 / 4 * x ^ 2 + 15 / 16) := by rw [hr, kurt]; ring
    rw [this, mul_pow, c24]; ring
  simp_rw [e]; rw [poly_even]; norm_num

theorem Cest_one_le : 2 * Cest 1 ≤ 1 / 2 + 0.06894 := by
  have h1 : √2 ≤ (1.41422 : ℝ) := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have h2 : √15 ≤ (3.87299 : ℝ) := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
  have h3 : 4 / 3.87299 ≤ 4 / √15 := by gcongr
  have h4 : (1.03279 : ℝ) ≤ 4 / 3.87299 := by norm_num
  have h5 := h4.trans h3
  rw [Cest_one]; norm_num at h1 h5 ⊢; linarith

/-- **Skewness.** For `β² ≥ 0.81` the squared real kernel beats the fitted normal density along
bounded directions as close as desired to `He₃/√6`. -/
theorem beats_fitted_skew (hβ : 0.81 ≤ β ^ 2) {δ : ℝ} (hδ : 0 < δ) :
    ∃ g B, Dir g B ∧ ∫ y, (g y - skew y) ^ 2 ∂law phi ≤ δ ∧ ∀ᶠ n : ℕ in atTop,
      IsDensity (pert g (β / √n)) ∧ ∫ x, pert g (β / √n) x * x = 0 ∧
      ∫ x, pert g (β / √n) x * x ^ 2 = 1 ∧
      hrisk (phatV 1 (n := n)) (pert g (β / √n)) < hrisk (fitted (n := n)) (pert g (β / √n)) := by
  obtain ⟨h2, a0, a1, a2, a3⟩ := skew_facts
  refine beats_near one_re_pos (by simp) (by unfold skew; fun_prop) h2 a0 a1 a2 ?_ hδ
  rw [skew_bias.2, a3]; have := Cest_one_le; norm_num at this hβ ⊢; linarith

/-- **Kurtosis.** For `β² ≥ 1.48` the squared real kernel beats the fitted normal density along
bounded directions as close as desired to `He₄/√24`. -/
theorem beats_fitted_kurt (hβ : 1.48 ≤ β ^ 2) {δ : ℝ} (hδ : 0 < δ) :
    ∃ g B, Dir g B ∧ ∫ y, (g y - kurt y) ^ 2 ∂law phi ≤ δ ∧ ∀ᶠ n : ℕ in atTop,
      IsDensity (pert g (β / √n)) ∧ ∫ x, pert g (β / √n) x * x = 0 ∧
      ∫ x, pert g (β / √n) x * x ^ 2 = 1 ∧
      hrisk (phatV 1 (n := n)) (pert g (β / √n)) < hrisk (fitted (n := n)) (pert g (β / √n)) := by
  obtain ⟨h2, a0, a1, a2, a3⟩ := kurt_facts
  refine beats_near one_re_pos (by simp) (by unfold kurt; fun_prop) h2 a0 a1 a2 ?_ hδ
  rw [kurt_bias.2, a3]; have := Cest_one_le; norm_num at this hβ ⊢; linarith

end SquaredKernel
