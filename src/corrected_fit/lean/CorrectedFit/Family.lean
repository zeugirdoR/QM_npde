import Mathlib

/-! # Self-adjoint Markov kernels with the semigroup property

`MarkovFamily μ k d` collects the properties of Mehler's kernel that the risk formula uses.
`op μ k r g` is the smoothing operator `T_r g`. The main results of this file are the
spectral gap `‖T_r g‖² ≤ r² ‖g‖²` for `g` of mean zero, and the strict positivity of `⟨g, T_r g⟩`. -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

noncomputable section
namespace CorrectedFit

variable {X : Type*} [MeasurableSpace X]

structure MarkovFamily (μ : Measure X) (k : ℝ → X → X → ℝ) (d : ℕ) : Prop where
  meas : ∀ r, Measurable fun p : X × X => k r p.1 p.2
  nonneg : ∀ {r}, 0 < r → r < 1 → ∀ x y, 0 ≤ k r x y
  symm : ∀ r x y, k r x y = k r y x
  int_one : ∀ {r}, 0 < r → r < 1 → ∀ y, Integrable (fun x => k r x y) μ
  one : ∀ {r}, 0 < r → r < 1 → ∀ y, ∫ x, k r x y ∂μ = 1
  int_semi : ∀ {r s}, 0 < r → r < 1 → 0 < s → s < 1 → ∀ y y',
    Integrable (fun x => k r x y * k s x y') μ
  semi : ∀ {r s}, 0 < r → r < 1 → 0 < s → s < 1 → ∀ y y',
    ∫ x, k r x y * k s x y' ∂μ = k (r * s) y y'
  int_trace : ∀ {r}, 0 < r → r < 1 → Integrable (fun x => k r x x) μ
  trace : ∀ {r}, 0 < r → r < 1 → ∫ x, k r x x ∂μ = ((1 - r) ^ d)⁻¹

/-- The smoothing operator `T_r g`. -/
def op (μ : Measure X) (k : ℝ → X → X → ℝ) (r : ℝ) (g : X → ℝ) (x : X) : ℝ := ∫ y, k r x y * g y ∂μ

theorem mul_lt1 {r s : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (s1 : s < 1) : r * s < 1 := by nlinarith

/-- The integral of a combination of three functions. -/
theorem lin3 {Y : Type*} [MeasurableSpace Y] {μ : Measure Y} {P A B C : Y → ℝ} (hA : Integrable A μ)
    (hB : Integrable B μ) (hC : Integrable C μ) (a b c : ℝ) (h : ∀ x, P x = a * A x + b * B x + c * C x) :
    ∫ x, P x ∂μ = a * ∫ x, A x ∂μ + b * ∫ x, B x ∂μ + c * ∫ x, C x ∂μ := by
  simp_rw [h]
  have i : Integrable (fun x => a * A x + b * B x) μ := (hA.const_mul a).add (hB.const_mul b)
  rw [integral_add i (hC.const_mul c), integral_add (hA.const_mul a) (hB.const_mul b)]; simp_rw [integral_const_mul]

/-- Cauchy–Schwarz for real functions. -/
theorem cs {μ : Measure X} {a b : X → ℝ} (ha : MemLp a 2 μ) (hb : MemLp b 2 μ) :
    (∫ y, a y * b y ∂μ) ^ 2 ≤ (∫ y, a y ^ 2 ∂μ) * ∫ y, b y ^ 2 ∂μ := by
  have h : ∀ x : ℝ, 0 ≤ (∫ y, b y ^ 2 ∂μ) * (x * x) + (2 * ∫ y, a y * b y ∂μ) * x + ∫ y, a y ^ 2 ∂μ := fun x => by
    have h0 : 0 ≤ ∫ y, (a y + x * b y) ^ 2 ∂μ := integral_nonneg fun y => sq_nonneg _
    rw [lin3 ha.integrable_sq (ha.integrable_mul hb) hb.integrable_sq 1 (2 * x) (x ^ 2)
      fun y => by simp only [Pi.mul_apply]; ring] at h0
    simp only [Pi.mul_apply] at h0; linarith
  have := discrim_le_zero h; rw [discrim] at this; linarith

namespace MarkovFamily

variable {μ : Measure X} [IsProbabilityMeasure μ] {k : ℝ → X → X → ℝ} {d : ℕ} {r s : ℝ} {g h : X → ℝ}

theorem meas_right (H : MarkovFamily μ k d) (x : X) : Measurable (k r x) :=
    (H.meas r).comp (measurable_const.prodMk measurable_id)

theorem one' (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (x : X) : ∫ y, k r x y ∂μ = 1 := by
  simp_rw [H.symm r x]; exact H.one h0 h1 x

theorem int_one' (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (x : X) : Integrable (k r x) μ :=
    (H.int_one h0 h1 x).congr (ae_of_all _ fun y => H.symm r y x)

theorem memLp_right (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (x : X) : MemLp (k r x) 2 μ := by
  refine (memLp_two_iff_integrable_sq (H.meas_right x).aestronglyMeasurable).2 ?_
  refine (H.int_semi h0 h1 h0 h1 x x).congr (ae_of_all _ fun y => ?_)
  simp only [H.symm r y x]; ring

theorem sq_right (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (x : X) :
    ∫ y, k r x y ^ 2 ∂μ = k (r * r) x x := by rw [← H.semi h0 h1 h0 h1 x x]; congr 1; ext y; rw [H.symm r y x]; ring

theorem int_fix (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hg : MemLp g 2 μ) (x : X) :
    Integrable (fun y => k r x y * g y) μ := (H.memLp_right h0 h1 x).integrable_mul hg

theorem int_prod_right (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : Integrable g μ) : Integrable (fun p : X × X => k r p.1 p.2 * g p.2) (μ.prod μ) := by
  have hms : Measurable fun p : X × X => k r p.1 p.2 * g p.2 := (H.meas r).mul (hm.comp measurable_snd)
  rw [integrable_prod_iff' hms.aestronglyMeasurable]
  refine ⟨ae_of_all _ fun y => (H.int_one h0 h1 y).mul_const (g y), ?_⟩
  refine hg.norm.congr (ae_of_all _ fun y => ?_)
  simp only [norm_mul]; rw [integral_mul_const]
  simp_rw [Real.norm_of_nonneg (H.nonneg h0 h1 _ _)]; rw [H.one h0 h1, one_mul]

theorem int_prod_left (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : Integrable g μ) : Integrable (fun p : X × X => k r p.1 p.2 * g p.1) (μ.prod μ) := by
  refine (H.int_prod_right h0 h1 hm hg).swap.congr (ae_of_all _ fun p => ?_)
  simp only [Function.comp, Prod.fst_swap, Prod.snd_swap]; rw [H.symm r p.2 p.1]

theorem int_tri (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (hm' : Measurable h) (hh : MemLp h 2 μ) :
    Integrable (fun p : X × X => h p.1 * (k r p.1 p.2 * g p.2)) (μ.prod μ) := by
  have hms : Measurable fun p : X × X => h p.1 * (k r p.1 p.2 * g p.2) :=
    (hm'.comp measurable_fst).mul ((H.meas r).mul (hm.comp measurable_snd))
  refine ((H.int_prod_right h0 h1 (hm.pow_const 2) hg.integrable_sq).add
      (H.int_prod_left h0 h1 (hm'.pow_const 2) hh.integrable_sq)).mono' hms.aestronglyMeasurable
      (ae_of_all _ fun p => ?_)
  have hk := H.nonneg h0 h1 p.1 p.2
  have : |h p.1| * |g p.2| ≤ g p.2 ^ 2 + h p.1 ^ 2 := by
    rw [← sq_abs (g p.2), ← sq_abs (h p.1)]; nlinarith [sq_nonneg (|h p.1| - |g p.2|)]
  simp only [Pi.add_apply]; rw [norm_mul, norm_mul, Real.norm_of_nonneg hk, Real.norm_eq_abs, Real.norm_eq_abs]
  nlinarith

theorem jensen (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) {x : X}
    (i1 : Integrable (fun y => k r x y * g y) μ) (i2 : Integrable (fun y => k r x y * g y ^ 2) μ) :
    op μ k r g x ^ 2 ≤ ∫ y, k r x y * g y ^ 2 ∂μ := by
  have h2 : 0 ≤ ∫ y, k r x y * (g y - op μ k r g x) ^ 2 ∂μ :=
    integral_nonneg fun y => mul_nonneg (H.nonneg h0 h1 _ _) (sq_nonneg _)
  rw [lin3 i2 i1 (H.int_one' h0 h1 x) 1 (-2 * op μ k r g x) (op μ k r g x ^ 2) fun y => by ring, H.one' h0 h1] at h2
  have h3 : ∫ y, k r x y * g y ∂μ = op μ k r g x := rfl; rw [h3] at h2; linarith

theorem measurable_op (H : MarkovFamily μ k d) (hm : Measurable g) : Measurable (op μ k r g) :=
    (((H.meas r).mul (hm.comp measurable_snd)).stronglyMeasurable.integral_prod_right' (ν := μ)).measurable

theorem op_contract (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) : MemLp (op μ k r g) 2 μ ∧ ∫ x, op μ k r g x ^ 2 ∂μ ≤ ∫ x, g x ^ 2 ∂μ := by
  have i := H.int_prod_right h0 h1 (hm.pow_const 2) hg.integrable_sq
  have hle : ∀ᵐ x ∂μ, op μ k r g x ^ 2 ≤ ∫ y, k r x y * g y ^ 2 ∂μ := by
    filter_upwards [i.prod_right_ae] with x hx using H.jensen h0 h1 (H.int_fix h0 h1 hg x) hx
  have i2 : Integrable (fun x => ∫ y, k r x y * g y ^ 2 ∂μ) μ := i.integral_prod_left
  have mo := H.measurable_op (r := r) hm
  have i3 : Integrable (fun x => op μ k r g x ^ 2) μ := i2.mono' (mo.pow_const 2).aestronglyMeasurable (by
    filter_upwards [hle] with x hx; rwa [Real.norm_of_nonneg (sq_nonneg _)])
  refine ⟨(memLp_two_iff_integrable_sq mo.aestronglyMeasurable).2 i3, (integral_mono_ae i3 i2 hle).trans_eq ?_⟩
  rw [integral_integral_swap i]; simp_rw [integral_mul_const, H.one h0 h1, one_mul]

theorem op_symm (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (hm' : Measurable h) (hh : MemLp h 2 μ) :
    ∫ x, h x * op μ k r g x ∂μ = ∫ x, op μ k r h x * g x ∂μ := by
  simp_rw [op, ← integral_const_mul, ← integral_mul_const]
  rw [integral_integral_swap (H.int_tri h0 h1 hm hg hm' hh)]
  congr 1; ext y; congr 1; ext x; rw [H.symm r x y]; ring

theorem op_semi (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (s0 : 0 < s) (s1 : s < 1)
    (hm : Measurable g) (hg : MemLp g 2 μ) (x : X) :
    op μ k r (op μ k s g) x = op μ k (r * s) g x := by
  have hrs0 : 0 < r * s := mul_pos h0 s0
  have hrs1 : r * s < 1 := mul_lt1 h0.le h1 s1
  have e1 : ∀ z, ∫ y, k r x y * k s y z ∂μ = k (r * s) x z := fun z => by
    rw [← H.semi h0 h1 s0 s1 x z]; congr 1; ext y; rw [H.symm r x y]
  have i1 : ∀ z, Integrable (fun y => k r x y * k s y z) μ := fun z =>
    (H.int_semi h0 h1 s0 s1 x z).congr (ae_of_all _ fun y => by simp only [H.symm r y x])
  have hms : Measurable fun p : X × X => k r x p.1 * (k s p.1 p.2 * g p.2) :=
    ((H.meas_right x).comp measurable_fst).mul ((H.meas s).mul (hm.comp measurable_snd))
  have i : Integrable (fun p : X × X => k r x p.1 * (k s p.1 p.2 * g p.2)) (μ.prod μ) := by
    rw [integrable_prod_iff' hms.aestronglyMeasurable]
    refine ⟨ae_of_all _ fun z => ((i1 z).mul_const (g z)).congr (ae_of_all _ fun y => by simp only; ring), ?_⟩
    refine (H.int_fix hrs0 hrs1 hg x).norm.congr (ae_of_all _ fun z => ?_)
    have e2 : ∀ y, ‖k r x y * (k s y z * g z)‖ = k r x y * k s y z * ‖g z‖ := fun y => by
      rw [norm_mul, norm_mul, Real.norm_of_nonneg (H.nonneg h0 h1 _ _), Real.norm_of_nonneg (H.nonneg s0 s1 _ _)]; ring
    simp only [e2]; rw [integral_mul_const, e1, norm_mul, Real.norm_of_nonneg (H.nonneg hrs0 hrs1 _ _)]
  simp_rw [op, ← integral_const_mul]; rw [integral_integral_swap i]
  congr 1; ext z; rw [← e1, ← integral_mul_const]; congr 1; ext y; ring

/-- `‖T_r g‖² = ⟨g, T_{r²} g⟩`. -/
theorem norm_op (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) : ∫ x, op μ k r g x ^ 2 ∂μ = ∫ x, g x * op μ k (r * r) g x ∂μ := by
  have := H.op_symm h0 h1 hm hg (H.measurable_op (r := r) hm) ((H.op_contract h0 h1 hm hg).1)
  simp_rw [H.op_semi h0 h1 h0 h1 hm hg] at this
  grind

theorem op_mean (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) : ∫ x, op μ k r g x ∂μ = ∫ x, g x ∂μ := by
  have := H.op_symm (h := fun _ => 1) h0 h1 hm hg measurable_const (memLp_const 1)
  have e : ∀ x, op μ k r (fun _ => 1) x = 1 := fun x => by simp [op, H.one' h0 h1]
  grind

/-- For `g` of mean zero, `‖T_r g‖² ≤ ((1 - r²)^{-d} - 1) ‖g‖²`. -/
theorem hs_bound (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (g0 : ∫ x, g x ∂μ = 0) :
    ∫ x, op μ k r g x ^ 2 ∂μ ≤ (((1 - r * r) ^ d)⁻¹ - 1) * ∫ x, g x ^ 2 ∂μ := by
  have r0 : 0 < r * r := mul_pos h0 h0
  have r1 : r * r < 1 := mul_lt1 h0.le h1 h1
  have hpt : ∀ x, op μ k r g x ^ 2 ≤ (k (r * r) x x - 1) * ∫ y, g y ^ 2 ∂μ := fun x => by
    have e1 : op μ k r g x = ∫ y, (k r x y - 1) * g y ∂μ := by
      simp_rw [sub_mul, one_mul]
      rw [integral_sub (H.int_fix h0 h1 hg x) (hg.integrable (by norm_num)), g0, sub_zero]; rfl
    have e2 : ∫ y, (k r x y - 1) ^ 2 ∂μ = k (r * r) x x - 1 := by
      rw [lin3 (H.memLp_right h0 h1 x).integrable_sq (H.int_one' h0 h1 x) (integrable_const 1) 1 (-2) 1
        fun y => by ring, H.one' h0 h1, H.sq_right h0 h1]
      simp; ring
    rw [e1, ← e2]; exact cs ((H.memLp_right h0 h1 x).sub (memLp_const 1)) hg
  have i1 : Integrable (fun x => (k (r * r) x x - 1) * ∫ y, g y ^ 2 ∂μ) μ :=
    ((H.int_trace r0 r1).sub (integrable_const 1)).mul_const _
  refine (integral_mono (H.op_contract h0 h1 hm hg).1.integrable_sq i1 hpt).trans_eq ?_
  rw [integral_mul_const, integral_sub (H.int_trace r0 r1) (integrable_const _), H.trace r0 r1]; simp

/-- The spectral gap: `‖T_r g‖² ≤ r² ‖g‖²` for `g` of mean zero. -/
theorem gap (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (g0 : ∫ x, g x ∂μ = 0) :
    ∫ x, op μ k r g x ^ 2 ∂μ ≤ r ^ 2 * ∫ x, g x ^ 2 ∂μ := by
  set N := ∫ x, g x ^ 2 ∂μ with hN
  have hN0 : 0 ≤ N := integral_nonneg fun x => sq_nonneg _
  rcases hN0.eq_or_lt with hz | hNp
  · have := (H.op_contract h0 h1 hm hg).2; rw [← hN, ← hz] at this; rw [← hz]; simpa using this
  set q : ℝ → ℝ := fun t => (∫ x, op μ k t g x ^ 2 ∂μ) / N with hq
  have step : ∀ t, 0 < t → t < 1 → q t ^ 2 ≤ q (t * t) := fun t t0 t1 => by
    have := cs hg (H.op_contract (mul_pos t0 t0) (mul_lt1 t0.le t1 t1) hm hg).1
    rw [← H.norm_op t0 t1 hm hg, ← hN] at this
    simp only [hq]; rw [div_pow, div_le_div_iff₀ (by positivity) hNp]; nlinarith
  have iter : ∀ j : ℕ, q r ^ 2 ^ j ≤ q (r ^ 2 ^ j) := fun j => by
    induction j with
    | zero => simp
    | succ j ih =>
      have p0 : 0 < r ^ 2 ^ j := by positivity
      calc q r ^ 2 ^ (j + 1) = (q r ^ 2 ^ j) ^ 2 := by rw [← pow_mul, pow_succ]
        _ ≤ q (r ^ 2 ^ j) ^ 2 := pow_le_pow_left₀ (pow_nonneg
              ((fun t => div_nonneg (integral_nonneg fun x => sq_nonneg _) hN0) r) _) ih 2
        _ ≤ q (r ^ 2 ^ j * r ^ 2 ^ j) := step _ p0 (pow_lt_one₀ h0.le h1 (by positivity))
        _ = q (r ^ 2 ^ (j + 1)) := by rw [← pow_add]; congr 2; ring
  -- a linear bound for small `t`
  set C : ℝ := d * ((1 - r * r) ^ d)⁻¹ with hC
  have rr1 : r * r < 1 := mul_lt1 h0.le h1 h1
  have lin : ∀ t, 0 < t → t ≤ r → q t ≤ C * t ^ 2 := fun t t0 tr => by
    have htt : t * t ≤ r * r := mul_le_mul tr tr t0.le h0.le
    have a1 : 1 - d * (t * t) ≤ (1 - t * t) ^ d := by
      have := one_add_mul_le_pow (a := -(t * t)) (by nlinarith) d
      grind
    have a3 : (1 - r * r) ^ d ≤ (1 - t * t) ^ d := pow_le_pow_left₀ (by linarith) (by linarith) _
    have a4 : (0 : ℝ) < (1 - t * t) ^ d := (pow_pos (by linarith) _).trans_le a3
    have a5 : ((1 - t * t) ^ d)⁻¹ - 1 ≤ C * t ^ 2 := by
      have e : ((1 - t * t) ^ d)⁻¹ - 1 = (1 - (1 - t * t) ^ d) * ((1 - t * t) ^ d)⁻¹ := by grind
      rw [e, hC]
      calc _ ≤ (d * (t * t)) * ((1 - t * t) ^ d)⁻¹ := by gcongr; linarith
        _ ≤ (d * (t * t)) * ((1 - r * r) ^ d)⁻¹ := by gcongr
        _ = _ := by ring
    simp only [hq]
    rw [div_le_iff₀ hNp]
    exact (H.hs_bound t0 (tr.trans_lt h1) hm hg g0).trans (mul_le_mul_of_nonneg_right a5 hN0)
  have key : q r ≤ r ^ 2 := by
    by_contra hcon
    push Not at hcon
    have hr2 : 0 < r ^ 2 := by positivity
    have hb : ∀ j : ℕ, (q r / r ^ 2) ^ 2 ^ j ≤ C := fun j => by
      have p0 : 0 < r ^ 2 ^ j := by positivity
      have := (iter j).trans (lin _ p0 (pow_le_of_le_one h0.le h1.le (by positivity)))
      rw [div_pow, div_le_iff₀ (by positivity)]
      calc _ ≤ _ := this
        _ = _ := by rw [← pow_mul, ← pow_mul, mul_comm (2 ^ j) 2]
    have ht : Tendsto (fun j : ℕ => (q r / r ^ 2) ^ 2 ^ j) atTop atTop :=
      (tendsto_pow_atTop_atTop_of_one_lt ((one_lt_div hr2).2 hcon)).comp (tendsto_pow_atTop_atTop_of_one_lt (r :=
          (2 : ℕ)) one_lt_two)
    obtain ⟨j, hj⟩ := (ht.eventually_gt_atTop C).exists
    exact absurd (hb j) (not_le.2 hj)
  simp only [hq] at key; rwa [div_le_iff₀ hNp] at key

/-- If `⟨g, T_r g⟩ = 0` then `T_t g = 0` for values of `t` that tend to `1`. -/
theorem zero_roots (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (hz : ∫ x, g x * op μ k r g x ∂μ = 0) :
    ∃ t : ℕ → ℝ, (∀ j, 0 < t j ∧ t j < 1) ∧ Tendsto t atTop (𝓝 1) ∧ ∀ j, op μ k (t j) g =ᵐ[μ] 0 := by
  set t : ℕ → ℝ := fun j => r ^ ((1 / 2 : ℝ) ^ (j + 1)) with ht
  have t0 : ∀ j, 0 < t j ∧ t j < 1 := fun j =>
    ⟨Real.rpow_pos_of_pos h0 _, Real.rpow_lt_one h0.le h1 (by positivity)⟩
  have tt : ∀ j, t (j + 1) * t (j + 1) = t j := fun j => by simp only [ht]; rw [← Real.rpow_add h0]; congr 1; ring
  have t00 : t 0 * t 0 = r := by simp only [ht]; rw [← Real.rpow_add h0]; norm_num
  have van : ∀ j, ∫ x, g x * op μ k (t j * t j) g x ∂μ = 0 → op μ k (t j) g =ᵐ[μ] 0 := fun j hj => by
    rw [← H.norm_op (t0 j).1 (t0 j).2 hm hg] at hj
    have := (integral_eq_zero_iff_of_nonneg (fun x => sq_nonneg _)
      (H.op_contract (t0 j).1 (t0 j).2 hm hg).1.integrable_sq).1 hj
    filter_upwards [this] with x hx
    exact pow_eq_zero_iff two_ne_zero |>.1 hx
  refine ⟨t, t0, ?_, fun j => ?_⟩
  · have h2 : Tendsto (fun j : ℕ => (1 / 2 : ℝ) ^ (j + 1)) atTop (𝓝 0) :=
      (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num)).comp (tendsto_add_atTop_nat 1)
    have := ((Real.continuous_const_rpow h0.ne').tendsto 0).comp h2; simpa [Function.comp_def, ht] using this
  · induction j with
    | zero => exact van 0 (by rw [t00]; exact hz)
    | succ j ih =>
      refine van (j + 1) ?_
      rw [tt, ← integral_zero X ℝ (μ := μ)]
      refine integral_congr_ae ?_
      filter_upwards [ih] with x hx; rw [hx]; simp

end MarkovFamily
end CorrectedFit
