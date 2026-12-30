import CorrectedFit.Family

/-! # Mehler's kernel -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

noncomputable section
namespace CorrectedFit

/-- Mehler's kernel on the line. -/
def m (r z y : ℝ) : ℝ :=
  (√(1 - r ^ 2))⁻¹ * Real.exp (-(r ^ 2 * z ^ 2 - 2 * r * z * y + r ^ 2 * y ^ 2) / (2 * (1 - r ^ 2)))

/-- The standard normal law on the line. -/
abbrev g1 : Measure ℝ := gaussianReal 0 1

theorem int_g1 (f : ℝ → ℝ) : ∫ x, f x ∂g1 = (√(2 * Real.pi))⁻¹ * ∫ x, Real.exp (-x ^ 2 / 2) * f x := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero, ← integral_const_mul]
  congr 1; ext x; simp [gaussianPDFReal]; ring

theorem quad {a : ℝ} (ha : 0 < 1 + 2 * a) (b c : ℝ) :
    ∫ x, Real.exp (-a * x ^ 2 + b * x + c) ∂g1 = (√(1 + 2 * a))⁻¹ * Real.exp (b ^ 2 / (2 * (1 + 2 * a)) + c) := by
  set A := 1 + 2 * a with hA
  have e : ∀ x, Real.exp (-x ^ 2 / 2) * Real.exp (-a * x ^ 2 + b * x + c) =
      Real.exp (b ^ 2 / (2 * A) + c) * Real.exp (-(A / 2) * (x - b / A) ^ 2) := fun x => by
    rw [← Real.exp_add, ← Real.exp_add]; congr 1; field_simp; rw [hA]; ring
  rw [int_g1]; simp_rw [e]
  rw [integral_const_mul, integral_sub_right_eq_self (fun x => Real.exp (-(A / 2) * x ^ 2)), integral_gaussian]
  have h1 : Real.pi / (A / 2) = 2 * Real.pi / A := by field_simp
  rw [h1, Real.sqrt_div (by positivity)]; field_simp

theorem m_pos {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (z y : ℝ) : 0 < m r z y := by
  have : 0 < 1 - r ^ 2 := by nlinarith
  rw [m]; positivity

theorem m_symm (r z y : ℝ) : m r z y = m r y z := by rw [m, m]; congr 2; ring

theorem m_zero (z y : ℝ) : m 0 z y = 1 := by simp [m]

theorem continuous_m (r : ℝ) : Continuous fun p : ℝ × ℝ => m r p.1 p.2 := by unfold m; fun_prop

theorem continuous_m_right (r z : ℝ) : Continuous (m r z) := by unfold m; fun_prop

theorem m_semi {r s : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (s0 : 0 ≤ s) (s1 : s < 1) (y y' : ℝ) :
    ∫ x, m r x y * m s x y' ∂g1 = m (r * s) y y' := by
  have hA : 0 < 1 - r ^ 2 := by nlinarith
  have hB : 0 < 1 - s ^ 2 := by nlinarith
  have hD : 0 < 1 - (r * s) ^ 2 := by nlinarith [mul_nonneg h0 s0]
  set A := 1 - r ^ 2 with hA'
  set B := 1 - s ^ 2 with hB'
  set D := 1 - (r * s) ^ 2 with hD'
  have ha : 1 + 2 * (r ^ 2 / (2 * A) + s ^ 2 / (2 * B)) = D / (A * B) := by
    field_simp; rw [hA', hB', hD']; ring
  have e : ∀ x, m r x y * m s x y' = ((√A)⁻¹ * (√B)⁻¹) *
      Real.exp (-(r ^ 2 / (2 * A) + s ^ 2 / (2 * B)) * x ^ 2 + (r * y / A + s * y' / B) * x +
        (-(r ^ 2 * y ^ 2) / (2 * A) - s ^ 2 * y' ^ 2 / (2 * B))) := fun x => by
    rw [m, m, ← hA', ← hB', mul_mul_mul_comm, ← Real.exp_add]; congr 2; field_simp; ring
  simp_rw [e]
  rw [integral_const_mul, quad (by rw [ha]; positivity), ha, m, ← hD', Real.sqrt_div hD.le,
    Real.sqrt_mul hA.le, ← mul_assoc]
  have h2 : √A ≠ 0 := by positivity
  have h3 : √B ≠ 0 := by positivity
  have h4 : √D ≠ 0 := by positivity
  congr 1
  · field_simp
  · congr 1; field_simp; rw [hA', hB', hD']; ring

theorem m_int {r s : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (s0 : 0 ≤ s) (s1 : s < 1) (y y' : ℝ) :
    Integrable (fun x => m r x y * m s x y') g1 := by
  refine Integrable.of_integral_ne_zero ?_
  rw [m_semi h0 h1 s0 s1]; exact (m_pos (mul_nonneg h0 s0) (mul_lt1 h0 h1 s1) _ _).ne'

theorem m_one {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (y : ℝ) : ∫ x, m r x y ∂g1 = 1 := by
  have := m_semi h0 h1 le_rfl one_pos y 0; simpa [m_zero] using this

theorem m_trace {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) : ∫ x, m r x x ∂g1 = (1 - r)⁻¹ := by
  have hA : 0 < 1 - r ^ 2 := by nlinarith
  have hq : 0 < 1 - r := by linarith
  have ha : 1 + 2 * (-(r / (1 + r))) = (1 - r) / (1 + r) := by field_simp; ring
  have e : ∀ x, m r x x = (√(1 - r ^ 2))⁻¹ * Real.exp (-(-(r / (1 + r))) * x ^ 2 + 0 * x + 0) := fun x => by
    rw [m]
    grind
  simp_rw [e]
  rw [integral_const_mul, quad (by rw [ha]; positivity), ha, ← mul_assoc, ← mul_inv, ← Real.sqrt_mul hA.le]
  have : (1 - r ^ 2) * ((1 - r) / (1 + r)) = (1 - r) ^ 2 := by field_simp; ring
  rw [this, Real.sqrt_sq hq.le]; simp

/-- Under `m r z ·` the variable has mean square distance `(1-r²) + (1-r)² z²` from `z`. -/
theorem m_second {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (z : ℝ) :
    Integrable (fun y => m r z y * (y - z) ^ 2) g1 ∧
    ∫ y, m r z y * (y - z) ^ 2 ∂g1 = (1 - r ^ 2) + (1 - r) ^ 2 * z ^ 2 := by
  have hA : 0 < 1 - r ^ 2 := by nlinarith
  set v : ℝ≥0 := ⟨1 - r ^ 2, hA.le⟩ with hv
  have hv' : (v : ℝ) = 1 - r ^ 2 := rfl
  have v0 : v ≠ 0 := by rw [← NNReal.coe_ne_zero, hv']; exact hA.ne'
  have pd : ∀ y, gaussianPDFReal 0 1 y * m r z y = gaussianPDFReal (r * z) v y := fun y => by
    rw [gaussianPDFReal, gaussianPDFReal, m, hv', Real.sqrt_mul (by positivity : (0:ℝ) ≤ 2 * Real.pi) (1 - r ^ 2),
      mul_inv, mul_mul_mul_comm, ← Real.exp_add]
    simp only [NNReal.coe_one, mul_one]
    congr 2; field_simp; ring
  have val : ∫ y, m r z y * (y - z) ^ 2 ∂g1 = ∫ y, (y - z) ^ 2 ∂gaussianReal (r * z) v := by
    rw [integral_gaussianReal_eq_integral_smul one_ne_zero, integral_gaussianReal_eq_integral_smul v0]
    congr 1; ext y; rw [smul_eq_mul, smul_eq_mul, ← mul_assoc, pd]
  have mem : MemLp (fun y : ℝ => y) 2 (gaussianReal (r * z) v) := memLp_id_gaussianReal 2
  have i2 := mem.integrable_sq
  have i1 : Integrable (fun y : ℝ => y) (gaussianReal (r * z) v) := mem.integrable (by norm_num)
  have mn : ∫ y, y ∂gaussianReal (r * z) v = r * z := integral_id_gaussianReal
  have sq : ∫ y, y ^ 2 ∂gaussianReal (r * z) v = (1 - r ^ 2) + (r * z) ^ 2 := by
    have h2 := variance_eq_sub mem
    have h3 : Var[fun y : ℝ => y; gaussianReal (r * z) v] = v := variance_fun_id_gaussianReal
    rw [h3, hv', mn] at h2; simp only [Pi.pow_apply] at h2; linarith
  have tot : ∫ y, (y - z) ^ 2 ∂gaussianReal (r * z) v = (1 - r ^ 2) + (1 - r) ^ 2 * z ^ 2 := by
    rw [lin3 i2 i1 (integrable_const 1) 1 (-2 * z) (z ^ 2) fun y => by ring, mn, sq]; simp; ring
  refine ⟨Integrable.of_integral_ne_zero ?_, val.trans tot⟩
  rw [val, tot]; positivity

variable {ι : Type*} [Fintype ι]

/-- The standard normal law on `ι → ℝ`. -/
def gauss (ι : Type*) [Fintype ι] : Measure (ι → ℝ) := Measure.pi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure (gauss ι) := by unfold gauss; infer_instance

/-- Mehler's kernel on `ι → ℝ`. -/
def M (r : ℝ) (z y : ι → ℝ) : ℝ := ∏ i, m r (z i) (y i)

theorem continuous_M (r : ℝ) : Continuous fun p : (ι → ℝ) × (ι → ℝ) => M r p.1 p.2 :=
    continuous_finsetProd (f := fun i (p : (ι → ℝ) × (ι → ℝ)) => m r (p.1 i) (p.2 i)) Finset.univ fun i _ =>
    (fun i => by unfold m; fun_prop) i

theorem continuous_M_right (r : ℝ) (z : ι → ℝ) : Continuous (M r z) :=
    continuous_finsetProd (f := fun i (y : ι → ℝ) => m r (z i) (y i)) Finset.univ fun i _ => (fun i => by
    unfold m; fun_prop) i

theorem M_pos {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (z y : ι → ℝ) : 0 < M r z y :=
    Finset.prod_pos fun i _ => m_pos h0 h1 _ _

theorem mehler_family : MarkovFamily (gauss ι) M (Fintype.card ι) := by
  have semi : ∀ {r s : ℝ}, 0 < r → r < 1 → 0 < s → s < 1 → ∀ y y' : ι → ℝ,
      ∫ x, M r x y * M s x y' ∂gauss ι = M (r * s) y y' := fun {r s} h0 h1 s0 s1 y y' => by
    simp_rw [M, ← Finset.prod_mul_distrib]
    rw [gauss, integral_fintype_prod_eq_prod (fun i x => m r x (y i) * m s x (y' i))]
    simp_rw [m_semi h0.le h1 s0.le s1]
  have one : ∀ {r : ℝ}, 0 < r → r < 1 → ∀ y : ι → ℝ, ∫ x, M r x y ∂gauss ι = 1 := fun {r} h0 h1 y => by
    simp_rw [M]; rw [gauss, integral_fintype_prod_eq_prod (fun i x => m r x (y i))]; simp_rw [m_one h0.le h1]; simp
  have tr : ∀ {r : ℝ}, 0 < r → r < 1 → ∫ x : ι → ℝ, M r x x ∂gauss ι = ((1 - r) ^ Fintype.card ι)⁻¹ :=
    fun {r} h0 h1 => by
    simp_rw [M]; rw [gauss, integral_fintype_prod_eq_prod (fun _ x => m r x x)]
    simp_rw [m_trace h0.le h1]; simp [inv_pow]
  refine ⟨fun r => (continuous_M r).measurable, fun h0 h1 x y => (M_pos h0.le h1 x y).le,
    fun r x y => Finset.prod_congr rfl fun i _ => m_symm _ _ _, fun h0 h1 y => ?_, one, ?_, semi, ?_, tr⟩
  · exact Integrable.of_integral_ne_zero (by rw [one h0 h1]; exact one_ne_zero)
  · intro r s h0 h1 s0 s1 y y'
    refine Integrable.of_integral_ne_zero ?_
    rw [semi h0 h1 s0 s1]; exact (M_pos (mul_pos h0 s0).le (mul_lt1 h0.le h1 s1) _ _).ne'
  · intro r h0 h1
    refine Integrable.of_integral_ne_zero ?_
    rw [tr h0 h1]; have : 0 < 1 - r := by linarith
    positivity

attribute [irreducible] m M

end CorrectedFit
