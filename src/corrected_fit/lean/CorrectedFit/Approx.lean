import CorrectedFit.Mehler

/-! # Mehler's kernel tends to the identity as `r → 1` -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology ContDiff

noncomputable section
namespace CorrectedFit

variable {ι : Type*} [Fintype ι]

/-- The mean square distance in one coordinate. -/
def V (r z : ℝ) : ℝ := (1 - r ^ 2) + (1 - r) ^ 2 * z ^ 2

theorem first_of_second {k : ℝ → ℝ} {z c v : ℝ} (i1 : Integrable k g1)
    (i2 : Integrable (fun y => k y * (y - z) ^ 2) g1) (o1 : ∫ y, k y ∂g1 = 1)
    (v2 : ∫ y, k y * (y - z) ^ 2 ∂g1 = v) (hv : v = c ^ 2) (hc0 : 0 < c) (hk : ∀ y, 0 ≤ k y)
    (hms : Continuous fun y => k y * |y - z|)
    (hle : ∀ y, k y * |y - z| ≤ c / 2 * k y + (2 * c)⁻¹ * (k y * (y - z) ^ 2)) :
    Integrable (fun y => k y * |y - z|) g1 ∧ ∫ y, k y * |y - z| ∂g1 ≤ c := by
  have j1 : Integrable (fun y => c / 2 * k y) g1 := i1.const_mul _
  have j2 : Integrable (fun y => (2 * c)⁻¹ * (k y * (y - z) ^ 2)) g1 := i2.const_mul _
  have ib : Integrable (fun y => c / 2 * k y + (2 * c)⁻¹ * (k y * (y - z) ^ 2)) g1 := j1.add j2
  have i3 : Integrable (fun y => k y * |y - z|) g1 := by
    refine ib.mono' hms.aestronglyMeasurable (ae_of_all _ fun y => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg (hk y) (abs_nonneg _))]; exact hle y
  refine ⟨i3, (integral_mono i3 ib hle).trans_eq ?_⟩
  rw [integral_add j1 j2, integral_const_mul, integral_const_mul]
  grind

theorem m_first {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (z : ℝ) :
    Integrable (fun y => m r z y * |y - z|) g1 ∧ ∫ y, m r z y * |y - z| ∂g1 ≤ √(V r z) := by
  obtain ⟨i2, v2⟩ := m_second h0 h1 z
  have hA : 0 < 1 - r ^ 2 := by nlinarith
  have hV : 0 < V r z := by unfold V; positivity
  have i1 : Integrable (fun y => m r z y) g1 := by
    refine Integrable.of_integral_ne_zero ?_
    simp_rw [m_symm r z]; rw [m_one h0 h1]; exact one_ne_zero
  have o1 : ∫ y, m r z y ∂g1 = 1 := by simp_rw [m_symm r z]; exact m_one h0 h1 z
  set c := √(V r z) with hc
  have hle : ∀ y, m r z y * |y - z| ≤ c / 2 * m r z y + (2 * c)⁻¹ * (m r z y * (y - z) ^ 2) := fun y => by
    have hm := (m_pos h0 h1 z y).le
    have h3 : |y - z| ≤ c / 2 + (2 * c)⁻¹ * (y - z) ^ 2 := by
      rw [← sq_abs (y - z)]
      have h4 : 0 ≤ (2 * c)⁻¹ * (|y - z| - c) ^ 2 := by positivity
      have h5 : (2 * c)⁻¹ * (|y - z| - c) ^ 2 = c / 2 + (2 * c)⁻¹ * |y - z| ^ 2 - |y - z| := by grind
      grind
    nlinarith
  have hms : Continuous fun y => m r z y * |y - z| := by
    have := continuous_m_right r z
    fun_prop
  exact first_of_second i1 i2 o1 v2 (Real.sq_sqrt hV.le).symm (Real.sqrt_pos.2 hV) (fun y => (m_pos h0 h1 z y).le) hms
      hle

theorem M_first {r : ℝ} (h0 : 0 < r) (h1 : r < 1) (z : ι → ℝ) (i : ι) :
    Integrable (fun y => M r z y * |y i - z i|) (gauss ι) ∧
    ∫ y, M r z y * |y i - z i| ∂gauss ι ≤ √(V r (z i)) := by
  classical
  have e : ∀ y : ι → ℝ, M r z y * |y i - z i| =
      ∏ j, (m r (z j) (y j) * if j = i then |y j - z j| else 1) := fun y => by
    rw [Finset.prod_mul_distrib]; simp [M]
  have val : ∫ y, M r z y * |y i - z i| ∂gauss ι = ∫ y, m r (z i) y * |y - z i| ∂g1 := by
    simp_rw [e]; rw [gauss, integral_fintype_prod_eq_prod (fun j y => m r (z j) y * if j = i then |y - z j| else 1),
      Finset.prod_eq_single i]
    · grind
    · intro j _ hj; simp only [hj, if_false, mul_one]
      simp_rw [m_symm r (z j)]; exact m_one h0.le h1 _
    grind
  refine ⟨?_, val.trans_le (m_first h0.le h1 _).2⟩
  simp_rw [e]
  refine Integrable.fintype_prod (f := fun j y => m r (z j) y * if j = i then |y - z j| else 1) fun j => ?_
  by_cases hj : j = i
  · simp only [hj, if_true]; exact (m_first h0.le h1 _).1
  · simp only [hj, if_false, mul_one]
    refine Integrable.of_integral_ne_zero ?_
    simp_rw [m_symm r (z j)]; rw [m_one h0.le h1]; exact one_ne_zero

theorem near_of_first {γ : Measure (ι → ℝ)} {k h : (ι → ℝ) → ℝ} {L : ℝ≥0} {z : ι → ℝ} {v : ι → ℝ}
    (hk : ∀ y, 0 ≤ k y) (hkc : Continuous k) (ik : Integrable k γ) (ok : ∫ y, k y ∂γ = 1)
    (hL : LipschitzWith L h) (hi : ∀ i, Integrable (fun y => k y * |y i - z i|) γ)
    (hv : ∀ i, ∫ y, k y * |y i - z i| ∂γ ≤ v i) : |∫ y, k y * h y ∂γ - h z| ≤ L * ∑ i, v i := by
  have ib : Integrable (fun y => L * ∑ i, k y * |y i - z i|) γ := (integrable_finsetSum _ fun i _ => hi i).const_mul _
  have hle : ∀ y, ‖k y * (h y - h z)‖ ≤ L * ∑ i, k y * |y i - z i| := fun y => by
    rw [norm_mul, Real.norm_of_nonneg (hk y), ← Finset.mul_sum]
    have h3 : ‖y - z‖ ≤ ∑ i, |y i - z i| := by
      refine (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun i _ => abs_nonneg _)).2 fun i => ?_
      exact Finset.single_le_sum (f := fun i => |y i - z i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)
    calc _ ≤ k y * (L * ∑ i, |y i - z i|) := mul_le_mul_of_nonneg_left
              ((hL.norm_sub_le y z).trans (mul_le_mul_of_nonneg_left h3 L.coe_nonneg)) (hk y)
      _ = _ := by ring
  have hc : Continuous fun y => k y * (h y - h z) := hkc.mul (hL.continuous.sub continuous_const)
  have i3 : Integrable (fun y => k y * h z) γ := ik.mul_const _
  have i2 : Integrable (fun y => k y * h y) γ :=
    ((ib.mono' hc.aestronglyMeasurable (ae_of_all _ hle)).add i3).congr (ae_of_all _ fun y => by
        simp only [Pi.add_apply]; ring)
  have e : ∫ y, k y * h y ∂γ - h z = ∫ y, k y * (h y - h z) ∂γ := by
    simp_rw [mul_sub]; rw [integral_sub i2 i3, integral_mul_const, ok, one_mul]
  rw [e]
  refine (norm_integral_le_of_norm_le ib (ae_of_all _ hle)).trans ?_
  rw [integral_const_mul, integral_finsetSum _ fun i _ => hi i]
  exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => hv i) L.coe_nonneg

theorem op_near {r : ℝ} (h0 : 0 < r) (h1 : r < 1) {h : (ι → ℝ) → ℝ} {L : ℝ≥0} (hL : LipschitzWith L h)
    (z : ι → ℝ) : |op (gauss ι) M r h z - h z| ≤ L * ∑ i, √(V r (z i)) := by
  have H := mehler_family (ι := ι)
  exact near_of_first (fun y => (M_pos h0.le h1 z y).le) (continuous_M_right r z) (H.int_one' h0 h1 z) (H.one' h0 h1 z)
      hL
    (fun i => (M_first h0 h1 z i).1) fun i => (M_first h0 h1 z i).2

theorem op_tendsto {t : ℕ → ℝ} (ht : ∀ j, 0 < t j ∧ t j < 1) (h1 : Tendsto t atTop (𝓝 1))
    {h : (ι → ℝ) → ℝ} {L : ℝ≥0} (hL : LipschitzWith L h) (z : ι → ℝ) :
    Tendsto (fun j => op (gauss ι) M (t j) h z) atTop (𝓝 (h z)) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero (fun _ => norm_nonneg _) (fun j => op_near (ht j).1 (ht j).2 hL z) ?_
  have hc : Continuous fun r : ℝ => (L : ℝ) * ∑ i, √(V r (z i)) := by unfold V; fun_prop
  have := (hc.tendsto 1).comp h1; simpa [V, Function.comp_def] using this

/-- If `T_t g = 0` along `t → 1`, then `g = 0`. -/
theorem vanish {t : ℕ → ℝ} (ht : ∀ j, 0 < t j ∧ t j < 1) (h1 : Tendsto t atTop (𝓝 1))
    {g : (ι → ℝ) → ℝ} (hm : Measurable g) (hg : MemLp g 2 (gauss ι))
    (hz : ∀ j, op (gauss ι) M (t j) g =ᵐ[gauss ι] 0) : g =ᵐ[gauss ι] 0 := by
  have H := mehler_family (ι := ι)
  have ig : Integrable g (gauss ι) := hg.integrable (by norm_num)
  refine ae_eq_zero_of_integral_contDiff_smul_eq_zero ig.locallyIntegrable fun h hh hs => ?_
  obtain ⟨L, hL⟩ := (hh.of_le (by norm_num : (1 : WithTop ℕ∞) ≤ ((⊤ : ℕ∞) :
      WithTop ℕ∞))).lipschitzWith_of_hasCompactSupport hs (by norm_num)
  obtain ⟨C, hC⟩ := hs.exists_bound_of_continuous hh.continuous
  have hmh := hh.continuous.measurable
  have zero : ∀ j, ∫ x, op (gauss ι) M (t j) h x * g x ∂gauss ι = 0 := fun j => by
    rw [← H.op_symm (ht j).1 (ht j).2 hm hg hmh (MemLp.of_bound hh.continuous.aestronglyMeasurable C (ae_of_all _ hC)),
        ← integral_zero (ι → ℝ) ℝ (μ := gauss ι)]
    refine integral_congr_ae ?_
    filter_upwards [hz j] with x hx; rw [hx]; simp
  have bd : ∀ j x, ‖op (gauss ι) M (t j) h x‖ ≤ C := fun j x => by
    refine (norm_integral_le_of_norm_le ((H.int_one' (ht j).1 (ht j).2 x).mul_const C)
      (ae_of_all _ fun y => ?_)).trans_eq ?_
    · have hk := H.nonneg (ht j).1 (ht j).2 x y
      rw [norm_mul, Real.norm_of_nonneg hk]; exact mul_le_mul_of_nonneg_left (hC y) hk
    · rw [integral_mul_const, H.one' (ht j).1 (ht j).2, one_mul]
  have lim := tendsto_integral_of_dominated_convergence (μ := gauss ι)
    (F := fun j x => op (gauss ι) M (t j) h x * g x) (f := fun x => h x * g x) (fun x => C * ‖g x‖)
    (fun j => ((H.measurable_op hmh).mul hm).aestronglyMeasurable) (ig.norm.const_mul C)
    (fun j => ae_of_all _ fun x => by rw [norm_mul]; exact mul_le_mul_of_nonneg_right (bd j x) (norm_nonneg _))
    (ae_of_all _ fun x => (op_tendsto ht h1 hL x).mul_const _)
  simp_rw [zero] at lim; simpa using (tendsto_nhds_unique lim tendsto_const_nhds)

end CorrectedFit
