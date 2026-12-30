import CorrectedFit.Family

/-! # The exact risk of the corrected guess -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

noncomputable section
namespace CorrectedFit

/-- Mean squared error of an average of independent real terms. -/
theorem real_mean_sq {Y : Type*} [MeasurableSpace Y] {n : ℕ} {μ : Measure Y} [IsProbabilityMeasure μ] (hn : 0 < n) {g :
    Y → ℝ}
    (hg : MemLp g 2 μ) (c : ℝ) :
    Integrable (fun X : Fin n → Y => ((n : ℝ)⁻¹ * ∑ i, g (X i) - c) ^ 2) (.pi fun _ => μ) ∧
    ∫ X, ((n : ℝ)⁻¹ * ∑ i, g (X i) - c) ^ 2 ∂(Measure.pi fun _ : Fin n => μ) =
      (∫ y, g y ^ 2 ∂μ - (∫ y, g y ∂μ) ^ 2) / n + (∫ y, g y ∂μ - c) ^ 2 := by
  set P : Measure (Fin n → Y) := Measure.pi fun _ => μ
  have hgi : ∀ i : Fin n, MemLp (fun X : Fin n → Y => g (X i)) 2 P := fun i =>
    hg.comp_measurePreserving (measurePreserving_eval (fun _ => μ) i)
  have hZ : MemLp (fun X : Fin n → Y => ∑ i, g (X i)) 2 P := memLp_finsetSum _ fun i _ => hgi i
  have hE : ∫ X, ∑ i, g (X i) ∂P = n * ∫ y, g y ∂μ := by
    rw [integral_finsetSum _ fun i _ => (hgi i).integrable (by norm_num)]
    simp_rw [P, integral_comp_eval (μ := fun _ : Fin n => μ) hg.aestronglyMeasurable]; simp
  have hV : Var[fun X : Fin n → Y => ∑ i, g (X i); P] = n * Var[g; μ] := by
    have := variance_sum_pi (μ := fun _ : Fin n => μ) (X := fun _ => g) fun _ => hg
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at this
    rw [← this]; congr 1; ext X; simp
  have hE2 : ∫ X, (∑ i, g (X i)) ^ 2 ∂P =
      n * (∫ y, g y ^ 2 ∂μ - (∫ y, g y ∂μ) ^ 2) + (n * ∫ y, g y ∂μ) ^ 2 := by
    have h1 := variance_eq_sub hZ
    have h2 := variance_eq_sub hg; simp only [Pi.pow_apply] at h1 h2
    grind
  have hexp : (fun X : Fin n → Y => ((n : ℝ)⁻¹ * ∑ i, g (X i) - c) ^ 2) = fun X => ((n : ℝ)⁻¹ ^ 2 * (∑ i, g (X i))
      ^ 2 - 2 * c * (n : ℝ)⁻¹ * ∑ i, g (X i)) + c ^ 2 := by grind
  have i1 : Integrable (fun X : Fin n → Y => (n : ℝ)⁻¹ ^ 2 * (∑ i, g (X i)) ^ 2) P := hZ.integrable_sq.const_mul _
  have i2 : Integrable (fun X : Fin n → Y => 2 * c * (n : ℝ)⁻¹ * ∑ i, g (X i)) P :=
    (hZ.integrable (by norm_num)).const_mul _
  rw [hexp]
  have i3 : Integrable (fun X : Fin n → Y => (n : ℝ)⁻¹ ^ 2 * (∑ i, g (X i)) ^ 2 -
      2 * c * (n : ℝ)⁻¹ * ∑ i, g (X i)) P := i1.sub i2
  refine ⟨i3.add (integrable_const _), ?_⟩
  rw [integral_add i3 (integrable_const _), integral_sub i1 i2, integral_const_mul, integral_const_mul, hE, hE2]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]; field_simp; ring

variable {X : Type*} [MeasurableSpace X]

/-- The law with density `1 + g` with respect to `μ`. -/
def tilt (μ : Measure X) (g : X → ℝ) : Measure X := μ.withDensity fun x => ENNReal.ofReal (1 + g x)

/-- The corrected guess divided by the guess: `1 - l + l R`. -/
def ratio (k : ℝ → X → X → ℝ) (l r : ℝ) {n : ℕ} (Z : Fin n → X) (x : X) : ℝ :=
  1 - l + l * ((n : ℝ)⁻¹ * ∑ i, k r x (Z i))

theorem MarkovFamily.measurable_ratio {μ : Measure X} {k : ℝ → X → X → ℝ} {d n : ℕ} (H : MarkovFamily μ k d)
    (l r : ℝ) : Measurable fun q : (Fin n → X) × X => ratio k l r q.1 q.2 := by
  have hk : ∀ i, Measurable fun q : (Fin n → X) × X => k r q.2 (q.1 i) := fun i =>
    (H.meas r).comp (measurable_snd.prodMk ((measurable_pi_apply i).comp measurable_fst))
  have hs : Measurable fun q : (Fin n → X) × X => ∑ i, k r q.2 (q.1 i) := Finset.measurable_sum _ fun i _ => hk i
  unfold ratio; fun_prop

theorem MarkovFamily.measurable_ratio_right {μ : Measure X} {k : ℝ → X → X → ℝ} {d n : ℕ} (H : MarkovFamily μ k d)
    (l r : ℝ) (Z : Fin n → X) : Measurable (ratio k l r Z) :=
        (((Finset.measurable_sum _ fun i _ => (fun i => (H.meas r).comp (measurable_id.prodMk measurable_const))
        i).const_mul _).const_mul _).const_add _

section
variable {μ : Measure X} [IsProbabilityMeasure μ] {g : X → ℝ}

theorem integral_tilt (hm : Measurable g) (hp : ∀ x, 0 ≤ 1 + g x) (F : X → ℝ) :
    ∫ x, F x ∂tilt μ g = ∫ x, F x * (1 + g x) ∂μ := by
  rw [tilt, integral_withDensity_eq_integral_toReal_smul (by fun_prop) (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  congr 1; ext x; rw [ENNReal.toReal_ofReal (hp x), smul_eq_mul, mul_comm]

theorem integrable_tilt (hm : Measurable g) (hp : ∀ x, 0 ≤ 1 + g x) (F : X → ℝ) :
    Integrable F (tilt μ g) ↔ Integrable (fun x => F x * (1 + g x)) μ := by
  rw [tilt, integrable_withDensity_iff_integrable_smul' (by fun_prop) (ae_of_all _ fun _ => ENNReal.ofReal_lt_top)]
  refine integrable_congr (ae_of_all _ fun x => ?_)
  simp only [ENNReal.toReal_ofReal (hp x), smul_eq_mul]; ring

theorem prob_tilt (hp : ∀ x, 0 ≤ 1 + g x) (hg : Integrable g μ) (g0 : ∫ x, g x ∂μ = 0) :
    IsProbabilityMeasure (tilt μ g) := ⟨by
  have i : Integrable (fun x => 1 + g x) μ := (integrable_const 1).add hg
  rw [tilt, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal i (ae_of_all _ hp),
    integral_add (integrable_const 1) hg, g0]; simp⟩

end

namespace MarkovFamily

variable {μ : Measure X} [IsProbabilityMeasure μ] {k : ℝ → X → X → ℝ} {d n : ℕ} {r l : ℝ} {g : X → ℝ}

/-- **Exact risk.** With `f/f₀ = 1 + g`, for every sample size,
`E ∫ (p̂-f)²/f₀ = ‖g - l T_r g‖² + l² V / n`, `V = E_f k_{r²}(X,X) - 1 - ‖T_r g‖²`. -/
theorem risk (H : MarkovFamily μ k d) (hn : 0 < n) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (g0 : ∫ x, g x ∂μ = 0) (hp : ∀ x, 0 ≤ 1 + g x)
    (hV : Integrable (fun y => k (r * r) y y) (tilt μ g)) :
    ∫⁻ Z, (∫⁻ x, ENNReal.ofReal ((ratio k l r Z x - (1 + g x)) ^ 2) ∂μ) ∂(Measure.pi fun _ : Fin n => tilt μ g) =
      ENNReal.ofReal (∫ x, (g x - l * op μ k r g x) ^ 2 ∂μ +
        l ^ 2 * (∫ y, k (r * r) y y ∂tilt μ g - 1 - ∫ x, op μ k r g x ^ 2 ∂μ) / n) := by
  have hPr := prob_tilt hp (hg.integrable (by norm_num)) g0
  obtain ⟨o2, -⟩ := H.op_contract h0 h1 hm hg
  have om : ∫ x, op μ k r g x ∂μ = 0 := by rw [H.op_mean h0 h1 hm hg, g0]
  -- joint measurability and Tonelli
  have hj : Measurable fun q : (Fin n → X) × X => ENNReal.ofReal ((ratio k l r q.1 q.2 - (1 + g q.2)) ^ 2) := by
    exact (((H.measurable_ratio l r).sub ((hm.comp measurable_snd).const_add _)).pow_const 2).ennreal_ofReal
  rw [lintegral_lintegral_swap hj.aemeasurable]
  -- the second moment of the kernel under the true law
  have hms : Measurable fun q : X × X => k r q.1 q.2 ^ 2 * (1 + g q.2) :=
    ((H.meas r).pow_const 2).mul ((hm.comp measurable_snd).const_add _)
  have hsq : ∀ y, ∫ x, k r x y ^ 2 ∂μ = k (r * r) y y := fun y => by
    rw [← H.semi h0 h1 h0 h1 y y]; congr 1; ext x; ring
  have isq : ∀ y, Integrable (fun x => k r x y ^ 2) μ := fun y =>
    (H.int_semi h0 h1 h0 h1 y y).congr (ae_of_all _ fun x => by simp only; ring)
  have iP : Integrable (fun q : X × X => k r q.1 q.2 ^ 2 * (1 + g q.2)) (μ.prod μ) := by
    rw [integrable_prod_iff' hms.aestronglyMeasurable]
    refine ⟨ae_of_all _ fun y => (isq y).mul_const (1 + g y),
        ((integrable_tilt hm hp _).1 hV).congr (ae_of_all _ fun y => ?_)⟩
    have e : ∀ x, ‖k r x y ^ 2 * (1 + g y)‖ = k r x y ^ 2 * (1 + g y) := fun x =>
      Real.norm_of_nonneg (mul_nonneg (sq_nonneg _) (hp y))
    simp only [e]; rw [integral_mul_const, hsq]
  set S : X → ℝ := fun x => ∫ y, k r x y ^ 2 * (1 + g y) ∂μ with hS
  have iS : Integrable S μ := iP.integral_prod_left
  have vS : ∫ x, S x ∂μ = ∫ y, k (r * r) y y ∂tilt μ g := by
    rw [integral_tilt hm hp, hS, integral_integral_swap iP]; congr 1; ext y; rw [integral_mul_const, hsq]
  -- the inner risk at a point
  have inner : ∀ᵐ x ∂μ, 0 ≤ l ^ 2 * (S x - (1 + op μ k r g x) ^ 2) / n + (g x - l * op μ k r g x) ^ 2 ∧
      ∫⁻ Z, ENNReal.ofReal ((ratio k l r Z x - (1 + g x)) ^ 2) ∂(Measure.pi fun _ : Fin n => tilt μ g) =
        ENNReal.ofReal (l ^ 2 * (S x - (1 + op μ k r g x) ^ 2) / n + (g x - l * op μ k r g x) ^ 2) := by
    filter_upwards [iP.prod_right_ae] with x hx
    have k2 : MemLp (k r x) 2 (tilt μ g) :=
      (memLp_two_iff_integrable_sq (H.meas_right x).aestronglyMeasurable).2 ((integrable_tilt hm hp _).2 hx)
    have hG : MemLp (fun y => 1 - l + l * k r x y) 2 (tilt μ g) := (memLp_const _).add (k2.const_mul l)
    obtain ⟨j1, j2⟩ := real_mean_sq hn hG (1 + g x)
    have e1 : ∀ Z : Fin n → X, (n : ℝ)⁻¹ * ∑ i, (1 - l + l * k r x (Z i)) = ratio k l r Z x := fun Z => by
      rw [ratio, Finset.sum_add_distrib, ← Finset.mul_sum]; simp; field_simp
    simp_rw [e1] at j1 j2
    have ik : Integrable (k r x) (tilt μ g) := k2.integrable (by norm_num)
    have v1 : ∫ y, k r x y ∂tilt μ g = 1 + op μ k r g x := by
      rw [integral_tilt hm hp]; simp_rw [mul_add, mul_one]
      rw [integral_add (H.int_one' h0 h1 x) (H.int_fix h0 h1 hg x), H.one' h0 h1]; rfl
    have w1 : ∫ y, (1 - l + l * k r x y) ∂tilt μ g = 1 - l + l * (1 + op μ k r g x) := by
      rw [lin3 ik ik (integrable_const 1) l 0 (1 - l) fun y => by ring, v1]; simp; ring
    have w2 : ∫ y, (1 - l + l * k r x y) ^ 2 ∂tilt μ g =
        (1 - l) ^ 2 + 2 * (1 - l) * l * (1 + op μ k r g x) + l ^ 2 * S x := by
      rw [lin3 k2.integrable_sq ik (integrable_const 1) (l ^ 2) (2 * (1 - l) * l) ((1 - l) ^ 2) fun y => by ring,
        v1, (integral_tilt hm hp _)]; simp; ring
    have tot : (∫ y, (1 - l + l * k r x y) ^ 2 ∂tilt μ g - (∫ y, (1 - l + l * k r x y) ∂tilt μ g) ^ 2) / n + (∫ y,
        (1 - l + l * k r x y) ∂tilt μ g - (1 + g x)) ^ 2 = l ^ 2 * (S x - (1 + op μ k r g x) ^ 2) / n + (g x - l *
            op μ k r g x) ^ 2 := by grind
    rw [tot] at j2
    refine ⟨j2 ▸ integral_nonneg fun Z => sq_nonneg _, ?_⟩
    rw [← ofReal_integral_eq_lintegral_ofReal j1 (ae_of_all _ fun Z => sq_nonneg _), j2]
  rw [lintegral_congr_ae (inner.mono fun x hx => hx.2)]
  have i1 : Integrable (fun x => (1 + op μ k r g x) ^ 2) μ := ((memLp_const 1).add o2).integrable_sq
  have i2 : Integrable (fun x => l ^ 2 * (S x - (1 + op μ k r g x) ^ 2) / n) μ := by fun_prop
  have i3 : Integrable (fun x => (g x - l * op μ k r g x) ^ 2) μ := (hg.sub (o2.const_mul l)).integrable_sq
  have i5 : Integrable (fun x => l ^ 2 * (S x - (1 + op μ k r g x) ^ 2) / n + (g x - l * op μ k r g x) ^ 2) μ :=
    i2.add i3
  rw [← ofReal_integral_eq_lintegral_ofReal i5 (inner.mono fun x hx => hx.1)]; congr 1
  have v3 : ∫ x, (1 + op μ k r g x) ^ 2 ∂μ = 1 + ∫ x, op μ k r g x ^ 2 ∂μ := by
    rw [lin3 o2.integrable_sq (o2.integrable (by norm_num)) (integrable_const 1) 1 2 1 fun x => by ring, om]; simp; ring
  rw [integral_add i2 i3, integral_div, integral_const_mul, integral_sub iS i1, vS, v3]; ring

/-- The gain in squared bias is at least `l (2 - l r) ⟨g, T_r g⟩`. -/
theorem bias_gain (H : MarkovFamily μ k d) (h0 : 0 < r) (h1 : r < 1) (hm : Measurable g)
    (hg : MemLp g 2 μ) (g0 : ∫ x, g x ∂μ = 0) :
    ∫ x, (g x - l * op μ k r g x) ^ 2 ∂μ ≤
      ∫ x, g x ^ 2 ∂μ - l * (2 - l * r) * ∫ x, g x * op μ k r g x ∂μ := by
  set t := √r with ht
  have tt : t * t = r := Real.mul_self_sqrt h0.le
  have t0 : 0 < t := Real.sqrt_pos.2 h0
  have t1 : t < 1 := by rw [ht, Real.sqrt_lt' one_pos]; simpa using h1
  obtain ⟨c1, -⟩ := H.op_contract t0 t1 hm hg
  obtain ⟨o2, -⟩ := H.op_contract h0 h1 hm hg
  have hgap := H.gap t0 t1 (H.measurable_op (r := t) hm) c1 (by rw [H.op_mean t0 t1 hm hg, g0])
  simp_rw [H.op_semi t0 t1 t0 t1 hm hg, tt] at hgap; rw [H.norm_op t0 t1 hm hg, tt] at hgap
  have ht2 : t ^ 2 = r := by rw [sq, tt]
  rw [ht2] at hgap; rw [lin3 hg.integrable_sq (hg.integrable_mul o2) o2.integrable_sq 1 (-2 * l) (l ^ 2)
    fun x => by simp only [Pi.mul_apply]; ring]
  simp only [Pi.mul_apply]; nlinarith [mul_le_mul_of_nonneg_left hgap (sq_nonneg l)]

end MarkovFamily
end CorrectedFit
