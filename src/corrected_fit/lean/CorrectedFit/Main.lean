import CorrectedFit.Approx
import CorrectedFit.Risk

/-! # The corrected fit: exact error, cost when the guess is right, gain when it is wrong -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

noncomputable section
namespace CorrectedFit

variable {Ω ι : Type*} [MeasurableSpace Ω] [Fintype ι]

/-- The law with density `f` with respect to the reference measure `m`. -/
def law (m : Measure Ω) (f : Ω → ℝ) : Measure Ω := m.withDensity fun x => ENNReal.ofReal (f x)

/-- `f₀ > 0` is a density and `T` is a one-to-one map that carries its law to the standard normal law. -/
structure Guess (m : Measure Ω) (f₀ : Ω → ℝ) (T : Ω → ι → ℝ) : Prop where
  meas : Measurable f₀
  pos : ∀ x, 0 < f₀ x
  emb : MeasurableEmbedding T
  normal : (law m f₀).map T = gauss ι

/-- `f` is a density. -/
structure Density (m : Measure Ω) (f : Ω → ℝ) : Prop where
  meas : Measurable f
  nonneg : ∀ x, 0 ≤ f x
  mass : ∫⁻ x, ENNReal.ofReal (f x) ∂m = 1

/-- Mehler's kernel seen through `T`. -/
def K (T : Ω → ι → ℝ) (r : ℝ) (x y : Ω) : ℝ := M r (T x) (T y)

/-- The corrected fit `p̂ = f₀ (1 - l + l R)`, `R(x) = avg_i M_r(T x, T Z_i)`. -/
def phat (f₀ : Ω → ℝ) (T : Ω → ι → ℝ) (l r : ℝ) {n : ℕ} (Z : Fin n → Ω) (x : Ω) : ℝ :=
  f₀ x * (1 - l + l * ((n : ℝ)⁻¹ * ∑ i, M r (T x) (T (Z i))))

/-- The error `∫ (p - f)² / f₀`. -/
def err (m : Measure Ω) (f₀ f p : Ω → ℝ) : ℝ≥0∞ := ∫⁻ x, ENNReal.ofReal ((p x - f x) ^ 2 / f₀ x) ∂m

/-- The mean error of the corrected fit over `n` independent draws from `f`. -/
def meanErr (m : Measure Ω) (f₀ f : Ω → ℝ) (T : Ω → ι → ℝ) (l r : ℝ) (n : ℕ) : ℝ≥0∞ :=
  ∫⁻ Z, err m f₀ f (phat f₀ T l r Z) ∂(Measure.pi fun _ : Fin n => law m f)

/-- The relative misfit `g = f / f₀ - 1`. -/
def misfit (f₀ f : Ω → ℝ) (x : Ω) : ℝ := f x / f₀ x - 1

/-- `‖g‖²`. -/
def size (m : Measure Ω) (f₀ f : Ω → ℝ) : ℝ := ∫ x, misfit f₀ f x ^ 2 ∂law m f₀

/-- The smoothed misfit `T_r g`. -/
def smooth (m : Measure Ω) (f₀ f : Ω → ℝ) (T : Ω → ι → ℝ) (r : ℝ) : Ω → ℝ := op (law m f₀) (K T) r (misfit f₀ f)

/-- `V = E_f M_{r²}(T X, T X) - 1 - ‖T_r g‖²`. -/
def var (m : Measure Ω) (f₀ f : Ω → ℝ) (T : Ω → ι → ℝ) (r : ℝ) : ℝ :=
  ∫ y, K T (r * r) y y ∂law m f - 1 - ∫ x, smooth m f₀ f T r x ^ 2 ∂law m f₀

/-- `⟨g, T_r g⟩`. -/
def overlap (m : Measure Ω) (f₀ f : Ω → ℝ) (T : Ω → ι → ℝ) (r : ℝ) : ℝ :=
  ∫ x, misfit f₀ f x * smooth m f₀ f T r x ∂law m f₀

variable {m : Measure Ω} {f₀ f : Ω → ℝ} {T : Ω → ι → ℝ} {l r : ℝ} {n : ℕ}

namespace Guess

theorem prob (G : Guess m f₀ T) : IsProbabilityMeasure (law m f₀) := by
  refine ⟨?_⟩
  have h : (law m f₀).map T Set.univ = 1 := by rw [G.normal]; exact measure_univ
  rwa [Measure.map_apply G.emb.measurable MeasurableSet.univ, Set.preimage_univ] at h

theorem density (G : Guess m f₀ T) : Density m f₀ := ⟨G.meas, fun x => (G.pos x).le, by
  have := G.prob.measure_univ; rwa [law, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ] at this⟩

/-- Mehler's kernel keeps its properties when it is seen through `T`. -/
theorem family (G : Guess m f₀ T) : MarkovFamily (law m f₀) (K T) (Fintype.card ι) := by
  have H := mehler_family (ι := ι)
  have hT := G.emb.measurable
  have mr : ∀ r (y : ι → ℝ), Measurable fun x => M r x y := fun r y =>
    (H.meas r).comp (measurable_id.prodMk measurable_const)
  have md : ∀ r, Measurable fun x : ι → ℝ => M r x x := fun r => (H.meas r).comp (measurable_id.prodMk measurable_id)
  have tI : ∀ {F : (ι → ℝ) → ℝ}, Measurable F → Integrable F (gauss ι) → Integrable (fun x => F (T x)) (law m f₀) :=
    fun hF hi => by rw [← G.normal] at hi; exact hi.comp_measurable hT
  have tV : ∀ {F : (ι → ℝ) → ℝ}, Measurable F → ∫ x, F (T x) ∂law m f₀ = ∫ y, F y ∂gauss ι := fun hF => by
    rw [← G.normal, integral_map hT.aemeasurable hF.aestronglyMeasurable]
  exact {
    meas := fun r => (H.meas r).comp ((hT.comp measurable_fst).prodMk (hT.comp measurable_snd))
    nonneg := fun h0 h1 x y => H.nonneg h0 h1 _ _
    symm := fun r x y => H.symm r _ _
    int_one := fun h0 h1 y => tI (mr _ _) (H.int_one h0 h1 (T y))
    one := fun h0 h1 y => (tV (mr _ _)).trans (H.one h0 h1 (T y))
    int_semi := fun h0 h1 s0 s1 y y' => tI ((mr _ _).mul (mr _ _)) (H.int_semi h0 h1 s0 s1 (T y) (T y'))
    semi := fun h0 h1 s0 s1 y y' => (tV ((mr _ _).mul (mr _ _))).trans (H.semi h0 h1 s0 s1 (T y) (T y'))
    int_trace := fun h0 h1 => tI (md _) (H.int_trace h0 h1)
    trace := fun h0 h1 => (tV (md _)).trans (H.trace h0 h1) }

theorem measurable_misfit (G : Guess m f₀ T) (D : Density m f) : Measurable (misfit f₀ f) :=
    (D.meas.div G.meas).sub_const 1

theorem law_eq (G : Guess m f₀ T) (D : Density m f) : law m f = tilt (law m f₀) (misfit f₀ f) := by
  have h1 := G.meas
  have h2 := D.meas; rw [tilt, law, law, ← withDensity_mul _ (by fun_prop) (by unfold misfit; fun_prop)]
  congr 1; ext x; rw [Pi.mul_apply, ← ENNReal.ofReal_mul (G.pos x).le]; congr 1
  have := (G.pos x).ne'; rw [misfit]; field_simp; ring

theorem one_add (G : Guess m f₀ T) (D : Density m f) (x : Ω) : 0 ≤ 1 + misfit f₀ f x := by
  have := div_nonneg (D.nonneg x) (G.pos x).le; rw [misfit]; linarith

theorem misfit_mean (G : Guess m f₀ T) (D : Density m f) (hg : MemLp (misfit f₀ f) 2 (law m f₀)) :
    ∫ x, misfit f₀ f x ∂law m f₀ = 0 := by
  have := G.prob
  have h : tilt (law m f₀) (misfit f₀ f) Set.univ = 1 := by
    rw [← G.law_eq D, law, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, D.mass]
  have ig : Integrable (misfit f₀ f) (law m f₀) := hg.integrable (by norm_num)
  have i : Integrable (fun x => 1 + misfit f₀ f x) (law m f₀) := (integrable_const 1).add ig
  rw [tilt, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ,
    ← ofReal_integral_eq_lintegral_ofReal i (ae_of_all _ (G.one_add D)), ENNReal.ofReal_eq_one,
    integral_add (integrable_const 1) ig] at h
  simpa using h

/-- The error in terms of the ratio `p / f₀`. -/
theorem err_eq (G : Guess m f₀ T) (D : Density m f) {q : Ω → ℝ} (hq : Measurable q) :
    err m f₀ f (fun x => f₀ x * q x) = ∫⁻ x, ENNReal.ofReal ((q x - (1 + misfit f₀ f x)) ^ 2) ∂law m f₀ := by
  have h1 := G.meas
  have h2 := G.measurable_misfit D; rw [law, lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) (by fun_prop)]
  refine lintegral_congr fun x => ?_
  rw [Pi.mul_apply, ← ENNReal.ofReal_mul (G.pos x).le]; congr 1
  have := (G.pos x).ne'; rw [misfit]; field_simp; ring

/-- For `0 ≤ l ≤ 1` the corrected fit is a density. -/
theorem phat_density (G : Guess m f₀ T) (hn : 0 < n) (h0 : 0 < r) (h1 : r < 1) (l0 : 0 ≤ l) (l1 : l ≤ 1)
    (Z : Fin n → Ω) : Density m (phat f₀ T l r Z) := by
  have := G.prob
  have H := G.family
  have hf := G.meas
  have hq : Measurable fun x => 1 - l + l * ((n : ℝ)⁻¹ * ∑ i, M r (T x) (T (Z i))) := H.measurable_ratio_right l r Z
  have q0 : ∀ x, 0 ≤ 1 - l + l * ((n : ℝ)⁻¹ * ∑ i, M r (T x) (T (Z i))) := fun x => by
    have : 0 ≤ ∑ i, M r (T x) (T (Z i)) := Finset.sum_nonneg fun i _ => (M_pos h0.le h1 _ _).le
    positivity
  refine ⟨hf.mul hq, fun x => mul_nonneg (G.pos x).le (q0 x), ?_⟩
  have ii : ∀ i, Integrable (fun x => M r (T x) (T (Z i))) (law m f₀) := fun i => H.int_one h0 h1 (Z i)
  have vi : ∀ i, ∫ x, M r (T x) (T (Z i)) ∂law m f₀ = 1 := fun i => H.one h0 h1 (Z i)
  have is : Integrable (fun x => l * ((n : ℝ)⁻¹ * ∑ i, M r (T x) (T (Z i)))) (law m f₀) := by fun_prop
  have e : ∫⁻ x, ENNReal.ofReal (phat f₀ T l r Z x) ∂m =
      ∫⁻ x, ENNReal.ofReal (1 - l + l * ((n : ℝ)⁻¹ * ∑ i, M r (T x) (T (Z i)))) ∂law m f₀ := by
    rw [law, lintegral_withDensity_eq_lintegral_mul _ (by fun_prop) (by fun_prop)]
    exact lintegral_congr fun x => ENNReal.ofReal_mul (G.pos x).le
  have it : Integrable (fun x => 1 - l + l * ((n : ℝ)⁻¹ * ∑ i, M r (T x) (T (Z i)))) (law m f₀) := by fun_prop
  rw [e, ← ofReal_integral_eq_lintegral_ofReal it (ae_of_all _ q0), ENNReal.ofReal_eq_one,
      integral_add (integrable_const _) is, integral_const_mul, integral_const_mul,
    integral_finsetSum _ fun i _ => ii i]
  simp [vi]; field_simp; ring

/-- **Theorem 1.** For every sample size, `E ∫ (p̂-f)²/f₀ = ‖g - l T_r g‖² + l² V / n`. -/
theorem exact_error (G : Guess m f₀ T) (D : Density m f) (hn : 0 < n) (h0 : 0 < r) (h1 : r < 1)
    (hg : MemLp (misfit f₀ f) 2 (law m f₀)) (hV : Integrable (fun y => K T (r * r) y y) (law m f)) :
    meanErr m f₀ f T l r n = ENNReal.ofReal
      (∫ x, (misfit f₀ f x - l * smooth m f₀ f T r x) ^ 2 ∂law m f₀ + l ^ 2 * var m f₀ f T r / n) := by
  have := G.prob; rw [G.law_eq D] at hV
  rw [var, G.law_eq D, smooth, ← G.family.risk hn h0 h1 (G.measurable_misfit D) hg (G.misfit_mean D hg)
    (G.one_add D) hV, meanErr, G.law_eq D]
  exact lintegral_congr fun Z => G.err_eq D (G.family.measurable_ratio_right l r Z)

/-- **(a) The guess is right.** The mean error is `l² ((1-r²)^{-d} - 1) / n`. -/
theorem error_at_guess (G : Guess m f₀ T) (hn : 0 < n) (h0 : 0 < r) (h1 : r < 1) :
    meanErr m f₀ f₀ T l r n = ENNReal.ofReal (l ^ 2 * (((1 - r ^ 2) ^ Fintype.card ι)⁻¹ - 1) / n) := by
  have g0 : misfit f₀ f₀ = fun _ => 0 := by ext x; rw [misfit, div_self (G.pos x).ne', sub_self]
  have s0 : smooth m f₀ f₀ T r = fun _ => 0 := by ext x; simp [smooth, op, g0]
  have r0 : 0 < r * r := mul_pos h0 h0
  have r1 : r * r < 1 := mul_lt1 h0.le h1 h1
  rw [G.exact_error G.density hn h0 h1 (by rw [g0]; exact MemLp.zero) (G.family.int_trace r0 r1), var, s0, g0,
    G.family.trace r0 r1]
  simp [sq]

/-- Twice the squared Hellinger distance is at most the error against the guess. -/
theorem hellinger_le (G : Guess m f₀ T) (p : Ω → ℝ) :
    ∫⁻ x, ENNReal.ofReal ((√(p x) - √(f₀ x)) ^ 2) ∂m ≤ err m f₀ f₀ p := by
  refine lintegral_mono fun x => ENNReal.ofReal_le_ofReal ?_
  have h := G.pos x
  have hb : √(f₀ x) ^ 2 = f₀ x := Real.sq_sqrt h.le; rw [le_div_iff₀ h]
  rcases le_total 0 (p x) with hp | hp
  · have ha : √(p x) ^ 2 = p x := Real.sq_sqrt hp
    calc _ = (√(p x) - √(f₀ x)) ^ 2 * √(f₀ x) ^ 2 := by rw [hb]
      _ ≤ (√(p x) - √(f₀ x)) ^ 2 * (√(p x) + √(f₀ x)) ^ 2 := by gcongr; linarith [Real.sqrt_nonneg (p x)]
      _ = (√(p x) ^ 2 - √(f₀ x) ^ 2) ^ 2 := by ring
      _ = _ := by rw [ha, hb]
  · rw [Real.sqrt_eq_zero_of_nonpos hp, zero_sub, neg_sq, hb]; nlinarith

/-- **(a) in Hellinger distance.** -/
theorem hellinger_at_guess (G : Guess m f₀ T) (hn : 0 < n) (h0 : 0 < r) (h1 : r < 1) :
    ∫⁻ Z, (∫⁻ x, ENNReal.ofReal ((√(phat f₀ T l r Z x) - √(f₀ x)) ^ 2) ∂m) ∂(Measure.pi fun _ : Fin n => law m f₀) ≤
      ENNReal.ofReal (l ^ 2 * (((1 - r ^ 2) ^ Fintype.card ι)⁻¹ - 1) / n) :=
          (lintegral_mono fun _ => G.hellinger_le _).trans_eq (G.error_at_guess hn h0 h1)

/-- The error of the guess itself is `‖g‖²`. -/
theorem guess_error (G : Guess m f₀ T) (D : Density m f) (hg : MemLp (misfit f₀ f) 2 (law m f₀)) :
    err m f₀ f f₀ = ENNReal.ofReal (size m f₀ f) := by
  have h := G.err_eq D (q := fun _ => 1) measurable_const; simp only [mul_one] at h
  rw [size, ofReal_integral_eq_lintegral_ofReal hg.integrable_sq (ae_of_all _ fun x => sq_nonneg _)]
  refine h.trans (lintegral_congr fun x => ?_); congr 1; ring

/-- `⟨g, T_r g⟩ > 0` unless the guess is right. -/
theorem overlap_pos (G : Guess m f₀ T) (D : Density m f) (h0 : 0 < r) (h1 : r < 1)
    (hg : MemLp (misfit f₀ f) 2 (law m f₀)) (hne : ¬ f =ᵐ[law m f₀] f₀) : 0 < overlap m f₀ f T r := by
  have := G.prob
  have H := G.family
  have hm := G.measurable_misfit D
  have hT := G.emb.measurable
  have hnn : 0 ≤ overlap m f₀ f T r := by
    have t1 : √r < 1 := by rw [Real.sqrt_lt' one_pos]; simpa using h1
    have := H.norm_op (Real.sqrt_pos.2 h0) t1 hm hg
    rw [(Real.mul_self_sqrt h0.le)] at this; rw [overlap, smooth, ← this]; exact integral_nonneg fun x => sq_nonneg _
  refine hnn.lt_of_ne fun hz => hne ?_
  obtain ⟨t, t01, tl, tz⟩ := H.zero_roots h0 h1 hm hg hz.symm
  obtain ⟨g', hm', hg'⟩ := G.emb.exists_measurable_extend hm fun _ => ⟨0⟩
  have hgx : ∀ x, g' (T x) = misfit f₀ f x := fun x => congrFun hg' x
  have h2 : MemLp g' 2 (gauss ι) := by
    rw [← G.normal, memLp_map_measure_iff hm'.aestronglyMeasurable hT.aemeasurable, hg']; exact hg
  have opT : ∀ s x, op (gauss ι) M s g' (T x) = op (law m f₀) (K T) s (misfit f₀ f) x := fun s x => by
    have hms : Measurable fun y => M s (T x) y * g' y := (mehler_family.meas_right (T x)).mul hm'
    rw [op, ← G.normal, integral_map hT.aemeasurable hms.aestronglyMeasurable]; simp_rw [hgx]; rfl
  have hv := vanish t01 tl hm' h2 fun j => by
    have h : ∀ᵐ y ∂(law m f₀).map T, op (gauss ι) M (t j) g' y = 0 := (G.emb.ae_map_iff).2 (by
      filter_upwards [tz j] with x hx; rw [opT, hx]; rfl)
    rw [G.normal] at h; exact h
  rw [← G.normal] at hv
  filter_upwards [(G.emb.ae_map_iff).1 hv] with x hx
  rw [hgx, misfit, Pi.zero_apply, sub_eq_zero, div_eq_one_iff_eq (G.pos x).ne'] at hx; exact hx

/-- **(b) The guess is wrong.** The corrected fit has the smaller mean error as soon as
`n (2 - l r) ⟨g, T_r g⟩ > l V`. -/
theorem correction_wins (G : Guess m f₀ T) (D : Density m f) (hn : 0 < n) (h0 : 0 < r) (h1 : r < 1) (l0 : 0 < l)
    (hg : MemLp (misfit f₀ f) 2 (law m f₀)) (hV : Integrable (fun y => K T (r * r) y y) (law m f))
    (h : l * var m f₀ f T r < n * ((2 - l * r) * overlap m f₀ f T r)) (hne : ¬ f =ᵐ[law m f₀] f₀) :
    meanErr m f₀ f T l r n < err m f₀ f f₀ := by
  have := G.prob
  have hn' : (0 : ℝ) < n := by positivity
  have hs : 0 < size m f₀ f := by
    refine (integral_nonneg fun x => sq_nonneg _).lt_of_ne fun hz => hne ?_
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun x => sq_nonneg _) hg.integrable_sq).1 hz.symm] with x hx
    have hx : misfit f₀ f x = 0 := pow_eq_zero_iff two_ne_zero |>.1 hx
    rwa [misfit, sub_eq_zero, div_eq_one_iff_eq (G.pos x).ne'] at hx
  rw [G.exact_error D hn h0 h1 hg hV, G.guess_error D hg, ENNReal.ofReal_lt_ofReal_iff hs]
  have h2 : l ^ 2 * var m f₀ f T r / n < l * (2 - l * r) * overlap m f₀ f T r := by
    rw [div_lt_iff₀ hn']; nlinarith [mul_lt_mul_of_pos_left h l0]
  exact (add_lt_add_of_le_of_lt (G.family.bias_gain (l := l) h0 h1 (G.measurable_misfit D) hg (G.misfit_mean D hg))
      h2).trans_eq (sub_add_cancel _ _)

/-- **(b), for large samples.** If the guess is wrong, the corrected fit wins from some `n` on. -/
theorem correction_wins_eventually (G : Guess m f₀ T) (D : Density m f) (h0 : 0 < r) (h1 : r < 1) (l0 : 0 < l)
    (l2 : l * r < 2) (hg : MemLp (misfit f₀ f) 2 (law m f₀))
    (hV : Integrable (fun y => K T (r * r) y y) (law m f)) (hne : ¬ f =ᵐ[law m f₀] f₀) :
    ∀ᶠ n : ℕ in atTop, meanErr m f₀ f T l r n < err m f₀ f f₀ := by
  have hp : 0 < (2 - l * r) * overlap m f₀ f T r := mul_pos (by linarith) (G.overlap_pos D h0 h1 hg hne)
  filter_upwards [((tendsto_natCast_atTop_atTop (R := ℝ)).atTop_mul_const hp).eventually_gt_atTop (l * var m f₀ f T r),
      eventually_gt_atTop 0] with n hn n0
  exact G.correction_wins D n0 h0 h1 l0 hg hV hn hne

end Guess
end CorrectedFit
