import SquaredKernel.Upper

/-! # Fourth moments of averages, under small perturbations of the Gaussian -/

open MeasureTheory ProbabilityTheory Complex
open scoped ENNReal NNReal

noncomputable section
namespace SquaredKernel

variable {n : ℕ}

theorem integral_add3 {α : Type*} [MeasurableSpace α] {μ : Measure α} {a b c : α → ℝ}
    (ha : Integrable a μ) (hb : Integrable b μ) (hc : Integrable c μ) :
    ∫ x, (a x + b x + c x) ∂μ = ∫ x, a x ∂μ + ∫ x, b x ∂μ + ∫ x, c x ∂μ := by
  have h : Integrable (fun x => a x + b x) μ := ha.add hb
  rw [integral_add h hc, integral_add ha hb]

theorem integral_add5 {α : Type*} [MeasurableSpace α] {μ : Measure α} {a b c d e : α → ℝ}
    (ha : Integrable a μ) (hb : Integrable b μ) (hc : Integrable c μ) (hd : Integrable d μ)
    (he : Integrable e μ) : ∫ x, (a x + b x + c x + d x + e x) ∂μ =
      ∫ x, a x ∂μ + ∫ x, b x ∂μ + ∫ x, c x ∂μ + ∫ x, d x ∂μ + ∫ x, e x ∂μ := by
  have h : Integrable (fun x => a x + b x + c x) μ := (ha.add hb).add hc
  have h' : Integrable (fun x => a x + b x + c x + d x) μ := h.add hd
  rw [integral_add h' he, integral_add h hd, integral_add3 ha hb hc]

theorem pow_dom (a b : ℝ) {i j : ℕ} (h : i + j ≤ 4) : |a ^ i * b ^ j| ≤ 1 + a ^ 4 + b ^ 4 := by
  rw [abs_mul, abs_pow, abs_pow, ← (by decide : Even 4).pow_abs a, ← (by decide : Even 4).pow_abs b]
  set u := |a|
  set v := |b|
  have hu : 0 ≤ u := abs_nonneg a
  have hv : 0 ≤ v := abs_nonneg b
  set m := max 1 (max u v)
  have hm : 1 ≤ m := le_max_left _ _
  have h1 : u ^ i * v ^ j ≤ m ^ 4 := by
    calc _ ≤ m ^ i * m ^ j := by
          gcongr
          · exact (le_max_left _ _).trans (le_max_right _ _)
          · exact (le_max_right _ _).trans (le_max_right _ _)
      _ = m ^ (i + j) := (pow_add _ _ _).symm
      _ ≤ m ^ 4 := pow_le_pow_right₀ hm h
  have h2 : m ^ 4 ≤ 1 + u ^ 4 + v ^ 4 := by
    have hu4 : 0 ≤ u ^ 4 := by positivity
    have hv4 : 0 ≤ v ^ 4 := by positivity
    rcases max_choice 1 (max u v) with h | h
    · simp only [m, h]; linarith [one_pow (M := ℝ) 4]
    · rcases max_choice u v with h' | h' <;> simp only [m, h, h'] <;> linarith
  exact h1.trans h2

/-- Moments of a sum of independent centred terms. -/
theorem fourth_sum {μ : Measure ℝ} [IsProbabilityMeasure μ] {g : ℝ → ℝ} (hg : Measurable g)
    (h4 : Integrable (fun y => g y ^ 4) μ) (h0 : ∫ y, g y ∂μ = 0) (S : Finset (Fin n)) :
    Integrable (fun X : Fin n → ℝ => (∑ i ∈ S, g (X i)) ^ 4) (.pi fun _ => μ) ∧
    ∫ X, (∑ i ∈ S, g (X i)) ∂(Measure.pi fun _ : Fin n => μ) = 0 ∧
    ∫ X, (∑ i ∈ S, g (X i)) ^ 2 ∂(Measure.pi fun _ : Fin n => μ) = S.card * ∫ y, g y ^ 2 ∂μ ∧
    ∫ X, (∑ i ∈ S, g (X i)) ^ 4 ∂(Measure.pi fun _ : Fin n => μ) ≤
      3 * (S.card : ℝ) ^ 2 * ∫ y, g y ^ 4 ∂μ := by
  classical
  set P : Measure (Fin n → ℝ) := Measure.pi fun _ => μ
  have hind : iIndepFun (fun (i : Fin n) (X : Fin n → ℝ) => g (X i)) P :=
    iIndepFun_pi (X := fun _ => g) fun i => hg.aemeasurable
  have h2 : Integrable (fun y => g y ^ 2) μ := by
    refine ((integrable_const (1 : ℝ)).add h4).mono' (by fun_prop) (ae_of_all _ fun y => ?_)
    have := pow_dom (g y) 0 (i := 2) (j := 0) (by norm_num)
    simpa using this
  have hκ : (∫ y, g y ^ 2 ∂μ) ^ 2 ≤ ∫ y, g y ^ 4 ∂μ := by
    have hm : MemLp (fun y => g y ^ 2) 2 μ := by
      rw [memLp_two_iff_integrable_sq (by fun_prop)]
      simpa [← pow_mul] using h4
    have := variance_nonneg (fun y => g y ^ 2) μ
    rw [variance_eq_sub hm] at this
    simp only [Pi.pow_apply, ← pow_mul] at this
    norm_num at this; linarith
  have hκ0 : 0 ≤ ∫ y, g y ^ 4 ∂μ := integral_nonneg fun y => by positivity
  have hσ0 : 0 ≤ ∫ y, g y ^ 2 ∂μ := integral_nonneg fun y => by positivity
  induction S using Finset.induction_on with
  | empty => simp
  | insert i S hi ih =>
    obtain ⟨ih1, ih2, ih3, ih4⟩ := ih
    set A : (Fin n → ℝ) → ℝ := fun X => ∑ j ∈ S, g (X j) with hA
    set Y : (Fin n → ℝ) → ℝ := fun X => g (X i) with hY
    have hAm : Measurable A := by fun_prop
    have hYm : Measurable Y := by fun_prop
    have hAY : IndepFun A Y P := by
      have := hind.indepFun_finsetSum_of_notMem (fun j => by fun_prop) hi
      convert this using 1; ext X; simp [hA]
    have hY4 : Integrable (fun X => Y X ^ 4) P := by
      exact (measurePreserving_eval (fun _ : Fin n => μ) i).integrable_comp_of_integrable h4
    have hmom : ∀ k : ℕ, ∫ X, Y X ^ k ∂P = ∫ y, g y ^ k ∂μ := fun k =>
      integral_comp_eval (μ := fun _ : Fin n => μ) (i := i) (f := fun y => g y ^ k)
        (by fun_prop : Measurable _).aestronglyMeasurable
    have hint : ∀ a b : ℕ, a + b ≤ 4 → Integrable (fun X => A X ^ a * Y X ^ b) P := by
      intro a b hab
      refine (((integrable_const (1 : ℝ)).add ih1).add hY4).mono' (by fun_prop)
        (ae_of_all _ fun X => ?_)
      exact pow_dom _ _ hab
    have hprod : ∀ a b : ℕ, ∫ X, A X ^ a * Y X ^ b ∂P = (∫ X, A X ^ a ∂P) * ∫ X, Y X ^ b ∂P := by
      intro a b
      exact hAY.integral_fun_comp_mul_comp (f := fun t => t ^ a) (g := fun t => t ^ b)
        hAm.aemeasurable hYm.aemeasurable (by fun_prop) (by fun_prop)
    have hsum : ∀ X : Fin n → ℝ, ∑ j ∈ insert i S, g (X j) = A X + Y X := fun X => by
      rw [Finset.sum_insert hi, add_comm]
    have hY1 : ∫ X, Y X ∂P = 0 := by simpa [h0] using hmom 1
    simp_rw [hsum]
    rw [Finset.card_insert_of_notMem hi]
    push_cast
    have e4 : (fun X => (A X + Y X) ^ 4) = fun X => A X ^ 4 * Y X ^ 0 + 4 * (A X ^ 3 * Y X ^ 1) +
        6 * (A X ^ 2 * Y X ^ 2) + 4 * (A X ^ 1 * Y X ^ 3) + A X ^ 0 * Y X ^ 4 := by ext X; ring
    have e2 : (fun X => (A X + Y X) ^ 2) = fun X => A X ^ 2 * Y X ^ 0 + 2 * (A X ^ 1 * Y X ^ 1) +
        A X ^ 0 * Y X ^ 2 := by ext X; ring
    have i40 := hint 4 0 (by norm_num)
    have i31 := (hint 3 1 (by norm_num)).const_mul 4
    have i22 := (hint 2 2 (by norm_num)).const_mul 6
    have i13 := (hint 1 3 (by norm_num)).const_mul 4
    have i04 := hint 0 4 (by norm_num)
    have i20 := hint 2 0 (by norm_num)
    have i11 := (hint 1 1 (by norm_num)).const_mul 2
    have i02 := hint 0 2 (by norm_num)
    have s1 := i40.add i31
    have s2 := s1.add i22
    have s3 := s2.add i13
    have A1 : ∫ X, A X ^ 1 ∂P = 0 := by simpa using ih2
    have Y1 : ∫ X, Y X ^ 1 ∂P = 0 := by simpa using hY1
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [e4]; exact s3.add i04
    · rw [integral_add (by simpa using hint 1 0 (by norm_num)) (by simpa using hint 0 1 (by norm_num)),
        ih2, hY1, add_zero]
    · rw [e2, integral_add3 i20 i11 i02, integral_const_mul, hprod 1 1, A1]
      simp only [pow_zero, mul_one, one_mul, zero_mul, mul_zero, add_zero]
      rw [ih3, hmom 2]; ring
    · have e : ∫ X, (A X + Y X) ^ 4 ∂P = ∫ X, A X ^ 4 ∂P + 4 * ((∫ X, A X ^ 3 ∂P) * 0) +
          6 * ((∫ X, A X ^ 2 ∂P) * ∫ y, g y ^ 2 ∂μ) + 4 * (0 * ∫ y, g y ^ 3 ∂μ) +
          ∫ y, g y ^ 4 ∂μ := by
        rw [e4, integral_add5 i40 i31 i22 i13 i04]
        simp only [integral_const_mul]
        rw [hprod 3 1, hprod 2 2, hprod 1 3, Y1, A1, hmom 2, hmom 3]
        simp only [pow_zero, mul_one, one_mul]
        rw [hmom 4]
      rw [e, ih3]
      set σ := ∫ y, g y ^ 2 ∂μ
      set κ := ∫ y, g y ^ 4 ∂μ
      have hc : (0 : ℝ) ≤ S.card := by positivity
      nlinarith [mul_nonneg hc hκ0, mul_le_mul_of_nonneg_left hκ hc]

theorem four_add (a b : ℝ) : (a + b) ^ 4 ≤ 8 * a ^ 4 + 8 * b ^ 4 := by
  have h1 : (a + b) ^ 2 ≤ 2 * (a ^ 2 + b ^ 2) := by nlinarith [sq_nonneg (a - b)]
  have h2 := pow_le_pow_left₀ (sq_nonneg _) h1 2
  nlinarith [sq_nonneg (a ^ 2 - b ^ 2)]

theorem jensen4 {μ : Measure ℝ} [IsProbabilityMeasure μ] {g : ℝ → ℝ} (hg : Measurable g)
    (h4 : Integrable (fun y => g y ^ 4) μ) : Integrable g μ ∧ Integrable (fun y => g y ^ 2) μ ∧
    (∫ y, g y ^ 2 ∂μ) ^ 2 ≤ ∫ y, g y ^ 4 ∂μ ∧ (∫ y, g y ∂μ) ^ 4 ≤ ∫ y, g y ^ 4 ∂μ := by
  have h2 : Integrable (fun y => g y ^ 2) μ := by
    refine ((integrable_const (1 : ℝ)).add h4).mono' (by fun_prop) (ae_of_all _ fun y => ?_)
    simpa using pow_dom (g y) 0 (i := 2) (j := 0) (by norm_num)
  have h1 : Integrable g μ := by
    refine ((integrable_const (1 : ℝ)).add h4).mono' (by fun_prop) (ae_of_all _ fun y => ?_)
    simpa using pow_dom (g y) 0 (i := 1) (j := 0) (by norm_num)
  have m1 : MemLp g 2 μ := (memLp_two_iff_integrable_sq (by fun_prop)).2 h2
  have m2 : MemLp (fun y => g y ^ 2) 2 μ := by
    rw [memLp_two_iff_integrable_sq (by fun_prop)]; simpa [← pow_mul] using h4
  have v1 := variance_nonneg g μ
  have v2 := variance_nonneg (fun y => g y ^ 2) μ
  rw [variance_eq_sub m1] at v1
  rw [variance_eq_sub m2] at v2
  simp only [Pi.pow_apply, ← pow_mul] at v1 v2
  norm_num at v2
  refine ⟨h1, h2, by linarith, ?_⟩
  have := pow_le_pow_left₀ (sq_nonneg _) (sub_nonneg.1 v1) 2
  nlinarith

/-- Fourth moment of an average with mean `δ`. -/
theorem fourth_avg {μ : Measure ℝ} [IsProbabilityMeasure μ] (hn : 0 < n) {g : ℝ → ℝ}
    (hg : Measurable g) (h4 : Integrable (fun y => g y ^ 4) μ) :
    ∫⁻ X, ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, g (X i)) ^ 4) ∂(Measure.pi fun _ : Fin n => μ) ≤
      ENNReal.ofReal (384 * (∫ y, g y ^ 4 ∂μ) / (n : ℝ) ^ 2 + 8 * (∫ y, g y ∂μ) ^ 4) := by
  obtain ⟨h1, -, -, hj⟩ := jensen4 hg h4
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  set δ := ∫ y, g y ∂μ
  set κ := ∫ y, g y ^ 4 ∂μ
  have hc4 : ∀ y, (g y - δ) ^ 4 ≤ 8 * g y ^ 4 + 8 * δ ^ 4 := fun y => by
    have := four_add (g y) (-δ)
    rw [sub_eq_add_neg]; simpa [(by decide : Even 4).neg_pow] using this
  have hi : Integrable (fun y => 8 * g y ^ 4 + 8 * δ ^ 4) μ := (h4.const_mul 8).add (integrable_const _)
  have h4' : Integrable (fun y => (g y - δ) ^ 4) μ := by
    refine hi.mono' (by fun_prop) (ae_of_all _ fun y => ?_)
    rw [Real.norm_of_nonneg (by positivity)]; exact hc4 y
  have h0 : ∫ y, (g y - δ) ∂μ = 0 := by
    rw [integral_sub h1 (integrable_const _)]; simp [δ]
  obtain ⟨j1, -, -, j2⟩ := fourth_sum (n := n) (by fun_prop : Measurable fun y => g y - δ) h4' h0
    Finset.univ
  have hκ' : ∫ y, (g y - δ) ^ 4 ∂μ ≤ 16 * κ := by
    calc _ ≤ ∫ y, (8 * g y ^ 4 + 8 * δ ^ 4) ∂μ := integral_mono h4' hi hc4
      _ = 8 * κ + 8 * δ ^ 4 := by
          rw [integral_add (h4.const_mul 8) (integrable_const _), integral_const_mul]; simp [κ]
      _ ≤ _ := by linarith
  have hsplit : ∀ X : Fin n → ℝ, ((n : ℝ)⁻¹ * ∑ i, g (X i)) ^ 4 ≤
      8 * (n : ℝ)⁻¹ ^ 4 * (∑ i, (g (X i) - δ)) ^ 4 + 8 * δ ^ 4 := by
    intro X
    have : (n : ℝ)⁻¹ * ∑ i, g (X i) = (n : ℝ)⁻¹ * ∑ i, (g (X i) - δ) + δ := by
      rw [Finset.sum_sub_distrib]; simp; field_simp; ring
    rw [this]
    refine (four_add _ _).trans_eq (by ring)
  have hI : Integrable (fun X : Fin n → ℝ => 8 * (n : ℝ)⁻¹ ^ 4 * (∑ i, (g (X i) - δ)) ^ 4 +
      8 * δ ^ 4) (.pi fun _ => μ) := (j1.const_mul _).add (integrable_const _)
  refine (lintegral_mono fun X => ENNReal.ofReal_le_ofReal (hsplit X)).trans ?_
  rw [← ofReal_integral_eq_lintegral_ofReal hI (ae_of_all _ fun X => by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [integral_add (j1.const_mul _) (integrable_const _), integral_const_mul]
  simp only [integral_const, probReal_univ, smul_eq_mul, one_mul, Finset.card_univ,
    Fintype.card_fin] at j2 ⊢
  have : 8 * (n : ℝ)⁻¹ ^ 4 * ∫ X, (∑ i, (g (X i) - δ)) ^ 4 ∂(Measure.pi fun _ : Fin n => μ) ≤
      8 * (n : ℝ)⁻¹ ^ 4 * (3 * (n : ℝ) ^ 2 * (16 * κ)) := by
    gcongr; exact j2.trans (by gcongr)
  have e : 8 * (n : ℝ)⁻¹ ^ 4 * (3 * (n : ℝ) ^ 2 * (16 * κ)) = 384 * κ / (n : ℝ) ^ 2 := by
    field_simp; ring
  linarith

/-! ### Perturbations of the Gaussian -/

/-- The density `φ (1 + ε g)`. -/
def pert (g : ℝ → ℝ) (ε : ℝ) (x : ℝ) : ℝ := phi x * (1 + ε * g x)

/-- A bounded direction `g` with `∫ g φ = 0`. -/
structure Dir (g : ℝ → ℝ) (B : ℝ) : Prop where
  measurable : Measurable g
  bound : ∀ x, |g x| ≤ B
  mean : ∫ x, g x ∂law phi = 0

variable {g : ℝ → ℝ} {B ε : ℝ}

theorem prob_phi : IsProbabilityMeasure (law phi) := isDensity_phi.isProb

theorem Dir.nonneg (h : Dir g B) : 0 ≤ B := (abs_nonneg _).trans (h.bound 0)

theorem Dir.mul_le (h : Dir g B) (hε : |ε| * B ≤ 1 / 2) (x : ℝ) : |ε * g x| ≤ 1 / 2 := by
  rw [abs_mul]; exact (mul_le_mul_of_nonneg_left (h.bound x) (abs_nonneg _)).trans hε

theorem Dir.integrable_mul (h : Dir g B) {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {k : ℝ → E} {μ : Measure ℝ} (hk : Integrable k μ) : Integrable (fun x => g x • k x) μ := by
  refine (hk.norm.const_mul B).mono' (h.measurable.aestronglyMeasurable.smul hk.aestronglyMeasurable)
    (ae_of_all _ fun x => ?_)
  rw [norm_smul]; exact mul_le_mul_of_nonneg_right (h.bound x) (norm_nonneg _)

theorem measurable_phi : Measurable phi := isDensity_phi.measurable

theorem Dir.isDensity (h : Dir g B) (hε : |ε| * B ≤ 1 / 2) : IsDensity (pert g ε) := by
  have hgm := h.measurable
  have hpm := measurable_phi
  have := prob_phi
  refine ⟨by unfold pert; fun_prop, fun x => ?_, ?_⟩
  · have := (abs_le.1 (h.mul_le hε x)).1
    exact mul_nonneg (phi_pos x).le (by linarith)
  · have h1 : ∫ x, pert g ε x = ∫ x, (1 + ε * g x) ∂law phi := by
      rw [integral_law isDensity_phi]; rfl
    have hgi : Integrable g (law phi) := by
      simpa using h.integrable_mul (integrable_const (1 : ℝ) (μ := law phi))
    rw [h1, integral_add (integrable_const _) (hgi.const_mul ε), integral_const_mul, h.mean]
    simp

theorem Dir.integral (h : Dir g B) (hε : |ε| * B ≤ 1 / 2) {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {k : ℝ → E} (hk : Integrable k (law phi)) :
    Integrable k (law (pert g ε)) ∧
    ∫ y, k y ∂law (pert g ε) = ∫ y, k y ∂law phi + ε • ∫ y, g y • k y ∂law phi := by
  have h2 := (h.integrable_mul hk).smul ε
  have e : ∀ y, pert g ε y • k y = phi y • (k y + ε • g y • k y) := fun y => by
    rw [pert, mul_smul, add_smul, one_smul, mul_smul]
  constructor
  · rw [integrable_law_iff (h.isDensity hε)]
    simp_rw [e]
    exact (integrable_law_iff isDensity_phi _).1 (hk.add h2)
  · rw [integral_law (h.isDensity hε)]
    simp_rw [e]
    have h3 : Integrable (fun y => ε • g y • k y) (law phi) := h2
    rw [← integral_law isDensity_phi (fun y => k y + ε • g y • k y), integral_add hk h3,
      integral_smul]

/-- The constant in the fourth-moment bound. -/
def C4 (β B : ℝ) : ℝ := 4 * (768 + 8 * (β ^ 2 * B ^ 2) ^ 2)

theorem C4_pos (β B : ℝ) : 0 < C4 β B := by unfold C4; positivity

theorem fourth_pert_real (h : Dir g B) {β : ℝ} (hn : 0 < n) (hε : |β / √n| * B ≤ 1 / 2)
    {r : ℝ → ℝ} (hr : Measurable r) (h4 : Integrable (fun y => r y ^ 4) (law phi))
    (h0 : ∫ y, r y ∂law phi = 0) :
    ∫⁻ X, ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, r (X i)) ^ 4) ∂sample (pert g (β / √n)) n ≤
      ENNReal.ofReal (C4 β B / 4 * (∫ y, r y ^ 4 ∂law phi) / (n : ℝ) ^ 2) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hpp := prob_phi
  set ε := β / √n with hεd
  have hf := h.isDensity hε
  have := hf.isProb
  obtain ⟨hr1, hr2, -, -⟩ := jensen4 hr h4
  obtain ⟨i4, e4⟩ := h.integral hε h4
  obtain ⟨i1, e1⟩ := h.integral hε hr1
  have hκ0 : 0 ≤ ∫ y, r y ^ 4 ∂law phi := integral_nonneg fun y => by positivity
  set κ := ∫ y, r y ^ 4 ∂law phi
  refine (fourth_avg hn hr i4).trans (ENNReal.ofReal_le_ofReal ?_)
  have b1 : ∫ y, r y ^ 4 ∂law (pert g ε) ≤ 2 * κ := by
    have hb : |∫ y, g y • r y ^ 4 ∂law phi| ≤ B * κ := by
      refine (abs_integral_le_integral_abs).trans ?_
      rw [← integral_const_mul]
      refine integral_mono (h.integrable_mul h4).abs (h4.const_mul B) fun y => ?_
      simp only [smul_eq_mul]
      rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ r y ^ 4)]
      exact mul_le_mul_of_nonneg_right (h.bound y) (by positivity)
    rw [e4, smul_eq_mul]
    have : ε * ∫ y, g y • r y ^ 4 ∂law phi ≤ 1 / 2 * κ := by
      calc _ ≤ |ε * ∫ y, g y • r y ^ 4 ∂law phi| := le_abs_self _
        _ = |ε| * |∫ y, g y • r y ^ 4 ∂law phi| := abs_mul _ _
        _ ≤ |ε| * (B * κ) := by gcongr
        _ = |ε| * B * κ := by ring
        _ ≤ _ := by gcongr
    linarith
  have b2 : (∫ y, r y ∂law (pert g ε)) ^ 4 ≤ (β ^ 2 * B ^ 2) ^ 2 * κ / (n : ℝ) ^ 2 := by
    rw [e1, h0, zero_add, smul_eq_mul, mul_pow]
    have hg4 : ∀ y, g y ^ 4 ≤ B ^ 4 := fun y => by
      rw [← (by decide : Even 4).pow_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (h.bound y) 4
    have h5 : Integrable (fun y => (g y • r y) ^ 4) (law phi) := by
      have : (fun y => (g y • r y) ^ 4) = fun y => g y ^ 4 * r y ^ 4 := by
        ext y; rw [smul_eq_mul, mul_pow]
      rw [this]
      have hgm := h.measurable
      refine (h4.const_mul (B ^ 4)).mono' (by fun_prop) (ae_of_all _ fun y => ?_)
      rw [Real.norm_of_nonneg (by positivity)]
      exact mul_le_mul_of_nonneg_right (hg4 y) (by positivity)
    have h6 := (jensen4 (by have := h.measurable; fun_prop) h5).2.2.2
    have h7 : ∫ y, (g y • r y) ^ 4 ∂law phi ≤ B ^ 4 * κ := by
      rw [← integral_const_mul]
      refine integral_mono h5 (h4.const_mul _) fun y => ?_
      simp only [smul_eq_mul, mul_pow]
      exact mul_le_mul_of_nonneg_right (hg4 y) (by positivity)
    have h8 : ε ^ 4 = (β ^ 2) ^ 2 / (n : ℝ) ^ 2 := by
      rw [hεd, div_pow]; congr 1
      · ring
      · rw [show 4 = 2 * 2 by norm_num, pow_mul, Real.sq_sqrt hn0.le]
    calc _ ≤ ε ^ 4 * (B ^ 4 * κ) := by gcongr; exact h6.trans h7
      _ = _ := by rw [h8]; ring
  calc _ ≤ 384 * (2 * κ) / (n : ℝ) ^ 2 + 8 * ((β ^ 2 * B ^ 2) ^ 2 * κ / (n : ℝ) ^ 2) := by gcongr
    _ = _ := by unfold C4; ring

/-- Fourth moment of a complex average whose terms are centred at the Gaussian. -/
theorem fourth_pert (h : Dir g B) {β : ℝ} (hn : 0 < n) (hε : |β / √n| * B ≤ 1 / 2)
    {r : ℝ → ℂ} (hr : Measurable r) (h4 : Integrable (fun y => ‖r y‖ ^ 4) (law phi))
    (h0 : ∫ y, r y ∂law phi = 0) :
    ∫⁻ X, ENNReal.ofReal (‖(n : ℂ)⁻¹ * ∑ i, r (X i)‖ ^ 4) ∂sample (pert g (β / √n)) n ≤
      ENNReal.ofReal (C4 β B * (∫ y, ‖r y‖ ^ 4 ∂law phi) / (n : ℝ) ^ 2) := by
  have hpp := prob_phi
  have hr1 : Integrable r (law phi) := by
    refine ((integrable_const (1 : ℝ)).add h4).mono' hr.aestronglyMeasurable (ae_of_all _ fun y => ?_)
    simpa using pow_dom ‖r y‖ 0 (i := 1) (j := 0) (by norm_num)
  have dr : ∀ z : ℂ, z.re ^ 4 ≤ ‖z‖ ^ 4 := fun z => by
    rw [← (by decide : Even 4).pow_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_re_le_norm z) 4
  have di : ∀ z : ℂ, z.im ^ 4 ≤ ‖z‖ ^ 4 := fun z => by
    rw [← (by decide : Even 4).pow_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_im_le_norm z) 4
  have i1 : Integrable (fun y => (r y).re ^ 4) (law phi) :=
    h4.mono' (by fun_prop) (ae_of_all _ fun y => by
      rw [Real.norm_of_nonneg (by positivity)]; exact dr _)
  have i2 : Integrable (fun y => (r y).im ^ 4) (law phi) :=
    h4.mono' (by fun_prop) (ae_of_all _ fun y => by
      rw [Real.norm_of_nonneg (by positivity)]; exact di _)
  have z1 : ∫ y, (r y).re ∂law phi = 0 := by
    have := integral_re hr1; simp only [RCLike.re_eq_complex_re] at this; rw [this, h0]; simp
  have z2 : ∫ y, (r y).im ∂law phi = 0 := by
    have := integral_im hr1; simp only [RCLike.im_eq_complex_im] at this; rw [this, h0]; simp
  have b1 := fourth_pert_real h hn hε (measurable_re.comp hr) i1 z1
  have b2 := fourth_pert_real h hn hε (measurable_im.comp hr) i2 z2
  have key : ∀ X : Fin n → ℝ, ENNReal.ofReal (‖(n : ℂ)⁻¹ * ∑ i, r (X i)‖ ^ 4) ≤
      2 * ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, (r (X i)).re) ^ 4) +
      2 * ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, (r (X i)).im) ^ 4) := by
    intro X
    have hc : (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) := by push_cast; rfl
    have hz : ‖(n : ℂ)⁻¹ * ∑ i, r (X i)‖ ^ 2 =
        ((n : ℝ)⁻¹ * ∑ i, (r (X i)).re) ^ 2 + ((n : ℝ)⁻¹ * ∑ i, (r (X i)).im) ^ 2 := by
      rw [← normSq_eq_norm_sq, normSq_apply, hc]; simp; ring
    have h2 : (2 : ℝ≥0∞) = ENNReal.ofReal 2 := by simp
    rw [h2, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_mul (by norm_num),
      ← ENNReal.ofReal_add (by positivity) (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [show 4 = 2 * 2 by norm_num, pow_mul, hz, pow_mul, pow_mul]
    nlinarith [sq_nonneg (((n : ℝ)⁻¹ * ∑ i, (r (X i)).re) ^ 2 - ((n : ℝ)⁻¹ * ∑ i, (r (X i)).im) ^ 2)]
  have hm : Measurable fun X : Fin n → ℝ =>
      2 * ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, (r (X i)).im) ^ 4) := by fun_prop
  refine (lintegral_mono key).trans ?_
  rw [lintegral_add_right _ hm, lintegral_const_mul' _ _ (by simp), lintegral_const_mul' _ _ (by simp)]
  have j1 : ∫ y, (r y).re ^ 4 ∂law phi ≤ ∫ y, ‖r y‖ ^ 4 ∂law phi := integral_mono i1 h4 fun y => dr _
  have j2 : ∫ y, (r y).im ^ 4 ∂law phi ≤ ∫ y, ‖r y‖ ^ 4 ∂law phi := integral_mono i2 h4 fun y => di _
  have hκ : 0 ≤ ∫ y, ‖r y‖ ^ 4 ∂law phi := integral_nonneg fun y => by positivity
  have hC := C4_pos β B
  set κ := ∫ y, ‖r y‖ ^ 4 ∂law phi
  calc _ ≤ 2 * ENNReal.ofReal (C4 β B / 4 * κ / (n : ℝ) ^ 2) +
        2 * ENNReal.ofReal (C4 β B / 4 * κ / (n : ℝ) ^ 2) := by
        gcongr
        · exact b1.trans (ENNReal.ofReal_le_ofReal (by gcongr; exact j1))
        · exact b2.trans (ENNReal.ofReal_le_ofReal (by gcongr; exact j2))
    _ = _ := by
        have h2 : (2 : ℝ≥0∞) = ENNReal.ofReal 2 := by simp
        rw [h2, ← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity)
          (by positivity)]
        congr 1; ring

end SquaredKernel
