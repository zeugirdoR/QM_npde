import SquaredKernel.Limit
import SquaredKernel.Det

/-! # The limit theorem for squared amplitudes -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {g : ℝ → ℝ} {B β : ℝ} {ρ : ℝ → ℝ → ℂ}

/-- A linear statistic `(1/n) ∑ ρ(x, X_i)`, centred at the Gaussian, with fourth moments. -/
structure LinK (ρ : ℝ → ℝ → ℂ) : Prop where
  meas : Measurable (Function.uncurry ρ)
  mean : ∀ x, ∫ y, ρ x y ∂law phi = 0
  int4 : ∀ x, Integrable (fun y => ‖ρ x y‖ ^ 4) (law phi)
  weight : Integrable fun x => √(∫ y, ‖ρ x y‖ ^ 4 ∂law phi)
  slice : ∀ y, MemLp (fun x => ρ x y) 2

/-- The linear statistic. -/
def avg (ρ : ℝ → ℝ → ℂ) {n : ℕ} (X : Fin n → ℝ) (x : ℝ) : ℂ := (n : ℂ)⁻¹ * ∑ i, ρ x (X i)

theorem LinK.meas_avg (h : LinK ρ) (n : ℕ) :
    Measurable (Function.uncurry fun (X : Fin n → ℝ) x => avg ρ X x) := by
  have h4 : ∀ i : Fin n, Measurable fun p : (Fin n → ℝ) × ℝ => ρ p.2 (p.1 i) := fun i =>
    h.meas.comp (measurable_snd.prodMk ((measurable_pi_apply i).comp measurable_fst))
  have h6 : Measurable fun p : (Fin n → ℝ) × ℝ => ∑ i, ρ p.2 (p.1 i) :=
    Finset.measurable_sum _ fun i _ => h4 i
  exact measurable_const.mul h6

theorem LinK.memLp_avg (h : LinK ρ) {n : ℕ} (X : Fin n → ℝ) : MemLp (avg ρ X) 2 :=
  (memLp_finsetSum _ fun i _ => h.slice (X i)).const_mul _

/-- The weight `(∫ |ρ(x,y)|⁴ φ(y) dy)^(1/2)`. -/
def wt (ρ : ℝ → ℝ → ℂ) (x : ℝ) : ℝ := √(∫ y, ‖ρ x y‖ ^ 4 ∂law phi)

theorem LinK.wint (h : LinK ρ) : Integrable (wt ρ) := h.weight

theorem wt_nonneg (ρ : ℝ → ℝ → ℂ) (x : ℝ) : 0 ≤ wt ρ x := Real.sqrt_nonneg _

theorem wt_sq (ρ : ℝ → ℝ → ℂ) (x : ℝ) : wt ρ x ^ 2 = ∫ y, ‖ρ x y‖ ^ 4 ∂law phi :=
  Real.sq_sqrt (integral_nonneg fun y => by positivity)

theorem LinK.fourth (h : LinK ρ) (hg : Dir g B) {n : ℕ} (hn : 0 < n)
    (hε : |β / √n| * B ≤ 1 / 2) (x : ℝ) :
    ∫⁻ X, ENNReal.ofReal (‖avg ρ X x‖ ^ 4) ∂sample (pert g (β / √n)) n ≤
      ENNReal.ofReal (C4 β B * wt ρ x ^ 2 / (n : ℝ) ^ 2) := by
  have hr : Measurable (ρ x) := h.meas.comp (measurable_const.prodMk measurable_id)
  rw [wt_sq]
  exact fourth_pert hg hn hε hr (h.int4 x) (h.mean x)

theorem ofReal_pow4_half (a : ℝ) (ha : 0 ≤ a) :
    ENNReal.ofReal (a ^ 2) ^ (1 / 2 : ℝ) = ENNReal.ofReal a := by
  rw [ENNReal.ofReal_rpow_of_nonneg (by positivity) (by norm_num), ← Real.sqrt_eq_rpow,
    Real.sqrt_sq ha]

theorem LinK.fourth_root (h : LinK ρ) (hg : Dir g B) {n : ℕ} (hn : 0 < n)
    (hε : |β / √n| * B ≤ 1 / 2) (x : ℝ) :
    (∫⁻ X, ENNReal.ofReal (‖avg ρ X x‖ ^ 2) ^ (2 : ℝ) ∂sample (pert g (β / √n)) n) ^ (1 / 2 : ℝ) ≤
      ENNReal.ofReal (√(C4 β B) * wt ρ x / n) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hC := C4_pos β B
  have hw := wt_nonneg ρ x
  have e : ∀ X : Fin n → ℝ, ENNReal.ofReal (‖avg ρ X x‖ ^ 2) ^ (2 : ℝ) =
      ENNReal.ofReal (‖avg ρ X x‖ ^ 4) := fun X => by
    rw [ENNReal.ofReal_rpow_of_nonneg (by positivity) (by norm_num), Real.rpow_two]; congr 1; ring
  simp_rw [e]
  have e2 : C4 β B * wt ρ x ^ 2 / (n : ℝ) ^ 2 = (√(C4 β B) * wt ρ x / n) ^ 2 := by
    rw [div_pow, mul_pow, Real.sq_sqrt hC.le]
  calc _ ≤ ENNReal.ofReal (C4 β B * wt ρ x ^ 2 / (n : ℝ) ^ 2) ^ (1 / 2 : ℝ) := by
        gcongr; exact h.fourth hg hn hε x
    _ = _ := by rw [e2, ofReal_pow4_half _ (by positivity)]

theorem lintegral_mul_le' {α : Type*} [MeasurableSpace α] (μ : Measure α) {F G : α → ℝ≥0∞}
    (hF : Measurable F) (hG : Measurable G) : ∫⁻ a, F a * G a ∂μ ≤
      (∫⁻ a, F a ^ (2 : ℝ) ∂μ) ^ (1 / 2 : ℝ) * (∫⁻ a, G a ^ (2 : ℝ) ∂μ) ^ (1 / 2 : ℝ) :=
  ENNReal.lintegral_mul_le_Lp_mul_Lq μ Real.HolderConjugate.two_two hF.aemeasurable hG.aemeasurable

/-- Minkowski's integral inequality, squared. -/
theorem minkowski {n : ℕ} (P : Measure (Fin n → ℝ)) [SFinite P] {F : (Fin n → ℝ) → ℝ → ℝ≥0∞}
    (hF : Measurable (Function.uncurry F)) : ∫⁻ X, (∫⁻ x, F X x) * (∫⁻ x, F X x) ∂P ≤
      (∫⁻ x, (∫⁻ X, F X x ^ (2 : ℝ) ∂P) ^ (1 / 2 : ℝ)) *
        (∫⁻ x, (∫⁻ X, F X x ^ (2 : ℝ) ∂P) ^ (1 / 2 : ℝ)) := by
  have m1 : ∀ X, Measurable (F X) := fun X => hF.comp (measurable_const.prodMk measurable_id)
  have m2 : ∀ x, Measurable fun X => F X x := fun x => hF.comp (measurable_id.prodMk measurable_const)
  have hF' : Measurable fun p : (Fin n → ℝ) × ℝ => F p.1 p.2 := hF
  have m3 : Measurable fun x => ∫⁻ X, F X x ^ (2 : ℝ) ∂P := by
    have : Measurable fun p : ℝ × (Fin n → ℝ) => F p.2 p.1 ^ (2 : ℝ) :=
      (hF'.comp measurable_swap).pow_const _
    exact this.lintegral_prod_right'
  have mr : Measurable fun x => (∫⁻ X, F X x ^ (2 : ℝ) ∂P) ^ (1 / 2 : ℝ) := m3.pow_const _
  have e1 : ∀ X, (∫⁻ x, F X x) * (∫⁻ x, F X x) = ∫⁻ x, ∫⁻ x', F X x * F X x' := by
    intro X
    rw [← lintegral_mul_const _ (m1 X)]
    exact lintegral_congr fun x => (lintegral_const_mul _ (m1 X)).symm
  simp_rw [e1]
  have m4 : Measurable fun p : (Fin n → ℝ) × ℝ => ∫⁻ x', F p.1 p.2 * F p.1 x' := by
    have : Measurable fun q : ((Fin n → ℝ) × ℝ) × ℝ => F q.1.1 q.1.2 * F q.1.1 q.2 :=
      (hF'.comp measurable_fst).mul (hF'.comp ((measurable_fst.comp measurable_fst).prodMk
        measurable_snd))
    exact this.lintegral_prod_right'
  rw [lintegral_lintegral_swap m4.aemeasurable, ← lintegral_mul_const _ mr]
  refine lintegral_mono fun x => ?_
  have m5 : Measurable fun p : (Fin n → ℝ) × ℝ => F p.1 x * F p.1 p.2 :=
    ((m2 x).comp measurable_fst).mul hF'
  rw [lintegral_lintegral_swap m5.aemeasurable, ← lintegral_const_mul _ mr]
  exact lintegral_mono fun x' => lintegral_mul_le' P (m2 x) (m2 x')

/-- `E‖(1/n)∑ρ‖⁴ = O(1/n²)`. -/
theorem LinK.nsq_sq (h : LinK ρ) (hg : Dir g B) {n : ℕ} (hn : 0 < n)
    (hε : |β / √n| * B ≤ 1 / 2) :
    ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (nsq (avg ρ X) ^ 2) ∂sample (pert g (β / √n)) n ≤
      ENNReal.ofReal (C4 β B * (∫ x, wt ρ x) ^ 2 / (n : ℝ) ^ 2) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hC := C4_pos β B
  have hP := isProb_sample (n := n) (hg.isDensity hε)
  have hm := h.meas_avg n
  have hm' : Measurable (Function.uncurry fun (X : Fin n → ℝ) x =>
      ENNReal.ofReal (‖avg ρ X x‖ ^ 2)) := by
    have : Measurable fun p : (Fin n → ℝ) × ℝ => avg ρ p.1 p.2 := hm
    simp only [Function.uncurry_def]; fun_prop
  have hI0 : 0 ≤ ∫ x, wt ρ x := integral_nonneg fun x => wt_nonneg ρ x
  have e : ∀ X : Fin n → ℝ, ENNReal.ofReal (nsq (avg ρ X) ^ 2) =
      (∫⁻ x, ENNReal.ofReal (‖avg ρ X x‖ ^ 2)) * ∫⁻ x, ENNReal.ofReal (‖avg ρ X x‖ ^ 2) := by
    intro X
    rw [lintegral_nsq (h.memLp_avg X), ← ENNReal.ofReal_mul (nsq_nonneg _), sq]
  simp_rw [e]
  refine (minkowski _ hm').trans ?_
  have hb : ∫⁻ x, (∫⁻ X, ENNReal.ofReal (‖avg ρ X x‖ ^ 2) ^ (2 : ℝ)
      ∂sample (pert g (β / √n)) n) ^ (1 / 2 : ℝ) ≤ ENNReal.ofReal (√(C4 β B) * (∫ x, wt ρ x) / n) := by
    calc _ ≤ ∫⁻ x, ENNReal.ofReal (√(C4 β B) / n * wt ρ x) := by
          refine lintegral_mono fun x => (h.fourth_root hg hn hε x).trans_eq ?_
          congr 1; ring
      _ = _ := by
          rw [← ofReal_integral_eq_lintegral_ofReal (h.wint.const_mul _)
            (ae_of_all _ fun x => mul_nonneg (by positivity) (wt_nonneg ρ x)), integral_const_mul]
          congr 1; ring
  calc _ ≤ ENNReal.ofReal (√(C4 β B) * (∫ x, wt ρ x) / n) *
        ENNReal.ofReal (√(C4 β B) * (∫ x, wt ρ x) / n) := by gcongr <;> exact hb
    _ = _ := by
        rw [← ENNReal.ofReal_mul (by positivity)]; congr 1
        have := Real.mul_self_sqrt hC.le
        rw [div_mul_div_comm, mul_mul_mul_comm, this]; ring

theorem tendsto_ofReal_div (c : ℝ) :
    Tendsto (fun n : ℕ => ENNReal.ofReal (c / n)) atTop (𝓝 0) := by
  have := (ENNReal.continuous_ofReal.tendsto _).comp (tendsto_const_div_atTop_nhds_zero_nat c)
  simpa [Function.comp_def] using this

theorem natCast_mul_ofReal {n : ℕ} (hn : 0 < n) (c : ℝ) :
    (n : ℝ≥0∞) * ENNReal.ofReal (c / (n : ℝ) ^ 2) = ENNReal.ofReal (c / n) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hn0.le]; congr 1; field_simp

theorem LinK.nsq_sq_limit (h : LinK ρ) (hg : Dir g B) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (nsq (avg ρ X) ^ 2)
      ∂sample (pert g (β / √n)) n) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_ofReal_div (C4 β B * (∫ x, wt ρ x) ^ 2)) (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_small_eps β B] with n hn
  rw [← natCast_mul_ofReal hn.1]
  gcongr
  exact h.nsq_sq hg hn.1 hn.2

/-- The remainder of the linearized modulus is negligible. -/
theorem LinK.modRem_limit (h : LinK ρ) (hg : Dir g B) {m : ℝ → ℂ} (hm : Measurable m)
    (hm0 : ∀ x, m x ≠ 0) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * S2 (sample (pert g (β / √n)) n)
      fun X x => modRem (m x) (avg ρ X x)) atTop (𝓝 0) := by
  have hC := C4_pos β B
  have mM : ∀ n : ℕ, Measurable fun p : (Fin n → ℝ) × ℝ =>
      ENNReal.ofReal (modRem (m p.2) (avg ρ p.1 p.2) ^ 2) := by
    intro n
    have h1 : Measurable fun p : (Fin n → ℝ) × ℝ => avg ρ p.1 p.2 := h.meas_avg n
    have h2 := continuous_conj.measurable
    unfold modRem; fun_prop
  set F : ℕ → ℝ → ℝ≥0∞ := fun n x => (n : ℝ≥0∞) *
    ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (modRem (m x) (avg ρ X x) ^ 2) ∂sample (pert g (β / √n)) n
  have key : Tendsto (fun n => ∫⁻ x, F n x) atTop (𝓝 (∫⁻ _ : ℝ, 0)) := by
    refine tendsto_lintegral_filter_of_dominated_convergence
      (fun x => ENNReal.ofReal (4 * √(C4 β B) * wt ρ x)) ?_ ?_ ?_ (ae_of_all _ fun x => ?_)
    · filter_upwards [eventually_small_eps β B] with n hn
      have hP := isProb_sample (n := n) (hg.isDensity hn.2)
      have : Measurable fun x => ∫⁻ X : Fin n → ℝ,
          ENNReal.ofReal (modRem (m x) (avg ρ X x) ^ 2) ∂sample (pert g (β / √n)) n :=
        ((mM n).comp measurable_swap).lintegral_prod_right'
      exact this.const_mul _
    · filter_upwards [eventually_small_eps β B] with n hn
      obtain ⟨hn, hε⟩ := hn
      have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
      have hP := isProb_sample (n := n) (hg.isDensity hε)
      refine ae_of_all _ fun x => ?_
      have hw := wt_nonneg ρ x
      have mx : Measurable fun X : Fin n → ℝ => avg ρ X x :=
        (h.meas_avg n).comp (measurable_id.prodMk measurable_const)
      calc F n x ≤ (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ, ENNReal.ofReal 4 *
            (ENNReal.ofReal (‖avg ρ X x‖ ^ 2) * 1) ∂sample (pert g (β / √n)) n := by
            refine mul_le_mul_right (lintegral_mono fun X => ?_) _
            obtain ⟨b0, b1, -⟩ := modRem_bounds (hm0 x) (avg ρ X x)
            rw [mul_one, ← ENNReal.ofReal_mul (by norm_num)]
            refine ENNReal.ofReal_le_ofReal ?_
            have := pow_le_pow_left₀ b0 b1 2; nlinarith
        _ ≤ (n : ℝ≥0∞) * (ENNReal.ofReal 4 * ENNReal.ofReal (√(C4 β B) * wt ρ x / n)) := by
            rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
            gcongr
            refine (lintegral_mul_le' _ (by fun_prop) measurable_const).trans ?_
            simp only [ENNReal.one_rpow, lintegral_const, measure_univ, mul_one]
            exact h.fourth_root hg hn hε x
        _ = _ := by
            rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_natCast,
              ← ENNReal.ofReal_mul hn0.le]
            congr 1; field_simp
    · rw [← ofReal_integral_eq_lintegral_ofReal (h.wint.const_mul _)
        (ae_of_all _ fun x => mul_nonneg (by positivity) (wt_nonneg ρ x))]
      exact ENNReal.ofReal_ne_top
    · refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
        (tendsto_ofReal_div (C4 β B * wt ρ x ^ 2 / (4 * ‖m x‖ ^ 2)))
        (Eventually.of_forall fun _ => bot_le) ?_
      filter_upwards [eventually_small_eps β B] with n hn
      obtain ⟨hn, hε⟩ := hn
      have hx : 0 < ‖m x‖ := norm_pos_iff.2 (hm0 x)
      calc F n x ≤ (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ, ENNReal.ofReal (1 / (4 * ‖m x‖ ^ 2)) *
            ENNReal.ofReal (‖avg ρ X x‖ ^ 4) ∂sample (pert g (β / √n)) n := by
            refine mul_le_mul_right (lintegral_mono fun X => ?_) _
            obtain ⟨b0, -, b2⟩ := modRem_bounds (hm0 x) (avg ρ X x)
            rw [← ENNReal.ofReal_mul (by positivity)]
            refine ENNReal.ofReal_le_ofReal ((pow_le_pow_left₀ b0 b2 2).trans_eq ?_)
            field_simp; norm_num
        _ ≤ (n : ℝ≥0∞) * (ENNReal.ofReal (1 / (4 * ‖m x‖ ^ 2)) *
              ENNReal.ofReal (C4 β B * wt ρ x ^ 2 / (n : ℝ) ^ 2)) := by
            rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
            gcongr
            exact h.fourth hg hn hε x
        _ = _ := by
            rw [← ENNReal.ofReal_mul (by positivity), ← natCast_mul_ofReal hn]
            congr 2; field_simp
  rw [lintegral_zero] at key
  refine key.congr' ?_
  filter_upwards [eventually_small_eps β B] with n hn
  have hP := isProb_sample (n := n) (hg.isDensity hn.2)
  have : Measurable fun x => ∫⁻ X : Fin n → ℝ,
      ENNReal.ofReal (modRem (m x) (avg ρ X x) ^ 2) ∂sample (pert g (β / √n)) n :=
    ((mM n).comp measurable_swap).lintegral_prod_right'
  rw [S2, lintegral_lintegral_swap (mM n).aemeasurable, ← lintegral_const_mul _ this]

/-! ### The influence function -/

/-- `m` is an amplitude of the Gaussian: `|m|²/‖m‖² = φ`. -/
structure Amp (m : ℝ → ℂ) : Prop where
  meas : Measurable m
  memLp : MemLp m 2
  pos : 0 < nsq m
  unit : ∀ x, ‖m x‖ ^ 2 / nsq m = phi x

theorem Amp.norm_eq {m : ℝ → ℂ} (h : Amp m) (x : ℝ) : ‖m x‖ = √(nsq m) * √(phi x) := by
  rw [← h.unit x, sqrt_sq_div _ h.pos.le]
  have := Real.sqrt_pos.2 h.pos
  field_simp

theorem Amp.ne {m : ℝ → ℂ} (h : Amp m) (x : ℝ) : m x ≠ 0 := by
  rw [← norm_pos_iff, h.norm_eq]
  exact mul_pos (Real.sqrt_pos.2 h.pos) (Real.sqrt_pos.2 (phi_pos x))

/-- `η(x,y) = Re(ρ/m) - ∫ φ Re(ρ/m)`. -/
def infl (ρ : ℝ → ℝ → ℂ) (m : ℝ → ℂ) (x y : ℝ) : ℝ :=
  (ρ x y / m x).re - ∫ x', (ρ x' y / m x').re ∂law phi

theorem abs_re_div_le (z w : ℂ) : |(z / w).re| ≤ ‖z‖ / ‖w‖ := by
  rw [← norm_div]; exact abs_re_le_norm _

theorem LinK.sq_int (h : LinK ρ) {m : ℝ → ℂ} (hm : Amp m) :
    Integrable (fun p : ℝ × ℝ => (ρ p.1 p.2 / m p.1).re ^ 2) ((law phi).prod (law phi)) := by
  have hP := prob_phi
  have hmm := hm.meas
  have hpm := measurable_phi
  have hr : Measurable fun p : ℝ × ℝ => ρ p.1 p.2 := h.meas
  have h2 : ∀ x, Integrable (fun y => ‖ρ x y‖ ^ 2) (law phi) ∧
      ∫ y, ‖ρ x y‖ ^ 2 ∂law phi ≤ wt ρ x := by
    intro x
    have hx : Measurable (ρ x) := h.meas.comp (measurable_const.prodMk measurable_id)
    obtain ⟨-, i2, j, -⟩ := jensen4 (g := fun y => ‖ρ x y‖) (by fun_prop) (h.int4 x)
    exact ⟨i2, Real.le_sqrt_of_sq_le j⟩
  have hm1 : Measurable fun p : ℝ × ℝ => (ρ p.1 p.2 / m p.1).re ^ 2 := by fun_prop
  rw [integrable_prod_iff hm1.aestronglyMeasurable]
  have hb : ∀ x y, (ρ x y / m x).re ^ 2 ≤ ‖ρ x y‖ ^ 2 / ‖m x‖ ^ 2 := fun x y => by
    rw [← div_pow, ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_re_div_le _ _) 2
  have hx1 : ∀ x, Integrable (fun y => (ρ x y / m x).re ^ 2) (law phi) := fun x => by
    refine ((h2 x).1.div_const (‖m x‖ ^ 2)).mono' (by
      have hx : Measurable (ρ x) := h.meas.comp (measurable_const.prodMk measurable_id)
      fun_prop) (ae_of_all _ fun y => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]; exact hb x y
  refine ⟨ae_of_all _ hx1, ?_⟩
  rw [integrable_law_iff isDensity_phi]
  have m3 : Measurable fun x => phi x • ∫ y, ‖(ρ x y / m x).re ^ 2‖ ∂law phi := by
    have : Measurable fun p : ℝ × ℝ => ‖(ρ p.1 p.2 / m p.1).re ^ 2‖ := hm1.norm
    exact hpm.smul (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).measurable
  refine (h.weight.const_mul (nsq m)⁻¹).mono' m3.aestronglyMeasurable (ae_of_all _ fun x => ?_)
  have hx0 : 0 < ‖m x‖ := norm_pos_iff.2 (hm.ne x)
  have hp := hm.pos
  have hin : ∫ y, ‖(ρ x y / m x).re ^ 2‖ ∂law phi ≤ wt ρ x / ‖m x‖ ^ 2 := by
    calc _ ≤ ∫ y, ‖ρ x y‖ ^ 2 / ‖m x‖ ^ 2 ∂law phi := by
          refine integral_mono (hx1 x).norm ((h2 x).1.div_const _) fun y => ?_
          simp only [Real.norm_of_nonneg (sq_nonneg _)]; exact hb x y
      _ = (∫ y, ‖ρ x y‖ ^ 2 ∂law phi) / ‖m x‖ ^ 2 := integral_div _ _
      _ ≤ _ := by gcongr; exact (h2 x).2
  have hin0 : 0 ≤ ∫ y, ‖(ρ x y / m x).re ^ 2‖ ∂law phi := integral_nonneg fun y => norm_nonneg _
  rw [smul_eq_mul, Real.norm_of_nonneg (mul_nonneg (phi_pos x).le hin0)]
  calc _ ≤ phi x * (wt ρ x / ‖m x‖ ^ 2) := by have := (phi_pos x).le; gcongr
    _ = (nsq m)⁻¹ * wt ρ x := by rw [← hm.unit x]; field_simp

theorem LinK.infl_ok (h : LinK ρ) {m : ℝ → ℂ} (hm : Amp m) : Infl (infl ρ m) := by
  have hP := prob_phi
  have hsq := h.sq_int hm
  have hmm := hm.meas
  have hr : Measurable fun p : ℝ × ℝ => ρ p.1 p.2 := h.meas
  have hw : Measurable fun p : ℝ × ℝ => (ρ p.1 p.2 / m p.1).re := by fun_prop
  have hw2 : MemLp (fun p : ℝ × ℝ => (ρ p.1 p.2 / m p.1).re) 2 ((law phi).prod (law phi)) :=
    (memLp_two_iff_integrable_sq hw.aestronglyMeasurable).2 hsq
  have hwi := hw2.integrable (by norm_num)
  have mc : Measurable fun y => ∫ x', (ρ x' y / m x').re ∂law phi := by
    have hr' : Measurable fun p : ℝ × ℝ => ρ p.2 p.1 := h.meas.comp measurable_swap
    have : Measurable fun p : ℝ × ℝ => (ρ p.2 p.1 / m p.2).re := by fun_prop
    exact (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).measurable
  have hrx : ∀ x, Integrable (ρ x) (law phi) := fun x => by
    have hx : Measurable (ρ x) := h.meas.comp (measurable_const.prodMk measurable_id)
    refine ((integrable_const (1 : ℝ)).add (h.int4 x)).mono' hx.aestronglyMeasurable
      (ae_of_all _ fun y => ?_)
    simpa using pow_dom ‖ρ x y‖ 0 (i := 1) (j := 0) (by norm_num)
  have hz : ∀ x, ∫ y, (ρ x y / m x).re ∂law phi = 0 := fun x => by
    have := integral_re ((hrx x).div_const (m x))
    simp only [RCLike.re_eq_complex_re] at this
    rw [this, integral_div, h.mean x]; simp
  have hc0 : ∫ y, (∫ x', (ρ x' y / m x').re ∂law phi) ∂law phi = 0 := by
    rw [← integral_integral_swap hwi]; simp [hz]
  have ic : Integrable (fun y => ∫ x', (ρ x' y / m x').re ∂law phi) (law phi) :=
    hwi.integral_prod_right
  refine ⟨hw.sub (mc.comp measurable_snd), fun x => ?_, ?_⟩
  · have i1 : Integrable (fun y => (ρ x y / m x).re) (law phi) := ((hrx x).div_const (m x)).re
    simp only [infl]
    rw [integral_sub i1 ic, hz, hc0, sub_zero]
  · have c2 : MemLp (fun p : ℝ × ℝ => ∫ x', (ρ x' p.2 / m x').re ∂law phi) 2
        ((law phi).prod (law phi)) := by
      have c1 : MemLp (fun y => ∫ x', (ρ x' y / m x').re ∂law phi) 2 (law phi) := by
        rw [memLp_two_iff_integrable_sq mc.aestronglyMeasurable]
        refine (hsq.integral_prod_right).mono' (mc.pow_const 2).aestronglyMeasurable ?_
        filter_upwards [hsq.prod_left_ae] with y hy
        rw [Real.norm_of_nonneg (sq_nonneg _)]
        have hyM : MemLp (fun x' => (ρ x' y / m x').re) 2 (law phi) := by
          have h1 : Measurable fun x' => ρ x' y := h.meas.comp (measurable_id.prodMk measurable_const)
          have h2 : Measurable fun x' => (ρ x' y / m x').re := by fun_prop
          rw [memLp_two_iff_integrable_sq h2.aestronglyMeasurable]
          exact hy
        have hv := variance_nonneg (fun x' => (ρ x' y / m x').re) (law phi)
        rw [variance_eq_sub hyM] at hv
        simpa using sub_nonneg.1 hv
      exact c1.comp_measurePreserving measurePreserving_snd
    exact (hw2.sub c2).integrable_sq

/-! ### The deterministic step -/

/-- The error of the linearization of `√p̂` for one sample. -/
theorem sample_expansion {m : ℝ → ℂ} (hm : Amp m) {a l : ℝ → ℂ} (ha : MemLp a 2) (hl : MemLp l 2) :
    ∫⁻ x, ENNReal.ofReal ((√(‖a x‖ ^ 2 / nsq a) - √(phi x) -
      √(phi x) * ((l x / m x).re - ∫ x', (l x' / m x').re ∂law phi)) ^ 2) ≤
      ENNReal.ofReal (2048 / nsq m ^ 2) * ENNReal.ofReal (nsq l ^ 2) +
      ENNReal.ofReal (1028 / nsq m) * (∫⁻ x, ENNReal.ofReal (‖a x - m x - l x‖ ^ 2)) +
      ENNReal.ofReal (4 / nsq m) * ∫⁻ x, ENNReal.ofReal (modRem (m x) (l x) ^ 2) := by
  have hμ := hm.pos
  set μ := nsq m with hμd
  have hM0 : 0 < √μ := Real.sqrt_pos.2 hμ
  set b : ℝ → ℝ := fun x => ‖m x‖
  set a' : ℝ → ℝ := fun x => ‖a x‖
  have hb : MemLp b 2 := hm.memLp.norm
  have ha' : MemLp a' 2 := ha.norm
  have hbn : ∫ x, b x ^ 2 = μ := rfl
  have han : ∫ x, a' x ^ 2 = nsq a := rfl
  have he : MemLp (fun x => a x - m x - l x) 2 := (ha.sub hm.memLp).sub hl
  set u : ℝ → ℝ := fun x => (l x * (starRingEnd ℂ) (m x)).re / ‖m x‖
  have hule : ∀ x, |u x| ≤ ‖l x‖ := fun x => by
    have h0 : 0 < ‖m x‖ := norm_pos_iff.2 (hm.ne x)
    simp only [u]
    rw [abs_div, abs_of_pos h0, div_le_iff₀ h0]
    refine (abs_re_le_norm _).trans_eq ?_
    rw [norm_mul, norm_conj]
  have hum : AEStronglyMeasurable u volume := by
    have h1 : AEStronglyMeasurable (fun x => (l x * (starRingEnd ℂ) (m x)).re) volume :=
      continuous_re.comp_aestronglyMeasurable (hl.aestronglyMeasurable.mul
        (continuous_conj.comp_aestronglyMeasurable hm.meas.aestronglyMeasurable))
    exact (h1.aemeasurable.div hm.meas.norm.aemeasurable).aestronglyMeasurable
  have hu : MemLp u 2 := hl.of_le hum (ae_of_all _ fun x => by
    rw [Real.norm_eq_abs]; exact hule x)
  have hd : MemLp (fun x => a' x - b x) 2 := ha'.sub hb
  -- identify the main term with `lin b u`
  have hur : ∀ x, u x = b x * (l x / m x).re := fun x => by
    have h0 : ‖m x‖ ≠ 0 := norm_ne_zero_iff.2 (hm.ne x)
    simp only [u, b]
    have : l x / m x = l x * (starRingEnd ℂ) (m x) * (((‖m x‖ ^ 2)⁻¹ : ℝ) : ℂ) := by
      rw [div_eq_mul_inv, inv_def, normSq_eq_norm_sq, mul_assoc]
    rw [this, re_mul_ofReal]; field_simp
  have hsφ : ∀ x, √(phi x) = b x / √μ := fun x => by
    rw [← hm.unit x, sqrt_sq_div _ hμ.le]
  have hint : ∫ x', (l x' / m x').re ∂law phi = (∫ y, b y * u y) / μ := by
    rw [integral_law isDensity_phi, ← integral_div]; congr 1; ext x
    rw [hur, ← hm.unit x, smul_eq_mul]; ring
  have hlin : ∀ x, √(phi x) * ((l x / m x).re - ∫ x', (l x' / m x').re ∂law phi) = lin b u x := by
    intro x
    rw [hint, hsφ, lin, hbn, hur x]
    have : √μ ^ 3 = μ * √μ := by rw [pow_succ, Real.sq_sqrt hμ.le]
    rw [this]; field_simp
  have hsa : ∀ x, √(‖a x‖ ^ 2 / nsq a) = a' x / √(nsq a) := fun x => sqrt_sq_div _ (nsq_nonneg a)
  -- the two remainders
  set r1 : ℝ → ℝ := fun x => a' x / √(nsq a) - b x / √μ - lin b (fun x => a' x - b x) x
  set r2 : ℝ → ℝ := lin b (fun x => (a' x - b x) - u x)
  have hdu : MemLp (fun x => (a' x - b x) - u x) 2 := hd.sub hu
  have hr2 : MemLp r2 2 := memLp_lin hb hdu
  have hr1 : MemLp r1 2 := by
    have := ((ha'.const_mul (√(nsq a))⁻¹).sub (hb.const_mul (√μ)⁻¹)).sub (memLp_lin hb hd)
    refine this.ae_eq (ae_of_all _ fun x => ?_)
    simp only [Pi.sub_apply, r1]; ring
  have hsplit : ∀ x, √(‖a x‖ ^ 2 / nsq a) - √(phi x) -
      √(phi x) * ((l x / m x).re - ∫ x', (l x' / m x').re ∂law phi) = r1 x + r2 x := by
    intro x
    rw [hlin, hsa, hsφ]
    have := lin_sub hb hd hu x
    simp only [r1, r2, ← this]; ring
  have hle : ∫⁻ x, ENNReal.ofReal ((r1 x + r2 x) ^ 2) ≤
      ENNReal.ofReal (2 * (∫ x, r1 x ^ 2) + 2 * ∫ x, r2 x ^ 2) := by
    have i1 : Integrable fun x => 2 * r1 x ^ 2 := (int_sq hr1).const_mul 2
    have i2 : Integrable fun x => 2 * r2 x ^ 2 := (int_sq hr2).const_mul 2
    have i3 : Integrable fun x => 2 * r1 x ^ 2 + 2 * r2 x ^ 2 := i1.add i2
    calc _ ≤ ∫⁻ x, ENNReal.ofReal (2 * r1 x ^ 2 + 2 * r2 x ^ 2) :=
          lintegral_mono fun x => ENNReal.ofReal_le_ofReal (by nlinarith [sq_nonneg (r1 x - r2 x)])
      _ = _ := by
          rw [← ofReal_integral_eq_lintegral_ofReal i3 (ae_of_all _ fun x => by positivity),
            integral_add i1 i2, integral_const_mul, integral_const_mul]
  simp_rw [hsplit]
  refine hle.trans ?_
  -- bounds
  have h1 := normalize_expansion ha' hb (fun x => norm_nonneg _) (fun x => norm_nonneg _)
    (by rw [hbn]; exact hμ)
  rw [hbn, han] at h1
  set E := nsq fun x => a x - m x - l x with hE
  set L := nsq l with hL
  have hE0 : 0 ≤ E := nsq_nonneg _
  have hL0 : 0 ≤ L := nsq_nonneg _
  set D := ∫ x, (a' x - b x) ^ 2 with hD
  have hD0 : 0 ≤ D := integral_nonneg fun x => sq_nonneg _
  have hDle : D ≤ 2 * L + 2 * E := by
    have i1 : Integrable fun x => 2 * ‖l x‖ ^ 2 := (SquaredKernel.sq_int hl).const_mul 2
    have i2 : Integrable fun x => 2 * ‖a x - m x - l x‖ ^ 2 := (SquaredKernel.sq_int he).const_mul 2
    calc D ≤ ∫ x, (2 * ‖l x‖ ^ 2 + 2 * ‖a x - m x - l x‖ ^ 2) := by
          refine integral_mono (int_sq hd) (i1.add i2) fun x => ?_
          have h3 : |a' x - b x| ≤ ‖l x‖ + ‖a x - m x - l x‖ := by
            refine (abs_norm_sub_norm_le (a x) (m x)).trans ?_
            have : ‖a x - m x‖ = ‖l x + (a x - m x - l x)‖ := by congr 1; ring
            exact this.trans_le (norm_add_le (l x) (a x - m x - l x))
          have h4 := pow_le_pow_left₀ (abs_nonneg _) h3 2
          rw [sq_abs] at h4
          simp only; nlinarith [sq_nonneg (‖l x‖ - ‖a x - m x - l x‖)]
      _ = _ := by rw [integral_add i1 i2, integral_const_mul, integral_const_mul]; rfl
  have hr1b : ∫ x, r1 x ^ 2 ≤ 1024 * L ^ 2 / μ ^ 2 + 256 * E / μ := by
    refine h1.trans ?_
    have t1 : 0 ≤ 1024 * L ^ 2 / μ ^ 2 := by positivity
    have t2 : 0 ≤ 256 * E / μ := by positivity
    rcases le_total E L with hc | hc
    · have : D ^ 2 ≤ 16 * L ^ 2 := by nlinarith
      have h5 : 64 * (D ^ 2 / μ ^ 2) ≤ 1024 * L ^ 2 / μ ^ 2 := by
        rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right (by linarith) (by positivity)
      have := mul_le_mul_of_nonneg_left (min_le_right (D / μ) (D ^ 2 / μ ^ 2))
        (by norm_num : (0 : ℝ) ≤ 64)
      linarith
    · have h5 : 64 * (D / μ) ≤ 256 * E / μ := by
        rw [← mul_div_assoc]; exact div_le_div_of_nonneg_right (by linarith) hμ.le
      have := mul_le_mul_of_nonneg_left (min_le_left (D / μ) (D ^ 2 / μ ^ 2))
        (by norm_num : (0 : ℝ) ≤ 64)
      linarith
  have hduq : ∀ x, |(a' x - b x) - u x - modRem (m x) (l x)| ≤ ‖a x - m x - l x‖ := by
    intro x
    have : (a' x - b x) - u x - modRem (m x) (l x) = ‖a x‖ - ‖m x + l x‖ := by
      simp only [a', b, u, modRem]; ring
    rw [this]
    refine (abs_norm_sub_norm_le (a x) (m x + l x)).trans_eq ?_
    congr 1; ring
  have hmr : MemLp (fun x => modRem (m x) (l x)) 2 := by
    have h2 : MemLp (fun x => ‖m x + l x‖ - ‖m x‖ - u x) 2 := ((hm.memLp.add hl).norm.sub hb).sub hu
    exact h2
  have hr2b : ∫ x, r2 x ^ 2 ≤ (2 * E + 2 * ∫ x, modRem (m x) (l x) ^ 2) / μ := by
    have h2 := integral_lin_le hb hdu (by rw [hbn]; exact hμ)
    rw [hbn] at h2
    refine h2.trans ?_
    gcongr
    have i1 : Integrable fun x => 2 * ‖a x - m x - l x‖ ^ 2 := (SquaredKernel.sq_int he).const_mul 2
    have i2 : Integrable fun x => 2 * modRem (m x) (l x) ^ 2 := (int_sq hmr).const_mul 2
    calc _ ≤ ∫ x, (2 * ‖a x - m x - l x‖ ^ 2 + 2 * modRem (m x) (l x) ^ 2) := by
          refine integral_mono (int_sq hdu) (i1.add i2) fun x => ?_
          have h4 := pow_le_pow_left₀ (abs_nonneg _) (hduq x) 2
          rw [sq_abs] at h4
          simp only
          nlinarith [sq_nonneg (((a' x - b x) - u x - modRem (m x) (l x)) - modRem (m x) (l x))]
      _ = _ := by rw [integral_add i1 i2, integral_const_mul, integral_const_mul]; rfl
  have hr0 : 0 ≤ ∫ x, modRem (m x) (l x) ^ 2 := integral_nonneg fun x => sq_nonneg _
  rw [lintegral_nsq he, ← ofReal_integral_eq_lintegral_ofReal (int_sq hmr)
    (ae_of_all _ fun x => sq_nonneg _), ← ENNReal.ofReal_mul (by positivity),
    ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_mul (by positivity),
    ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← ENNReal.ofReal_add (by positivity) (by positivity)]
  refine ENNReal.ofReal_le_ofReal ?_
  calc _ ≤ 2 * (1024 * L ^ 2 / μ ^ 2 + 256 * E / μ) +
        2 * ((2 * E + 2 * ∫ x, modRem (m x) (l x) ^ 2) / μ) := by gcongr
    _ ≤ 2048 / μ ^ 2 * L ^ 2 + 1028 / μ * E + 4 / μ * ∫ x, modRem (m x) (l x) ^ 2 := by
        have : 0 ≤ E / μ := by positivity
        have e1 : 2 * (1024 * L ^ 2 / μ ^ 2 + 256 * E / μ) +
          2 * ((2 * E + 2 * ∫ x, modRem (m x) (l x) ^ 2) / μ) = 2048 / μ ^ 2 * L ^ 2 +
          516 * (E / μ) + 4 / μ * ∫ x, modRem (m x) (l x) ^ 2 := by ring
        have e2 : 1028 / μ * E = 1028 * (E / μ) := by ring
        rw [e1, e2]; linarith

/-- The normalized square of an amplitude. -/
def sqEst {n : ℕ} (Θ : (Fin n → ℝ) → ℝ → ℂ) (X : Fin n → ℝ) (x : ℝ) : ℝ :=
  ‖Θ X x‖ ^ 2 / nsq (Θ X)

theorem measurable_sqEst {n : ℕ} {Θ : (Fin n → ℝ) → ℝ → ℂ} (h : Measurable (Function.uncurry Θ)) :
    Measurable (Function.uncurry (sqEst Θ)) := by
  have h' : Measurable fun p : (Fin n → ℝ) × ℝ => Θ p.1 p.2 := h
  have h1 : Measurable fun X => nsq (Θ X) := by
    have : Measurable fun p : (Fin n → ℝ) × ℝ => ‖Θ p.1 p.2‖ ^ 2 := by fun_prop
    exact (this.stronglyMeasurable.integral_prod_right' (ν := volume)).measurable
  exact (h'.norm.pow_const 2).div (h1.comp measurable_fst)

/-- **Limit theorem for squared amplitudes.** If `Θ = m + (1/n)∑ρ(·,X_i)` up to a negligible error,
then `n E‖√p̂ - √f_n‖²` converges to the value for the influence function `infl ρ m`. -/
theorem kernel_limit (h : LinK ρ) {m : ℝ → ℂ} (hm : Amp m) (hg : Dir g B)
    {Θ : ∀ n : ℕ, (Fin n → ℝ) → ℝ → ℂ} (hΘ : ∀ n, Measurable (Function.uncurry (Θ n)))
    (hΘ2 : ∀ᶠ n : ℕ in atTop, ∀ᵐ X ∂sample (pert g (β / √n)) n, MemLp (Θ n X) 2)
    (hE : Tendsto (fun n : ℕ => (n : ℝ≥0∞) * ∫⁻ X, (∫⁻ x, ENNReal.ofReal
      (‖Θ n X x - m x - avg ρ X x‖ ^ 2)) ∂sample (pert g (β / √n)) n) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (sqEst (Θ n)) (pert g (β / √n))) atTop
      (𝓝 (ENNReal.ofReal (limitRisk (infl ρ m) g β))) := by
  have hP := prob_phi
  refine limit_of_linearization (h.infl_ok hm) hg (fun n => measurable_sqEst (hΘ n)) ?_
  have hμ := hm.pos
  have c1 := ENNReal.Tendsto.const_mul (h.nsq_sq_limit (β := β) hg)
    (Or.inr (ENNReal.ofReal_ne_top (r := 2048 / nsq m ^ 2)))
  have c2 := ENNReal.Tendsto.const_mul hE (Or.inr (ENNReal.ofReal_ne_top (r := 1028 / nsq m)))
  have c3 := ENNReal.Tendsto.const_mul (h.modRem_limit (β := β) hg hm.meas hm.ne)
    (Or.inr (ENNReal.ofReal_ne_top (r := 4 / nsq m)))
  have hsum := (c1.add c2).add c3
  simp only [mul_zero, add_zero] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hsum
    (Eventually.of_forall fun _ => bot_le) (hΘ2.mono fun n hn2 => ?_)
  -- the centring of `infl` in the average
  have hw2 : MemLp (fun p : ℝ × ℝ => (ρ p.1 p.2 / m p.1).re) 2 ((law phi).prod (law phi)) := by
    have hr : Measurable fun p : ℝ × ℝ => ρ p.1 p.2 := h.meas
    have hmm := hm.meas
    exact (memLp_two_iff_integrable_sq (by fun_prop : Measurable _).aestronglyMeasurable).2 (h.sq_int hm)
  have hiy : ∀ y, Integrable (fun x => (ρ x y / m x).re) (law phi) := fun y => by
    have hs := h.slice y
    have hm1 : AEStronglyMeasurable (fun x => ρ x y / m x) (law phi) :=
      ((h.meas.comp (measurable_id.prodMk measurable_const)).div hm.meas).aestronglyMeasurable
    have : Integrable (fun x => ρ x y / m x) (law phi) := by
      rw [integrable_law_iff isDensity_phi]
      refine ((mul_int hs hm.memLp).const_mul (nsq m)⁻¹).mono' ?_ (ae_of_all _ fun x => ?_)
      · exact (measurable_phi.smul ((h.meas.comp (measurable_id.prodMk measurable_const)).div
          hm.meas)).aestronglyMeasurable
      · have h0 : 0 < ‖m x‖ := norm_pos_iff.2 (hm.ne x)
        rw [norm_smul, norm_div, Real.norm_of_nonneg (phi_pos x).le, ← hm.unit x]
        apply le_of_eq; field_simp
    exact this.re
  have hav : ∀ (X : Fin n → ℝ) x, (n : ℝ)⁻¹ * ∑ i, infl ρ m x (X i) =
      (avg ρ X x / m x).re - ∫ x', (avg ρ X x' / m x').re ∂law phi := by
    intro X x
    have e : ∀ x, (avg ρ X x / m x).re = (n : ℝ)⁻¹ * ∑ i, (ρ x (X i) / m x).re := fun x => by
      have hc : (n : ℂ)⁻¹ = (((n : ℝ)⁻¹ : ℝ) : ℂ) := by push_cast; rfl
      rw [avg, mul_div_assoc, Finset.sum_div, hc, re_ofReal_mul, re_sum]
    simp_rw [e, infl]
    rw [integral_const_mul, integral_finsetSum _ fun i _ => hiy (X i), Finset.sum_sub_distrib, mul_sub]
  simp_rw [hav]
  have m1 : Measurable fun X : Fin n → ℝ => ENNReal.ofReal (nsq (avg ρ X) ^ 2) := by
    have h1 : Measurable fun p : (Fin n → ℝ) × ℝ => avg ρ p.1 p.2 := h.meas_avg n
    have h2 : Measurable fun p : (Fin n → ℝ) × ℝ => ‖avg ρ p.1 p.2‖ ^ 2 := by fun_prop
    have h3 : Measurable fun X : Fin n → ℝ => nsq (avg ρ X) :=
      (h2.stronglyMeasurable.integral_prod_right' (ν := volume)).measurable
    fun_prop
  have m2 : Measurable fun X : Fin n → ℝ =>
      ∫⁻ x, ENNReal.ofReal (‖Θ n X x - m x - avg ρ X x‖ ^ 2) := by
    have h1 : Measurable fun p : (Fin n → ℝ) × ℝ => avg ρ p.1 p.2 := h.meas_avg n
    have h2 : Measurable fun p : (Fin n → ℝ) × ℝ => Θ n p.1 p.2 := hΘ n
    have h3 := hm.meas
    have h4 : Measurable fun p : (Fin n → ℝ) × ℝ =>
        ENNReal.ofReal (‖Θ n p.1 p.2 - m p.2 - avg ρ p.1 p.2‖ ^ 2) :=
      (((h2.sub (h3.comp measurable_snd)).sub h1).norm.pow_const 2).ennreal_ofReal
    exact h4.lintegral_prod_right'
  calc _ ≤ (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ, (ENNReal.ofReal (2048 / nsq m ^ 2) *
        ENNReal.ofReal (nsq (avg ρ X) ^ 2) + ENNReal.ofReal (1028 / nsq m) *
        (∫⁻ x, ENNReal.ofReal (‖Θ n X x - m x - avg ρ X x‖ ^ 2)) + ENNReal.ofReal (4 / nsq m) *
        ∫⁻ x, ENNReal.ofReal (modRem (m x) (avg ρ X x) ^ 2)) ∂sample (pert g (β / √n)) n := by
        refine mul_le_mul_right (lintegral_mono_ae ?_) _
        filter_upwards [hn2] with X hX
        exact sample_expansion hm hX (h.memLp_avg X)
    _ = _ := by
        have m3 : Measurable fun X : Fin n → ℝ => ENNReal.ofReal (2048 / nsq m ^ 2) *
            ENNReal.ofReal (nsq (avg ρ X) ^ 2) + ENNReal.ofReal (1028 / nsq m) *
            (∫⁻ x, ENNReal.ofReal (‖Θ n X x - m x - avg ρ X x‖ ^ 2)) :=
          (m1.const_mul _).add (m2.const_mul _)
        rw [lintegral_add_left m3, lintegral_add_left (m1.const_mul _), lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, S2]
        ring

end SquaredKernel
