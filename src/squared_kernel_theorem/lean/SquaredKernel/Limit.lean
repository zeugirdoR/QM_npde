import SquaredKernel.Fourth

/-! # A limit theorem for estimators that are linear in the observations to first order -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {g : ℝ → ℝ} {B β : ℝ}

/-- Expected integrated square of a random function. -/
def S2 {n : ℕ} (P : Measure (Fin n → ℝ)) (F : (Fin n → ℝ) → ℝ → ℝ) : ℝ≥0∞ :=
  ∫⁻ X, (∫⁻ x, ENNReal.ofReal (F X x ^ 2)) ∂P

theorem ofReal_sq_eq (a : ℝ) : ENNReal.ofReal (a ^ 2) = ‖a‖ₑ ^ (2 : ℝ) := by
  rw [← ofReal_norm, ENNReal.ofReal_rpow_of_nonneg (norm_nonneg _) (by norm_num)]
  congr 1; rw [Real.norm_eq_abs, Real.rpow_two, sq_abs]

theorem S2_tri {n : ℕ} {P : Measure (Fin n → ℝ)} [SFinite P] {F G : (Fin n → ℝ) → ℝ → ℝ}
    (hF : Measurable (Function.uncurry F)) (hG : Measurable (Function.uncurry G)) :
    S2 P (fun X x => F X x + G X x) ^ (1 / 2 : ℝ) ≤ S2 P F ^ (1 / 2 : ℝ) + S2 P G ^ (1 / 2 : ℝ) := by
  have e : ∀ H : (Fin n → ℝ) → ℝ → ℝ, Measurable (Function.uncurry H) →
      S2 P H = ∫⁻ p, ‖Function.uncurry H p‖ₑ ^ (2 : ℝ) ∂(P.prod volume) := by
    intro H hH
    rw [lintegral_prod _ (by fun_prop), S2]
    refine lintegral_congr fun X => lintegral_congr fun x => ?_
    rw [ofReal_sq_eq]; rfl
  have hFG : Measurable (Function.uncurry fun X x => F X x + G X x) := hF.add hG
  rw [e _ hF, e _ hG, e _ hFG]
  refine le_trans ?_ (ENNReal.lintegral_Lp_add_le (μ := P.prod volume)
    (f := fun p => ‖Function.uncurry F p‖ₑ) (g := fun p => ‖Function.uncurry G p‖ₑ)
    (by fun_prop) (by fun_prop) (by norm_num : (1 : ℝ) ≤ 2))
  gcongr with p
  exact enorm_add_le _ _

theorem eventually_small_eps (β B : ℝ) : ∀ᶠ n : ℕ in atTop, 0 < n ∧ |β / √n| * B ≤ 1 / 2 := by
  have h1 : Tendsto (fun n : ℕ => |β / √n| * B) atTop (𝓝 0) := by
    have h2 : Tendsto (fun n : ℕ => β / √(n : ℝ)) atTop (𝓝 0) :=
      (Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop (R := ℝ))).const_div_atTop β
    simpa using (h2.abs).mul_const B
  exact (eventually_gt_atTop 0).and (h1.eventually_le_const (by norm_num))

/-- A centred square-integrable influence function `η(x, y)`, normalized by `√φ(x)`. -/
structure Infl (η : ℝ → ℝ → ℝ) : Prop where
  meas : Measurable (Function.uncurry η)
  mean : ∀ x, ∫ y, η x y ∂law phi = 0
  sq : Integrable (fun p : ℝ × ℝ => η p.1 p.2 ^ 2) ((law phi).prod (law phi))

/-- The mean response of the linearized estimator to the direction `g`. -/
def resp (η : ℝ → ℝ → ℝ) (g : ℝ → ℝ) (x : ℝ) : ℝ := ∫ y, g y * η x y ∂law phi

/-- The limiting value of `n E‖√p̂ - √f_n‖²`: variance plus squared bias. -/
def limitRisk (η : ℝ → ℝ → ℝ) (g : ℝ → ℝ) (β : ℝ) : ℝ :=
  ∫ x, (∫ y, η x y ^ 2 ∂law phi) ∂law phi + β ^ 2 * ∫ x, (resp η g x - g x / 2) ^ 2 ∂law phi

theorem sqrt_phi_sq (x : ℝ) : √(phi x) ^ 2 = phi x := Real.sq_sqrt (phi_pos x).le

/-- The main term. -/
def mainTerm (η : ℝ → ℝ → ℝ) (g : ℝ → ℝ) (β : ℝ) {n : ℕ} (X : Fin n → ℝ) (x : ℝ) : ℝ :=
  √(phi x) * ((n : ℝ)⁻¹ * ∑ i, η x (X i) - β / (2 * √n) * g x)

theorem measurable_mainTerm {η : ℝ → ℝ → ℝ} (h : Infl η) (hg : Dir g B) (β : ℝ) (n : ℕ) :
    Measurable (Function.uncurry fun (X : Fin n → ℝ) x => mainTerm η g β X x) := by
  have h1 := h.meas
  have h2 := hg.measurable
  have h3 := measurable_phi
  have h4 : ∀ i : Fin n, Measurable fun p : (Fin n → ℝ) × ℝ => η p.2 (p.1 i) := fun i =>
    h1.comp (measurable_snd.prodMk ((measurable_pi_apply i).comp measurable_fst))
  unfold mainTerm Function.uncurry
  fun_prop

theorem main_limit {η : ℝ → ℝ → ℝ} (h : Infl η) (hg : Dir g B) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * S2 (sample (pert g (β / √n)) n) (mainTerm η g β)) atTop
      (𝓝 (ENNReal.ofReal (limitRisk η g β))) := by
  have hP := prob_phi
  have hgm := hg.measurable
  have hB := hg.nonneg
  have hηm := h.meas
  have hηx : ∀ x, Measurable (η x) := fun x => hηm.comp (measurable_const.prodMk measurable_id)
  have hae : ∀ᵐ x ∂law phi, Integrable (fun y => η x y ^ 2) (law phi) := h.sq.prod_right_ae
  set a : ℝ → ℝ := fun x => ∫ y, η x y ^ 2 ∂law phi with ha
  set b : ℝ → ℝ := fun x => ∫ y, g y • η x y ^ 2 ∂law phi with hb
  have ia : Integrable a (law phi) := h.sq.integral_prod_left
  have mb : AEStronglyMeasurable b (law phi) := by
    have : Measurable fun p : ℝ × ℝ => g p.2 • η p.1 p.2 ^ 2 := by
      have h1 : Measurable fun p : ℝ × ℝ => η p.1 p.2 := hηm
      fun_prop
    exact (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).aestronglyMeasurable
  have mT : AEStronglyMeasurable (resp η g) (law phi) := by
    have : Measurable fun p : ℝ × ℝ => g p.2 * η p.1 p.2 := by
      have h1 : Measurable fun p : ℝ × ℝ => η p.1 p.2 := hηm
      fun_prop
    exact (this.stronglyMeasurable.integral_prod_right' (ν := law phi)).aestronglyMeasurable
  have hb' : ∀ᵐ x ∂law phi, |b x| ≤ B * a x := by
    filter_upwards [hae] with x hx
    refine abs_integral_le_integral_abs.trans ?_
    rw [ha, ← integral_const_mul]
    refine integral_mono (hg.integrable_mul hx).abs (hx.const_mul B) fun y => ?_
    simp only [smul_eq_mul]
    rw [abs_mul, abs_of_nonneg (sq_nonneg (η x y))]
    exact mul_le_mul_of_nonneg_right (hg.bound y) (sq_nonneg _)
  have hT' : ∀ᵐ x ∂law phi, resp η g x ^ 2 ≤ B ^ 2 * a x := by
    filter_upwards [hae] with x hx
    have hm : MemLp (fun y => g y * η x y) 2 (law phi) := by
      rw [memLp_two_iff_integrable_sq (by have := hηx x; fun_prop)]
      refine (hx.const_mul (B ^ 2)).mono' (by have := hηx x; fun_prop) (ae_of_all _ fun y => ?_)
      rw [Real.norm_of_nonneg (sq_nonneg _), mul_pow]
      exact mul_le_mul_of_nonneg_right (by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hg.bound y) 2)
        (sq_nonneg _)
    have hv := variance_nonneg (fun y => g y * η x y) (law phi)
    rw [variance_eq_sub hm] at hv
    simp only [Pi.pow_apply] at hv
    refine (sub_nonneg.1 hv).trans ?_
    rw [ha, ← integral_const_mul]
    refine integral_mono hm.integrable_sq (hx.const_mul _) fun y => ?_
    simp only [mul_pow]
    exact mul_le_mul_of_nonneg_right (by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hg.bound y) 2)
        (sq_nonneg _)
  have ib : Integrable b (law phi) := (ia.const_mul B).mono' mb hb'
  have iT : Integrable (fun x => resp η g x ^ 2) (law phi) :=
    (ia.const_mul (B ^ 2)).mono' (mT.pow 2) (by
      filter_upwards [hT'] with x hx; rwa [Real.norm_of_nonneg (sq_nonneg _)])
  have mT2 : MemLp (resp η g) 2 (law phi) := (memLp_two_iff_integrable_sq mT).2 iT
  have mg2 : MemLp (fun x => g x / 2) 2 (law phi) := by
    refine MemLp.of_bound (by fun_prop) (B / 2) (ae_of_all _ fun x => ?_)
    rw [Real.norm_eq_abs, abs_div, abs_two]; have := hg.bound x; gcongr
  have ic : Integrable (fun x => (resp η g x - g x / 2) ^ 2) (law phi) :=
    (mT2.sub mg2).integrable_sq
  set H : ℕ → ℝ → ℝ := fun n x => a x + β / √n * b x - (β / √n) ^ 2 * resp η g x ^ 2 +
    β ^ 2 * (resp η g x - g x / 2) ^ 2
  -- the exact value for each large `n`
  have hex : ∀ᶠ n : ℕ in atTop, (n : ℝ≥0∞) * S2 (sample (pert g (β / √n)) n) (mainTerm η g β) =
      ENNReal.ofReal (∫ x, H n x ∂law phi) := by
    filter_upwards [eventually_small_eps β B] with n hn
    obtain ⟨hn, hε⟩ := hn
    have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
    have hs0 : 0 < √(n : ℝ) := Real.sqrt_pos.2 hn0
    set ε := β / √n with hεd
    have hf := hg.isDensity hε
    have := hf.isProb
    have hPn := isProb_sample (n := n) hf
    have hpt : ∀ᵐ x ∂law phi, (n : ℝ≥0∞) * ∫⁻ X, ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, η x (X i) -
        β / (2 * √n) * g x) ^ 2) ∂sample (pert g ε) n = ENNReal.ofReal (H n x) ∧ 0 ≤ H n x := by
      filter_upwards [hae] with x hx
      have m2 : MemLp (η x) 2 (law phi) :=
        (memLp_two_iff_integrable_sq (hηx x).aestronglyMeasurable).2 hx
      obtain ⟨j2, e2⟩ := hg.integral hε hx
      obtain ⟨j1, e1⟩ := hg.integral hε (m2.integrable (by norm_num))
      have m2' : MemLp (η x) 2 (law (pert g ε)) :=
        (memLp_two_iff_integrable_sq (hηx x).aestronglyMeasurable).2 j2
      obtain ⟨r1, r2⟩ := real_mean_sq (n := n) hn m2' (β / (2 * √n) * g x)
      have e1' : ∫ y, η x y ∂law (pert g ε) = ε * resp η g x := by
        rw [e1, h.mean x, zero_add, smul_eq_mul]; rfl
      have e2' : ∫ y, η x y ^ 2 ∂law (pert g ε) = a x + ε * b x := by rw [e2, smul_eq_mul]
      rw [e1', e2'] at r2
      have hval : (n : ℝ) * ∫ X, ((n : ℝ)⁻¹ * ∑ i, η x (X i) - β / (2 * √n) * g x) ^ 2
          ∂sample (pert g ε) n = H n x := by
        show (n : ℝ) * ∫ X, _ ∂(Measure.pi fun _ : Fin n => law (pert g ε)) = _
        rw [r2]
        have h1 : (n : ℝ) = √n ^ 2 := (Real.sq_sqrt hn0.le).symm
        have h2 : (ε * resp η g x - β / (2 * √n) * g x) ^ 2 =
            β ^ 2 * (resp η g x - g x / 2) ^ 2 / n := by
          rw [hεd]; nth_rw 3 [h1]; field_simp
        rw [h2]; simp only [H, ← hεd]; field_simp
      have hnn : 0 ≤ ∫ X, ((n : ℝ)⁻¹ * ∑ i, η x (X i) - β / (2 * √n) * g x) ^ 2
          ∂sample (pert g ε) n := integral_nonneg fun X => sq_nonneg _
      have r1' : Integrable (fun X : Fin n → ℝ => ((n : ℝ)⁻¹ * ∑ i, η x (X i) -
          β / (2 * √n) * g x) ^ 2) (sample (pert g ε) n) := r1
      refine ⟨?_, hval ▸ mul_nonneg hn0.le hnn⟩
      rw [← ofReal_integral_eq_lintegral_ofReal r1' (ae_of_all _ fun X => sq_nonneg _), ← hval,
        ENNReal.ofReal_mul hn0.le, ENNReal.ofReal_natCast]
    have iH : Integrable (H n) (law phi) :=
      ((ia.add (ib.const_mul _)).sub (iT.const_mul _)).add (ic.const_mul _)
    have hmm := measurable_mainTerm h hg β n
    have hmm2 : Measurable fun p : (Fin n → ℝ) × ℝ => ENNReal.ofReal (mainTerm η g β p.1 p.2 ^ 2) := by
      have : Measurable fun p : (Fin n → ℝ) × ℝ => mainTerm η g β p.1 p.2 := hmm
      fun_prop
    rw [S2, lintegral_lintegral_swap hmm2.aemeasurable,
      ofReal_integral_eq_lintegral_ofReal iH (hpt.mono fun x hx => hx.2)]
    have hstep : ∫⁻ x, ENNReal.ofReal (H n x) ∂law phi = ∫⁻ x, (n : ℝ≥0∞) *
        ∫⁻ X, ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, η x (X i) - β / (2 * √n) * g x) ^ 2)
          ∂sample (pert g ε) n ∂law phi :=
      lintegral_congr_ae (hpt.mono fun x hx => hx.1.symm)
    have hinm : Measurable fun x => ∫⁻ X, ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, η x (X i) -
        β / (2 * √n) * g x) ^ 2) ∂sample (pert g ε) n := by
      have h4 : ∀ i : Fin n, Measurable fun p : ℝ × (Fin n → ℝ) => η p.1 (p.2 i) := fun i =>
        hηm.comp (measurable_fst.prodMk ((measurable_pi_apply i).comp measurable_snd))
      have : Measurable fun p : ℝ × (Fin n → ℝ) => ENNReal.ofReal (((n : ℝ)⁻¹ *
        ∑ i, η p.1 (p.2 i) - β / (2 * √n) * g p.1) ^ 2) := by fun_prop
      exact this.lintegral_prod_right'
    rw [hstep, lintegral_const_mul _ hinm, lintegral_law isDensity_phi hinm]
    congr 1
    refine lintegral_congr fun x => ?_
    rw [← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine lintegral_congr fun X => ?_
    rw [← ENNReal.ofReal_mul (phi_pos x).le, mainTerm, mul_pow, sqrt_phi_sq]
  have hlim : Tendsto (fun n : ℕ => ∫ x, H n x ∂law phi) atTop (𝓝 (limitRisk η g β)) := by
    have hε0 : Tendsto (fun n : ℕ => β / √(n : ℝ)) atTop (𝓝 0) :=
      (Real.tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop (R := ℝ))).const_div_atTop β
    have hv : ∀ n : ℕ, ∫ x, H n x ∂law phi = ∫ x, a x ∂law phi + β / √n * ∫ x, b x ∂law phi -
        (β / √n) ^ 2 * ∫ x, resp η g x ^ 2 ∂law phi +
        β ^ 2 * ∫ x, (resp η g x - g x / 2) ^ 2 ∂law phi := by
      intro n
      have k1 : Integrable (fun x => a x + β / √n * b x) (law phi) := ia.add (ib.const_mul _)
      have k2 : Integrable (fun x => a x + β / √n * b x - (β / √n) ^ 2 * resp η g x ^ 2) (law phi) :=
        k1.sub (iT.const_mul _)
      rw [integral_add k2 (ic.const_mul _), integral_sub k1 (iT.const_mul _),
        integral_add ia (ib.const_mul _), integral_const_mul, integral_const_mul, integral_const_mul]
    simp_rw [hv]
    have := (((hε0.mul_const (∫ x, b x ∂law phi)).const_add (∫ x, a x ∂law phi)).sub
      ((hε0.pow 2).mul_const (∫ x, resp η g x ^ 2 ∂law phi))).add_const
      (β ^ 2 * ∫ x, (resp η g x - g x / 2) ^ 2 ∂law phi)
    simpa [limitRisk, ha] using this
  exact ((ENNReal.continuous_ofReal.tendsto _).comp hlim).congr'
    (hex.mono fun n hn => hn.symm)

/-- `√f_n` is `√φ(1 + βg/(2√n))` up to a negligible error. -/
theorem sqrt_pert_error (hg : Dir g B) {n : ℕ} (hn : 0 < n) (hε : |β / √n| * B ≤ 1 / 2) (x : ℝ) :
    (√(phi x) + √(phi x) * (β / (2 * √n) * g x) - √(pert g (β / √n) x)) ^ 2 ≤
      phi x * ((β ^ 2 * B ^ 2) ^ 2 / (n : ℝ) ^ 2) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  set t := β / √n * g x with ht
  have hb := abs_le.1 (hg.mul_le hε x)
  have h1 : β / (2 * √n) * g x = t / 2 := by rw [ht]; ring
  have h2 : √(pert g (β / √n) x) = √(phi x) * √(1 + t) := by
    rw [pert, Real.sqrt_mul (phi_pos x).le]
  rw [h1, h2]
  have h3 : √(phi x) + √(phi x) * (t / 2) - √(phi x) * √(1 + t) =
      √(phi x) * (1 + t / 2 - √(1 + t)) := by ring
  rw [h3, mul_pow, sqrt_phi_sq]
  have hs := Real.sq_sqrt (by linarith [hb.1] : 0 ≤ 1 + t)
  have hs0 := Real.sqrt_nonneg (1 + t)
  have h4 : 0 ≤ 1 + t / 2 - √(1 + t) := by
    have : √(1 + t) ≤ 1 + t / 2 := Real.sqrt_le_iff.2 ⟨by linarith [hb.1], by nlinarith [sq_nonneg t]⟩
    linarith
  have h5 : 1 + t / 2 - √(1 + t) ≤ t ^ 2 := by nlinarith [sq_nonneg t, hb.1]
  have h6 : t ^ 2 ≤ β ^ 2 * B ^ 2 / n := by
    rw [ht, mul_pow, div_pow, Real.sq_sqrt hn0.le]
    have : g x ^ 2 ≤ B ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hg.bound x) 2
    calc _ ≤ β ^ 2 / n * B ^ 2 := by gcongr
      _ = _ := by ring
  refine mul_le_mul_of_nonneg_left ?_ (phi_pos x).le
  rw [← div_pow]
  exact pow_le_pow_left₀ h4 (h5.trans h6) 2

theorem lintegral_phi : ∫⁻ x, ENNReal.ofReal (phi x) = 1 := by
  rw [← ofReal_integral_eq_lintegral_ofReal isDensity_phi.integrable
    (ae_of_all _ fun x => (phi_pos x).le), isDensity_phi.integral_eq_one, ENNReal.ofReal_one]

/-- **Limit theorem.** If `√p̂ - √φ` is an average of `√φ(x) η(x, X_i)` up to a negligible error,
then `n E‖√p̂ - √f_n‖²` converges to variance plus squared bias. -/
theorem limit_of_linearization {η : ℝ → ℝ → ℝ} (h : Infl η) (hg : Dir g B)
    {est : ∀ n : ℕ, (Fin n → ℝ) → ℝ → ℝ} (hm : ∀ n, Measurable (Function.uncurry (est n)))
    (hR : Tendsto (fun n : ℕ => (n : ℝ≥0∞) * S2 (sample (pert g (β / √n)) n) fun X x =>
      √(est n X x) - √(phi x) - √(phi x) * ((n : ℝ)⁻¹ * ∑ i, η x (X i))) atTop (𝓝 0)) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (est n) (pert g (β / √n))) atTop
      (𝓝 (ENNReal.ofReal (limitRisk η g β))) := by
  have hgm := hg.measurable
  have hpm := measurable_phi
  set P : ∀ n : ℕ, Measure (Fin n → ℝ) := fun n => sample (pert g (β / √n)) n
  set R1 : ∀ n : ℕ, (Fin n → ℝ) → ℝ → ℝ := fun n X x =>
    √(est n X x) - √(phi x) - √(phi x) * ((n : ℝ)⁻¹ * ∑ i, η x (X i))
  set R2 : ∀ n : ℕ, (Fin n → ℝ) → ℝ → ℝ := fun n _ x =>
    √(phi x) + √(phi x) * (β / (2 * √n) * g x) - √(pert g (β / √n) x)
  have mR1 : ∀ n, Measurable (Function.uncurry (R1 n)) := by
    intro n
    have h1 := hm n
    have h4 : ∀ i : Fin n, Measurable fun p : (Fin n → ℝ) × ℝ => η p.2 (p.1 i) := fun i =>
      h.meas.comp (measurable_snd.prodMk ((measurable_pi_apply i).comp measurable_fst))
    have h5 : Measurable fun p : (Fin n → ℝ) × ℝ => est n p.1 p.2 := h1
    have h6 : Measurable fun p : (Fin n → ℝ) × ℝ => ∑ i, η p.2 (p.1 i) :=
      Finset.measurable_sum _ fun i _ => h4 i
    exact (h5.sqrt.sub (hpm.sqrt.comp measurable_snd)).sub ((hpm.sqrt.comp measurable_snd).mul
      (measurable_const.mul h6))
  have mR2 : ∀ n, Measurable (Function.uncurry (R2 n)) := by
    intro n; simp only [R2, Function.uncurry_def, pert]; fun_prop
  have mA := fun n => measurable_mainTerm h hg β n
  have hdec : ∀ n : ℕ, ∀ X x, √(est n X x) - √(pert g (β / √n) x) =
      mainTerm η g β X x + (R1 n X x + R2 n X x) := by
    intro n X x; simp only [R1, R2, mainTerm]; ring
  have mR : ∀ n, Measurable (Function.uncurry fun X x => R1 n X x + R2 n X x) := fun n =>
    (mR1 n).add (mR2 n)
  -- roots of `n S2`
  set ρ : (n : ℕ) → ((Fin n → ℝ) → ℝ → ℝ) → ℝ≥0∞ := fun n F => ((n : ℝ≥0∞) * S2 (P n) F) ^ (1 / 2 : ℝ)
  have hhalf : (0 : ℝ) < 1 / 2 := by norm_num
  have hR1 : Tendsto (fun n => ρ n (R1 n)) atTop (𝓝 0) := by
    have := (ENNReal.continuous_rpow_const (y := 1 / 2)).tendsto (0 : ℝ≥0∞) |>.comp hR
    rwa [ENNReal.zero_rpow_of_pos hhalf] at this
  have hR2 : Tendsto (fun n => ρ n (R2 n)) atTop (𝓝 0) := by
    have hc : Tendsto (fun n : ℕ => ENNReal.ofReal ((β ^ 2 * B ^ 2) ^ 2 / n)) atTop (𝓝 0) := by
      have := (ENNReal.continuous_ofReal.tendsto _).comp
        (tendsto_const_div_atTop_nhds_zero_nat ((β ^ 2 * B ^ 2) ^ 2))
      simpa [Function.comp_def] using this
    have hz : Tendsto (fun n : ℕ => (n : ℝ≥0∞) * S2 (P n) (R2 n)) atTop (𝓝 0) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hc
        (Eventually.of_forall fun _ => bot_le) ?_
      filter_upwards [eventually_small_eps β B] with n hn
      obtain ⟨hn, hε⟩ := hn
      have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
      have hPn := isProb_sample (n := n) (hg.isDensity hε)
      have h1 : S2 (P n) (R2 n) ≤ ENNReal.ofReal ((β ^ 2 * B ^ 2) ^ 2 / (n : ℝ) ^ 2) := by
        calc _ ≤ ∫⁻ _, ENNReal.ofReal ((β ^ 2 * B ^ 2) ^ 2 / (n : ℝ) ^ 2) ∂P n := by
              refine lintegral_mono fun X => ?_
              calc _ ≤ ∫⁻ x, ENNReal.ofReal (phi x) *
                    ENNReal.ofReal ((β ^ 2 * B ^ 2) ^ 2 / (n : ℝ) ^ 2) := by
                    refine lintegral_mono fun x => ?_
                    rw [← ENNReal.ofReal_mul (phi_pos x).le]
                    exact ENNReal.ofReal_le_ofReal (sqrt_pert_error hg hn hε x)
                _ = _ := by rw [lintegral_mul_const' _ _ ENNReal.ofReal_ne_top, lintegral_phi, one_mul]
          _ = _ := by simp [P]
      calc _ ≤ (n : ℝ≥0∞) * ENNReal.ofReal ((β ^ 2 * B ^ 2) ^ 2 / (n : ℝ) ^ 2) := by gcongr
        _ = _ := by
          rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hn0.le]; congr 1; field_simp
    have := (ENNReal.continuous_rpow_const (y := 1 / 2)).tendsto (0 : ℝ≥0∞) |>.comp hz
    rwa [ENNReal.zero_rpow_of_pos hhalf] at this
  have hA : Tendsto (fun n => ρ n (mainTerm η g β)) atTop
      (𝓝 (ENNReal.ofReal (limitRisk η g β) ^ (1 / 2 : ℝ))) :=
    (ENNReal.continuous_rpow_const.tendsto _).comp (main_limit h hg)
  have htri : ∀ᶠ n : ℕ in atTop, ∀ F G : (Fin n → ℝ) → ℝ → ℝ, Measurable (Function.uncurry F) →
      Measurable (Function.uncurry G) → ρ n (fun X x => F X x + G X x) ≤ ρ n F + ρ n G := by
    filter_upwards [eventually_small_eps β B] with n hn F G hF hG
    have hPn := isProb_sample (n := n) (hg.isDensity hn.2)
    simp only [ρ, ENNReal.mul_rpow_of_nonneg _ _ hhalf.le]
    rw [← mul_add]; gcongr; exact S2_tri hF hG
  have hneg : ∀ n (F : (Fin n → ℝ) → ℝ → ℝ), ρ n (fun X x => -F X x) = ρ n F := by
    intro n F; simp only [ρ, S2, neg_sq]
  have hRR : Tendsto (fun n => ρ n (fun X x => R1 n X x + R2 n X x)) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
      (by simpa using hR1.add hR2) (Eventually.of_forall fun _ => bot_le) ?_
    filter_upwards [htri] with n hn using hn _ _ (mR1 n) (mR2 n)
  have hF : Tendsto (fun n => ρ n fun X x => √(est n X x) - √(pert g (β / √n) x)) atTop
      (𝓝 (ENNReal.ofReal (limitRisk η g β) ^ (1 / 2 : ℝ))) := by
    have hfin : ENNReal.ofReal (limitRisk η g β) ^ (1 / 2 : ℝ) ≠ ∞ :=
      ENNReal.rpow_ne_top_of_nonneg hhalf.le ENNReal.ofReal_ne_top
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le'
      (by simpa using ENNReal.Tendsto.sub hA hRR (Or.inl hfin)) (by simpa using hA.add hRR) ?_ ?_
    · filter_upwards [htri] with n hn
      rw [tsub_le_iff_right]
      have mF : Measurable (Function.uncurry fun X x => √(est n X x) - √(pert g (β / √n) x)) := by
        have : (fun X x => √(est n X x) - √(pert g (β / √n) x)) =
            fun X x => mainTerm η g β X x + (R1 n X x + R2 n X x) := by
          funext X x; exact hdec n X x
        rw [this]; exact (mA n).add (mR n)
      have := hn _ (fun X x => -(R1 n X x + R2 n X x)) mF (mR n).neg
      have e : (fun (X : Fin n → ℝ) x => (√(est n X x) - √(pert g (β / √n) x)) +
          -(R1 n X x + R2 n X x)) = mainTerm η g β := by
        funext X x; rw [hdec]; ring
      calc _ = ρ n (fun X x => (√(est n X x) - √(pert g (β / √n) x)) + -(R1 n X x + R2 n X x)) := by
            rw [e]
        _ ≤ ρ n (fun X x => √(est n X x) - √(pert g (β / √n) x)) +
            ρ n (fun X x => -(R1 n X x + R2 n X x)) := this
        _ = _ := by rw [hneg n fun X x => R1 n X x + R2 n X x]
    · filter_upwards [htri] with n hn
      simp_rw [hdec]
      exact hn _ _ (mA n) (mR n)
  have := (ENNReal.continuous_rpow_const (y := 2)).tendsto _ |>.comp hF
  have e2 : ∀ z : ℝ≥0∞, (z ^ (1 / 2 : ℝ)) ^ (2 : ℝ) = z := fun z => by
    rw [← ENNReal.rpow_mul]; norm_num
  rw [e2] at this
  refine this.congr fun n => ?_
  simp only [Function.comp_apply, ρ, e2]; rfl

end SquaredKernel
