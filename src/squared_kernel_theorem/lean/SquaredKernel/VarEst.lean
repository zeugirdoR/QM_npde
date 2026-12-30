import SquaredKernel.Width

/-! # The squared kernel whose width is the sample variance -/

open MeasureTheory ProbabilityTheory Filter Complex
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {s : ℂ} {g f : ℝ → ℝ} {B β : ℝ} {n : ℕ}

/-- The sample mean. -/
def xbar (X : Fin n → ℝ) : ℝ := (n : ℝ)⁻¹ * ∑ i, X i

/-- The sample variance `(1/n) ∑ (X_i - X̄)²`. -/
def vhat (X : Fin n → ℝ) : ℝ := (n : ℝ)⁻¹ * ∑ i, (X i - xbar X) ^ 2

/-- The centred second moment `(1/n) ∑ (X_i² - 1)`. -/
def m2c (X : Fin n → ℝ) : ℝ := (n : ℝ)⁻¹ * ∑ i, (X i ^ 2 - 1)

theorem vhat_eq (hn : 0 < n) (X : Fin n → ℝ) : vhat X = 1 + m2c X - xbar X ^ 2 := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have h1 : ∑ i, X i = n * xbar X := by rw [xbar]; field_simp
  have h2 : ∑ i, (X i - xbar X) ^ 2 = ∑ i, X i ^ 2 - n * xbar X ^ 2 := by
    have : ∀ i, (X i - xbar X) ^ 2 = X i ^ 2 - 2 * xbar X * X i + xbar X ^ 2 := fun i => by ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, h1]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  have h3 : ∑ i, (X i ^ 2 - 1) = ∑ i, X i ^ 2 - n := by
    rw [Finset.sum_sub_distrib]; simp
  rw [vhat, m2c, h2, h3]; field_simp; ring

theorem vhat_nonneg (X : Fin n → ℝ) : 0 ≤ vhat X := by unfold vhat; positivity

theorem measurable_xbar : Measurable (xbar (n := n)) := by unfold xbar; fun_prop
theorem measurable_vhat : Measurable (vhat (n := n)) := by
  have := measurable_xbar (n := n); unfold vhat; fun_prop
theorem measurable_m2c : Measurable (m2c (n := n)) := by unfold m2c; fun_prop

/-- Two observations with a density are almost surely different. -/
theorem ae_ne (hf : IsDensity f) {i j : Fin n} (hij : i ≠ j) : ∀ᵐ X ∂sample f n, X i ≠ X j := by
  have := hf.isProb
  have hP := isProb_sample (n := n) hf
  have hind : IndepFun (fun X : Fin n → ℝ => X i) (fun X : Fin n → ℝ => X j) (sample f n) := by
    have := iIndepFun_pi (μ := fun _ : Fin n => law f) (X := fun _ => (id : ℝ → ℝ))
      (fun _ => aemeasurable_id)
    exact this.indepFun hij
  have hmi : ∀ k : Fin n, (sample f n).map (fun X => X k) = law f := fun k =>
    (measurePreserving_eval (fun _ : Fin n => law f) k).map_eq
  have hmap := (indepFun_iff_map_prod_eq_prod_map_map (measurable_pi_apply i).aemeasurable
    (measurable_pi_apply j).aemeasurable).1 hind
  rw [hmi, hmi] at hmap
  have hms : MeasurableSet {p : ℝ × ℝ | p.1 = p.2} := measurableSet_eq_fun measurable_fst measurable_snd
  have hz : ((law f).prod (law f)) {p : ℝ × ℝ | p.1 = p.2} = 0 := by
    rw [Measure.measure_prod_null hms]
    refine ae_of_all _ fun x => ?_
    have : Prod.mk x ⁻¹' {p : ℝ × ℝ | p.1 = p.2} = {x} := by ext y; simp [eq_comm]
    show (law f) (Prod.mk x ⁻¹' {p : ℝ × ℝ | p.1 = p.2}) = 0
    rw [this]
    exact withDensity_absolutelyContinuous _ _ (measure_singleton x)
  rw [← hmap, Measure.map_apply (by fun_prop) hms] at hz
  rw [ae_iff]; simpa using hz

theorem ae_vhat_pos (hf : IsDensity f) (hn : 2 ≤ n) : ∀ᵐ X ∂sample f n, 0 < vhat X := by
  have h01 : (⟨0, by omega⟩ : Fin n) ≠ ⟨1, by omega⟩ := by simp
  filter_upwards [ae_ne hf h01] with X hX
  refine (vhat_nonneg X).lt_of_ne' fun h0 => hX ?_
  have hn0 : (n : ℝ)⁻¹ ≠ 0 := by positivity
  have h1 := (mul_eq_zero.1 h0).resolve_left hn0
  have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg (X i - xbar X)).1 h1
  have h3 := fun i => sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 (h2 i (Finset.mem_univ i)))
  rw [h3, h3]

/-! ### The change of width, for every width -/

theorem re_scale {v : ℝ} (hv : 0 < v) (hs : 0 < s.re) : 0 < ((v : ℂ) * s).re := by
  rw [re_ofReal_mul]; positivity

theorem nsq_K_scale {v : ℝ} (hv : 0 < v) (s : ℂ) : nsq (K (v * s)) = √v * nsq (K s) := by
  rw [nsq_K, nsq_K, ← Real.sqrt_mul hv.le, mul_inv, ← ofReal_inv, re_ofReal_mul]
  congr 1; field_simp

theorem nsq_add3 {a b c : ℝ → ℂ} (ha : MemLp a 2) (hb : MemLp b 2) (hc : MemLp c 2) :
    nsq (fun x => a x + b x + c x) ≤ 3 * (nsq a + nsq b + nsq c) := by
  have habc : MemLp (fun x => a x + b x + c x) 2 := (ha.add hb).add hc
  have i := (sq_int ha).const_mul 3
  have j := (sq_int hb).const_mul 3
  have k := (sq_int hc).const_mul 3
  calc _ ≤ ∫ x, (3 * ‖a x‖ ^ 2 + 3 * ‖b x‖ ^ 2 + 3 * ‖c x‖ ^ 2) := by
        refine integral_mono (sq_int habc) ((i.add j).add k) fun x => ?_
        have h1 := pow_le_pow_left₀ (norm_nonneg _) (norm_add₃_le (a := a x) (b := b x) (c := c x)) 2
        simp only
        nlinarith [sq_nonneg (‖a x‖ - ‖b x‖), sq_nonneg (‖a x‖ - ‖c x‖), sq_nonneg (‖b x‖ - ‖c x‖)]
    _ = _ := by
        rw [integral_add3 i j k, integral_const_mul, integral_const_mul, integral_const_mul]
        simp only [nsq]; ring

/-- `min((v-1)⁴, (v-1)²)`. -/
def mm (v : ℝ) : ℝ := min ((v - 1) ^ 4) ((v - 1) ^ 2)

theorem mm_nonneg (v : ℝ) : 0 ≤ mm v := le_min (by positivity) (by positivity)

theorem mm_near {v : ℝ} (h : |v - 1| ≤ 1) : mm v = (v - 1) ^ 4 := by
  refine min_eq_left ?_
  have : (v - 1) ^ 2 ≤ 1 := by rw [← sq_abs]; exact pow_le_one₀ (abs_nonneg _) h
  nlinarith [sq_nonneg (v - 1)]

theorem mm_far {v : ℝ} (h : 1 / 2 ≤ |v - 1|) : (v - 1) ^ 2 ≤ 4 * mm v := by
  have h1 : 1 / 4 ≤ (v - 1) ^ 2 := by rw [← sq_abs]; nlinarith
  rcases min_choice ((v - 1) ^ 4) ((v - 1) ^ 2) with h2 | h2 <;> rw [mm, h2] <;> nlinarith

theorem mm_le (a t : ℝ) : mm (1 + a - t ^ 2) ≤ 8 * a ^ 4 + 8 * t ^ 4 := by
  have e : 1 + a - t ^ 2 - 1 = a + -t ^ 2 := by ring
  rw [mm, e]
  set b := t ^ 2 with hb
  have hb0 : 0 ≤ b := sq_nonneg t
  have hb2 : t ^ 4 = b ^ 2 := by rw [hb]; ring
  rw [hb2]
  by_cases ha : a ^ 2 ≤ 1
  · by_cases h1 : b ≤ 1
    · refine (min_le_left _ _).trans ((four_add a (-b)).trans ?_)
      have : (-b) ^ 4 ≤ b ^ 2 := by
        have : b ^ 2 ≤ 1 := pow_le_one₀ hb0 h1
        nlinarith [sq_nonneg b]
      linarith
    · refine (min_le_right _ _).trans ?_
      push Not at h1
      nlinarith [sq_nonneg (a - b), sq_nonneg (a ^ 2), sq_nonneg (a + b)]
  · refine (min_le_right _ _).trans ?_
    push Not at ha
    nlinarith [sq_nonneg (a - b), sq_nonneg (a ^ 2), sq_nonneg (a + b)]

theorem Krem_global (hs : 0 < s.re) : ∃ L ≥ 0, ∀ v : ℝ, 0 < v →
    MemLp (Krem s v) 2 ∧ nsq (Krem s v) ≤ L * mm v := by
  obtain ⟨L, hL, h⟩ := Krem_bound hs
  have hk := nsq_nonneg (K s)
  have hd := nsq_nonneg (Kdot s)
  refine ⟨L + 120 * nsq (K s) + 12 * nsq (Kdot s), by positivity, fun v hv => ?_⟩
  have hm := mm_nonneg v
  have m1 := memLp_K (re_scale hv hs)
  have m2 := (memLp_K hs).const_mul (-1)
  have m3 := (decay_Kdot hs).memLp.const_mul (-((v : ℂ) - 1))
  have e : Krem s v = fun u => K (v * s) u + -1 * K s u + -((v : ℂ) - 1) * Kdot s u := by
    ext u; simp only [Krem]; ring
  have hM : MemLp (Krem s v) 2 := by rw [e]; exact (m1.add m2).add m3
  refine ⟨hM, ?_⟩
  by_cases hv1 : |v - 1| ≤ 1 / 2
  · refine (h v hv1).2.trans ?_
    rw [mm_near (by linarith)]; gcongr
    have : 0 ≤ 120 * nsq (K s) + 12 * nsq (Kdot s) := by positivity
    linarith
  · push Not at hv1
    have hfar := mm_far hv1.le
    have e2 : nsq (fun u => -1 * K s u) = nsq (K s) := by simp [nsq]
    have e3 : nsq (fun u => -((v : ℂ) - 1) * Kdot s u) = (v - 1) ^ 2 * nsq (Kdot s) := by
      have : ‖-((v : ℂ) - 1)‖ ^ 2 = (v - 1) ^ 2 := by
        rw [norm_neg, ← ofReal_one, ← ofReal_sub, ofReal_norm_sq]
      simp only [nsq, norm_mul, mul_pow, this]; rw [integral_const_mul]
    have h3 := nsq_add3 m1 m2 m3
    rw [← e, nsq_K_scale hv, e2, e3] at h3
    have hw : 1 / 4 ≤ (v - 1) ^ 2 := by rw [← sq_abs]; nlinarith
    have hr : √v ≤ 6 * (v - 1) ^ 2 := by
      have h5 : √v ≤ 1 + |v - 1| := by
        rw [Real.sqrt_le_left (by positivity)]
        nlinarith [le_abs_self (v - 1), abs_nonneg (v - 1)]
      rw [← sq_abs]; nlinarith
    have h6 : √v * nsq (K s) ≤ 6 * (v - 1) ^ 2 * nsq (K s) := by gcongr
    have h7 : nsq (K s) ≤ 4 * (v - 1) ^ 2 * nsq (K s) := by nlinarith
    calc _ ≤ 3 * (6 * (v - 1) ^ 2 * nsq (K s) + 4 * (v - 1) ^ 2 * nsq (K s) +
          (v - 1) ^ 2 * nsq (Kdot s)) := by linarith
      _ = (v - 1) ^ 2 * (30 * nsq (K s) + 3 * nsq (Kdot s)) := by ring
      _ ≤ 4 * mm v * (30 * nsq (K s) + 3 * nsq (Kdot s)) := by gcongr
      _ ≤ _ := by nlinarith [mul_nonneg hL hm]

/-! ### The estimator -/

/-- The amplitude with estimated width. -/
def ampV (s : ℂ) (n : ℕ) (X : Fin n → ℝ) (x : ℝ) : ℂ := emp (K (vhat X * s)) X x

/-- The squared-kernel estimator with width `s σ̂²`. -/
def phatV (s : ℂ) {n : ℕ} (X : Fin n → ℝ) (x : ℝ) : ℝ := phat (vhat X * s) X x

/-- `∂(K_{vs} * φ)/∂v` at `v = 1`. -/
def Dphi (s : ℂ) : ℝ → ℂ := smooth (Kdot s) phi

/-- The linear part of the amplitude with estimated width. -/
def rhoV (s : ℂ) (x y : ℝ) : ℂ :=
  (K s (x - y) - smooth (K s) phi x) + ((y ^ 2 - 1 : ℝ) : ℂ) * Dphi s x

theorem linK_rhoV (hs : 0 < s.re) : LinK (rhoV s) :=
  (decay_K hs).linK.add (linK_var (measurable_smooth isDensity_phi (decay_Kdot hs).cont.measurable)
    (decay_Kdot hs).memLp_smooth)

theorem avg_center (G : ℝ → ℂ) (m : ℝ → ℂ) (hn : 0 < n) (X : Fin n → ℝ) (x : ℝ) :
    avg (fun x y => G (x - y) - m x) X x = emp G X x - m x := by
  have hn0 : (n : ℂ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [avg, emp, Finset.sum_sub_distrib, mul_sub]; simp; field_simp

theorem avg_rhoV (hn : 0 < n) (X : Fin n → ℝ) (x : ℝ) : avg (rhoV s) X x =
    emp (K s) X x - smooth (K s) phi x + (m2c X : ℂ) * Dphi s x := by
  rw [← avg_center (K s) _ hn, avg, avg, m2c]
  simp only [rhoV, Finset.sum_add_distrib, mul_add, ← Finset.sum_mul]
  push_cast; ring

theorem ampV_error (hn : 0 < n) (X : Fin n → ℝ) (x : ℝ) :
    ampV s n X x - smooth (K s) phi x - avg (rhoV s) X x =
      emp (Krem s (vhat X)) X x +
      ((vhat X : ℂ) - 1) * avg (fun x y => Kdot s (x - y) - Dphi s x) X x +
      -((xbar X ^ 2 : ℝ) : ℂ) * Dphi s x := by
  have hv : ((m2c X : ℝ) : ℂ) = (vhat X : ℂ) - 1 + ((xbar X ^ 2 : ℝ) : ℂ) := by
    rw [vhat_eq hn X]; push_cast; ring
  have hr : emp (Krem s (vhat X)) X x =
      emp (K (vhat X * s)) X x - emp (K s) X x - ((vhat X : ℂ) - 1) * emp (Kdot s) X x := by
    simp only [emp, Krem, Finset.sum_sub_distrib, ← Finset.mul_sum]; ring
  rw [avg_rhoV hn, avg_center (Kdot s) (Dphi s) hn, hr, ampV, hv]; ring

/-- The error in the linearization of the amplitude, for one sample. -/
theorem ampV_bound (hs : 0 < s.re) : ∃ C ≥ 0, ∀ n : ℕ, 0 < n → ∀ X : Fin n → ℝ, 0 < vhat X →
    MemLp (ampV s n X) 2 ∧
    ∫⁻ x, ENNReal.ofReal (‖ampV s n X x - smooth (K s) phi x - avg (rhoV s) X x‖ ^ 2) ≤
      ENNReal.ofReal (C * (m2c X ^ 4 + xbar X ^ 4 +
        nsq (avg (fun x y => Kdot s (x - y) - Dphi s x) X) ^ 2)) := by
  obtain ⟨L, hL, hK⟩ := Krem_global hs
  have hJ := decay_Kdot hs
  have hd := nsq_nonneg (Kdot s)
  have hDd : nsq (Dphi s) ≤ nsq (Kdot s) := (memLp_smooth isDensity_phi hJ.cont.measurable hJ.memLp).2
  have hD0 := nsq_nonneg (Dphi s)
  set N0 := 4 * nsq (Kdot s)
  refine ⟨3 * (8 * (L + N0 + 1) + nsq (Dphi s) + 1), by positivity, fun n hn X hv => ?_⟩
  obtain ⟨hKm, hKb⟩ := hK _ hv
  refine ⟨memLp_emp (memLp_K (re_scale hv hs)) X, ?_⟩
  simp_rw [ampV_error hn X]
  set l := avg (fun x y => Kdot s (x - y) - Dphi s x) X
  have hl : MemLp l 2 := hJ.linK.memLp_avg X
  have m1 := memLp_emp hKm X
  have m2 := hl.const_mul ((vhat X : ℂ) - 1)
  have m3 : MemLp (fun x => -((xbar X ^ 2 : ℝ) : ℂ) * Dphi s x) 2 :=
    hJ.memLp_smooth.const_mul (-((xbar X ^ 2 : ℝ) : ℂ))
  have hsum : MemLp (fun x => emp (Krem s (vhat X)) X x + ((vhat X : ℂ) - 1) * l x +
      -((xbar X ^ 2 : ℝ) : ℂ) * Dphi s x) 2 := (m1.add m2).add m3
  rw [lintegral_nsq hsum]
  refine ENNReal.ofReal_le_ofReal ((nsq_add3 m1 m2 m3).trans ?_)
  have hmm := mm_nonneg (vhat X)
  have hmmle : mm (vhat X) ≤ 8 * m2c X ^ 4 + 8 * xbar X ^ 4 := by
    rw [vhat_eq hn X]; exact mm_le _ _
  have b1 : nsq (emp (Krem s (vhat X)) X) ≤ L * mm (vhat X) := (nsq_emp_le hKm hn X).trans hKb
  have e2 : nsq (fun x => ((vhat X : ℂ) - 1) * l x) = (vhat X - 1) ^ 2 * nsq l := by
    have : ‖(vhat X : ℂ) - 1‖ ^ 2 = (vhat X - 1) ^ 2 := by
      rw [← ofReal_one, ← ofReal_sub, ofReal_norm_sq]
    simp only [nsq, norm_mul, mul_pow, this]; rw [integral_const_mul]
  have e3 : nsq (fun x => -((xbar X ^ 2 : ℝ) : ℂ) * Dphi s x) = xbar X ^ 4 * nsq (Dphi s) := by
    have : ‖-((xbar X ^ 2 : ℝ) : ℂ)‖ ^ 2 = xbar X ^ 4 := by rw [norm_neg, ofReal_norm_sq]; ring
    simp only [nsq, norm_mul, mul_pow, this]; rw [integral_const_mul]
  have hl0 := nsq_nonneg l
  have hN : nsq l ≤ N0 := by
    have e : l = fun x => emp (Kdot s) X x + -1 * Dphi s x + 0 := by
      ext x; simp only [l]; rw [avg_center (Kdot s) (Dphi s) hn]; ring
    have i1 := (sq_int (memLp_emp hJ.memLp X)).const_mul 2
    have i2 := (sq_int hJ.memLp_smooth).const_mul 2
    calc nsq l ≤ ∫ x, (2 * ‖emp (Kdot s) X x‖ ^ 2 + 2 * ‖smooth (Kdot s) phi x‖ ^ 2) := by
          refine integral_mono (sq_int hl) (i1.add i2) fun x => ?_
          simp only [l]
          rw [avg_center (Kdot s) (Dphi s) hn]
          have h1 := pow_le_pow_left₀ (norm_nonneg _) (norm_sub_le (emp (Kdot s) X x) (Dphi s x)) 2
          have h2 : (‖emp (Kdot s) X x‖ + ‖Dphi s x‖) ^ 2 ≤
            2 * ‖emp (Kdot s) X x‖ ^ 2 + 2 * ‖Dphi s x‖ ^ 2 := by
            nlinarith [sq_nonneg (‖emp (Kdot s) X x‖ - ‖Dphi s x‖)]
          exact h1.trans h2
      _ = 2 * nsq (emp (Kdot s) X) + 2 * nsq (Dphi s) := by
          rw [integral_add i1 i2, integral_const_mul, integral_const_mul]; rfl
      _ ≤ _ := by have := nsq_emp_le hJ.memLp hn X; simp only [N0]; linarith
  have b2 : (vhat X - 1) ^ 2 * nsq l ≤ (N0 + 1) * mm (vhat X) + nsq l ^ 2 := by
    set w := (vhat X - 1) ^ 2 with hw
    have hw0 : 0 ≤ w := sq_nonneg _
    have hw4 : (vhat X - 1) ^ 4 = w ^ 2 := by rw [hw]; ring
    have hN0 : 0 ≤ N0 := by positivity
    rcases min_choice ((vhat X - 1) ^ 4) ((vhat X - 1) ^ 2) with h2 | h2
    · rw [mm, h2, hw4]; nlinarith [sq_nonneg (w - nsq l), mul_nonneg hN0 (sq_nonneg w)]
    · rw [mm, h2, ← hw]; nlinarith [mul_le_mul_of_nonneg_left hN hw0, sq_nonneg (nsq l)]
  rw [e2, e3]
  have h8 : (L + N0 + 1) * mm (vhat X) ≤ (L + N0 + 1) * (8 * m2c X ^ 4 + 8 * xbar X ^ 4) := by
    gcongr
  have p1 : 0 ≤ m2c X ^ 4 := by positivity
  have p2 : 0 ≤ xbar X ^ 4 := by positivity
  have p3 : 0 ≤ nsq l ^ 2 := by positivity
  have p4 : 0 ≤ L + N0 + 1 := by positivity
  calc _ ≤ 3 * ((L + N0 + 1) * (8 * m2c X ^ 4 + 8 * xbar X ^ 4) + nsq l ^ 2 +
        xbar X ^ 4 * nsq (Dphi s)) := by linarith
    _ ≤ _ := by
        nlinarith [mul_nonneg p4 p3, mul_nonneg hD0 p1, mul_nonneg hD0 p3]

/-- Fourth moments of centred averages are `o(1/n)`. -/
theorem fourth_limit (hg : Dir g B) {r : ℝ → ℝ} (hr : Measurable r)
    (h4 : Integrable (fun y => r y ^ 4) (law phi)) (h0 : ∫ y, r y ∂law phi = 0) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ,
      ENNReal.ofReal (((n : ℝ)⁻¹ * ∑ i, r (X i)) ^ 4) ∂sample (pert g (β / √n)) n) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (tendsto_ofReal_div (C4 β B / 4 * ∫ y, r y ^ 4 ∂law phi)) (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_small_eps β B] with n hn
  rw [← natCast_mul_ofReal hn.1]
  gcongr
  exact fourth_pert_real hg hn.1 hn.2 hr h4 h0

theorem xbar_limit (hg : Dir g B) : Tendsto (fun n : ℕ => (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ,
    ENNReal.ofReal (xbar X ^ 4) ∂sample (pert g (β / √n)) n) atTop (𝓝 0) :=
  fourth_limit hg (r := fun y => y) measurable_id (int_pow 4) mean_id

theorem m2c_limit (hg : Dir g B) : Tendsto (fun n : ℕ => (n : ℝ≥0∞) * ∫⁻ X : Fin n → ℝ,
    ENNReal.ofReal (m2c X ^ 4) ∂sample (pert g (β / √n)) n) atTop (𝓝 0) :=
  fourth_limit hg (r := fun y => y ^ 2 - 1) (by fun_prop) int_he2_4 mean_he2

theorem amp_smooth (hs : 0 < s.re) (h1 : ‖s‖ = 1) : Amp (smooth (K s) phi) :=
  ⟨measurable_smooth isDensity_phi (continuous_K s).measurable, memLp_smooth_K hs isDensity_phi,
    nsq_smooth_pos hs, norm_smooth_unit hs h1⟩

theorem measurable_ampV (s : ℂ) (n : ℕ) : Measurable (Function.uncurry (ampV s n)) := by
  have hv := measurable_vhat (n := n)
  have h4 : ∀ i : Fin n, Measurable fun p : (Fin n → ℝ) × ℝ =>
      cexp (-((p.2 - p.1 i : ℝ) : ℂ) ^ 2 / (2 * ((vhat p.1 : ℂ) * s))) := fun i => by fun_prop
  have h6 := Finset.measurable_sum Finset.univ fun i _ => h4 i
  exact measurable_const.mul h6

/-- The limiting risk of the squared kernel with estimated width, along `f_n = φ(1 + βg/√n)`. -/
theorem limit_estimated (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hg : Dir g B) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (phatV s (n := n)) (pert g (β / √n))) atTop
      (𝓝 (ENNReal.ofReal (limitRisk (infl (rhoV s) (smooth (K s) phi)) g β))) := by
  obtain ⟨C, hC, hb⟩ := ampV_bound hs
  have hpos : ∀ᶠ n : ℕ in atTop, 0 < n ∧ IsProbabilityMeasure (sample (pert g (β / √n)) n) ∧
      ∀ᵐ X ∂sample (pert g (β / √n)) n, 0 < vhat X := by
    filter_upwards [eventually_small_eps β B, eventually_ge_atTop 2] with n hn h2
    have hf := hg.isDensity hn.2
    exact ⟨hn.1, isProb_sample hf, ae_vhat_pos hf h2⟩
  have hJ := (decay_Kdot hs).linK
  refine kernel_limit (linK_rhoV hs) (amp_smooth hs h1) hg (Θ := ampV s) (measurable_ampV s) ?_ ?_
  · filter_upwards [hpos] with n hn
    filter_upwards [hn.2.2] with X hX using (hb n hn.1 X hX).1
  · have hlim := ENNReal.Tendsto.const_mul (((m2c_limit (β := β) hg).add (xbar_limit (β := β) hg)).add
      (hJ.nsq_sq_limit (β := β) hg)) (Or.inr (ENNReal.ofReal_ne_top (r := C)))
    simp only [add_zero, mul_zero] at hlim
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
      (Eventually.of_forall fun _ => bot_le) ?_
    filter_upwards [hpos] with n hn
    obtain ⟨hn, hP, hv⟩ := hn
    have ma := (measurable_m2c (n := n)).pow_const 4 |>.ennreal_ofReal
    have mb := (measurable_xbar (n := n)).pow_const 4 |>.ennreal_ofReal
    have mab : Measurable fun X : Fin n → ℝ =>
      ENNReal.ofReal (m2c X ^ 4) + ENNReal.ofReal (xbar X ^ 4) := ma.add mb
    calc _ ≤ (n : ℝ≥0∞) * ∫⁻ X, ENNReal.ofReal C * (ENNReal.ofReal (m2c X ^ 4) +
          ENNReal.ofReal (xbar X ^ 4) + ENNReal.ofReal (nsq (avg (fun x y => Kdot s (x - y) -
            smooth (Kdot s) phi x) X) ^ 2)) ∂sample (pert g (β / √n)) n := by
          refine mul_le_mul_right (lintegral_mono_ae ?_) _
          filter_upwards [hv] with X hX
          rw [← ENNReal.ofReal_add (by positivity) (by positivity),
            ← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul hC]
          exact (hb n hn X hX).2
      _ = _ := by
          rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left mab,
            lintegral_add_left ma]
          ring

/-- The limiting risk of the squared kernel with known width, along `f_n = φ(1 + βg/√n)`. -/
theorem limit_known (hs : 0 < s.re) (h1 : ‖s‖ = 1) (hg : Dir g B) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (phat s (n := n)) (pert g (β / √n))) atTop
      (𝓝 (ENNReal.ofReal (limitRisk (infl (fun x y => K s (x - y) - smooth (K s) phi x)
        (smooth (K s) phi)) g β))) := by
  refine kernel_limit (decay_K hs).linK (amp_smooth hs h1) hg (Θ := fun n X => emp (K s) X) ?_
    (Eventually.of_forall fun n => ae_of_all _ fun X => memLp_emp (memLp_K hs) X) ?_
  · intro n
    have h4 : ∀ i : Fin n, Measurable fun p : (Fin n → ℝ) × ℝ => K s (p.2 - p.1 i) := fun i => by
      have := (continuous_K s).measurable; fun_prop
    have h6 := Finset.measurable_sum Finset.univ fun i _ => h4 i
    exact measurable_const.mul h6
  · refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with n hn
    have : ∀ (X : Fin n → ℝ) x, emp (K s) X x - smooth (K s) phi x -
        avg (fun x y => K s (x - y) - smooth (K s) phi x) X x = 0 := fun X x => by
      rw [avg_center (K s) _ hn]; ring
    simp [this]

end SquaredKernel
