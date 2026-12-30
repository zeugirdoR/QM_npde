import SquaredKernel.VarEst

/-! # The normal density with fitted mean and variance -/

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal NNReal Topology

noncomputable section
namespace SquaredKernel

variable {g f : ℝ → ℝ} {B β : ℝ} {n : ℕ}

/-- The normal density with the sample mean and the sample variance. -/
def fitted (X : Fin n → ℝ) (x : ℝ) : ℝ :=
  (√(2 * Real.pi * vhat X))⁻¹ * Real.exp (-(x - xbar X) ^ 2 / (2 * vhat X))

/-! ### Moments -/

theorem hasDeriv_phi (x : ℝ) : HasDerivAt phi (-x * phi x) x := by
  have h : HasDerivAt (fun x : ℝ => -x ^ 2 / 2) (-x) x := by
    convert ((hasDerivAt_pow 2 x).neg.div_const 2) using 1; ring
  refine HasDerivAt.congr_deriv (f := phi) (h.exp.const_mul (√(2 * Real.pi))⁻¹) ?_
  rw [phi]; ring

theorem moment_rec (k : ℕ) : ∫ y, y ^ (k + 2) ∂law phi = (k + 1) * ∫ y, y ^ k ∂law phi := by
  have i1 : ∀ j : ℕ, Integrable fun y => phi y * y ^ j := fun j => by
    have := (integrable_law_iff isDensity_phi _).1 (int_pow j); simpa using this
  have h := integral_eq_zero_of_hasDerivAt_of_integrable (f := fun y => phi y * y ^ (k + 1))
    (f' := fun y => (k + 1) * (phi y * y ^ k) - phi y * y ^ (k + 2)) (fun y => by
      refine ((hasDeriv_phi y).mul (hasDerivAt_pow (k + 1) y)).congr_deriv ?_
      push_cast; ring)
    (((i1 k).const_mul _).sub (i1 (k + 2))) (i1 (k + 1))
  rw [integral_sub ((i1 k).const_mul _) (i1 (k + 2)), integral_const_mul] at h
  rw [integral_law isDensity_phi, integral_law isDensity_phi]
  simp only [smul_eq_mul]; linarith

theorem mean_cube : ∫ y, y ^ 3 ∂law phi = 0 := by
  have := moment_rec 1; simp only [pow_one, mean_id] at this; simpa using this

theorem mean_four : ∫ y, y ^ 4 ∂law phi = 3 := by
  have := moment_rec 2; rw [mean_sq] at this; norm_num at this; exact this

theorem int_he2_sq : Integrable (fun y : ℝ => (y ^ 2 - 1) ^ 2) (law phi) := by
  have hP := prob_phi
  have : (fun y : ℝ => (y ^ 2 - 1) ^ 2) = fun y => y ^ 4 - 2 * y ^ 2 + 1 := by ext y; ring
  rw [this]; exact ((int_pow 4).sub ((int_pow 2).const_mul 2)).add (integrable_const _)

theorem mean_he2_sq : ∫ y, (y ^ 2 - 1) ^ 2 ∂law phi = 2 := by
  have hP := prob_phi
  have : (fun y : ℝ => (y ^ 2 - 1) ^ 2) = fun y => y ^ 4 - 2 * y ^ 2 + 1 := by ext y; ring
  have h1 : Integrable (fun y : ℝ => y ^ 4 - 2 * y ^ 2) (law phi) :=
    (int_pow 4).sub ((int_pow 2).const_mul 2)
  rw [this, integral_add h1 (integrable_const _), integral_sub (int_pow 4) ((int_pow 2).const_mul 2),
    integral_const_mul, mean_four, mean_sq]
  simp; norm_num

theorem int_y_he2 : Integrable (fun y : ℝ => y * (y ^ 2 - 1)) (law phi) := by
  have : (fun y : ℝ => y * (y ^ 2 - 1)) = fun y => y ^ 3 - y ^ 1 := by ext y; ring
  rw [this]; exact (int_pow 3).sub (int_pow 1)

theorem mean_y_he2 : ∫ y, y * (y ^ 2 - 1) ∂law phi = 0 := by
  have : (fun y : ℝ => y * (y ^ 2 - 1)) = fun y => y ^ 3 - y ^ 1 := by ext y; ring
  rw [this, integral_sub (int_pow 3) (int_pow 1), mean_cube]; simp [mean_id]

/-! ### Second-order expansion of the square root of the normal density -/

theorem taylor2 {γ γ' γ'' : ℝ → ℝ} {M : ℝ} (h1 : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt γ (γ' t) t)
    (h2 : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt γ' (γ'' t) t)
    (hM : ∀ t ∈ Set.Icc (0 : ℝ) 1, |γ'' t| ≤ M) : |γ 1 - γ 0 - γ' 0| ≤ M := by
  have h0 : (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := ⟨le_rfl, zero_le_one⟩
  have h10 : (1 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := ⟨zero_le_one, le_rfl⟩
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0 h0)
  have h3 : ∀ t ∈ Set.Icc (0 : ℝ) 1, |γ' t - γ' 0| ≤ M := fun t ht => by
    have h := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun x hx => (h2 x hx).hasDerivWithinAt) (fun x hx => hM x hx) h0 ht
    rw [Real.norm_eq_abs, Real.norm_eq_abs, sub_zero, abs_of_nonneg ht.1] at h
    exact h.trans (mul_le_of_le_one_right hM0 ht.2)
  have h := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := fun t => γ t - t * γ' 0) (f' := fun t => γ' t - γ' 0) (C := M)
    (fun x hx => by
      have := (h1 x hx).sub ((hasDerivAt_id x).mul_const (γ' 0))
      rw [one_mul] at this; exact this.hasDerivWithinAt)
    (fun x hx => h3 x hx) h0 h10
  simp only [Real.norm_eq_abs, one_mul, zero_mul, sub_zero, abs_one, mul_one] at h
  convert h using 2; ring

/-- The exponent of `√φ_{ta, 1+tw}`. -/
def hh (a w x t : ℝ) : ℝ := -(1 / 4) * Real.log (2 * Real.pi * (1 + t * w)) -
  (x - t * a) ^ 2 / (4 * (1 + t * w))

def hh1 (a w x t : ℝ) : ℝ := -w / (4 * (1 + t * w)) + a * (x - t * a) / (2 * (1 + t * w)) +
  w * (x - t * a) ^ 2 / (4 * (1 + t * w) ^ 2)

def hh2 (a w x t : ℝ) : ℝ := w ^ 2 / (4 * (1 + t * w) ^ 2) - a ^ 2 / (2 * (1 + t * w)) -
  a * w * (x - t * a) / (1 + t * w) ^ 2 - w ^ 2 * (x - t * a) ^ 2 / (2 * (1 + t * w) ^ 3)

theorem hasDeriv_hh {a w x t : ℝ} (hp : 0 < 1 + t * w) : HasDerivAt (hh a w x) (hh1 a w x t) t := by
  have hpi := Real.pi_pos
  have d1 : HasDerivAt (fun t : ℝ => 1 + t * w) w t := by
    simpa using ((hasDerivAt_id t).mul_const w).const_add 1
  have d2 : HasDerivAt (fun t : ℝ => x - t * a) (-a) t := by
    simpa using ((hasDerivAt_id t).mul_const a).const_sub x
  have d3 := ((d1.const_mul (2 * Real.pi)).log (by positivity)).const_mul (-(1 / 4))
  have d4 := (d2.pow 2).div (d1.const_mul 4) (by positivity)
  refine HasDerivAt.congr_deriv (f := hh a w x) (d3.sub d4) ?_
  have hp' := hp.ne'
  have hpi' := hpi.ne'
  rw [hh1]; simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, Pi.pow_apply]
  field_simp; ring

theorem hasDeriv_hh1 {a w x t : ℝ} (hp : 0 < 1 + t * w) : HasDerivAt (hh1 a w x) (hh2 a w x t) t := by
  have d1 : HasDerivAt (fun t : ℝ => 1 + t * w) w t := by
    simpa using ((hasDerivAt_id t).mul_const w).const_add 1
  have d2 : HasDerivAt (fun t : ℝ => x - t * a) (-a) t := by
    simpa using ((hasDerivAt_id t).mul_const a).const_sub x
  have hp' := hp.ne'
  have e1 := (hasDerivAt_const t (-w)).div (d1.const_mul 4) (by positivity)
  have e2 := (d2.const_mul a).div (d1.const_mul 2) (by positivity)
  have e3 := ((d2.pow 2).const_mul w).div ((d1.pow 2).const_mul 4)
    (by simp only [Pi.pow_apply]; positivity)
  refine HasDerivAt.congr_deriv (f := hh1 a w x) ((e1.add e2).add e3) ?_
  rw [hh2]; simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, Pi.pow_apply]
  field_simp; ring

theorem hh1_abs {a w x t : ℝ} (hp : 1 / 2 ≤ 1 + t * w) :
    hh1 a w x t ^ 2 ≤ 2 * (a ^ 2 + w ^ 2) * (1 + (x - t * a) ^ 2) ^ 2 := by
  rw [hh1]
  generalize 1 + t * w = p at hp ⊢
  generalize x - t * a = z
  have hp0 : 0 < p := by linarith
  set i := p⁻¹ with hi
  have hi0 : 0 < i := by positivity
  have hi2 : i ≤ 2 := by rw [hi, inv_le_comm₀ hp0 two_pos]; linarith
  have e : -w / (4 * p) + a * z / (2 * p) + w * z ^ 2 / (4 * p ^ 2) =
      a * (z * i / 2) + w * (z ^ 2 * i ^ 2 / 4 - i / 4) := by
    rw [hi]; field_simp; ring
  have b1 : (z * i / 2) ^ 2 ≤ (1 + z ^ 2) ^ 2 := by
    have : (z * i / 2) ^ 2 = z ^ 2 * (i / 2) ^ 2 := by ring
    rw [this]
    have h1 : (i / 2) ^ 2 ≤ 1 := by nlinarith
    nlinarith [sq_nonneg z, sq_nonneg (z ^ 2), mul_le_mul_of_nonneg_left h1 (sq_nonneg z)]
  have b2 : (z ^ 2 * i ^ 2 / 4 - i / 4) ^ 2 ≤ (1 + z ^ 2) ^ 2 := by
    have h1 : i ^ 2 / 4 ≤ 1 := by nlinarith
    have h2 : 0 ≤ i ^ 2 / 4 := by positivity
    have h3 : 0 ≤ z ^ 2 * i ^ 2 / 4 := by positivity
    have h4 : z ^ 2 * i ^ 2 / 4 ≤ z ^ 2 := by nlinarith [mul_le_mul_of_nonneg_left h1 (sq_nonneg z)]
    exact sq_le_sq' (by nlinarith [sq_nonneg z]) (by nlinarith [sq_nonneg z])
  rw [e]
  nlinarith [sq_nonneg (a * (z ^ 2 * i ^ 2 / 4 - i / 4) - w * (z * i / 2)), sq_nonneg a, sq_nonneg w,
    mul_le_mul_of_nonneg_left b1 (sq_nonneg a), mul_le_mul_of_nonneg_left b2 (sq_nonneg w),
    mul_le_mul_of_nonneg_left b1 (sq_nonneg w), mul_le_mul_of_nonneg_left b2 (sq_nonneg a),
    sq_nonneg (a * (z * i / 2) - w * (z ^ 2 * i ^ 2 / 4 - i / 4))]

theorem hh2_abs {a w x t : ℝ} (hp : 1 / 2 ≤ 1 + t * w) :
    |hh2 a w x t| ≤ 6 * (a ^ 2 + w ^ 2) * (1 + (x - t * a) ^ 2) ^ 2 := by
  rw [hh2]
  generalize 1 + t * w = p at hp ⊢
  generalize x - t * a = z
  have hp0 : 0 < p := by linarith
  set i := p⁻¹ with hi
  have hi0 : 0 < i := by positivity
  have hi2 : i ≤ 2 := by rw [hi, inv_le_comm₀ hp0 two_pos]; linarith
  have h1 : i ^ 2 ≤ 4 := by nlinarith
  have h3 : i ^ 3 ≤ 8 := by
    calc i ^ 3 ≤ 2 ^ 3 := pow_le_pow_left₀ hi0.le hi2 3
      _ = 8 := by norm_num
  have e : w ^ 2 / (4 * p ^ 2) - a ^ 2 / (2 * p) - a * w * z / p ^ 2 -
      w ^ 2 * z ^ 2 / (2 * p ^ 3) = w ^ 2 * i ^ 2 / 4 - a ^ 2 * i / 2 - a * w * z * i ^ 2 -
      w ^ 2 * z ^ 2 * i ^ 3 / 2 := by rw [hi]; field_simp
  have c1 : w ^ 2 * i ^ 2 / 4 ≤ w ^ 2 := by nlinarith [sq_nonneg w]
  have c1' : 0 ≤ w ^ 2 * i ^ 2 / 4 := by positivity
  have c2 : a ^ 2 * i / 2 ≤ a ^ 2 := by nlinarith [sq_nonneg a]
  have c2' : 0 ≤ a ^ 2 * i / 2 := by positivity
  have c3 : |a * w * z * i ^ 2| ≤ (a ^ 2 + w ^ 2) * (1 + z ^ 2) := by
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg i)]
    have k1 : |a| * |w| ≤ (a ^ 2 + w ^ 2) / 2 := by
      nlinarith [sq_nonneg (|a| - |w|), sq_abs a, sq_abs w]
    have k2 : |z| ≤ (1 + z ^ 2) / 2 := by nlinarith [sq_nonneg (|z| - 1), sq_abs z]
    calc _ ≤ (a ^ 2 + w ^ 2) / 2 * ((1 + z ^ 2) / 2) * 4 := by gcongr
      _ = _ := by ring
  have c4 : w ^ 2 * z ^ 2 * i ^ 3 / 2 ≤ 4 * (w ^ 2 * z ^ 2) := by
    nlinarith [mul_nonneg (sq_nonneg w) (sq_nonneg z)]
  have c4' : 0 ≤ w ^ 2 * z ^ 2 * i ^ 3 / 2 := by positivity
  obtain ⟨c5, c6⟩ := abs_le.1 c3
  have hS : 0 ≤ a ^ 2 + w ^ 2 := by positivity
  have hz1 : 1 + z ^ 2 ≤ (1 + z ^ 2) ^ 2 := by nlinarith [sq_nonneg z, sq_nonneg (z ^ 2)]
  have hfin : a ^ 2 + w ^ 2 + (a ^ 2 + w ^ 2) * (1 + z ^ 2) + 4 * (w ^ 2 * z ^ 2) ≤
      6 * (a ^ 2 + w ^ 2) * (1 + z ^ 2) ^ 2 := by
    nlinarith [mul_le_mul_of_nonneg_left hz1 hS, mul_nonneg (sq_nonneg a) (sq_nonneg z),
      mul_nonneg (sq_nonneg w) (sq_nonneg z)]
  rw [e, abs_le]; constructor <;> nlinarith [sq_nonneg a, sq_nonneg w]

/-- `√` of the normal density with mean `a` and variance `v`. -/
def rootN (a v x : ℝ) : ℝ := √((√(2 * Real.pi * v))⁻¹ * Real.exp (-(x - a) ^ 2 / (2 * v)))

theorem rootN_eq {a v : ℝ} (hv : 0 < v) (x : ℝ) : rootN a v x = Real.exp (hh a (v - 1) x 1) := by
  have hpi := Real.pi_pos
  have h0 : 0 < 2 * Real.pi * v := by positivity
  have h1 : (√(2 * Real.pi * v))⁻¹ = Real.exp (-(1 / 2) * Real.log (2 * Real.pi * v)) := by
    rw [neg_mul, Real.exp_neg, mul_comm (1 / 2) (Real.log _), ← Real.rpow_def_of_pos h0,
      ← Real.sqrt_eq_rpow]
  rw [rootN, h1, ← Real.exp_add, ← Real.exp_half, hh]
  congr 1
  have : 1 + 1 * (v - 1) = v := by ring
  rw [this]; field_simp; ring

theorem root_phi_eq (a w x : ℝ) : √(phi x) = Real.exp (hh a w x 0) := by
  have h := rootN_eq (a := 0) one_pos x
  have e : rootN 0 1 x = √(phi x) := by rw [rootN, phi]; simp
  rw [← e, h]; simp [hh]

/-- The remainder of the first-order expansion. -/
def Rfit (a v x : ℝ) : ℝ :=
  rootN a v x - √(phi x) - √(phi x) * (a * x / 2 + (v - 1) * (x ^ 2 - 1) / 4)

theorem Rfit_near : ∃ C ≥ 0, ∀ a v x : ℝ, |a| ≤ 1 → |v - 1| ≤ 1 / 2 →
    |Rfit a v x| ≤ C * (a ^ 2 + (v - 1) ^ 2) * Real.exp (-(1 / 24) * x ^ 2) := by
  obtain ⟨C, hC, h⟩ := pow_absorb (a := 1) (p := 1 / 12) zero_le_one (by norm_num)
  refine ⟨24 * C * Real.exp (1 / 12), by positivity, fun a v x ha hv => ?_⟩
  set w := v - 1 with hw
  obtain ⟨hw1, hw2⟩ := abs_le.1 hv
  have hv0 : 0 < v := by linarith
  have hpt : ∀ t ∈ Set.Icc (0 : ℝ) 1, 1 / 2 ≤ 1 + t * w ∧ 1 + t * w ≤ 3 / 2 := fun t ht => by
    obtain ⟨h1, h2⟩ := ht; constructor <;> nlinarith
  have hS : 0 ≤ a ^ 2 + w ^ 2 := by positivity
  have key := taylor2 (γ := fun t => Real.exp (hh a w x t))
    (γ' := fun t => Real.exp (hh a w x t) * hh1 a w x t)
    (γ'' := fun t => Real.exp (hh a w x t) * hh1 a w x t * hh1 a w x t +
      Real.exp (hh a w x t) * hh2 a w x t)
    (M := 24 * C * Real.exp (1 / 12) * (a ^ 2 + w ^ 2) * Real.exp (-(1 / 24) * x ^ 2))
    (fun t ht => (hasDeriv_hh (by linarith [(hpt t ht).1])).exp)
    (fun t ht => ((hasDeriv_hh (by linarith [(hpt t ht).1])).exp).mul
      (hasDeriv_hh1 (by linarith [(hpt t ht).1]))) (fun t ht => by
      obtain ⟨p1, p2⟩ := hpt t ht
      have hp0 : 0 < 1 + t * w := by linarith
      set z := x - t * a with hz
      have b1 := hh1_abs (a := a) (w := w) (x := x) p1
      have b2 := hh2_abs (a := a) (w := w) (x := x) p1
      rw [← hz] at b1 b2
      have b3 : Real.exp (hh a w x t) ≤ Real.exp (-(1 / 6) * z ^ 2) := by
        refine Real.exp_le_exp.2 ?_
        have l1 : 0 ≤ Real.log (2 * Real.pi * (1 + t * w)) := by
          refine Real.log_nonneg ?_
          nlinarith [Real.pi_gt_three]
        have l2 : 1 / 6 * z ^ 2 ≤ z ^ 2 / (4 * (1 + t * w)) := by
          rw [le_div_iff₀ (by positivity)]; nlinarith [sq_nonneg z]
        rw [hh, ← hz]; linarith
      have b4 : (1 + z ^ 2) ^ 2 ≤ 3 * (C * Real.exp (1 / 12 * z ^ 2)) := by
        have := h z; rw [one_mul] at this
        nlinarith [sq_nonneg (z ^ 4 - 1), sq_nonneg (z ^ 2 - 1)]
      have b5 : |Real.exp (hh a w x t) * hh1 a w x t * hh1 a w x t +
          Real.exp (hh a w x t) * hh2 a w x t| ≤
          Real.exp (hh a w x t) * (8 * (a ^ 2 + w ^ 2) * (1 + z ^ 2) ^ 2) := by
        have : Real.exp (hh a w x t) * hh1 a w x t * hh1 a w x t +
          Real.exp (hh a w x t) * hh2 a w x t =
          Real.exp (hh a w x t) * (hh1 a w x t ^ 2 + hh2 a w x t) := by ring
        rw [this, abs_mul, abs_of_pos (Real.exp_pos _)]
        refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans ?_) (Real.exp_pos _).le
        rw [abs_of_nonneg (sq_nonneg _)]; linarith
      have b6 : -(1 / 12) * z ^ 2 ≤ 1 / 12 + -(1 / 24) * x ^ 2 := by
        have h1 : (t * a) ^ 2 ≤ 1 := by
          have h2 : |t * a| ≤ 1 := by
            rw [abs_mul, abs_of_nonneg ht.1]; exact mul_le_one₀ ht.2 (abs_nonneg _) ha
          rw [← sq_abs]; exact pow_le_one₀ (abs_nonneg _) h2
        have h3 : x = z + t * a := by rw [hz]; ring
        have h4 : x ^ 2 ≤ 2 * z ^ 2 + 2 * (t * a) ^ 2 := by
          rw [h3]; nlinarith [sq_nonneg (z - t * a)]
        linarith
      calc _ ≤ _ := b5
        _ ≤ Real.exp (-(1 / 6) * z ^ 2) * (8 * (a ^ 2 + w ^ 2) *
              (3 * (C * Real.exp (1 / 12 * z ^ 2)))) := by gcongr
        _ = 24 * C * (a ^ 2 + w ^ 2) * Real.exp (-(1 / 12) * z ^ 2) := by
            have : Real.exp (-(1 / 12) * z ^ 2) =
              Real.exp (-(1 / 6) * z ^ 2) * Real.exp (1 / 12 * z ^ 2) := by
              rw [← Real.exp_add]; congr 1; ring
            rw [this]; ring
        _ ≤ 24 * C * (a ^ 2 + w ^ 2) * (Real.exp (1 / 12) * Real.exp (-(1 / 24) * x ^ 2)) := by
            gcongr; rw [← Real.exp_add]; exact Real.exp_le_exp.2 b6
        _ = _ := by ring)
  have e : Rfit a v x = Real.exp (hh a w x 1) - Real.exp (hh a w x 0) -
      Real.exp (hh a w x 0) * hh1 a w x 0 := by
    rw [Rfit, rootN_eq hv0, ← root_phi_eq a w x]; simp only [hh1]
    congr 1; rw [← hw]; ring_nf
  rw [e]; exact key

theorem rootN_sq {a v : ℝ} (hv : 0 < v) : ∫⁻ x, ENNReal.ofReal (rootN a v x ^ 2) = 1 := by
  have := lintegral_gaussianPDFReal_eq_one a (v := ⟨v, hv.le⟩) (by
    intro h; exact hv.ne' (congrArg NNReal.toReal h))
  rw [← this]
  refine lintegral_congr fun x => ?_
  rw [rootN, Real.sq_sqrt (by positivity)]; rfl

theorem measurable_rootN (a v : ℝ) : Measurable (rootN a v) := by unfold rootN; fun_prop

theorem Rfit_global : ∃ C ≥ 0, ∀ a v : ℝ, 0 < v →
    ∫⁻ x, ENNReal.ofReal (Rfit a v x ^ 2) ≤ ENNReal.ofReal (C * (mm v + a ^ 4)) := by
  obtain ⟨C, hC, h⟩ := Rfit_near
  have hP := prob_phi
  have hpm := measurable_phi
  set J := ∫ x : ℝ, Real.exp (-(1 / 12) * x ^ 2)
  have hJ : 0 ≤ J := integral_nonneg fun x => (Real.exp_pos _).le
  have hJi : Integrable fun x : ℝ => Real.exp (-(1 / 12) * x ^ 2) :=
    integrable_exp_neg_mul_sq (by norm_num)
  refine ⟨2 * C ^ 2 * J + 200, by positivity, fun a v hv => ?_⟩
  have hm := mm_nonneg v
  have ha4 : 0 ≤ a ^ 4 := by positivity
  by_cases hc : |a| ≤ 1 ∧ |v - 1| ≤ 1 / 2
  · have hm4 := mm_near (v := v) (by linarith [hc.2])
    calc _ ≤ ∫⁻ x, ENNReal.ofReal ((C * (a ^ 2 + (v - 1) ^ 2)) ^ 2 * Real.exp (-(1 / 12) * x ^ 2)) := by
          refine lintegral_mono fun x => ENNReal.ofReal_le_ofReal ?_
          have := pow_le_pow_left₀ (abs_nonneg _) (h a v x hc.1 hc.2) 2
          rw [sq_abs, mul_pow _ (Real.exp _), ← Real.exp_nat_mul] at this
          refine this.trans_eq ?_
          congr 2; push_cast; ring
      _ = ENNReal.ofReal ((C * (a ^ 2 + (v - 1) ^ 2)) ^ 2 * J) := by
          rw [← ofReal_integral_eq_lintegral_ofReal (hJi.const_mul _)
            (ae_of_all _ fun x => by positivity), integral_const_mul]
      _ ≤ _ := by
          refine ENNReal.ofReal_le_ofReal ?_
          rw [hm4]
          have h1 : (a ^ 2 + (v - 1) ^ 2) ^ 2 ≤ 2 * ((v - 1) ^ 4 + a ^ 4) := by
            nlinarith [sq_nonneg (a ^ 2 - (v - 1) ^ 2)]
          have h2 : 0 ≤ (v - 1) ^ 4 := by positivity
          calc _ = C ^ 2 * J * (a ^ 2 + (v - 1) ^ 2) ^ 2 := by ring
            _ ≤ C ^ 2 * J * (2 * ((v - 1) ^ 4 + a ^ 4)) := by gcongr
            _ ≤ _ := by nlinarith
  · -- the far case
    set u := v - 1 with hu
    have hbd : 6 + 3 / 2 * a ^ 2 + 3 / 4 * u ^ 2 ≤ 200 * (mm v + a ^ 4) := by
      by_cases hv1 : |u| ≤ 1 / 2
      · have ha1 : 1 < |a| := by
          by_contra h1; exact hc ⟨not_lt.1 h1, hv1⟩
        have h2 : 1 ≤ a ^ 2 := by rw [← sq_abs]; nlinarith
        have h3 : u ^ 2 ≤ 1 := by rw [← sq_abs]; nlinarith [abs_nonneg u]
        nlinarith
      · push Not at hv1
        have h2 := mm_far (v := v) hv1.le
        have h3 : 1 / 4 ≤ u ^ 2 := by rw [← sq_abs]; nlinarith
        rw [← hu] at h2
        nlinarith [sq_nonneg (a ^ 2 - 1)]
    have mR := measurable_rootN a v
    have e1 : ∫⁻ x, ENNReal.ofReal (3 * phi x) = ENNReal.ofReal 3 := by
      simp_rw [ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 3)]
      rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_phi, mul_one]
    have hp1 : Integrable fun x => phi x * x ^ 2 := by
      have := (integrable_law_iff isDensity_phi _).1 (int_pow 2); simpa using this
    have hp2 : Integrable fun x => phi x * (x ^ 2 - 1) ^ 2 := by
      have := (integrable_law_iff isDensity_phi _).1 int_he2_sq; simpa using this
    have v1 : ∫ x, phi x * x ^ 2 = 1 := by
      have := mean_sq; rw [integral_law isDensity_phi] at this; simpa using this
    have v2 : ∫ x, phi x * (x ^ 2 - 1) ^ 2 = 2 := by
      have := mean_he2_sq; rw [integral_law isDensity_phi] at this; simpa using this
    have i12 : Integrable fun x => 3 / 2 * a ^ 2 * (phi x * x ^ 2) +
        3 / 8 * u ^ 2 * (phi x * (x ^ 2 - 1) ^ 2) := (hp1.const_mul _).add (hp2.const_mul _)
    have e2 : ∫⁻ x, ENNReal.ofReal (3 / 2 * a ^ 2 * (phi x * x ^ 2) +
        3 / 8 * u ^ 2 * (phi x * (x ^ 2 - 1) ^ 2)) = ENNReal.ofReal (3 / 2 * a ^ 2 + 3 / 4 * u ^ 2) := by
      rw [← ofReal_integral_eq_lintegral_ofReal i12 (ae_of_all _ fun x => by
        have := (phi_pos x).le; positivity), integral_add (hp1.const_mul _) (hp2.const_mul _),
        integral_const_mul, integral_const_mul, v1, v2]
      congr 1; ring
    calc _ ≤ ∫⁻ x, (ENNReal.ofReal 3 * ENNReal.ofReal (rootN a v x ^ 2) + ENNReal.ofReal (3 * phi x) +
          ENNReal.ofReal (3 / 2 * a ^ 2 * (phi x * x ^ 2) +
            3 / 8 * u ^ 2 * (phi x * (x ^ 2 - 1) ^ 2))) := by
          refine lintegral_mono fun x => ?_
          have hφ := (phi_pos x).le
          rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity),
            ← ENNReal.ofReal_add (by positivity) (by positivity)]
          refine ENNReal.ofReal_le_ofReal ?_
          set q := a * x / 2 + u * (x ^ 2 - 1) / 4
          have hq : q ^ 2 ≤ a ^ 2 * x ^ 2 / 2 + u ^ 2 * (x ^ 2 - 1) ^ 2 / 8 := by
            simp only [q]; nlinarith [sq_nonneg (a * x / 2 - u * (x ^ 2 - 1) / 4)]
          have h3 : Rfit a v x ^ 2 ≤ 3 * rootN a v x ^ 2 + 3 * √(phi x) ^ 2 + 3 * (√(phi x) * q) ^ 2 := by
            have : Rfit a v x = rootN a v x - √(phi x) - √(phi x) * q := rfl
            rw [this]
            nlinarith [sq_nonneg (rootN a v x + √(phi x)), sq_nonneg (rootN a v x + √(phi x) * q),
              sq_nonneg (√(phi x) - √(phi x) * q)]
          rw [mul_pow, sqrt_phi_sq] at h3
          have h4 := mul_le_mul_of_nonneg_left hq hφ
          linarith
      _ = ENNReal.ofReal 3 + ENNReal.ofReal 3 + ENNReal.ofReal (3 / 2 * a ^ 2 + 3 / 4 * u ^ 2) := by
          have m1 : Measurable fun x => ENNReal.ofReal 3 * ENNReal.ofReal (rootN a v x ^ 2) := by
            fun_prop
          have m2 : Measurable fun x => ENNReal.ofReal 3 * ENNReal.ofReal (rootN a v x ^ 2) +
              ENNReal.ofReal (3 * phi x) := by fun_prop
          rw [lintegral_add_left m2, lintegral_add_left m1,
            lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, rootN_sq hv, mul_one, e1, e2]
      _ = ENNReal.ofReal (6 + 3 / 2 * a ^ 2 + 3 / 4 * u ^ 2) := by
          rw [← ENNReal.ofReal_add (by norm_num) (by norm_num),
            ← ENNReal.ofReal_add (by norm_num) (by positivity)]
          congr 1; ring
      _ ≤ _ := by
          refine ENNReal.ofReal_le_ofReal (hbd.trans ?_)
          have : 0 ≤ 2 * C ^ 2 * J := by positivity
          have h5 : 0 ≤ mm v + a ^ 4 := by positivity
          nlinarith [mul_nonneg this h5]

/-! ### The limit -/

/-- The influence function of the fitted normal density. -/
def etaFit (x y : ℝ) : ℝ := x * y / 2 + (x ^ 2 - 1) * (y ^ 2 - 1) / 4

theorem infl_etaFit : Infl etaFit := by
  have hP := prob_phi
  have i1 : Integrable (fun y : ℝ => y) (law phi) := by simpa using int_pow 1
  have i2 : Integrable (fun y : ℝ => y ^ 2 - 1) (law phi) := (int_pow 2).sub (integrable_const _)
  refine ⟨by unfold etaFit; simp only [Function.uncurry_def]; fun_prop, fun x => ?_, ?_⟩
  · have e : ∀ y, etaFit x y = x / 2 * y + (x ^ 2 - 1) / 4 * (y ^ 2 - 1) := fun y => by
      rw [etaFit]; ring
    simp_rw [e]
    rw [integral_add (i1.const_mul _) (i2.const_mul _), integral_const_mul, integral_const_mul,
      mean_id, mean_he2]; ring
  · have e : (fun p : ℝ × ℝ => etaFit p.1 p.2 ^ 2) = fun p => 1 / 4 * (p.1 ^ 2 * p.2 ^ 2) +
        1 / 4 * (p.1 * (p.1 ^ 2 - 1) * (p.2 * (p.2 ^ 2 - 1))) +
        1 / 16 * ((p.1 ^ 2 - 1) ^ 2 * (p.2 ^ 2 - 1) ^ 2) := by ext p; rw [etaFit]; ring
    rw [e]
    exact ((((int_pow 2).mul_prod (int_pow 2)).const_mul _).add
      ((int_y_he2.mul_prod int_y_he2).const_mul _)).add ((int_he2_sq.mul_prod int_he2_sq).const_mul _)

theorem limitRisk_fit (hg : Dir g B) (g1 : ∫ y, g y * y ∂law phi = 0)
    (g2 : ∫ y, g y * y ^ 2 ∂law phi = 0) :
    limitRisk etaFit g β = 1 / 2 + β ^ 2 / 4 * ∫ x, g x ^ 2 ∂law phi := by
  have hP := prob_phi
  have i1 : Integrable (fun y : ℝ => y) (law phi) := by simpa using int_pow 1
  have a1 : ∀ x, ∫ y, etaFit x y ^ 2 ∂law phi = 1 / 4 * x ^ 2 + 1 / 8 * (x ^ 2 - 1) ^ 2 := fun x => by
    have e : ∀ y, etaFit x y ^ 2 = x ^ 2 / 4 * y ^ 2 + x * (x ^ 2 - 1) / 4 * (y * (y ^ 2 - 1)) +
      (x ^ 2 - 1) ^ 2 / 16 * (y ^ 2 - 1) ^ 2 := fun y => by rw [etaFit]; ring
    simp_rw [e]
    rw [integral_add3 ((int_pow 2).const_mul _) (int_y_he2.const_mul _) (int_he2_sq.const_mul _),
      integral_const_mul, integral_const_mul, integral_const_mul, mean_sq, mean_y_he2, mean_he2_sq]
    ring
  have a2 : ∀ x, resp etaFit g x = 0 := fun x => by
    have j1 := hg.integrable_mul i1
    have j2 := hg.integrable_mul (int_pow 2)
    have j3 := hg.integrable_mul (integrable_const (1 : ℝ) (μ := law phi))
    simp only [smul_eq_mul, mul_one] at j1 j2 j3
    have e : ∀ y, g y * etaFit x y = x / 2 * (g y * y) + (x ^ 2 - 1) / 4 * (g y * y ^ 2) +
      -((x ^ 2 - 1) / 4) * g y := fun y => by rw [etaFit]; ring
    rw [resp]; simp_rw [e]
    rw [integral_add3 (j1.const_mul _) (j2.const_mul _) (j3.const_mul _), integral_const_mul,
      integral_const_mul, integral_const_mul, g1, g2, hg.mean]; ring
  rw [limitRisk]; simp_rw [a1, a2]
  rw [integral_add ((int_pow 2).const_mul _) (int_he2_sq.const_mul _), integral_const_mul,
    integral_const_mul, mean_sq, mean_he2_sq]
  have : ∀ x, (0 - g x / 2) ^ 2 = 1 / 4 * g x ^ 2 := fun x => by ring
  simp_rw [this]; rw [integral_const_mul]; ring

theorem measurable_fitted : Measurable (Function.uncurry (fitted (n := n))) := by
  have h1 := measurable_vhat (n := n)
  have h2 := measurable_xbar (n := n)
  unfold fitted; simp only [Function.uncurry_def]; fun_prop

theorem fit_error : ∃ C ≥ 0, ∀ n : ℕ, 0 < n → ∀ X : Fin n → ℝ, 0 < vhat X →
    ∫⁻ x, ENNReal.ofReal ((√(fitted X x) - √(phi x) - √(phi x) * ((n : ℝ)⁻¹ *
      ∑ i, etaFit x (X i))) ^ 2) ≤ ENNReal.ofReal (C * (m2c X ^ 4 + xbar X ^ 4)) := by
  obtain ⟨C, hC, h⟩ := Rfit_global
  refine ⟨2 * (9 * C) + 1, by positivity, fun n hn X hv => ?_⟩
  have hmm : mm (vhat X) ≤ 8 * m2c X ^ 4 + 8 * xbar X ^ 4 := by rw [vhat_eq hn X]; exact mm_le _ _
  have hm := mm_nonneg (vhat X)
  have p1 : 0 ≤ m2c X ^ 4 := by positivity
  have p2 : 0 ≤ xbar X ^ 4 := by positivity
  have hav : ∀ x, (n : ℝ)⁻¹ * ∑ i, etaFit x (X i) = xbar X * x / 2 + m2c X * (x ^ 2 - 1) / 4 := by
    intro x
    have : ∀ i, etaFit x (X i) = x / 2 * X i + (x ^ 2 - 1) / 4 * (X i ^ 2 - 1) := fun i => by
      rw [etaFit]; ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, xbar, m2c]; ring
  have e : ∀ x, √(fitted X x) - √(phi x) - √(phi x) * ((n : ℝ)⁻¹ * ∑ i, etaFit x (X i)) =
      Rfit (xbar X) (vhat X) x - √(phi x) * (xbar X ^ 2 * (x ^ 2 - 1) / 4) := by
    intro x
    have h1 : √(fitted X x) = rootN (xbar X) (vhat X) x := rfl
    rw [hav, h1, Rfit, vhat_eq hn X]; ring
  simp_rw [e]
  have hpm := measurable_phi
  have mR : Measurable (Rfit (xbar X) (vhat X)) := by
    have := measurable_rootN (xbar X) (vhat X); unfold Rfit; fun_prop
  have hp2 : Integrable fun x => phi x * (x ^ 2 - 1) ^ 2 := by
    have := (integrable_law_iff isDensity_phi _).1 int_he2_sq; simpa using this
  have v2 : ∫ x, phi x * (x ^ 2 - 1) ^ 2 = 2 := by
    have := mean_he2_sq; rw [integral_law isDensity_phi] at this; simpa using this
  calc _ ≤ ∫⁻ x, (ENNReal.ofReal 2 * ENNReal.ofReal (Rfit (xbar X) (vhat X) x ^ 2) +
        ENNReal.ofReal (xbar X ^ 4 / 8 * (phi x * (x ^ 2 - 1) ^ 2))) := by
        refine lintegral_mono fun x => ?_
        have hφ := (phi_pos x).le
        rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have h2 := sqrt_phi_sq x
        have h3 : (√(phi x) * (xbar X ^ 2 * (x ^ 2 - 1) / 4)) ^ 2 =
          xbar X ^ 4 / 16 * (phi x * (x ^ 2 - 1) ^ 2) := by rw [mul_pow, h2]; ring
        nlinarith [sq_nonneg (Rfit (xbar X) (vhat X) x + √(phi x) * (xbar X ^ 2 * (x ^ 2 - 1) / 4))]
    _ ≤ ENNReal.ofReal 2 * ENNReal.ofReal (C * (mm (vhat X) + xbar X ^ 4)) +
          ENNReal.ofReal (xbar X ^ 4 / 8 * 2) := by
        rw [lintegral_add_left (by fun_prop), lintegral_const_mul' _ _ ENNReal.ofReal_ne_top,
          ← ofReal_integral_eq_lintegral_ofReal (hp2.const_mul _) (ae_of_all _ fun x => by
            have := (phi_pos x).le; positivity), integral_const_mul, v2]
        gcongr
        exact h _ _ hv
    _ ≤ _ := by
        rw [← ENNReal.ofReal_mul (by norm_num), ← ENNReal.ofReal_add (by positivity) (by positivity)]
        refine ENNReal.ofReal_le_ofReal ?_
        have : C * (mm (vhat X) + xbar X ^ 4) ≤ C * (9 * (m2c X ^ 4 + xbar X ^ 4)) := by
          gcongr; linarith
        linarith

/-- **Theorem 4, fitted Gaussian.** Along `f_n = φ(1 + βg/√n)`, with `g` bounded and orthogonal to
`1, x, x²`, the fitted normal density has `2n E H² → 1/2 + (β²/4) ∫ g² φ`. -/
theorem theorem4_fitted (hg : Dir g B) (g1 : ∫ y, g y * y ∂law phi = 0)
    (g2 : ∫ y, g y * y ^ 2 ∂law phi = 0) (β : ℝ) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) * hrisk (fitted (n := n)) (pert g (β / √n))) atTop
      (𝓝 (ENNReal.ofReal (1 / 2 + β ^ 2 / 4 * ∫ x, g x ^ 2 ∂law phi))) := by
  rw [← limitRisk_fit hg g1 g2]
  obtain ⟨C, hC, hb⟩ := fit_error
  refine limit_of_linearization infl_etaFit hg (fun n => measurable_fitted) ?_
  have hlim := ENNReal.Tendsto.const_mul ((m2c_limit (β := β) hg).add (xbar_limit (β := β) hg))
    (Or.inr (ENNReal.ofReal_ne_top (r := C)))
  simp only [add_zero, mul_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_small_eps β B, eventually_ge_atTop 2] with n hn h2
  have hf := hg.isDensity hn.2
  have hv := ae_vhat_pos hf h2
  have ma := (measurable_m2c (n := n)).pow_const 4 |>.ennreal_ofReal
  calc _ ≤ (n : ℝ≥0∞) * ∫⁻ X, ENNReal.ofReal C * (ENNReal.ofReal (m2c X ^ 4) +
        ENNReal.ofReal (xbar X ^ 4)) ∂sample (pert g (β / √n)) n := by
        refine mul_le_mul_right (lintegral_mono_ae ?_) _
        filter_upwards [hv] with X hX
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_mul hC]
        exact hb n hn.1 X hX
    _ = _ := by
        rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_add_left ma]; ring

end SquaredKernel
