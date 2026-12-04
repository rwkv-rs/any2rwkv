module

public import Mathlib.Analysis.Calculus.Gradient.Basic
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic

/-! Affine homotopies and convergence of full-gradient descent. -/

@[expose] public section

open Finset
open scoped InnerProductSpace RealInnerProductSpace

namespace Proofs

section Homotopy

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Interpolate between source and target in the vector space of the interpolated quantities. -/
def homotopy (source target : E) (lambda : ℝ) : E :=
  (1 - lambda) • source + lambda • target

@[simp] theorem homotopy_zero (source target : E) : homotopy source target 0 = source := by
  simp [homotopy]

@[simp] theorem homotopy_one (source target : E) : homotopy source target 1 = target := by
  simp [homotopy]

theorem homotopy_norm_sub (source target : E) (a b : ℝ) :
    ‖homotopy source target a - homotopy source target b‖ =
      |a - b| * ‖target - source‖ := by
  have h : homotopy source target a - homotopy source target b =
      (a - b) • (target - source) := by
    unfold homotopy
    module
  rw [h, norm_smul, Real.norm_eq_abs]

theorem homotopy_lipschitz (source target : E) :
    LipschitzWith ‖target - source‖₊ (homotopy source target) := by
  apply LipschitzWith.of_dist_le_mul
  intro a b
  rw [dist_eq_norm, Real.dist_eq, homotopy_norm_sub, mul_comm]
  rfl

end Homotopy

section GradientDescent

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
variable {F : E → ℝ} {grad : E → E} {L eta : ℝ}

/-- The smoothness inequality derived from a globally Lipschitz gradient. -/
theorem smoothness_bound (hgrad : ∀ x, HasGradientAt F (grad x) x)
    (hsmooth : ∀ x y, ‖grad x - grad y‖ ≤ L * ‖x - y‖) (x v : E) :
    F (x + v) ≤ F x + ⟪grad x, v⟫_ℝ + L / 2 * ‖v‖ ^ 2 := by
  let remainder (t : ℝ) :=
    F (x + t • v) - F x - t * ⟪grad x, v⟫_ℝ - L / 2 * t ^ 2 * ‖v‖ ^ 2
  let slope (t : ℝ) := ⟪grad (x + t • v) - grad x, v⟫_ℝ - L * t * ‖v‖ ^ 2
  have hderiv (t : ℝ) : HasDerivAt remainder (slope t) t := by
    have hline : HasDerivAt (fun u : ℝ => x + u • v) v t := by
      simpa using ((hasDerivAt_id t).smul_const v).const_add x
    have hF : HasDerivAt (fun u : ℝ => F (x + u • v)) ⟪grad (x + t • v), v⟫_ℝ t := by
      simpa [Function.comp_def, InnerProductSpace.toDual_apply_apply] using
        (hgrad (x + t • v)).hasFDerivAt.comp_hasDerivAt t hline
    have h := ((hF.sub_const (F x)).sub ((hasDerivAt_id t).mul_const
      ⟪grad x, v⟫_ℝ)).sub ((((hasDerivAt_id t).pow 2).const_mul (L / 2)).mul_const
      (‖v‖ ^ 2))
    convert h using 1
    · rfl
    · simp only [slope, inner_sub_left, id_eq]
      ring
  have hnonpos (t : ℝ) (ht : 0 ≤ t) : slope t ≤ 0 := by
    have hdist : ‖x + t • v - x‖ = t * ‖v‖ := by
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht]
    have hLip := hsmooth (x + t • v) x
    rw [hdist] at hLip
    have hinner : ⟪grad (x + t • v) - grad x, v⟫_ℝ ≤ L * (t * ‖v‖) * ‖v‖ :=
      (real_inner_le_norm _ _).trans (mul_le_mul_of_nonneg_right hLip (norm_nonneg v))
    dsimp [slope]
    linarith only [hinner, show L * (t * ‖v‖) * ‖v‖ = L * t * ‖v‖ ^ 2 by ring]
  have hanti : AntitoneOn remainder (Set.Icc (0 : ℝ) 1) :=
    antitoneOn_of_hasDerivWithinAt_nonpos (convex_Icc _ _)
      (fun t _ => (hderiv t).continuousAt.continuousWithinAt)
      (fun t _ => (hderiv t).hasDerivWithinAt)
      (fun t ht => hnonpos t (interior_subset ht).1)
  have h := hanti (by simp : (0 : ℝ) ∈ Set.Icc 0 1) (by simp : (1 : ℝ) ∈ Set.Icc 0 1)
    (by norm_num : (0 : ℝ) ≤ 1)
  simp [remainder] at h
  linarith

theorem gradient_descent_step (hgrad : ∀ x, HasGradientAt F (grad x) x)
    (hsmooth : ∀ x y, ‖grad x - grad y‖ ≤ L * ‖x - y‖)
    (hL : 0 < L) (heta : 0 < eta) (hstep : eta ≤ 1 / L) (x : E) :
    F (x - eta • grad x) ≤ F x - eta / 2 * ‖grad x‖ ^ 2 := by
  have h := smoothness_bound hgrad hsmooth x ((-eta) • grad x)
  rw [neg_smul, ← sub_eq_add_neg, inner_neg_right, real_inner_smul_right,
    real_inner_self_eq_norm_sq, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_pos heta] at h
  have hLipStep : eta * L ≤ 1 := (le_div_iff₀ hL).mp hstep
  have hquad := mul_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hLipStep)
    (mul_nonneg heta.le (sq_nonneg ‖grad x‖))
  nlinarith only [h, hquad]

/-- The iterates use the exact gradient with a fixed step size. -/
def gradientIterates (grad : E → E) (eta : ℝ) (initial : E) : ℕ → E
  | 0 => initial
  | t + 1 => gradientIterates grad eta initial t - eta • grad (gradientIterates grad eta initial t)

theorem gradient_descent_stationarity
    (hgrad : ∀ x, HasGradientAt F (grad x) x)
    (hsmooth : ∀ x y, ‖grad x - grad y‖ ≤ L * ‖x - y‖)
    (hL : 0 < L) (heta : 0 < eta) (hstep : eta ≤ 1 / L)
    {F_inf : ℝ} (hlower : ∀ x, F_inf ≤ F x) (initial : E) {T : ℕ} (hT : 0 < T) :
    (1 / (T : ℝ)) * (∑ t ∈ range T, ‖grad (gradientIterates grad eta initial t)‖ ^ 2) ≤
      2 * (F initial - F_inf) / (eta * T) := by
  let theta := gradientIterates grad eta initial
  have hsum (n : ℕ) :
      eta / 2 * (∑ t ∈ range n, ‖grad (theta t)‖ ^ 2) ≤ F initial - F (theta n) := by
    induction n with
    | zero => simp [theta, gradientIterates]
    | succ n ih =>
      rw [sum_range_succ, mul_add]
      have h := gradient_descent_step hgrad hsmooth hL heta hstep (theta n)
      change F (theta (n + 1)) ≤ _ at h
      linarith
  have h := (hsum T).trans (sub_le_sub_left (hlower (theta T)) (F initial))
  have hTr : 0 < (T : ℝ) := by exact_mod_cast hT
  have hscaled : (∑ t ∈ range T, ‖grad (theta t)‖ ^ 2) ≤
      2 * (F initial - F_inf) / eta := by
    apply (le_div_iff₀ heta).2
    nlinarith only [h]
  change (1 / (T : ℝ)) * (∑ t ∈ range T, ‖grad (theta t)‖ ^ 2) ≤ _
  rw [one_div, mul_comm, ← div_eq_mul_inv, ← div_div]
  exact div_le_div_of_nonneg_right hscaled hTr.le

theorem gradient_descent_min_iterate
    (hgrad : ∀ x, HasGradientAt F (grad x) x)
    (hsmooth : ∀ x y, ‖grad x - grad y‖ ≤ L * ‖x - y‖)
    (hL : 0 < L) (heta : 0 < eta) (hstep : eta ≤ 1 / L)
    {F_inf : ℝ} (hlower : ∀ x, F_inf ≤ F x) (initial : E) {T : ℕ} (hT : 0 < T) :
    ∃ t < T, ‖grad (gradientIterates grad eta initial t)‖ ^ 2 ≤
      2 * (F initial - F_inf) / (eta * T) := by
  let score (t : ℕ) := ‖grad (gradientIterates grad eta initial t)‖ ^ 2
  let bound := 2 * (F initial - F_inf) / (eta * T)
  have h : (1 / (T : ℝ)) * (∑ t ∈ range T, score t) ≤ bound :=
    gradient_descent_stationarity hgrad hsmooth hL heta hstep hlower initial hT
  change ∃ t < T, score t ≤ bound
  by_contra! hbad
  have hstrict : (∑ t ∈ range T, bound) < ∑ t ∈ range T, score t :=
    sum_lt_sum_of_nonempty ⟨0, mem_range.mpr hT⟩
      (fun t ht => hbad t (mem_range.mp ht))
  simp only [sum_const, card_range, nsmul_eq_mul] at hstrict
  have hTr : 0 < (T : ℝ) := by exact_mod_cast hT
  rw [one_div, mul_comm, ← div_eq_mul_inv] at h
  exact hstrict.not_ge (by simpa only [mul_comm] using (div_le_iff₀ hTr).mp h)

theorem gradient_descent_PL (hgrad : ∀ x, HasGradientAt F (grad x) x)
    (hsmooth : ∀ x y, ‖grad x - grad y‖ ≤ L * ‖x - y‖)
    (hL : 0 < L) (heta : 0 < eta) (hstep : eta ≤ 1 / L)
    {mu F_star : ℝ} (hlower : ∀ x, F_star ≤ F x)
    (hPL : ∀ x, 2 * mu * (F x - F_star) ≤ ‖grad x‖ ^ 2) (initial : E) (T : ℕ) :
    F (gradientIterates grad eta initial T) - F_star ≤
      (1 - mu * eta) ^ T * (F initial - F_star) := by
  let theta := gradientIterates grad eta initial
  let rate := 1 - mu * eta
  have hcontract (t : ℕ) : F (theta (t + 1)) - F_star ≤ rate * (F (theta t) - F_star) := by
    have h := gradient_descent_step hgrad hsmooth hL heta hstep (theta t)
    change F (theta (t + 1)) ≤ _ at h
    have hpl := mul_le_mul_of_nonneg_left (hPL (theta t)) (by positivity : 0 ≤ eta / 2)
    dsimp [rate]
    nlinarith only [h, hpl]
  change F (theta T) - F_star ≤ rate ^ T * (F initial - F_star)
  by_cases hrate : 0 ≤ rate
  · induction T with
    | zero => simp [theta, gradientIterates]
    | succ t ih =>
      calc
        _ ≤ rate * (F (theta t) - F_star) := hcontract t
        _ ≤ rate * (rate ^ t * (F initial - F_star)) := mul_le_mul_of_nonneg_left ih hrate
        _ = _ := by rw [pow_succ]; ring
  · have hzero (t : ℕ) : F (theta t) - F_star = 0 := by
      have hgap := sub_nonneg.mpr (hlower (theta t))
      have hnext := sub_nonneg.mpr (hlower (theta (t + 1)))
      by_contra h
      exact (mul_neg_of_neg_of_pos (lt_of_not_ge hrate)
        (lt_of_le_of_ne hgap (Ne.symm h))).not_ge (hnext.trans (hcontract t))
    rw [hzero T, show F initial - F_star = 0 from hzero 0, mul_zero]

end GradientDescent

/-- Unroll a scalar recurrence with nonnegative multipliers and additive perturbations. -/
theorem affine_recurrence_bound (err a b : ℕ → ℝ) (ha : ∀ i, 0 ≤ a i)
    (hstep : ∀ i, err (i + 1) ≤ a i * err i + b i) (K : ℕ) :
    err K ≤ err 0 * (∏ j ∈ range K, a j) +
      ∑ i ∈ range K, b i * (∏ j ∈ range K with i < j, a j) := by
  classical
  induction K with
  | zero => simp
  | succ k ih =>
    rw [prod_range_succ, sum_range_succ]
    have hlast : (range (k + 1)).filter (fun j => k < j) = ∅ := by
      ext j
      simp only [mem_filter, mem_range, notMem_empty, iff_false]
      omega
    have htail (i : ℕ) (hi : i ∈ range k) :
        (∏ j ∈ range (k + 1) with i < j, a j) =
          (∏ j ∈ range k with i < j, a j) * a k := by
      rw [range_add_one, filter_insert, ite_eq_left (mem_range.mp hi)]
      rw [prod_insert (fun h => (Nat.lt_irrefl k) (mem_range.mp (mem_filter.mp h).1)), mul_comm]
    rw [hlast, prod_empty, mul_one]
    have hsum :
        (∑ i ∈ range k, b i * (∏ j ∈ range (k + 1) with i < j, a j)) =
          (∑ i ∈ range k, b i * (∏ j ∈ range k with i < j, a j)) * a k := by
      rw [sum_mul]
      exact sum_congr rfl fun i hi => by rw [htail i hi, mul_assoc]
    rw [hsum]
    calc
      _ ≤ a k * err k + b k := hstep k
      _ ≤ a k * (err 0 * (∏ j ∈ range k, a j) +
          ∑ i ∈ range k, b i * (∏ j ∈ range k with i < j, a j)) + b k :=
        add_le_add (mul_le_mul_of_nonneg_left ih (ha k)) le_rfl
      _ = _ := by ring

/-- At stage i the objective change costs at most Delta i before contraction by rho i. -/
theorem multistage_homotopy_bound (gap Delta rho : ℕ → ℝ)
    (hrho : ∀ i, rho i ∈ Set.Ico (0 : ℝ) 1)
    (hstage : ∀ i, gap (i + 1) ≤ rho i * (gap i + Delta i)) (K : ℕ) :
    gap K ≤ gap 0 * (∏ j ∈ range K, rho j) +
      ∑ i ∈ range K, (rho i * Delta i) * (∏ j ∈ range K with i < j, rho j) := by
  apply affine_recurrence_bound gap rho (fun i => rho i * Delta i) (fun i => (hrho i).1) _ K
  intro i
  rw [← mul_add]
  exact hstage i

/-- Keep the finite geometric factor when the multiplier and perturbation are uniform. -/
theorem uniform_affine_recurrence_bound (err : ℕ → ℝ) {rho shock : ℝ}
    (hrho : rho ∈ Set.Ico (0 : ℝ) 1) (K : ℕ)
    (hstep : ∀ k < K, err (k + 1) ≤ rho * err k + shock) :
    err K ≤ rho ^ K * err 0 + shock * (1 - rho ^ K) / (1 - rho) := by
  have hden : 1 - rho ≠ 0 := sub_ne_zero.mpr hrho.2.ne'
  induction K with
  | zero => simp
  | succ k ih =>
    have hprefix := ih (fun j hj => hstep j (Nat.lt_succ_of_lt hj))
    calc
      _ ≤ rho * err k + shock := hstep k (Nat.lt_succ_self k)
      _ ≤ rho * (rho ^ k * err 0 + shock * (1 - rho ^ k) / (1 - rho)) + shock :=
        add_le_add_left (mul_le_mul_of_nonneg_left hprefix hrho.1) _
      _ = _ := by rw [pow_succ]; field_simp; ring

section UniformHomotopy

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A uniform stage schedule controls the objective shock by the step length along the homotopy. -/
theorem uniform_homotopy_suboptimality (source target : E) (gap Δ : ℕ → ℝ)
    {K : ℕ} (hK : 0 < K) {rho M : ℝ} (hrho : rho ∈ Set.Ico (0 : ℝ) 1)
    (hM : 0 ≤ M)
    (hshock : ∀ k < K, Δ k ≤ M *
      ‖homotopy source target ((k + 1 : ℕ) / (K : ℝ)) -
        homotopy source target (k / (K : ℝ))‖)
    (hstage : ∀ k < K, gap (k + 1) ≤ rho * (gap k + Δ k)) :
    gap K ≤ rho ^ K * gap 0 + (rho / (1 - rho)) * (M * ‖target - source‖ / K) := by
  have hKr : 0 < (K : ℝ) := by exact_mod_cast hK
  let shock := M * ‖target - source‖ / (K : ℝ)
  have hstep (k : ℕ) (hk : k < K) : gap (k + 1) ≤ rho * gap k + rho * shock := by
    have hdist := (homotopy_lipschitz source target).dist_le_mul
      ((k + 1 : ℕ) / (K : ℝ)) (k / (K : ℝ))
    rw [dist_eq_norm, Real.dist_eq, Nat.cast_add, Nat.cast_one,
      ← sub_div, add_sub_cancel_left, abs_of_nonneg (by positivity)] at hdist
    have hΔ : Δ k ≤ shock := calc
      _ ≤ _ := hshock k hk
      _ ≤ M * (‖target - source‖ * (1 / (K : ℝ))) :=
        mul_le_mul_of_nonneg_left (by
          simpa only [Nat.cast_add, Nat.cast_one, coe_nnNorm] using hdist) hM
      _ = shock := by simp [shock, div_eq_mul_inv, mul_assoc]
    calc
      _ ≤ rho * (gap k + Δ k) := hstage k hk
      _ ≤ rho * (gap k + shock) :=
        mul_le_mul_of_nonneg_left (add_le_add_right hΔ _) hrho.1
      _ = _ := mul_add ..
  refine (uniform_affine_recurrence_bound gap hrho K hstep).trans ?_
  apply add_le_add_right
  rw [div_mul_eq_mul_div]
  apply div_le_div_of_nonneg_right _ (sub_nonneg.mpr hrho.2.le)
  exact mul_le_of_le_one_right (mul_nonneg hrho.1 (by dsimp [shock]; positivity))
    (sub_le_self _ (pow_nonneg hrho.1 _))

end UniformHomotopy

end Proofs
