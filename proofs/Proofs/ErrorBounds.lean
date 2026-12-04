module

public import Proofs.Convergence
public import Mathlib.Data.Matrix.Mul
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.LinearAlgebra.Matrix.Rank
import Mathlib.Tactic

/-! Exact recurrence transfers and bounds on the errors of approximate transfers. -/

@[expose] public section

open Finset Set MeasureTheory
open scoped InnerProductSpace RealInnerProductSpace

namespace Proofs

noncomputable def sigmoid (z : ℝ) : ℝ := (1 + Real.exp (-z))⁻¹

theorem sigmoid_neg (z : ℝ) : sigmoid (-z) = 1 - sigmoid z := by
  simp only [sigmoid, neg_neg, Real.exp_neg]
  have hz := Real.exp_pos z
  field_simp
  ring

theorem sigmoid_mem_Ioo (z : ℝ) : sigmoid z ∈ Ioo (0 : ℝ) 1 := by
  have hz := Real.exp_pos (-z)
  constructor
  · unfold sigmoid
    positivity
  · rw [sigmoid, ← one_div, div_lt_iff₀ (by positivity)]
    linarith

noncomputable def rwkvDecay (scale logit : ℝ) : ℝ :=
  Real.exp (-scale * sigmoid logit)

theorem rwkv_decay_range {scale : ℝ} (hs : 0 < scale) :
    Set.range (rwkvDecay scale) = Ioo (Real.exp (-scale)) 1 := by
  ext d
  constructor
  · rintro ⟨z, rfl⟩
    obtain ⟨hpos, hlt⟩ := sigmoid_mem_Ioo z
    change Real.exp (-scale) < rwkvDecay scale z ∧ rwkvDecay scale z < 1
    unfold rwkvDecay
    constructor
    · exact Real.exp_lt_exp.mpr (by nlinarith [mul_pos hs (sub_pos.mpr hlt)])
    · exact Real.exp_lt_one_iff.mpr (mul_neg_of_neg_of_pos (neg_lt_zero.mpr hs) hpos)
  · intro hd
    have hdpos : 0 < d := (Real.exp_pos _).trans hd.1
    have hlo : -scale < Real.log d := (Real.lt_log_iff_exp_lt hdpos).mpr hd.1
    have hhi : Real.log d < 0 := Real.log_neg hdpos hd.2
    let p := -Real.log d / scale
    have hp : 0 < p := div_pos (neg_pos.mpr hhi) hs
    have hp1 : p < 1 := (div_lt_iff₀ hs).2 (by linarith)
    let q := (1 - p) / p
    have hq : 0 < q := div_pos (sub_pos.mpr hp1) hp
    refine ⟨-Real.log q, ?_⟩
    have hsig : sigmoid (-Real.log q) = p := by
      rw [sigmoid, neg_neg, Real.exp_log hq]
      dsimp [q]
      field_simp
      ring
    rw [rwkvDecay, hsig]
    calc
      Real.exp (-scale * p) = Real.exp (Real.log d) := by
        congr 1
        dsimp [p]
        field_simp
      _ = d := Real.exp_log hdpos

/-- The GDN state has key rows and value columns. Erase uses the decayed prediction. -/
noncomputable def gdnDeltaStep {ι ν : Type*} [Fintype ι] (d beta : ℝ)
    (key : ι → ℝ) (value : ν → ℝ) (state : Matrix ι ν ℝ) : Matrix ι ν ℝ :=
  fun i c => d * state i c + key i * (beta * (value c - ∑ j, key j * (d * state j c)))

/-- A diagonal transition plus an outer product and a rank-one write. -/
noncomputable def rwkvDPLRStep {ι ν : Type*} [Fintype ι] (decay erase direction key : ι → ℝ)
    (value : ν → ℝ) (state : Matrix ι ν ℝ) : Matrix ι ν ℝ :=
  fun i c => decay i * state i c + erase i * (∑ j, direction j * state j c) + key i * value c

theorem gdn_delta_eq_rwkv7_dplr {ι ν : Type*} [Fintype ι] {scale decay : ℝ}
    (hs : 0 < scale) (hd : decay ∈ Ioo (Real.exp (-scale)) 1) (beta : ℝ)
    (key : ι → ℝ) (value : ν → ℝ) (state : Matrix ι ν ℝ) :
    ∃ logit, rwkvDecay scale logit = decay ∧
      gdnDeltaStep decay beta key value state =
        rwkvDPLRStep (fun _ => rwkvDecay scale logit) (fun i => beta * decay * key i)
          (fun i => -key i) key (fun c => beta * value c) state := by
  rw [← rwkv_decay_range hs] at hd
  obtain ⟨logit, hlogit⟩ := hd
  refine ⟨logit, hlogit, ?_⟩
  ext i c
  have hsum : (∑ j, key j * (decay * state j c)) = decay * ∑ j, key j * state j c := by
    rw [mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  simp only [gdnDeltaStep, rwkvDPLRStep, hlogit, hsum, neg_mul, sum_neg_distrib]
  ring

theorem rwkv_unreachable_decay_measure {scale : ℝ} (hs : 0 < scale) :
    volume.real (Ioo (0 : ℝ) 1 \ Set.range (rwkvDecay scale)) = Real.exp (-scale) := by
  rw [rwkv_decay_range hs]
  have hupper : Real.exp (-scale) < 1 := Real.exp_lt_one_iff.mpr (neg_lt_zero.mpr hs)
  have hset : Ioo (0 : ℝ) 1 \ Ioo (Real.exp (-scale)) 1 = Ioc 0 (Real.exp (-scale)) := by
    ext x
    simp only [Set.mem_sdiff, Set.mem_Ioo, Set.mem_Ioc]
    constructor
    · rintro ⟨⟨hpos, hlt⟩, hnot⟩
      exact ⟨hpos, le_of_not_gt (fun hx => hnot ⟨hx, hlt⟩)⟩
    · rintro ⟨hpos, hle⟩
      exact ⟨⟨hpos, hle.trans_lt hupper⟩, fun h => h.1.not_ge hle⟩
  rw [hset, measureReal_def, Real.volume_Ioc, sub_zero,
    ENNReal.toReal_ofReal (Real.exp_pos _).le]

theorem rwkv_unreachable_measure_strictAnti :
    StrictAnti (fun scale : ℝ => Real.exp (-scale)) :=
  fun _ _ h => Real.exp_lt_exp.mpr (neg_lt_neg h)

theorem rwkv_unreachable_volume_strictAntiOn :
    StrictAntiOn (fun scale : ℝ =>
      volume.real (Ioo (0 : ℝ) 1 \ Set.range (rwkvDecay scale))) (Ioi 0) := by
  intro s hs t ht hst
  dsimp only
  rw [rwkv_unreachable_decay_measure hs, rwkv_unreachable_decay_measure ht]
  exact rwkv_unreachable_measure_strictAnti hst

theorem decay_scale_eight_improves :
    Real.exp (-8) < Real.exp (-Real.exp (-(1 / 2 : ℝ))) := by
  apply rwkv_unreachable_measure_strictAnti
  exact (Real.exp_lt_one_iff.mpr (by norm_num)).trans (by norm_num)

section ValueSplit

variable {Scalar : Type*} {n : ℕ} {C D : Type*}

/-- An ordered sum of products in the key dimension. Its operations may be floating-point
operations, with the same reduction order on the full state and each value half. -/
def orderedDot (zero : Scalar) (add mul : Scalar → Scalar → Scalar)
    (x y : Fin n → Scalar) : Scalar :=
  (List.finRange n).foldl (fun acc i => add acc (mul (x i) (y i))) zero

/-- A key-side matrix transition and rank-one write, evaluated independently per value column. -/
def valueColumnStates (zero : Scalar) (add mul : Scalar → Scalar → Scalar)
    (transition : ℕ → Fin n → Fin n → Scalar) (key : ℕ → Fin n → Scalar)
    (value : ℕ → C → Scalar) (initial : Fin n → C → Scalar) : ℕ → Fin n → C → Scalar
  | 0 => initial
  | t + 1 => fun i c =>
    add (orderedDot zero add mul (transition t i)
      (fun j => valueColumnStates zero add mul transition key value initial t j c))
      (mul (key t i) (value t c))

private theorem valueColumnStates_reindex (zero : Scalar) (add mul : Scalar → Scalar → Scalar)
    (transition : ℕ → Fin n → Fin n → Scalar) (key : ℕ → Fin n → Scalar)
    (value : ℕ → C → Scalar) (initial : Fin n → C → Scalar) (index : D → C)
    (t : ℕ) (i : Fin n) (c : D) :
    valueColumnStates zero add mul transition key (fun u c => value u (index c))
        (fun j c => initial j (index c)) t i c =
      valueColumnStates zero add mul transition key value initial t i (index c) := by
  induction t generalizing i with
  | zero => rfl
  | succ t ih =>
    simp only [valueColumnStates]
    rw [show (fun j => valueColumnStates zero add mul transition key (fun u c => value u (index c))
        (fun j c => initial j (index c)) t j c) =
        (fun j => valueColumnStates zero add mul transition key value initial t j (index c))
      from funext ih]

/-- Splitting the value axis preserves each readout with the identical scalar operations and
key reduction order. This equality applies directly to exact scalars and to a type of bit patterns
with deterministic arithmetic operations. -/
theorem gqa_value_half_split {width : ℕ} (zero : Scalar) (add mul : Scalar → Scalar → Scalar)
    (transition : ℕ → Fin n → Fin n → Scalar) (key : ℕ → Fin n → Scalar)
    (value : ℕ → Fin (width + width) → Scalar) (initial : Fin n → Fin (width + width) → Scalar)
    (query : Fin n → Scalar) (t : ℕ) (c : Fin width) :
    let readout (index : Fin width → Fin (width + width)) :=
      orderedDot zero add mul query (fun i =>
        valueColumnStates zero add mul transition key (fun u j => value u (index j))
          (fun k j => initial k (index j)) t i c)
    let full (column : Fin (width + width)) :=
      orderedDot zero add mul query
        (fun i => valueColumnStates zero add mul transition key value initial t i column)
    readout (Fin.castAdd width) = full (Fin.castAdd width c) ∧
      readout (Fin.natAdd width) = full (Fin.natAdd width c) := by
  dsimp only
  constructor <;> simp only [valueColumnStates_reindex]

end ValueSplit

section OutputGate

noncomputable def silu (z : ℝ) : ℝ := z * sigmoid z
noncomputable def evenSiLU (z : ℝ) : ℝ := (silu z + silu (-z)) / 2

/-- A finite weighted sum of bias-free sigmoid units has constant even part. -/
theorem canonical_gate_constant_plus_odd {ι : Type*} [Fintype ι] (w a : ι → ℝ) :
    ∃ (c : ℝ) (h : ℝ → ℝ), (∀ z, h (-z) = -h z) ∧
      ∀ z, (∑ i, w i * sigmoid (a i * z)) = c + h z := by
  let gate (z : ℝ) := ∑ i, w i * sigmoid (a i * z)
  let c := (∑ i, w i) / 2
  have hgate (z : ℝ) : gate (-z) + gate z = ∑ i, w i := by
    dsimp [gate]
    rw [← sum_add_distrib]
    apply sum_congr rfl
    intro i _
    rw [mul_neg, sigmoid_neg]
    ring
  refine ⟨c, fun z => gate z - c, ?_, ?_⟩
  · intro z
    have := hgate z
    dsimp [c]
    linarith
  · intro z
    change gate z = c + (gate z - c)
    ring

private theorem evenSiLU_neg (z : ℝ) : evenSiLU (-z) = evenSiLU z := by
  simp [evenSiLU, add_comm]

private theorem evenSiLU_abs (z : ℝ) : evenSiLU |z| = evenSiLU z := by
  rcases le_total 0 z with h | h
  · rw [abs_of_nonneg h]
  · rw [abs_of_nonpos h, evenSiLU_neg]

private theorem evenSiLU_formula (z : ℝ) :
    evenSiLU z = z * (1 / 2 - (1 + Real.exp z)⁻¹) := by
  have hs : sigmoid z = 1 - sigmoid (-z) := by linarith [sigmoid_neg z]
  rw [evenSiLU, silu, silu, hs, sigmoid, neg_neg]
  ring

theorem evenSiLU_strictMonoOn : StrictMonoOn evenSiLU (Ici 0) := by
  intro x hx y _ hxy
  have hex := Real.exp_pos x
  have hey := Real.exp_pos y
  have hex_le : 1 ≤ Real.exp x := Real.one_le_exp_iff.mpr hx
  have hxy_exp : Real.exp x < Real.exp y := Real.exp_lt_exp.mpr hxy
  have hinv : (1 + Real.exp y)⁻¹ < (1 + Real.exp x)⁻¹ :=
    (inv_lt_inv₀ (by linarith) (by linarith)).2 (by linarith)
  have hnonneg : 0 ≤ 1 / 2 - (1 + Real.exp x)⁻¹ := by
    rw [sub_nonneg, ← one_div, div_le_div_iff₀ (by positivity) (by norm_num)]
    linarith
  rw [evenSiLU_formula, evenSiLU_formula]
  exact (mul_le_mul_of_nonneg_right hxy.le hnonneg).trans_lt
    (mul_lt_mul_of_pos_left (by linarith) (hx.trans_lt hxy))

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Each representative stands for two equally weighted points z and -z. -/
noncomputable def pairedGateMSE (z : ι → ℝ) (g : ℝ → ℝ) : ℝ :=
  (∑ i, ((silu (z i) - g (z i)) ^ 2 + (silu (-z i) - g (-z i)) ^ 2) / 2) /
    (Fintype.card ι : ℝ)

noncomputable def evenSiLUMean (z : ι → ℝ) : ℝ :=
  (∑ i, evenSiLU (z i)) / (Fintype.card ι : ℝ)

noncomputable def evenSiLUVariance (z : ι → ℝ) : ℝ :=
  (∑ i, (evenSiLU (z i) - evenSiLUMean z) ^ 2) / (Fintype.card ι : ℝ)

/-- Orthogonal decomposition into even-part variance, squared constant bias, and odd-part error. -/
theorem silu_gate_orthogonal_decomposition (z : ι → ℝ) (c : ℝ) (h : ℝ → ℝ)
    (hodd : ∀ x, h (-x) = -h x) :
    pairedGateMSE z (fun x => c + h x) =
      evenSiLUVariance z + (evenSiLUMean z - c) ^ 2 +
      (∑ i, ((silu (z i) - silu (-z i)) / 2 - h (z i)) ^ 2) / (Fintype.card ι : ℝ) := by
  let m := evenSiLUMean z
  let n : ℝ := Fintype.card ι
  have hn : 0 < n := by
    dsimp [n]
    exact_mod_cast Fintype.card_pos (α := ι)
  have hcenter : (∑ i, (evenSiLU (z i) - m)) = 0 := by
    rw [sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
    change (∑ i, evenSiLU (z i)) - n * ((∑ i, evenSiLU (z i)) / n) = 0
    field_simp
    ring
  have hsplit : (∑ i, (evenSiLU (z i) - c) ^ 2) =
      (∑ i, (evenSiLU (z i) - m) ^ 2) + n * (m - c) ^ 2 := by
    calc
      _ = ∑ i, ((evenSiLU (z i) - m) ^ 2 + (m - c) ^ 2 +
          (2 * (m - c)) * (evenSiLU (z i) - m)) :=
        sum_congr rfl fun _ _ => by ring
      _ = _ := by
        rw [sum_add_distrib, sum_add_distrib, ← mul_sum, hcenter, mul_zero, add_zero,
          sum_const, card_univ, nsmul_eq_mul]
  unfold pairedGateMSE evenSiLUVariance
  rw [show (∑ i, ((silu (z i) - (c + h (z i))) ^ 2 +
          (silu (-z i) - (c + h (-z i))) ^ 2) / 2) =
      ∑ i, ((evenSiLU (z i) - c) ^ 2 + ((silu (z i) - silu (-z i)) / 2 - h (z i)) ^ 2)
    from sum_congr rfl fun i _ => by rw [hodd, evenSiLU]; ring]
  rw [sum_add_distrib, hsplit]
  change (_ + n * (m - c) ^ 2 + _) / n = _ / n + (m - c) ^ 2 + _ / n
  field_simp
  ring

theorem silu_gate_structural_lower_bound (z : ι → ℝ) (c : ℝ) (h : ℝ → ℝ)
    (hodd : ∀ x, h (-x) = -h x) :
    evenSiLUVariance z ≤ pairedGateMSE z (fun x => c + h x) := by
  rw [silu_gate_orthogonal_decomposition z c h hodd]
  have hsum : 0 ≤ ∑ i, ((silu (z i) - silu (-z i)) / 2 - h (z i)) ^ 2 :=
    sum_nonneg fun _ _ => sq_nonneg _
  have hdiv := div_nonneg hsum (Nat.cast_nonneg (Fintype.card ι))
  linarith [sq_nonneg (evenSiLUMean z - c)]

/-- Two distinct magnitudes give strictly positive irreducible error. -/
theorem evenSiLU_variance_pos (z : ι → ℝ) {i j : ι} (hmag : |z i| ≠ |z j|) :
    0 < evenSiLUVariance z := by
  have hij : evenSiLU (z i) ≠ evenSiLU (z j) := by
    rw [← evenSiLU_abs (z i), ← evenSiLU_abs (z j)]
    exact fun h => hmag (evenSiLU_strictMonoOn.injOn (abs_nonneg _) (abs_nonneg _) h)
  have hsome : ∃ k, evenSiLU (z k) ≠ evenSiLUMean z := by
    by_cases h : evenSiLU (z i) = evenSiLUMean z
    · exact ⟨j, fun hj => hij (h.trans hj.symm)⟩
    · exact ⟨i, h⟩
  obtain ⟨k, hk⟩ := hsome
  apply div_pos
  · exact sum_pos' (fun _ _ => sq_nonneg _) ⟨k, mem_univ k, sq_pos_of_ne_zero (sub_ne_zero.mpr hk)⟩
  · exact_mod_cast Fintype.card_pos (α := ι)

theorem evenSiLU_variance_zero_of_constant_magnitude (z : ι → ℝ) (radius : ℝ)
    (hmagnitude : ∀ i, |z i| = radius) :
    evenSiLUVariance z = 0 := by
  have heven (i : ι) : evenSiLU (z i) = evenSiLU radius := by
    rw [← evenSiLU_abs (z i), hmagnitude i]
  have hcard : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have hmean : evenSiLUMean z = evenSiLU radius := by
    simp only [evenSiLUMean, heven, sum_const, card_univ, nsmul_eq_mul]
    exact mul_div_cancel_left₀ _ hcard
  simp [evenSiLUVariance, heven, hmean]

theorem silu_canonical_gate_positive_error {ν : Type*} [Fintype ν] (z : ι → ℝ)
    {i j : ι} (hmag : |z i| ≠ |z j|) (w a : ν → ℝ) :
    0 < pairedGateMSE z (fun x => ∑ k, w k * sigmoid (a k * x)) := by
  obtain ⟨c, h, hodd, hgate⟩ := canonical_gate_constant_plus_odd w a
  rw [show (fun x => ∑ k, w k * sigmoid (a k * x)) = (fun x => c + h x) from funext hgate]
  exact (evenSiLU_variance_pos z hmag).trans_le (silu_gate_structural_lower_bound z c h hodd)

end OutputGate

section Residuals

variable {E : Type*} [NormedAddCommGroup E]

/-- Orthogonality of the remaining residual to the fitted linear correction gives Pythagoras.
Here correction is the fitted term Delta W X, and all three quantities use the same inner product. -/
theorem residual_absorption_pythagoras [InnerProductSpace ℝ E] (Y Yhat correction : E)
    (hnormal : ⟪Y - Yhat - correction, correction⟫_ℝ = 0) :
    ‖Y - (Yhat + correction)‖ ^ 2 + ‖correction‖ ^ 2 = ‖Y - Yhat‖ ^ 2 := by
  have hsum : (Y - Yhat - correction) + correction = Y - Yhat := sub_add_cancel _ _
  have hres : Y - (Yhat + correction) = Y - Yhat - correction := by abel
  rw [hres]
  conv_rhs => rw [← hsum, norm_add_sq_real, hnormal]
  ring

theorem residual_absorption_monotone [InnerProductSpace ℝ E] (Y Yhat correction : E)
    (hnormal : ⟪Y - Yhat - correction, correction⟫_ℝ = 0) :
    ‖Y - (Yhat + correction)‖ ^ 2 ≤ ‖Y - Yhat‖ ^ 2 := by
  linarith [residual_absorption_pythagoras Y Yhat correction hnormal, sq_nonneg ‖correction‖]

theorem residual_network_error (source target : ℕ → E → E) (hS hT : ℕ → E)
    (eps lip : ℕ → ℝ) (hinit : hS 0 = hT 0) (hlip : ∀ j, 0 ≤ lip j)
    (hSstep : ∀ j, hS (j + 1) = hS j + source j (hS j))
    (hTstep : ∀ j, hT (j + 1) = hT j + target j (hT j))
    (hL : ∀ j x y, ‖source j x - source j y‖ ≤ lip j * ‖x - y‖)
    (heps : ∀ j, ‖source j (hT j) - target j (hT j)‖ ≤ eps j) (depth : ℕ) :
    ‖hS depth - hT depth‖ ≤
      ∑ i ∈ range depth, eps i * (∏ j ∈ range depth with i < j, (1 + lip j)) := by
  let err (j : ℕ) := ‖hS j - hT j‖
  have hstep (j : ℕ) : err (j + 1) ≤ (1 + lip j) * err j + eps j := by
    have hdecompose : hS (j + 1) - hT (j + 1) =
        (hS j - hT j) + (source j (hS j) - source j (hT j)) +
          (source j (hT j) - target j (hT j)) := by
      rw [hSstep, hTstep]
      abel
    change ‖hS (j + 1) - hT (j + 1)‖ ≤ _
    rw [hdecompose, add_mul, one_mul]
    dsimp [err]
    exact (norm_add_le _ _).trans
      (add_le_add ((norm_add_le _ _).trans (add_le_add le_rfl (hL j _ _))) (heps j))
  have h := affine_recurrence_bound err (fun j => 1 + lip j) eps (by intro j; linarith [hlip j])
    hstep depth
  have hzero : err 0 = 0 := by simp [err, hinit]
  simpa only [hzero, zero_mul, zero_add, err] using h

/-- A student-prefix fit with contractive incoming drift retains the finite geometric factor. -/
theorem student_prefix_distillation_error (hS hT : ℕ → E) (hinit : hS 0 = hT 0)
    {alpha eps : ℝ} (halpha : alpha ∈ Ico (0 : ℝ) 1) (depth : ℕ)
    (hstep : ∀ i < depth, ‖hS (i + 1) - hT (i + 1)‖ ≤ alpha * ‖hS i - hT i‖ + eps) :
    ‖hS depth - hT depth‖ ≤ eps * (1 - alpha ^ depth) / (1 - alpha) := by
  simpa [hinit] using uniform_affine_recurrence_bound
    (fun i => ‖hS i - hT i‖) halpha depth hstep

theorem student_prefix_distillation_ceiling {alpha eps : ℝ}
    (halpha : alpha ∈ Ico (0 : ℝ) 1) (heps : 0 ≤ eps) (depth : ℕ) :
    eps * (1 - alpha ^ depth) / (1 - alpha) ≤ eps / (1 - alpha) := by
  exact div_le_div_of_nonneg_right
    (mul_le_of_le_one_right heps (sub_le_self _ (pow_nonneg halpha.1 _)))
    (sub_nonneg.mpr halpha.2.le)

theorem student_prefix_distillation_ceiling_strict {alpha eps : ℝ}
    (halpha : alpha ∈ Ioo (0 : ℝ) 1) (heps : 0 < eps) (depth : ℕ) :
    eps * (1 - alpha ^ depth) / (1 - alpha) < eps / (1 - alpha) := by
  apply div_lt_div_of_pos_right _ (sub_pos.mpr halpha.2)
  exact mul_lt_of_lt_one_right heps (sub_lt_self _ (pow_pos halpha.1 _))

end Residuals

section Retrieval

/-- Squared Frobenius norm in the standard coordinate bases. -/
noncomputable def frobeniusSq {ι κ : Type*} [Fintype ι] [Fintype κ] (A : Matrix ι κ ℝ) : ℝ :=
  ∑ i, ∑ j, A i j ^ 2

theorem static_attention_rank_bound {T m : ℕ} (Q K : Matrix (Fin T) (Fin m) ℝ) :
    (Q * K.transpose).rank ≤ m := by
  simpa using (Matrix.rank_mul_le_left Q K.transpose).trans Q.rank_le_card_width

/-- Kernel directions of the key map retain their full error under identity retrieval. -/
theorem static_attention_identity_lower_bound {T m : ℕ}
    (Q K : Matrix (Fin T) (Fin m) ℝ) :
    (T : ℝ) - m ≤ frobeniusSq (1 - Q * K.transpose) := by
  classical
  let V := EuclideanSpace ℝ (Fin T)
  let key : V →ₗ[ℝ] (Fin m → ℝ) :=
    K.transpose.mulVecLin.comp (WithLp.linearEquiv 2 ℝ (Fin T → ℝ)).toLinearMap
  let S := LinearMap.ker key
  let b := stdOrthonormalBasis ℝ S
  let u (j : Fin (Module.finrank ℝ S)) : V := b j
  let A := 1 - Q * K.transpose
  have hu : Orthonormal ℝ u := b.orthonormal
  have hdim : T ≤ m + Module.finrank ℝ S := by
    have h := key.finrank_range_add_finrank_ker
    rw [finrank_euclideanSpace_fin] at h
    have hr := key.range.finrank_le
    rw [Module.finrank_pi, Fintype.card_fin] at hr
    change T ≤ m + Module.finrank ℝ (LinearMap.ker key)
    omega
  have hkernel (j : Fin (Module.finrank ℝ S)) :
      K.transpose.mulVec (u j).ofLp = 0 := LinearMap.mem_ker.mp (b j).property
  have hfixed (j : Fin (Module.finrank ℝ S)) : A.mulVec (u j).ofLp = (u j).ofLp := by
    dsimp only [A]
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, ← Matrix.mulVec_mulVec, hkernel,
      Matrix.mulVec_zero, sub_zero]
  have hrow (i : Fin T) : (∑ j, (u j i) ^ 2) ≤ ∑ k, A i k ^ 2 := by
    let row : V := WithLp.toLp 2 (A i)
    have h := hu.sum_inner_products_le (s := univ) row
    have hinner (j : Fin (Module.finrank ℝ S)) : ⟪u j, row⟫_ℝ = u j i := by
      rw [EuclideanSpace.inner_eq_star_dotProduct]
      rw [star_trivial]
      exact congrFun (hfixed j) i
    rw [EuclideanSpace.real_norm_sq_eq] at h
    simpa only [hinner, Real.norm_eq_abs, sq_abs] using h
  have hnorm (j : Fin (Module.finrank ℝ S)) : ∑ i, (u j i) ^ 2 = 1 := by
    rw [← EuclideanSpace.real_norm_sq_eq, hu.norm_eq_one, one_pow]
  calc
    _ ≤ (Module.finrank ℝ S : ℝ) := by
      have hr : (T : ℝ) ≤ (m : ℝ) + (Module.finrank ℝ S : ℝ) := by exact_mod_cast hdim
      linarith
    _ = ∑ j, ∑ i, (u j i) ^ 2 := by simp [hnorm]
    _ = ∑ i, ∑ j, (u j i) ^ 2 := sum_comm
    _ ≤ _ := sum_le_sum (fun i _ => hrow i)

/-- The first m coordinate vectors attain the lower bound. -/
theorem static_attention_identity_lower_bound_tight {T m : ℕ} (hm : m ≤ T) :
    let Q : Matrix (Fin T) (Fin m) ℝ := fun i j => if i.val = j.val then 1 else 0
    frobeniusSq (1 - Q * Q.transpose) = (T : ℝ) - m := by
  classical
  dsimp
  let Q : Matrix (Fin T) (Fin m) ℝ := fun i j => if i.val = j.val then 1 else 0
  change frobeniusSq (1 - Q * Q.transpose) = _
  have hprod (i j : Fin T) : (Q * Q.transpose) i j =
      if i = j ∧ i.val < m then 1 else 0 := by
    rw [Matrix.mul_apply]
    by_cases hi : i.val < m
    · rw [sum_eq_single (⟨i.val, hi⟩ : Fin m)]
      · rw [Matrix.transpose_apply]
        simp [Q, hi, Fin.ext_iff, eq_comm]
      · intro k _ hk
        have hne : i.val ≠ k.val := fun h => hk (Fin.ext h.symm)
        simp [Q, hne]
      · simp
    · have hz (k : Fin m) : i.val ≠ k.val := fun h => hi (h ▸ k.isLt)
      simp [Q, hz, hi]
  have hres (i j : Fin T) : ((1 - Q * Q.transpose : Matrix (Fin T) (Fin T) ℝ) i j) ^ 2 =
      if i = j ∧ m ≤ i.val then 1 else 0 := by
    rw [Matrix.sub_apply, Matrix.one_apply, hprod]
    by_cases hij : i = j
    · subst j
      by_cases hi : i.val < m
      · simp [hi, hi.not_ge]
      · simp [hi, Nat.le_of_not_gt hi]
    · simp [hij]
  simp_rw [frobeniusSq, hres]
  have hsum (i : Fin T) : (∑ j : Fin T, if i = j ∧ m ≤ i.val then (1 : ℝ) else 0) =
      if m ≤ i.val then 1 else 0 := by
    by_cases hi : m ≤ i.val <;> simp [hi]
  rw [sum_congr rfl (fun i _ => hsum i)]
  rw [Fin.sum_univ_eq_sum_range (fun i : ℕ => if m ≤ i then (1 : ℝ) else 0)]
  conv_lhs => rw [← Nat.add_sub_of_le hm, sum_range_add]
  have hz : (∑ x ∈ range m, if m ≤ x then (1 : ℝ) else 0) = 0 :=
    sum_eq_zero (fun i hi => ite_eq_right (not_le_of_gt (mem_range.mp hi)))
  rw [hz, zero_add]
  simp [Nat.cast_sub hm]

end Retrieval

end Proofs
