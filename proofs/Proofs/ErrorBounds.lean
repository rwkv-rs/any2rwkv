module

public import Proofs.Convergence
public import Mathlib.Data.Matrix.Mul
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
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

section AttentionMemory

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Compare two reconstructions on the same exact set, keeping the cross term. -/
theorem attention_mass_content_error (localRead far predicted : E) (m p : ℝ) :
    let a := (p - m) • (far - localRead)
    let b := p • (predicted - far)
    ‖p • (predicted - localRead) - m • (far - localRead)‖ ^ 2 =
      ‖a‖ ^ 2 + 2 * ⟪a, b⟫_ℝ + ‖b‖ ^ 2 := by
  have split : p • (predicted - localRead) - m • (far - localRead) =
      (p - m) • (far - localRead) + p • (predicted - far) := by module
  rw [split, norm_add_sq_real]

/-- A positive feature read is a convex combination of the frozen bucket means.
The query and bucket totals need not be individually normalized. -/
theorem positive_read_mixture {J : Type*} [Fintype J] (q z : J → ℝ) (v : J → E)
    (hq : ∀ j, 0 ≤ q j) (hz : ∀ j, 0 < z j) (hd : 0 < ∑ j, q j * z j) :
    ∃ w : J → ℝ, (∀ j, 0 ≤ w j) ∧ ∑ j, w j = 1 ∧
      (∑ j, q j * z j)⁻¹ • (∑ j, q j • v j) = ∑ j, w j • ((z j)⁻¹ • v j) := by
  refine ⟨fun j => q j * z j / (∑ k, q k * z k),
    fun j => div_nonneg (mul_nonneg (hq j) (hz j).le) hd.le, ?_, ?_⟩
  · rw [← sum_div, div_self hd.ne']
  · rw [smul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [smul_smul, smul_smul]
    congr 1
    have hj := hz j
    field_simp

/-- Optimizing an independent gate and simplex per head is equivalent to allowing
subprobability weights. Their slack is the weight of the zero correction. -/
theorem free_mass_mixture {J : Type*} [Fintype J] [Nonempty J] (a : J → ℝ) :
    ((∀ j, 0 ≤ a j) ∧ (∑ j, a j) ≤ 1) ↔
      ∃ (p : ℝ) (w : J → ℝ), p ∈ Icc (0 : ℝ) 1 ∧ (∀ j, 0 ≤ w j) ∧
        (∑ j, w j) = 1 ∧ ∀ j, a j = p * w j := by
  classical
  constructor
  · rintro ⟨ha, hs⟩
    have hn : 0 ≤ ∑ j, a j := sum_nonneg fun j _ => ha j
    rcases hn.eq_or_lt with hz | hp
    · have hall := (sum_eq_zero_iff_of_nonneg fun j _ => ha j).mp hz.symm
      obtain ⟨i⟩ := ‹Nonempty J›
      refine ⟨0, fun j => if j = i then 1 else 0, by simp, ?_, by simp, ?_⟩
      · intro j
        exact ite_nonneg zero_le_one le_rfl
      · intro j
        simpa using hall j (mem_univ j)
    · refine ⟨_, fun j => a j / ∑ k, a k, ⟨hp.le, hs⟩, fun j => div_nonneg (ha j) hp.le,
        ?_, ?_⟩
      · rw [← sum_div, div_self hp.ne']
      · intro j
        field_simp
  · rintro ⟨p, w, hp, hw, hs, ha⟩
    refine ⟨fun j => (ha j).symm ▸ mul_nonneg hp.1 (hw j), ?_⟩
    simp_rw [ha]
    rw [← mul_sum, hs, mul_one]
    exact hp.2

/-- With a positive local partition and shared normalization, the far weights
sum to strictly less than one. A cap on the total query feature weight gives
one more linear constraint. Both conditions together are sufficient. -/
theorem shared_normalizer_mixture {J : Type*} [Fintype J] (a z : J → ℝ) (c R : ℝ)
    (hz : ∀ j, 0 < z j) (hc : 0 < c) :
    (∃ q : J → ℝ, (∀ j, 0 ≤ q j) ∧ (∑ j, q j) ≤ R ∧
      ∀ j, a j = q j * z j / (c + ∑ k, q k * z k)) ↔
    (∀ j, 0 ≤ a j) ∧ (∑ j, a j) < 1 ∧
      c * (∑ j, a j / z j) ≤ R * (1 - ∑ j, a j) := by
  constructor
  · rintro ⟨q, hq, hR, ha⟩
    let D := c + ∑ k, q k * z k
    have hd : 0 < D := add_pos_of_pos_of_nonneg hc
      (sum_nonneg fun j _ => mul_nonneg (hq j) (hz j).le)
    have slack : 1 - ∑ j, a j = c / D := by
      simp_rw [ha]
      rw [← sum_div]
      unfold D at *
      field_simp
      ring
    have scale : ∑ j, a j / z j = (∑ j, q j) / D := by
      rw [sum_div]
      refine sum_congr rfl fun j _ => ?_
      rw [ha j, div_right_comm, mul_div_cancel_right₀ _ (hz j).ne']
    refine ⟨fun j => (ha j).symm ▸ div_nonneg (mul_nonneg (hq j) (hz j).le) hd.le,
      sub_pos.mp (slack.symm ▸ div_pos hc hd), ?_⟩
    rw [scale, slack, ← mul_div_assoc, ← mul_div_assoc, mul_comm R c]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hR hc.le) hd.le
  · rintro ⟨ha, hs, hR⟩
    let q (j : J) := c * (a j / z j) / (1 - ∑ k, a k)
    have hd := sub_pos.mpr hs
    have prod (j : J) : q j * z j = c * a j / (1 - ∑ k, a k) := by
      unfold q
      rw [div_mul_eq_mul_div, mul_assoc, div_mul_cancel₀ _ (hz j).ne']
    have denom : c + ∑ k, q k * z k = c / (1 - ∑ k, a k) := by
      simp_rw [prod]
      rw [← sum_div, ← mul_sum]
      field_simp
      ring
    refine ⟨q, fun j => div_nonneg (mul_nonneg hc.le (div_nonneg (ha j) (hz j).le)) hd.le,
      ?_, ?_⟩
    · unfold q
      rw [← sum_div, ← mul_sum]
      exact (div_le_iff₀ hd).mpr hR
    · intro j
      rw [denom, prod]
      field_simp

/-- A separating direction certifies an error floor even with arbitrary query
weights in each head's simplex. Atoms already include mass and output projection. -/
theorem projected_retrieval_certificate {H J : Type*} [Fintype H] [Fintype J]
    (atom : H → J → E) (w : H → J → ℝ) (lower : H → ℝ) (n y : E)
    (hn : ‖n‖ ≤ 1) (hw : ∀ h j, 0 ≤ w h j) (hs : ∀ h, ∑ j, w h j = 1)
    (hl : ∀ h j, lower h ≤ ⟪n, atom h j⟫_ℝ) :
    max 0 ((∑ h, lower h) - ⟪n, y⟫_ℝ) ≤ ‖(∑ h, ∑ j, w h j • atom h j) - y‖ := by
  let x := ∑ h, ∑ j, w h j • atom h j
  have hproj : (∑ h, lower h) ≤ ⟪n, x⟫_ℝ := by
    dsimp [x]
    rw [inner_sum]
    refine sum_le_sum fun h _ => ?_
    rw [inner_sum]
    calc
      lower h = ∑ j, w h j * lower h := by rw [← sum_mul, hs, one_mul]
      _ ≤ _ := sum_le_sum fun j _ => by
        rw [real_inner_smul_right]
        exact mul_le_mul_of_nonneg_left (hl h j) (hw h j)
  refine max_le (norm_nonneg _) ?_
  calc
    _ ≤ ⟪n, x - y⟫_ℝ := by rw [inner_sub_right]; gcongr
    _ ≤ ‖n‖ * ‖x - y‖ := real_inner_le_norm _ _
    _ ≤ ‖x - y‖ := mul_le_of_le_one_left (norm_nonneg _) hn

/-- The certificate is sharp at a closest feasible correction. The feasible set
must allow replacing one head's contribution with any of its atoms. -/
theorem projected_retrieval_sharp {H J : Type*} [Fintype H]
    {K : Set E} (hK : Convex ℝ K) (atom : H → J → E) (part : H → E) (x y : E)
    (hx : x ∈ K) (hs : ∑ h, part h = x)
    (hswap : ∀ h j, x + (atom h j - part h) ∈ K)
    (hmin : ‖y - x‖ = ⨅ w : K, ‖y - w‖) :
    ∃ n : E, ‖n‖ ≤ 1 ∧ (∀ h j, ⟪n, part h⟫_ℝ ≤ ⟪n, atom h j⟫_ℝ) ∧
      (∑ h, ⟪n, part h⟫_ℝ) - ⟪n, y⟫_ℝ = ‖x - y‖ := by
  by_cases heq : x = y
  · exact ⟨0, by simp [heq]⟩
  have hpos := norm_pos_iff.mpr (sub_ne_zero.mpr heq)
  refine ⟨‖x - y‖⁻¹ • (x - y), ?_, ?_, ?_⟩
  · rw [norm_smul, Real.norm_of_nonneg (by positivity), inv_mul_cancel₀ hpos.ne']
  · intro h j
    have hproj := (norm_eq_iInf_iff_real_inner_le_zero hK hx).mp hmin _ (hswap h j)
    rw [add_sub_cancel_left, ← neg_sub x y, inner_neg_left, neg_nonpos, inner_sub_right,
      sub_nonneg] at hproj
    rw [real_inner_smul_left, real_inner_smul_left]
    exact mul_le_mul_of_nonneg_left hproj (by positivity)
  · rw [← inner_sum, hs, ← inner_sub_right, real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp

/-- The finite dictionary always admits both an optimal mixture and a matching
certificate. No closest point or geometric closure hypothesis is required. -/
theorem projected_retrieval_optimum {H J : Type*} [Fintype H] [Fintype J] [Nonempty J]
    (atom : H → J → E) (y : E) :
    ∃ (w : H → J → ℝ) (n : E) (lower : H → ℝ),
      (∀ h j, 0 ≤ w h j) ∧ (∀ h, ∑ j, w h j = 1) ∧ ‖n‖ ≤ 1 ∧
      (∀ h j, lower h ≤ ⟪n, atom h j⟫_ℝ) ∧
      (∑ h, lower h) - ⟪n, y⟫_ℝ = ‖(∑ h, ∑ j, w h j • atom h j) - y‖ := by
  classical
  let S : Set (J → ℝ) := {u | (∀ j, 0 ≤ u j) ∧ ∑ j, u j = 1}
  have compactS : IsCompact S := by
    refine (isCompact_Icc (a := (0 : J → ℝ)) (b := 1)).of_isClosed_subset ?_ ?_
    · exact (isClosed_Ici (a := (0 : J → ℝ))).inter
        (isClosed_eq (f := fun u : J → ℝ => ∑ j, u j) (by fun_prop) continuous_const)
    · intro u hu
      exact ⟨hu.1, fun j => (single_le_sum (fun k _ => hu.1 k) (mem_univ j)).trans_eq hu.2⟩
  have vertex (j : J) : Pi.single j (1 : ℝ) ∈ S := by
    exact ⟨fun i => by simp [Pi.single_apply]; split <;> norm_num, by simp⟩
  let D : Set (H → J → ℝ) := {w | ∀ h, w h ∈ S}
  let F (w : H → J → ℝ) := ∑ h, ∑ j, w h j • atom h j
  let K := F '' D
  have hc : IsCompact D :=
    isCompact_pi_infinite (s := fun _ : H => S) fun _ => compactS
  have hne : D.Nonempty :=
    ⟨fun _ => Pi.single (Classical.arbitrary J) 1, fun _ => vertex _⟩
  have hF : Continuous F := by unfold F; fun_prop
  have hK : Convex ℝ K := by
    rintro _ ⟨u, hu, rfl⟩ _ ⟨v, hv, rfl⟩ a b ha hb hab
    refine ⟨a • u + b • v, ?_, ?_⟩
    · intro h
      refine ⟨fun j => add_nonneg (mul_nonneg ha ((hu h).1 j)) (mul_nonneg hb ((hv h).1 j)), ?_⟩
      simp [sum_add_distrib, ← mul_sum, (hu h).2, (hv h).2, hab]
    simp only [F, Pi.add_apply, Pi.smul_apply, add_smul, smul_sum, smul_smul,
      smul_eq_mul, sum_add_distrib]
  obtain ⟨x, hx, hbest⟩ := (hc.image hF).exists_isMinOn (hne.image F)
    (f := fun x => ‖y - x‖) (by fun_prop)
  obtain ⟨w, hw, rfl⟩ := hx
  have hmin : ‖y - F w‖ = ⨅ z : K, ‖y - z.val‖ := by
    have : Nonempty K := ⟨⟨F w, w, hw, rfl⟩⟩
    refine le_antisymm (le_ciInf fun z => hbest z.property)
      (ciInf_le (f := fun z : K => ‖y - z.val‖) ?_ ⟨F w, w, hw, rfl⟩)
    exact ⟨0, by rintro _ ⟨z, rfl⟩; exact norm_nonneg _⟩
  let part (h : H) := ∑ j, w h j • atom h j
  have swap (h : H) (j : J) : F w + (atom h j - part h) ∈ K := by
    refine ⟨Function.update w h (Pi.single j 1), ?_, ?_⟩
    · intro k
      by_cases e : k = h
      · subst k
        simpa using vertex j
      · simpa [e] using hw k
    · unfold F
      rw [← add_sum_erase _ _ (mem_univ h), ← add_sum_erase _ (fun k => ∑ i, w k i • atom k i)
        (mem_univ h)]
      have eq : ∀ k ∈ univ.erase h, Function.update w h (Pi.single j 1) k = w k :=
        fun k hk => Function.update_of_ne (mem_erase.mp hk).1 _ _
      rw [sum_congr (s₁ := univ.erase h) (g := part) rfl (fun k hk => by rw [eq k hk])]
      simp [Pi.single_apply, ite_smul, part]
      abel
  obtain ⟨n, hn, hl, he⟩ :=
    projected_retrieval_sharp hK atom part (F w) y ⟨w, hw, rfl⟩ rfl swap hmin
  exact ⟨w, n, fun h => ⟪n, part h⟫_ℝ, (fun h => (hw h).1), (fun h => (hw h).2), hn, hl, he⟩

/-- Exact random access to arbitrary records forces the persistent state to
distinguish every possible history, irrespective of how the encoder was trained. -/
theorem exact_indexed_recall_bits {n b s : ℕ}
    (encode : (Fin n → Fin b → Bool) → Fin s → Bool)
    (read : (Fin s → Bool) → Fin n → Fin b → Bool)
    (correct : ∀ x i, read (encode x) i = x i) :
    n * b ≤ s := by
  have inj : Function.Injective encode := by
    intro x y h
    funext i
    rw [← correct x i, h, correct]
  have bound := Fintype.card_le_of_injective encode inj
  simp only [Fintype.card_fun, Fintype.card_fin, Fintype.card_bool, ← pow_mul] at bound
  rw [Nat.mul_comm]
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp bound

end AttentionMemory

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

section MicroHeadDPLR

/-- Outer product matrix `v uᵀ` as a real matrix. -/
def rankOne {μ ν : Type*} (v : μ → ℝ) (u : ν → ℝ) : Matrix μ ν ℝ :=
  Matrix.of fun i j => v i * u j

/-- Linear recurrence with right-multiplied state transition `T t` and rank-one write `v t (k t)ᵀ`. -/
def matrixRecurrence {μ ν : Type*} [Fintype ν]
    (T : ℕ → Matrix ν ν ℝ) (v : ℕ → μ → ℝ) (k : ℕ → ν → ℝ) (S0 : Matrix μ ν ℝ) :
    ℕ → Matrix μ ν ℝ
  | 0 => S0
  | t + 1 => matrixRecurrence T v k S0 t * T t + rankOne (v t) (k t)

private theorem rankOne_mulVec_apply {μ ν : Type*} [Fintype ν]
    (y : μ → ℝ) (u q : ν → ℝ) (i : μ) :
    (rankOne y u).mulVec q i = y i * dotProduct u q := by
  simp only [rankOne, Matrix.mulVec, Matrix.of_apply, dotProduct, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- P0-1: Partitioning the value axis by matrices `R b` satisfying `∑ b, R bᵀ R b = I`
preserves the entire recurrence trajectory, arbitrary queries, and shared-gate residual blending. -/
theorem value_partition_recurrence_equiv {B μ ν ρ : Type*}
    [Fintype B] [Fintype μ] [Fintype ν] [Fintype ρ] [DecidableEq μ]
    (R : B → Matrix ρ μ ℝ) (hR : ∑ b, (R b).transpose * R b = (1 : Matrix μ μ ℝ))
    (T : ℕ → Matrix ν ν ℝ) (v : ℕ → μ → ℝ) (k : ℕ → ν → ℝ) (S0 : Matrix μ ν ℝ) :
    let S := matrixRecurrence T v k S0
    let Sb (b : B) := matrixRecurrence T (fun t => (R b).mulVec (v t)) k (R b * S0)
    (∀ t b, Sb b t = R b * S t) ∧
    (∀ t (q : ν → ℝ), ∑ b, (R b).transpose.mulVec ((Sb b t).mulVec q) = (S t).mulVec q) ∧
    (∀ t (q : ν → ℝ) (L : μ → ℝ) (g : ℝ),
      L + ∑ b, (R b).transpose.mulVec (g • ((Sb b t).mulVec q - (R b).mulVec L)) =
        L + g • ((S t).mulVec q - L)) := by
  dsimp only
  have htraj : ∀ t b,
      matrixRecurrence T (fun t => (R b).mulVec (v t)) k (R b * S0) t =
        R b * matrixRecurrence T v k S0 t := by
    intro t
    induction t with
    | zero => intro b; rfl
    | succ t ih =>
      intro b
      simp only [matrixRecurrence, ih b, Matrix.mul_add, Matrix.mul_assoc]
      congr 1
      ext i j
      simp only [rankOne, Matrix.mul_apply, Matrix.of_apply, Matrix.mulVec, dotProduct,
        Finset.sum_mul]
      exact Finset.sum_congr rfl fun l _ => by ring
  have hsumVec : ∀ x : μ → ℝ, ∑ b, (R b).transpose.mulVec ((R b).mulVec x) = x := by
    intro x
    ext i
    have hmul : (∑ b, (R b).transpose * R b).mulVec x = x := by rw [hR, Matrix.one_mulVec]
    rw [← congrFun hmul i]
    simp only [Finset.sum_apply, Matrix.mulVec_mulVec, Matrix.sum_mulVec]
  refine ⟨htraj, ?_, ?_⟩
  · intro t q
    have hstep (b : B) :
        (matrixRecurrence T (fun t => (R b).mulVec (v t)) k (R b * S0) t).mulVec q =
          (R b).mulVec ((matrixRecurrence T v k S0 t).mulVec q) := by
      rw [htraj t b, ← Matrix.mulVec_mulVec]
    simp_rw [hstep]
    exact hsumVec _
  · intro t q L g
    have hstep (b : B) :
        (R b).transpose.mulVec
            (g • ((matrixRecurrence T (fun t => (R b).mulVec (v t)) k (R b * S0) t).mulVec q -
              (R b).mulVec L)) =
          g • (R b).transpose.mulVec
            ((R b).mulVec ((matrixRecurrence T v k S0 t).mulVec q - L)) := by
      rw [htraj t b, ← Matrix.mulVec_mulVec, ← Matrix.mulVec_sub, Matrix.mulVec_smul]
    simp_rw [hstep, ← Finset.smul_sum, hsumVec]

/-- P0-2: Commutator between erase-then-decay `(I - η u uᵀ) D` and decay-then-erase `D (I - η u uᵀ)`,
the exact `u²`-weighted decay variance formula, and the overwrite error along `u`. -/
theorem delta_order_commutator {μ ν : Type*} [Fintype μ] [Fintype ν] [DecidableEq ν]
    (S : Matrix μ ν ℝ) (w u : ν → ℝ) (v : μ → ℝ) (η : ℝ) (hu : dotProduct u u = 1) :
    let D : Matrix ν ν ℝ := Matrix.diagonal w
    let P : Matrix ν ν ℝ := rankOne u u
    let z : ν → ℝ := (1 - P).mulVec (D.mulVec u)
    let SA := S * ((1 - η • P) * D) + η • rankOne v u
    ((1 - η • P) * D - D * (1 - η • P) =
      η • (rankOne z u - rankOne u z)) ∧
    (dotProduct z z = (∑ i, u i ^ 2 * w i ^ 2) - (∑ i, u i ^ 2 * w i) ^ 2) ∧
    (SA.mulVec u - ((1 - η) • (S * D).mulVec u + η • v) = η • S.mulVec z) := by
  dsimp only
  set D : Matrix ν ν ℝ := Matrix.diagonal w
  set P : Matrix ν ν ℝ := rankOne u u
  let m : ℝ := ∑ j, u j ^ 2 * w j
  have hDu (i : ν) : (D.mulVec u) i = w i * u i := by
    simp [D, Matrix.mulVec, dotProduct, Matrix.diagonal]
  have hPDu (i : ν) : (P.mulVec (D.mulVec u)) i = m * u i := by
    rw [rankOne_mulVec_apply]
    have hdot : dotProduct u (D.mulVec u) = m := by
      simp only [dotProduct, hDu, m]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hdot]; ring
  have hz (i : ν) : ((1 - P).mulVec (D.mulVec u)) i = (w i - m) * u i := by
    rw [Matrix.sub_mulVec, Matrix.one_mulVec, Pi.sub_apply, hDu, hPDu]
    ring
  have hPmulD (i j : ν) : (P * D) i j = u i * u j * w j := by
    simp [P, D, rankOne, Matrix.mul_diagonal]
  have hDmulP (i j : ν) : (D * P) i j = w i * u i * u j := by
    simp [P, D, rankOne, Matrix.diagonal_mul, mul_assoc]
  refine ⟨?_, ?_, ?_⟩
  · ext i j
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one,
      Matrix.smul_mul, Matrix.mul_smul, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul,
      hPmulD, hDmulP, rankOne, Matrix.of_apply, hz]
    ring
  · have hu2 : ∑ i, u i ^ 2 = 1 := by simpa [dotProduct, sq] using hu
    simp only [dotProduct, hz]
    have h1 : ∑ i, (w i - m) * u i * ((w i - m) * u i) =
        ∑ i, (u i ^ 2 * w i ^ 2 - 2 * m * (u i ^ 2 * w i) + m ^ 2 * u i ^ 2) :=
      Finset.sum_congr rfl fun i _ => by ring
    rw [h1]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hu2]
    dsimp [m]
    ring
  · ext i
    have hrank : (rankOne v u).mulVec u i = v i := by
      rw [rankOne_mulVec_apply, hu, mul_one]
    have hSzu : (S * (P * D)).mulVec u i = m * S.mulVec u i := by
      rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec,
        show P.mulVec (D.mulVec u) = fun j => m * u j from funext hPDu]
      simp only [Matrix.mulVec, dotProduct]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    have hSz : S.mulVec ((1 - P).mulVec (D.mulVec u)) i =
        (S * D).mulVec u i - m * S.mulVec u i := by
      rw [Matrix.sub_mulVec, Matrix.one_mulVec, Matrix.mulVec_sub, Pi.sub_apply]
      have h1 : S.mulVec (D.mulVec u) i = (S * D).mulVec u i := by
        rw [Matrix.mulVec_mulVec]
      have h2 : S.mulVec (P.mulVec (D.mulVec u)) i = m * S.mulVec u i := by
        rw [show P.mulVec (D.mulVec u) = fun j => m * u j from funext hPDu]
        simp only [Matrix.mulVec, dotProduct]
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [h1, h2]
    have hSA : (S * ((1 - η • P) * D) + η • rankOne v u).mulVec u i =
        (S * D).mulVec u i - η * (S * (P * D)).mulVec u i + η * (rankOne v u).mulVec u i := by
      rw [Matrix.sub_mul, Matrix.one_mul, Matrix.smul_mul, Matrix.mul_sub, Matrix.mul_smul,
        Matrix.add_mulVec, Matrix.sub_mulVec, Matrix.smul_mulVec, Matrix.smul_mulVec]
      simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    rw [hSA, hrank, hSzu, hSz]
    ring

/-- P0-3: Exact overwrite and exact Frobenius energy identity (plus spectral bound) for
decay-then-erase vector Delta Rule `S' = S D + η (v - S D u) uᵀ`. -/
theorem diagonal_delta_energy_identity {μ ν : Type*} [Fintype μ] [Fintype ν] [DecidableEq ν]
    (S : Matrix μ ν ℝ) (w u : ν → ℝ) (v : μ → ℝ) (η : ℝ) (hu : dotProduct u u = 1) :
    let D : Matrix ν ν ℝ := Matrix.diagonal w
    let p : μ → ℝ := (S * D).mulVec u
    let S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u
    (S'.mulVec u = (1 - η) • p + η • v) ∧
    (frobeniusSq S' = frobeniusSq (S * D) + η * dotProduct v v - η * dotProduct p p -
      η * (1 - η) * dotProduct (v - p) (v - p)) := by
  dsimp only
  set D : Matrix ν ν ℝ := Matrix.diagonal w
  set p : μ → ℝ := (S * D).mulVec u
  set S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u
  have hu_sum : ∑ j, u j ^ 2 = 1 := by simpa [dotProduct, sq] using hu
  constructor
  · ext i
    have hrank : (rankOne (v - p) u).mulVec u i = (v - p) i := by
      rw [rankOne_mulVec_apply, hu, mul_one]
    simp only [S', Matrix.add_mulVec, Matrix.smul_mulVec, Pi.add_apply, Pi.smul_apply,
      smul_eq_mul, hrank, Pi.sub_apply]
    ring
  · have hrow (i : μ) :
        ∑ j, (S' i j) ^ 2 =
          (∑ j, ((S * D) i j) ^ 2) + η * (v i) ^ 2 - η * (p i) ^ 2 -
            η * (1 - η) * (v i - p i) ^ 2 := by
      have hdot : ∑ j, (S * D) i j * u j = p i := rfl
      have hexp : ∑ j, (S' i j) ^ 2 =
          (∑ j, ((S * D) i j) ^ 2) +
          2 * η * (v i - p i) * (∑ j, (S * D) i j * u j) +
          η ^ 2 * (v i - p i) ^ 2 * (∑ j, u j ^ 2) := by
        calc
          ∑ j, (S' i j) ^ 2
              = ∑ j, (((S * D) i j) ^ 2 +
                  2 * η * (v i - p i) * ((S * D) i j * u j) +
                  η ^ 2 * (v i - p i) ^ 2 * u j ^ 2) :=
            Finset.sum_congr rfl fun j _ => by
              simp only [S', Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, rankOne,
                Matrix.of_apply, Pi.sub_apply]
              ring
          _ = _ := by
            simp only [Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hexp, hdot, hu_sum]
      ring
    simp only [frobeniusSq, hrow, Finset.sum_sub_distrib, Finset.sum_add_distrib,
      ← Finset.mul_sum]
    simp only [dotProduct, Pi.sub_apply, sq]

theorem diagonal_delta_energy_bound {μ ν : Type*} [Fintype μ] [Fintype ν] [DecidableEq ν]
    (S : Matrix μ ν ℝ) (w u : ν → ℝ) (v : μ → ℝ) {η ρ : ℝ}
    (hu : dotProduct u u = 1) (hη0 : 0 ≤ η) (hη1 : η ≤ 1)
    (hw : ∀ j, |w j| ≤ ρ) :
    let D : Matrix ν ν ℝ := Matrix.diagonal w
    let p : μ → ℝ := (S * D).mulVec u
    let S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u
    frobeniusSq S' ≤ ρ ^ 2 * frobeniusSq S + η * dotProduct v v := by
  dsimp only
  obtain ⟨_, hid⟩ := diagonal_delta_energy_identity S w u v η hu
  rw [hid]
  have hSD : frobeniusSq (S * Matrix.diagonal w) ≤ ρ ^ 2 * frobeniusSq S := by
    simp only [frobeniusSq, Matrix.mul_diagonal, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    have hw2 : w j ^ 2 ≤ ρ ^ 2 := by
      have := mul_self_le_mul_self (abs_nonneg (w j)) (hw j)
      simpa [sq, abs_mul_abs_self] using this
    nlinarith [sq_nonneg (S i j)]
  have hp : 0 ≤ dotProduct ((S * Matrix.diagonal w).mulVec u) ((S * Matrix.diagonal w).mulVec u) :=
    Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hvp : 0 ≤ dotProduct (v - (S * Matrix.diagonal w).mulVec u)
      (v - (S * Matrix.diagonal w).mulVec u) :=
    Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hterm1 : 0 ≤ η * dotProduct ((S * Matrix.diagonal w).mulVec u)
      ((S * Matrix.diagonal w).mulVec u) := mul_nonneg hη0 hp
  have hterm2 : 0 ≤ η * (1 - η) * dotProduct (v - (S * Matrix.diagonal w).mulVec u)
      (v - (S * Matrix.diagonal w).mulVec u) :=
    mul_nonneg (mul_nonneg hη0 (sub_nonneg.mpr hη1)) hvp
  linarith

/-- P0-4: Constrained asymmetric orthogonal-erase DPLR preserves exact overwrite along `u`
and obeys the closed-form energy bound whenever `γ² ‖δ‖² ≤ (1 - γ²)(1 - γ²(1 - η))`. -/
theorem orthogonal_dplr_exact_overwrite_energy {μ ν : Type*}
    [Fintype μ] [Fintype ν] [DecidableEq ν]
    (S : Matrix μ ν ℝ) (w u δ : ν → ℝ) (v : μ → ℝ) {η γ : ℝ}
    (hu : dotProduct u u = 1) (horth : dotProduct u δ = 0)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) (hγ0 : 0 ≤ γ) (hγ1 : γ ≤ 1)
    (hw : ∀ j, |w j| ≤ γ)
    (hδ : γ ^ 2 * dotProduct δ δ ≤ (1 - γ ^ 2) * (1 - γ ^ 2 * (1 - η))) :
    let D : Matrix ν ν ℝ := Matrix.diagonal w
    let p : μ → ℝ := (S * D).mulVec u
    let S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
    (S'.mulVec u = (1 - η) • p + η • v) ∧
    (frobeniusSq S' ≤ frobeniusSq S + η * dotProduct v v) := by
  dsimp only
  set D : Matrix ν ν ℝ := Matrix.diagonal w
  set p : μ → ℝ := (S * D).mulVec u
  set S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
  have hu_sum : ∑ j, u j ^ 2 = 1 := by simpa [dotProduct, sq] using hu
  have hdu : dotProduct δ u = 0 := by rw [dotProduct_comm, horth]
  constructor
  · ext i
    have h1 : (rankOne (v - p) u).mulVec u i = (v - p) i := by
      rw [rankOne_mulVec_apply, hu, mul_one]
    have h2 : (rankOne p δ).mulVec u i = 0 := by
      rw [rankOne_mulVec_apply, hdu, mul_zero]
    simp only [S', Matrix.sub_mulVec, Matrix.add_mulVec, Matrix.smul_mulVec, Pi.sub_apply,
      Pi.add_apply, Pi.smul_apply, smul_eq_mul, h1, h2]
    ring
  · have hrow (i : μ) :
        ∑ j, (S' i j) ^ 2 ≤ (∑ j, (S i j) ^ 2) + η * (v i) ^ 2 := by
      let x : ν → ℝ := fun j => (S * D) i j
      let α : ℝ := p i
      let β : ℝ := dotProduct x δ
      let d2 : ℝ := dotProduct δ δ
      have hx_u : ∑ j, x j * u j = α := rfl
      have hx_δ : ∑ j, x j * δ j = β := rfl
      have hδ_sum : ∑ j, δ j ^ 2 = d2 := by simp [d2, dotProduct, sq]
      have huδ_sum : ∑ j, u j * δ j = 0 := horth
      have hx_le : ∑ j, x j ^ 2 ≤ γ ^ 2 * ∑ j, (S i j) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun j _ => ?_
        have hw2 : w j ^ 2 ≤ γ ^ 2 := by
          have := mul_self_le_mul_self (abs_nonneg (w j)) (hw j)
          simpa [sq, abs_mul_abs_self] using this
        have hxj : x j = S i j * w j := by simp [x, D, Matrix.mul_diagonal]
        rw [hxj]
        nlinarith [sq_nonneg (S i j)]
      have hexp : ∑ j, (S' i j) ^ 2 =
          (∑ j, x j ^ 2) - α ^ 2 + ((1 - η) * α + η * v i) ^ 2 + α ^ 2 * d2 - 2 * α * β := by
        have hsum : ∑ j, (S' i j) ^ 2 =
            (∑ j, x j ^ 2) +
            η ^ 2 * (v i - α) ^ 2 * (∑ j, u j ^ 2) +
            α ^ 2 * (∑ j, δ j ^ 2) +
            2 * η * (v i - α) * (∑ j, x j * u j) -
            2 * α * (∑ j, x j * δ j) -
            2 * η * (v i - α) * α * (∑ j, u j * δ j) := by
          calc
            ∑ j, (S' i j) ^ 2
                = ∑ j, (x j ^ 2 +
                    η ^ 2 * (v i - α) ^ 2 * u j ^ 2 +
                    α ^ 2 * δ j ^ 2 +
                    2 * η * (v i - α) * (x j * u j) -
                    2 * α * (x j * δ j) -
                    2 * η * (v i - α) * α * (u j * δ j)) :=
              Finset.sum_congr rfl fun j _ => by
                simp only [S', Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
                  rankOne, Matrix.of_apply, Pi.sub_apply, x, α]
                ring
            _ = _ := by
              simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
        rw [hsum, hu_sum, hδ_sum, hx_u, hx_δ, huδ_sum]
        ring
      have hconv : ((1 - η) * α + η * v i) ^ 2 ≤ (1 - η) * α ^ 2 + η * (v i) ^ 2 := by
        have hrem : 0 ≤ η * (1 - η) * (v i - α) ^ 2 :=
          mul_nonneg (mul_nonneg hη0 (sub_nonneg.mpr hη1)) (sq_nonneg _)
        linarith [show ((1 - η) * α + η * v i) ^ 2 + η * (1 - η) * (v i - α) ^ 2 =
            (1 - η) * α ^ 2 + η * (v i) ^ 2 by ring]
      have hcs : β ^ 2 ≤ ((∑ j, x j ^ 2) - α ^ 2) * d2 := by
        have hperp : ∑ j, (x j - α * u j) * δ j = β := by
          calc
            ∑ j, (x j - α * u j) * δ j
                = (∑ j, x j * δ j) - α * (∑ j, u j * δ j) := by
              simp only [sub_mul, mul_assoc, Finset.sum_sub_distrib, ← Finset.mul_sum]
            _ = β := by rw [hx_δ, huδ_sum, mul_zero, sub_zero]
        have hnorm : ∑ j, (x j - α * u j) ^ 2 = (∑ j, x j ^ 2) - α ^ 2 := by
          calc
            ∑ j, (x j - α * u j) ^ 2
                = (∑ j, x j ^ 2) - 2 * α * (∑ j, x j * u j) + α ^ 2 * (∑ j, u j ^ 2) := by
              simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib]
              have h1 : ∑ j, 2 * x j * (α * u j) = 2 * α * ∑ j, x j * u j := by
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl fun j _ => by ring
              have h2 : ∑ j, (α * u j) ^ 2 = α ^ 2 * ∑ j, u j ^ 2 := by
                rw [Finset.mul_sum]
                exact Finset.sum_congr rfl fun j _ => by ring
              rw [h1, h2]
            _ = (∑ j, x j ^ 2) - α ^ 2 := by rw [hx_u, hu_sum]; ring
        rw [← hperp, ← hnorm, ← hδ_sum]
        exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => x j - α * u j) δ
      have hquad : (∑ j, x j ^ 2) - η * α ^ 2 + α ^ 2 * d2 - 2 * α * β ≤ ∑ j, (S i j) ^ 2 := by
        have hSnonneg : 0 ≤ ∑ j, (S i j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
        have hxnonneg : 0 ≤ ∑ j, x j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
        have hd2nonneg : 0 ≤ d2 := Finset.sum_nonneg fun j _ => mul_self_nonneg _
        rcases eq_or_lt_of_le hγ0 with rfl | hγpos
        · have hx0 : ∑ j, x j ^ 2 = 0 := le_antisymm (by simpa using hx_le) hxnonneg
          have hα0 : α = 0 := by
            have h0 : ∀ j ∈ Finset.univ, x j ^ 2 = 0 :=
              (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j)).mp hx0
            have hxj0 : ∀ j, x j = 0 := fun j => sq_eq_zero_iff.mp (h0 j (Finset.mem_univ j))
            simp [α, p, Matrix.mulVec, dotProduct, show ∀ j, (S * D) i j = 0 from hxj0]
          rw [hx0, hα0]
          linarith
        · rcases eq_or_lt_of_le hγ1 with rfl | hγlt
          · have hd20 : d2 = 0 := le_antisymm (by simpa using hδ) hd2nonneg
            have hβ0 : β = 0 := by
              have hβ2 : β ^ 2 ≤ 0 := by simpa [hd20] using hcs
              exact sq_eq_zero_iff.mp (le_antisymm hβ2 (sq_nonneg β))
            rw [hd20, hβ0]
            have hηa : 0 ≤ η * α ^ 2 := mul_nonneg hη0 (sq_nonneg α)
            linarith [show ∑ j, x j ^ 2 ≤ ∑ j, (S i j) ^ 2 by simpa using hx_le]
          · have h1mγ : 0 < 1 - γ ^ 2 := by nlinarith
            have hγ2pos : 0 < γ ^ 2 := sq_pos_of_pos hγpos
            suffices hcore :
                γ ^ 2 * ((∑ j, x j ^ 2) - η * α ^ 2 + α ^ 2 * d2 - 2 * α * β) ≤
                  ∑ j, x j ^ 2 by
              have hcomb : γ ^ 2 * ((∑ j, x j ^ 2) - η * α ^ 2 + α ^ 2 * d2 - 2 * α * β) ≤
                  γ ^ 2 * ∑ j, (S i j) ^ 2 := hcore.trans hx_le
              exact le_of_mul_le_mul_left hcomb hγ2pos
            rcases eq_or_lt_of_le hd2nonneg with hd0 | hdpos
            · have hd20 : d2 = 0 := hd0.symm
              have hβ0 : β = 0 := by
                have hβ2 : β ^ 2 ≤ 0 := by simpa [hd20] using hcs
                exact sq_eq_zero_iff.mp (le_antisymm hβ2 (sq_nonneg β))
              rw [hd20, hβ0]
              have h1 : 0 ≤ (1 - γ ^ 2) * ∑ j, x j ^ 2 := mul_nonneg h1mγ.le hxnonneg
              have h2 : 0 ≤ γ ^ 2 * η * α ^ 2 := mul_nonneg (mul_nonneg hγ2pos.le hη0) (sq_nonneg α)
              linarith
            · have htermA : 0 ≤ (1 - γ ^ 2) ^ 2 * (((∑ j, x j ^ 2) - α ^ 2) * d2 - β ^ 2) :=
                mul_nonneg (sq_nonneg _) (sub_nonneg.mpr hcs)
              have htermB : 0 ≤ ((1 - γ ^ 2) * β + γ ^ 2 * d2 * α) ^ 2 := sq_nonneg _
              have htermC : 0 ≤ d2 * ((1 - γ ^ 2) * (1 - γ ^ 2 * (1 - η)) - γ ^ 2 * d2) * α ^ 2 :=
                mul_nonneg (mul_nonneg hdpos.le (sub_nonneg.mpr hδ)) (sq_nonneg α)
              have hident :
                  (1 - γ ^ 2) * d2 *
                      ((∑ j, x j ^ 2) -
                        γ ^ 2 * ((∑ j, x j ^ 2) - η * α ^ 2 + α ^ 2 * d2 - 2 * α * β)) =
                    (1 - γ ^ 2) ^ 2 * (((∑ j, x j ^ 2) - α ^ 2) * d2 - β ^ 2) +
                    ((1 - γ ^ 2) * β + γ ^ 2 * d2 * α) ^ 2 +
                    d2 * ((1 - γ ^ 2) * (1 - γ ^ 2 * (1 - η)) - γ ^ 2 * d2) * α ^ 2 := by
                ring
              have hprod : 0 < (1 - γ ^ 2) * d2 := mul_pos h1mγ hdpos
              have hnonneg : 0 ≤ (1 - γ ^ 2) * d2 *
                  ((∑ j, x j ^ 2) -
                    γ ^ 2 * ((∑ j, x j ^ 2) - η * α ^ 2 + α ^ 2 * d2 - 2 * α * β)) := by
                linarith
              have hdiff : 0 ≤ (∑ j, x j ^ 2) -
                  γ ^ 2 * ((∑ j, x j ^ 2) - η * α ^ 2 + α ^ 2 * d2 - 2 * α * β) :=
                nonneg_of_mul_nonneg_right hnonneg hprod
              linarith
      linarith
    simp only [frobeniusSq, dotProduct]
    calc
      ∑ i, ∑ j, (S' i j) ^ 2
          ≤ ∑ i, ((∑ j, (S i j) ^ 2) + η * (v i) ^ 2) := Finset.sum_le_sum fun i _ => hrow i
      _ = (∑ i, ∑ j, (S i j) ^ 2) + η * ∑ i, v i * v i := by
        rw [Finset.sum_add_distrib, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring

/-- P0-4 (sharp iff): For `0 < γ < 1` and `η ∈ [0, 1]`, the condition
`γ² ‖δ‖² ≤ (1 - γ²)(1 - γ²(1 - η))` is both necessary and sufficient for the
orthogonal-erase asymmetric DPLR energy bound to hold uniformly across all states `S`,
values `v`, and diagonal decays satisfying `|w j| ≤ γ`. -/
theorem orthogonal_dplr_exact_overwrite_energy_iff {μ ν : Type*}
    [Fintype μ] [Fintype ν] [DecidableEq μ] [DecidableEq ν] [Nonempty μ]
    (u δ : ν → ℝ) {η γ : ℝ}
    (hu : dotProduct u u = 1) (horth : dotProduct u δ = 0)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) (hγ0 : 0 < γ) (hγ1 : γ < 1) :
    (∀ (S : Matrix μ ν ℝ) (w : ν → ℝ) (v : μ → ℝ), (∀ j, |w j| ≤ γ) →
      let D : Matrix ν ν ℝ := Matrix.diagonal w
      let p : μ → ℝ := (S * D).mulVec u
      let S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
      frobeniusSq S' ≤ frobeniusSq S + η * dotProduct v v) ↔
    γ ^ 2 * dotProduct δ δ ≤ (1 - γ ^ 2) * (1 - γ ^ 2 * (1 - η)) := by
  constructor
  · intro huniv
    obtain ⟨i₀⟩ := ‹Nonempty μ›
    have hγne : γ ≠ 0 := ne_of_gt hγ0
    have h1mγ : 0 < 1 - γ ^ 2 := by nlinarith
    have h1mγne : 1 - γ ^ 2 ≠ 0 := ne_of_gt h1mγ
    have hu_sum : ∑ j, u j ^ 2 = 1 := by simpa [dotProduct, sq] using hu
    have hδ_sum : ∑ j, δ j ^ 2 = dotProduct δ δ := by simp [dotProduct, sq]
    have hdu : ∑ j, δ j * u j = 0 := by simpa [dotProduct] using (dotProduct_comm u δ).symm.trans horth
    let w : ν → ℝ := fun _ => γ
    let v : μ → ℝ := fun i => if i = i₀ then 1 else 0
    let c : ℝ := γ ^ 2 / (1 - γ ^ 2)
    let S : Matrix μ ν ℝ := Matrix.of fun i j =>
      if i = i₀ then (u j - c * δ j) / γ else 0
    have hw : ∀ j, |w j| ≤ γ := fun _ => by simp [w, abs_of_pos hγ0]
    have hineq := huniv S w v hw
    dsimp only at hineq
    set D : Matrix ν ν ℝ := Matrix.diagonal w
    set p : μ → ℝ := (S * D).mulVec u
    set S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
    have hSD : ∀ i j, (S * D) i j = if i = i₀ then u j - c * δ j else 0 := by
      intro i j
      by_cases hi : i = i₀
      · simp [S, D, w, hi, Matrix.mul_diagonal, div_mul_cancel₀ _ hγne]
      · simp [S, D, w, hi, Matrix.mul_diagonal]
    have hp : ∀ i, p i = if i = i₀ then 1 else 0 := by
      intro i
      by_cases hi : i = i₀
      · simp only [p, Matrix.mulVec, dotProduct, hSD, hi, ↓reduceIte]
        calc
          ∑ j, (u j - c * δ j) * u j
              = (∑ j, u j ^ 2) - c * (∑ j, δ j * u j) := by
            simp only [sub_mul, mul_assoc, Finset.sum_sub_distrib, ← Finset.mul_sum]
            refine congrArg (· - _) (Finset.sum_congr rfl fun j _ => by ring)
          _ = 1 := by rw [hu_sum, hdu]; ring
      · simp [p, Matrix.mulVec, dotProduct, hSD, hi]
    have hS' : ∀ i j, S' i j = if i = i₀ then u j - (c + 1) * δ j else 0 := by
      intro i j
      by_cases hi : i = i₀
      · simp only [S', Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
          rankOne, Matrix.of_apply, Pi.sub_apply, hSD, hp, v, hi, ↓reduceIte]
        ring
      · simp [S', Matrix.sub_apply, Matrix.add_apply, smul_eq_mul,
          rankOne, Matrix.of_apply, Pi.sub_apply, hSD, hp, v, hi]
    have hlin (a b : ℝ) : ∑ j, (a * u j - b * δ j) ^ 2 = a ^ 2 + b ^ 2 * dotProduct δ δ := by
      calc
        ∑ j, (a * u j - b * δ j) ^ 2
            = a ^ 2 * (∑ j, u j ^ 2) - 2 * a * b * (∑ j, u j * δ j) + b ^ 2 * (∑ j, δ j ^ 2) := by
          simp only [sub_sq, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum]
          congr 1
          · congr 1
            · exact Finset.sum_congr rfl fun j _ => by ring
            · exact Finset.sum_congr rfl fun j _ => by ring
          · exact Finset.sum_congr rfl fun j _ => by ring
        _ = a ^ 2 + b ^ 2 * dotProduct δ δ := by
          rw [hu_sum, hδ_sum, show ∑ j, u j * δ j = 0 from horth]
          ring
    have hFrobS : frobeniusSq S = (1 + c ^ 2 * dotProduct δ δ) / γ ^ 2 := by
      simp only [frobeniusSq]
      rw [Finset.sum_eq_single i₀]
      · have hrow : ∑ j, (S i₀ j) ^ 2 = ∑ j, ((1 / γ) * u j - (c / γ) * δ j) ^ 2 :=
          Finset.sum_congr rfl fun j _ => by simp [S]; ring
        rw [hrow, hlin]
        field_simp [hγne]
      · intro i _ hi
        simp [S, hi]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    have hFrobS' : frobeniusSq S' = 1 + (c + 1) ^ 2 * dotProduct δ δ := by
      simp only [frobeniusSq]
      rw [Finset.sum_eq_single i₀]
      · have hrow : ∑ j, (S' i₀ j) ^ 2 = ∑ j, (1 * u j - (c + 1) * δ j) ^ 2 :=
          Finset.sum_congr rfl fun j _ => by rw [hS' i₀ j]; simp
        rw [hrow, hlin]
        ring
      · intro i _ hi
        simp [hS', hi]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    have hvdot : dotProduct v v = 1 := by
      simp only [dotProduct, v]
      rw [Finset.sum_eq_single i₀]
      · simp
      · intro i _ hi; simp [hi]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    rw [hFrobS', hFrobS, hvdot, mul_one] at hineq
    have hmul : 0 < γ ^ 2 * (1 - γ ^ 2) := mul_pos (sq_pos_of_pos hγ0) h1mγ
    have hscaled : γ ^ 2 * (1 - γ ^ 2) * (1 + (c + 1) ^ 2 * dotProduct δ δ) ≤
        γ ^ 2 * (1 - γ ^ 2) * ((1 + c ^ 2 * dotProduct δ δ) / γ ^ 2 + η) :=
      mul_le_mul_of_nonneg_left hineq hmul.le
    have hidentL :
        γ ^ 2 * (1 - γ ^ 2) * (1 + (c + 1) ^ 2 * dotProduct δ δ) -
        γ ^ 2 * (1 - γ ^ 2) * ((1 + c ^ 2 * dotProduct δ δ) / γ ^ 2 + η) =
        γ ^ 2 * dotProduct δ δ - (1 - γ ^ 2) * (1 - γ ^ 2 * (1 - η)) := by
      dsimp only [c]
      field_simp [hγne, h1mγne]
      ring
    linarith
  · intro hδ S w v hw
    exact (orthogonal_dplr_exact_overwrite_energy S w u δ v hu horth hη0 hη1 hγ0.le hγ1.le hw hδ).2

/-- Sharp direction-dependent energy bound (iff): for any fixed strict diagonal decay
`0 < w j < 1`, unit key `u`, orthogonal erasure vector `δ` (`dotProduct u δ = 0`), and
`η ∈ [0, 1]`, let `hInv j = w j ^ 2 / (1 - w j ^ 2)` be the diagonal of `(D⁻² - I)⁻¹`,
`a = ∑ j, hInv j * u j ^ 2`, `b = ∑ j, hInv j * u j * δ j`, and `c = ∑ j, hInv j * δ j ^ 2`.
Then the single-step Frobenius energy bound `frobeniusSq S' ≤ frobeniusSq S + η * dotProduct v v`
holds for all states `S` and values `v` if and only if
`dotProduct δ δ + c - (1 + b) ^ 2 / a ≤ η`.
When `δ = s • z` with `‖z‖ = 1` and `z ⊥ u`, this reduces to the closed-form quadratic
`(1 + c_z - b_z ^ 2 / a) * s ^ 2 - (2 * b_z / a) * s ≤ η + 1 / a`, strictly generalizing
`orthogonal_dplr_exact_overwrite_energy_iff` to anisotropic multi-scale decays `D`. -/
theorem orthogonal_dplr_directional_energy_iff {μ ν : Type*}
    [Fintype μ] [Fintype ν] [DecidableEq μ] [DecidableEq ν] [Nonempty μ]
    (w u δ : ν → ℝ) {η : ℝ}
    (hw0 : ∀ j, 0 < w j) (hw1 : ∀ j, w j < 1)
    (hu : dotProduct u u = 1) (horth : dotProduct u δ = 0)
    (hη0 : 0 ≤ η) (hη1 : η ≤ 1) :
    let hInv : ν → ℝ := fun j => w j ^ 2 / (1 - w j ^ 2)
    let a : ℝ := ∑ j, hInv j * u j ^ 2
    let b : ℝ := ∑ j, hInv j * u j * δ j
    let c : ℝ := ∑ j, hInv j * δ j ^ 2
    (∀ (S : Matrix μ ν ℝ) (v : μ → ℝ),
      let D : Matrix ν ν ℝ := Matrix.diagonal w
      let p : μ → ℝ := (S * D).mulVec u
      let S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
      frobeniusSq S' ≤ frobeniusSq S + η * dotProduct v v) ↔
    dotProduct δ δ + c - (1 + b) ^ 2 / a ≤ η := by
  dsimp only
  set hInv : ν → ℝ := fun j => w j ^ 2 / (1 - w j ^ 2)
  set a : ℝ := ∑ j, hInv j * u j ^ 2
  set b : ℝ := ∑ j, hInv j * u j * δ j
  set c : ℝ := ∑ j, hInv j * δ j ^ 2
  have hw2pos : ∀ j, 0 < w j ^ 2 := fun j => sq_pos_of_pos (hw0 j)
  have h1mw2pos : ∀ j, 0 < 1 - w j ^ 2 := fun j => by
    have h0 := hw0 j
    have h1 := hw1 j
    nlinarith
  have hhInv_pos : ∀ j, 0 < hInv j := fun j => div_pos (hw2pos j) (h1mw2pos j)
  have hu_sum : ∑ j, u j ^ 2 = 1 := by simpa [dotProduct, sq] using hu
  have hδ_sum : ∑ j, δ j ^ 2 = dotProduct δ δ := by simp [dotProduct, sq]
  have hud_sum : ∑ j, u j * δ j = 0 := by simpa [dotProduct] using horth
  have ha_pos : 0 < a := by
    have hne : ∃ j, u j ≠ 0 := by
      by_contra h
      push Not at h
      have h0 : ∑ j, u j ^ 2 = 0 := Finset.sum_eq_zero fun j _ => by simp [h j]
      linarith
    obtain ⟨j₀, hj₀⟩ := hne
    exact Finset.sum_pos' (fun j _ => mul_nonneg (hhInv_pos j).le (sq_nonneg (u j)))
      ⟨j₀, Finset.mem_univ j₀, mul_pos (hhInv_pos j₀) (sq_pos_of_ne_zero hj₀)⟩
  have ha_ne : a ≠ 0 := ne_of_gt ha_pos
  have hInv_mul : ∀ j, (1 - w j ^ 2) / w j ^ 2 * hInv j = 1 := fun j => by
    dsimp [hInv]
    have h1 := ne_of_gt (hw0 j)
    have h2 := ne_of_gt (h1mw2pos j)
    field_simp [h1, h2]
  have hInv_sq : ∀ j, (1 - w j ^ 2) / w j ^ 2 * hInv j ^ 2 = hInv j := fun j => by
    calc
      (1 - w j ^ 2) / w j ^ 2 * hInv j ^ 2
          = ((1 - w j ^ 2) / w j ^ 2 * hInv j) * hInv j := by ring
      _ = 1 * hInv j := by rw [hInv_mul j]
      _ = hInv j := one_mul _
  constructor
  · intro huniv
    obtain ⟨i₀⟩ := ‹Nonempty μ›
    let lam : ℝ := (1 + b) / a
    let xStar : ν → ℝ := fun j => hInv j * (lam * u j - δ j)
    let S : Matrix μ ν ℝ := Matrix.of fun i j => if i = i₀ then xStar j / w j else 0
    let v : μ → ℝ := fun i => if i = i₀ then 1 else 0
    have hineq := huniv S v
    set D : Matrix ν ν ℝ := Matrix.diagonal w
    set p : μ → ℝ := (S * D).mulVec u
    set S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
    have hSD : ∀ i j, (S * D) i j = if i = i₀ then xStar j else 0 := by
      intro i j
      by_cases hi : i = i₀
      · simp [S, D, hi, Matrix.mul_diagonal, div_mul_cancel₀ _ (ne_of_gt (hw0 j))]
      · simp [S, D, hi, Matrix.mul_diagonal]
    have hxStar_u : ∑ j, xStar j * u j = 1 := by
      have h1 : ∑ j, xStar j * u j = lam * a - b := by
        calc
          ∑ j, xStar j * u j
              = ∑ j, (lam * (hInv j * u j ^ 2) - hInv j * u j * δ j) :=
            Finset.sum_congr rfl fun j _ => by dsimp [xStar]; ring
          _ = lam * a - b := by
            rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [h1]
      dsimp [lam]
      field_simp [ha_ne]
      ring
    have hp : ∀ i, p i = if i = i₀ then 1 else 0 := by
      intro i
      by_cases hi : i = i₀
      · simp only [p, Matrix.mulVec, dotProduct, hSD, hi, ↓reduceIte, hxStar_u]
      · simp [p, Matrix.mulVec, dotProduct, hSD, hi]
    have hS' : ∀ i j, S' i j = if i = i₀ then xStar j - δ j else 0 := by
      intro i j
      by_cases hi : i = i₀
      · simp only [S', Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
          rankOne, Matrix.of_apply, Pi.sub_apply, hSD, hp, v, hi, ↓reduceIte]
        ring
      · simp [S', Matrix.sub_apply, Matrix.add_apply, smul_eq_mul,
          rankOne, Matrix.of_apply, Pi.sub_apply, hSD, hp, v, hi]
    have hFrobS : frobeniusSq S = ∑ j, (xStar j) ^ 2 + ∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2 := by
      simp only [frobeniusSq]
      rw [Finset.sum_eq_single i₀]
      · rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [S, Matrix.of_apply, ↓reduceIte]
        have hwn := ne_of_gt (hw0 j)
        field_simp [hwn]
        ring
      · intro i _ hi; simp [S, hi]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    have hFrobS' : frobeniusSq S' = (∑ j, (xStar j) ^ 2) - 2 * (∑ j, xStar j * δ j) + dotProduct δ δ := by
      simp only [frobeniusSq]
      rw [Finset.sum_eq_single i₀]
      · calc
          ∑ j, (S' i₀ j) ^ 2 = ∑ j, ((xStar j) ^ 2 - 2 * (xStar j * δ j) + δ j ^ 2) :=
            Finset.sum_congr rfl fun j _ => by rw [hS' i₀ j]; simp only [↓reduceIte]; ring
          _ = (∑ j, (xStar j) ^ 2) - 2 * (∑ j, xStar j * δ j) + dotProduct δ δ := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hδ_sum]
      · intro i _ hi; simp [hS', hi]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    have hquad_star :
        ∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2 + 2 * ∑ j, xStar j * δ j =
          (1 + b) ^ 2 / a - c := by
      have h1 : ∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2 =
          lam ^ 2 * a - 2 * lam * b + c := by
        calc
          ∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2
              = ∑ j, (lam ^ 2 * (hInv j * u j ^ 2) - 2 * lam * (hInv j * u j * δ j) +
                  hInv j * δ j ^ 2) :=
            Finset.sum_congr rfl fun j _ => by
              have hs := hInv_sq j
              dsimp [xStar]
              calc
                (1 - w j ^ 2) / w j ^ 2 * (hInv j * (lam * u j - δ j)) ^ 2
                    = ((1 - w j ^ 2) / w j ^ 2 * hInv j ^ 2) * (lam * u j - δ j) ^ 2 := by ring
                _ = hInv j * (lam * u j - δ j) ^ 2 := by rw [hs]
                _ = _ := by ring
          _ = lam ^ 2 * a - 2 * lam * b + c := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      have h2 : ∑ j, xStar j * δ j = lam * b - c := by
        calc
          ∑ j, xStar j * δ j
              = ∑ j, (lam * (hInv j * u j * δ j) - hInv j * δ j ^ 2) :=
            Finset.sum_congr rfl fun j _ => by dsimp [xStar]; ring
          _ = lam * b - c := by
            rw [Finset.sum_sub_distrib, ← Finset.mul_sum]
      rw [h1, h2]
      dsimp [lam]
      field_simp [ha_ne]
      ring
    have hvdot : dotProduct v v = 1 := by
      simp only [dotProduct, v]
      rw [Finset.sum_eq_single i₀]
      · simp
      · intro i _ hi; simp [hi]
      · intro h; exact absurd (Finset.mem_univ i₀) h
    rw [hFrobS', hFrobS, hvdot, mul_one] at hineq
    linarith
  · intro hbound S v
    set D : Matrix ν ν ℝ := Matrix.diagonal w
    set p : μ → ℝ := (S * D).mulVec u
    set S' : Matrix μ ν ℝ := S * D + η • rankOne (v - p) u - rankOne p δ
    have hrow : ∀ i : μ, ∑ j, (S' i j) ^ 2 ≤ (∑ j, (S i j) ^ 2) + η * (v i) ^ 2 := by
      intro i
      let x : ν → ℝ := fun j => (S * D) i j
      let α : ℝ := p i
      let lam : ℝ := (1 + b) / a
      let xStar : ν → ℝ := fun j => α * hInv j * (lam * u j - δ j)
      have hx_u : ∑ j, x j * u j = α := rfl
      have hS'_row : ∀ j, S' i j = x j + η * (v i - α) * u j - α * δ j := fun j => by
        simp [S', x, α, rankOne, mul_assoc]
      have hS'_sq :
          ∑ j, (S' i j) ^ 2 =
            (∑ j, x j ^ 2) + η ^ 2 * (v i - α) ^ 2 + 2 * η * α * (v i - α) +
              α ^ 2 * dotProduct δ δ - 2 * α * (∑ j, x j * δ j) := by
        calc
          ∑ j, (S' i j) ^ 2
              = ∑ j, (x j ^ 2 + (η * (v i - α)) ^ 2 * u j ^ 2 + α ^ 2 * δ j ^ 2 +
                  2 * η * (v i - α) * (x j * u j) - 2 * α * (x j * δ j) -
                  2 * η * (v i - α) * α * (u j * δ j)) :=
            Finset.sum_congr rfl fun j _ => by rw [hS'_row]; ring
          _ = (∑ j, x j ^ 2) + (η * (v i - α)) ^ 2 * (∑ j, u j ^ 2) + α ^ 2 * (∑ j, δ j ^ 2) +
                2 * η * (v i - α) * (∑ j, x j * u j) - 2 * α * (∑ j, x j * δ j) -
                2 * η * (v i - α) * α * (∑ j, u j * δ j) := by
            simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
          _ = _ := by rw [hu_sum, hδ_sum, hx_u, hud_sum]; ring
      have hval :
          η ^ 2 * (v i - α) ^ 2 + 2 * η * α * (v i - α) ≤ η * (v i) ^ 2 - η * α ^ 2 := by
        have hdiff :
            (η * (v i) ^ 2 - η * α ^ 2) - (η ^ 2 * (v i - α) ^ 2 + 2 * η * α * (v i - α)) =
              η * (1 - η) * (v i - α) ^ 2 := by ring
        have hnn : 0 ≤ η * (1 - η) * (v i - α) ^ 2 :=
          mul_nonneg (mul_nonneg hη0 (sub_nonneg.mpr hη1)) (sq_nonneg _)
        linarith
      have hS_split :
          ∑ j, (S i j) ^ 2 = (∑ j, x j ^ 2) + ∑ j, (1 - w j ^ 2) / w j ^ 2 * x j ^ 2 := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        have hxj : x j = S i j * w j := by simp [x, D, Matrix.mul_diagonal]
        have hwn := ne_of_gt (hw0 j)
        rw [hxj]
        field_simp [hwn]
        ring
      have hcomp_nonneg : 0 ≤ ∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j - xStar j) ^ 2 :=
        Finset.sum_nonneg fun j _ =>
          mul_nonneg (div_pos (h1mw2pos j) (hw2pos j)).le (sq_nonneg _)
      have hcomp_expand :
          ∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j - xStar j) ^ 2 =
            (∑ j, (1 - w j ^ 2) / w j ^ 2 * x j ^ 2) + 2 * α * (∑ j, x j * δ j) +
              α ^ 2 * (c - (1 + b) ^ 2 / a) := by
        have hterm1 :
            ∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j * xStar j) =
              α ^ 2 * lam - α * (∑ j, x j * δ j) := by
          calc
            ∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j * xStar j)
                = ∑ j, (α * lam * (x j * u j) - α * (x j * δ j)) :=
              Finset.sum_congr rfl fun j _ => by
                have hm := hInv_mul j
                dsimp [xStar]
                calc
                  (1 - w j ^ 2) / w j ^ 2 * (x j * (α * hInv j * (lam * u j - δ j)))
                      = ((1 - w j ^ 2) / w j ^ 2 * hInv j) * (α * x j * (lam * u j - δ j)) := by ring
                  _ = 1 * (α * x j * (lam * u j - δ j)) := by rw [hm]
                  _ = _ := by ring
            _ = α * lam * (∑ j, x j * u j) - α * (∑ j, x j * δ j) := by
              rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
            _ = α ^ 2 * lam - α * (∑ j, x j * δ j) := by rw [hx_u]; ring
        have hterm2 :
            ∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2 =
              α ^ 2 * (lam ^ 2 * a - 2 * lam * b + c) := by
          calc
            ∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2
                = ∑ j, (α ^ 2 * lam ^ 2 * (hInv j * u j ^ 2) -
                    2 * α ^ 2 * lam * (hInv j * u j * δ j) + α ^ 2 * (hInv j * δ j ^ 2)) :=
              Finset.sum_congr rfl fun j _ => by
                have hs := hInv_sq j
                dsimp [xStar]
                calc
                  (1 - w j ^ 2) / w j ^ 2 * (α * hInv j * (lam * u j - δ j)) ^ 2
                      = ((1 - w j ^ 2) / w j ^ 2 * hInv j ^ 2) * (α ^ 2 * (lam * u j - δ j) ^ 2) := by ring
                  _ = hInv j * (α ^ 2 * (lam * u j - δ j) ^ 2) := by rw [hs]
                  _ = _ := by ring
            _ = α ^ 2 * lam ^ 2 * a - 2 * α ^ 2 * lam * b + α ^ 2 * c := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,
                ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
            _ = α ^ 2 * (lam ^ 2 * a - 2 * lam * b + c) := by ring
        calc
          ∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j - xStar j) ^ 2
              = (∑ j, (1 - w j ^ 2) / w j ^ 2 * x j ^ 2) -
                  2 * (∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j * xStar j)) +
                  (∑ j, (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2) := by
            have h0 :
                ∑ j, (1 - w j ^ 2) / w j ^ 2 * (x j - xStar j) ^ 2 =
                  ∑ j, ((1 - w j ^ 2) / w j ^ 2 * x j ^ 2 -
                    2 * ((1 - w j ^ 2) / w j ^ 2 * (x j * xStar j)) +
                    (1 - w j ^ 2) / w j ^ 2 * (xStar j) ^ 2) :=
              Finset.sum_congr rfl fun j _ => by ring
            rw [h0, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
          _ = (∑ j, (1 - w j ^ 2) / w j ^ 2 * x j ^ 2) + 2 * α * (∑ j, x j * δ j) +
                α ^ 2 * (lam ^ 2 * a - 2 * lam * b - 2 * lam + c) := by
            rw [hterm1, hterm2]; ring
          _ = (∑ j, (1 - w j ^ 2) / w j ^ 2 * x j ^ 2) + 2 * α * (∑ j, x j * δ j) +
                α ^ 2 * (c - (1 + b) ^ 2 / a) := by
            have hcoeff : lam ^ 2 * a - 2 * lam * b - 2 * lam + c = c - (1 + b) ^ 2 / a := by
              dsimp [lam]
              field_simp [ha_ne]
              ring
            rw [hcoeff]
      have hmargin : 0 ≤ α ^ 2 * (η - (dotProduct δ δ + c - (1 + b) ^ 2 / a)) :=
        mul_nonneg (sq_nonneg α) (sub_nonneg.mpr hbound)
      linarith
    simp only [frobeniusSq, dotProduct]
    calc
      ∑ i, ∑ j, (S' i j) ^ 2
          ≤ ∑ i, ((∑ j, (S i j) ^ 2) + η * (v i) ^ 2) := Finset.sum_le_sum fun i _ => hrow i
      _ = (∑ i, ∑ j, (S i j) ^ 2) + η * ∑ i, v i * v i := by
        rw [Finset.sum_add_distrib, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring

/-- P0-5: Exact diagonal scale-conjugacy equivalence `S = Z C` for isolating slow decay in FP32,
plus exact rescaling invariance `(Z J)(J⁻¹ C) = Z C`. -/
theorem diagonal_scale_recurrence_conjugacy {μ ν : Type*}
    [Fintype μ] [Fintype ν] [DecidableEq ν]
    (Z : Matrix μ ν ℝ) (c w u q j : ν → ℝ) (v : μ → ℝ) (η : ℝ)
    (hc : ∀ i, c i ≠ 0) (hw : ∀ i, w i ≠ 0) (hj : ∀ i, j i ≠ 0) :
    let c' : ν → ℝ := fun i => c i * w i
    let C : Matrix ν ν ℝ := Matrix.diagonal c
    let C' : Matrix ν ν ℝ := Matrix.diagonal c'
    let D : Matrix ν ν ℝ := Matrix.diagonal w
    let S : Matrix μ ν ℝ := Z * C
    let a : ν → ℝ := C'.mulVec u
    let b : ν → ℝ := fun i => (c' i)⁻¹ * u i
    let Z' : Matrix μ ν ℝ := Z + η • rankOne (v - Z.mulVec a) b
    (Z' * C' = S * D + η • rankOne (v - (S * D).mulVec u) u) ∧
    ((Z' * C').mulVec q = Z'.mulVec (C'.mulVec q)) ∧
    ((Z * Matrix.diagonal j) * (Matrix.diagonal (fun i => (j i)⁻¹) * C) = Z * C) := by
  dsimp only
  have hSD : Z * Matrix.diagonal c * Matrix.diagonal w =
      Z * Matrix.diagonal (fun i => c i * w i) := by
    rw [Matrix.mul_assoc, Matrix.diagonal_mul_diagonal]
  have hZa : Z.mulVec ((Matrix.diagonal (fun i => c i * w i)).mulVec u) =
      (Z * Matrix.diagonal c * Matrix.diagonal w).mulVec u := by
    rw [hSD, Matrix.mulVec_mulVec]
  refine ⟨?_, ?_, ?_⟩
  · ext r s
    simp only [Matrix.mul_diagonal, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul,
      rankOne, Matrix.of_apply, Pi.sub_apply, hZa]
    have hcs1 : c s ≠ 0 := hc s
    have hcs2 : w s ≠ 0 := hw s
    field_simp [hcs1, hcs2]
  · rw [← Matrix.mulVec_mulVec]
  · rw [Matrix.mul_assoc, ← Matrix.mul_assoc (Matrix.diagonal j), Matrix.diagonal_mul_diagonal]
    have h1 : Matrix.diagonal (fun i => j i * (j i)⁻¹) = (1 : Matrix ν ν ℝ) := by
      ext r s
      by_cases hrs : r = s
      · subst hrs; simp [Matrix.diagonal, hj r]
      · simp [Matrix.diagonal, hrs]
    rw [h1, Matrix.one_mul]

/-- P0-6: Exact correction gain identity, optimality of the clipped scalar reliability gate `g*`,
and monotonicity of per-micro-head gating over shared per-query-head gating. -/
theorem bounded_correction_gate_gain {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (yStar L R : E) :
    let r := yStar - L
    let d := R - L
    let gStar : ℝ := by
      classical
      exact if d = 0 then 0 else max 0 (min 1 (⟪r, d⟫_ℝ / ‖d‖ ^ 2))
    (∀ g : ℝ, ‖r‖ ^ 2 - ‖r - g • d‖ ^ 2 = 2 * g * ⟪r, d⟫_ℝ - g ^ 2 * ‖d‖ ^ 2) ∧
    (gStar ∈ Set.Icc (0 : ℝ) 1) ∧
    (∀ g ∈ Set.Icc (0 : ℝ) 1, ‖r - gStar • d‖ ^ 2 ≤ ‖r - g • d‖ ^ 2) := by
  classical
  dsimp only
  set r := yStar - L
  set d := R - L
  set gStar : ℝ := if d = 0 then 0 else max 0 (min 1 (⟪r, d⟫_ℝ / ‖d‖ ^ 2))
  have hgain (g : ℝ) : ‖r‖ ^ 2 - ‖r - g • d‖ ^ 2 = 2 * g * ⟪r, d⟫_ℝ - g ^ 2 * ‖d‖ ^ 2 := by
    have hsub : ‖r - g • d‖ ^ 2 = ‖r‖ ^ 2 - 2 * ⟪r, g • d⟫_ℝ + ‖g • d‖ ^ 2 :=
      norm_sub_sq_real r (g • d)
    rw [hsub, real_inner_smul_right, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  refine ⟨hgain, ?_, ?_⟩
  · by_cases hd : d = 0
    · simp [gStar, hd]
    · simp only [gStar, hd, ↓reduceIte, Set.mem_Icc]
      exact ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩
  · intro g hg
    by_cases hd : d = 0
    · simp [gStar, hd]
    · have hd2 : 0 < ‖d‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hd)
      set t := ⟪r, d⟫_ℝ / ‖d‖ ^ 2
      have hinner : ⟪r, d⟫_ℝ = t * ‖d‖ ^ 2 := (div_eq_iff hd2.ne').mp rfl
      have hdiff (x : ℝ) :
          ‖r - x • d‖ ^ 2 = ‖r‖ ^ 2 - 2 * x * (t * ‖d‖ ^ 2) + x ^ 2 * ‖d‖ ^ 2 := by
        have hx := hgain x
        rw [hinner] at hx
        linarith
      have hgs : gStar = max 0 (min 1 t) := by simp [gStar, hd, t]
      rw [hdiff gStar, hdiff g, hgs]
      have hsq : (max 0 (min 1 t) - t) ^ 2 ≤ (g - t) ^ 2 := by
        rcases le_total t 0 with ht0 | ht0
        · have hm : max 0 (min 1 t) = 0 := max_eq_left (min_le_of_right_le ht0)
          rw [hm]
          nlinarith [hg.1, ht0]
        · rcases le_total t 1 with ht1 | ht1
          · have hm : max 0 (min 1 t) = t := by rw [min_eq_right ht1, max_eq_right ht0]
            rw [hm]
            nlinarith [sq_nonneg (g - t)]
          · have hm : max 0 (min 1 t) = 1 := by rw [min_eq_left ht1]; norm_num
            rw [hm]
            nlinarith [hg.2, ht1]
      nlinarith

theorem microhead_gate_monotone {H B E : Type*} [Fintype H] [Fintype B]
    [NormedAddCommGroup E] [Module ℝ E] (A : H → B → E) (r : E)
    (h : H → ℝ) (hh : ∀ i, h i ∈ Set.Icc (0 : ℝ) 1) :
    ∃ g : H → B → ℝ, (∀ i b, g i b ∈ Set.Icc (0 : ℝ) 1) ∧
      ‖(∑ i, ∑ b, g i b • A i b) - r‖ ^ 2 = ‖(∑ i, h i • ∑ b, A i b) - r‖ ^ 2 := by
  refine ⟨fun i _ => h i, fun i _ => hh i, ?_⟩
  have hsum : (∑ i, ∑ b, h i • A i b) = ∑ i, h i • ∑ b, A i b :=
    Finset.sum_congr rfl fun i _ => (Finset.smul_sum).symm
  rw [hsum]

/-- Exact Pythagorean error decomposition for decoupled orthogonal readout:
given exact attention `Y⋆ = (1 - m) L + m F` with nonzero local output `L ≠ 0`,
define `F_⊥ = F - (⟪F, L⟫ / ‖L‖²) L`, `R_⊥ = R - (⟪R, L⟫ / ‖L‖²) L`, and
`α⋆ = m (1 - ⟪F, L⟫ / ‖L‖²)`. Then for any attenuation `α` and read weight `β`,
the readout `Y = (1 - α) L + β R_⊥` satisfies
`‖Y - Y⋆‖² = (α - α⋆)² ‖L‖² + ‖β R_⊥ - m F_⊥‖²`. -/
theorem decoupled_orthogonal_readout_decomposition {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (L F R : E) (hL : L ≠ 0) (m α β : ℝ) :
    let F_perp : E := F - (⟪F, L⟫_ℝ / ‖L‖ ^ 2) • L
    let R_perp : E := R - (⟪R, L⟫_ℝ / ‖L‖ ^ 2) • L
    let αStar : ℝ := m * (1 - ⟪F, L⟫_ℝ / ‖L‖ ^ 2)
    let YStar : E := (1 - m) • L + m • F
    let Y : E := (1 - α) • L + β • R_perp
    ‖Y - YStar‖ ^ 2 = (α - αStar) ^ 2 * ‖L‖ ^ 2 + ‖β • R_perp - m • F_perp‖ ^ 2 := by
  dsimp only
  have hL2 : ‖L‖ ^ 2 ≠ 0 := pow_ne_zero 2 (norm_ne_zero_iff.mpr hL)
  set F_perp : E := F - (⟪F, L⟫_ℝ / ‖L‖ ^ 2) • L
  set R_perp : E := R - (⟪R, L⟫_ℝ / ‖L‖ ^ 2) • L
  set αStar : ℝ := m * (1 - ⟪F, L⟫_ℝ / ‖L‖ ^ 2)
  set u : E := (αStar - α) • L
  set v : E := β • R_perp - m • F_perp
  have hF_orth : ⟪F_perp, L⟫_ℝ = 0 := by
    simp only [F_perp, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
    rw [div_mul_cancel₀ _ hL2, sub_self]
  have hR_orth : ⟪R_perp, L⟫_ℝ = 0 := by
    simp only [R_perp, inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
    rw [div_mul_cancel₀ _ hL2, sub_self]
  have huv_orth : ⟪u, v⟫_ℝ = 0 := by
    dsimp [u, v]
    rw [real_inner_smul_left, inner_sub_right, real_inner_smul_right, real_inner_smul_right,
      real_inner_comm R_perp L, real_inner_comm F_perp L, hR_orth, hF_orth]
    ring
  have hdiff : ((1 - α) • L + β • R_perp) - ((1 - m) • L + m • F) = u + v := by
    have hF_eq : F = F_perp + (⟪F, L⟫_ℝ / ‖L‖ ^ 2) • L := by
      dsimp [F_perp]; abel
    conv_lhs => rw [hF_eq]
    dsimp [u, v, αStar]
    rw [smul_add, smul_smul]
    have hcoeff :
        (1 - α) • L - (1 - m) • L - (m * (⟪F, L⟫_ℝ / ‖L‖ ^ 2)) • L =
          (m * (1 - ⟪F, L⟫_ℝ / ‖L‖ ^ 2) - α) • L := by
      rw [← sub_smul, ← sub_smul]
      congr 1
      ring
    calc
      ((1 - α) • L + β • R_perp) - ((1 - m) • L + (m • F_perp + (m * (⟪F, L⟫_ℝ / ‖L‖ ^ 2)) • L))
          = ((1 - α) • L - (1 - m) • L - (m * (⟪F, L⟫_ℝ / ‖L‖ ^ 2)) • L) +
              (β • R_perp - m • F_perp) := by abel
      _ = (m * (1 - ⟪F, L⟫_ℝ / ‖L‖ ^ 2) - α) • L + (β • R_perp - m • F_perp) := by rw [hcoeff]
  rw [hdiff, norm_add_sq_real, huv_orth, mul_zero, add_zero]
  have hu_norm : ‖u‖ ^ 2 = (α - αStar) ^ 2 * ‖L‖ ^ 2 := by
    dsimp [u]
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    ring
  rw [hu_norm]

end MicroHeadDPLR

end Proofs
