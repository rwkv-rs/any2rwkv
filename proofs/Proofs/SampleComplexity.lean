module

public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Probability.Moments.Variance
public import Mathlib.Probability.Moments.SubGaussian
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic

/-! Identifiability, expected squared estimation error, and finite-class risk bounds. -/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Set
open scoped Matrix ProbabilityTheory NNReal ENNReal

namespace Proofs

section Identifiability

variable {N d : ℕ}

theorem sample_matrix_nonzero_kernel (X : Matrix (Fin N) (Fin d) ℝ) (hNd : N < d) :
    ∃ v : Fin d → ℝ, v ≠ 0 ∧ X.mulVec v = 0 := by
  by_contra! h
  have hinj : Function.Injective X.mulVecLin :=
    LinearMap.ker_eq_bot.mp (Matrix.ker_mulVecLin_eq_bot_iff.mpr fun v hv => by
      by_contra hz
      exact h v hz hv)
  have hdim := LinearMap.finrank_le_finrank_of_injective hinj
  simp only [Module.finrank_pi, Fintype.card_fin] at hdim
  exact hNd.not_ge hdim

theorem linear_identifiability_sample_lower_bound (X : Matrix (Fin N) (Fin d) ℝ)
    (hident : Function.Injective X.mulVec) : d ≤ N := by
  by_contra! h
  obtain ⟨v, hv, hX⟩ := sample_matrix_nonzero_kernel X h
  exact hv (hident (by simpa using hX))

/-- A null direction can have any prescribed positive Euclidean norm. A test covariate aligned with
that direction witnesses positive squared prediction error. -/
theorem indistinguishable_weights_arbitrary_norm (X : Matrix (Fin N) (Fin d) ℝ) (hNd : N < d)
    (w : Fin d → ℝ) {radius : ℝ} (hradius : 0 < radius) :
    ∃ v : EuclideanSpace ℝ (Fin d), ‖v‖ = radius ∧ X.mulVec (w + v.ofLp) = X.mulVec w ∧
      0 < (dotProduct v.ofLp (w + v.ofLp) - dotProduct v.ofLp w) ^ 2 := by
  obtain ⟨u, hu, hXu⟩ := sample_matrix_nonzero_kernel X hNd
  let u₂ : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 u
  have hu₂ : u₂ ≠ 0 := fun h => hu congr(WithLp.ofLp $h)
  let v := (radius / ‖u₂‖) • u₂
  have huNorm : 0 < ‖u₂‖ := norm_pos_iff.mpr hu₂
  have hvNorm : ‖v‖ = radius := by
    rw [show v = (radius / ‖u₂‖) • u₂ from rfl, norm_smul, Real.norm_eq_abs,
      abs_of_pos (div_pos hradius huNorm), div_mul_cancel₀ _ huNorm.ne']
  have hXv : X.mulVecLin v.ofLp = 0 := by
    change X.mulVecLin ((radius / ‖u₂‖) • u) = 0
    rw [map_smul, Matrix.mulVecLin_apply, hXu, smul_zero]
  refine ⟨v, hvNorm, ?_, ?_⟩
  · change X.mulVecLin (w + v.ofLp) = X.mulVecLin w
    rw [map_add, hXv, add_zero]
  · have hdot : dotProduct v.ofLp v.ofLp = ‖v‖ ^ 2 := by
      rw [EuclideanSpace.real_norm_sq_eq]
      simp only [dotProduct, pow_two]
    rw [dotProduct_add, add_sub_cancel_left, hdot, hvNorm]
    positivity

end Identifiability

section StatisticalLowerBound

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- The empirical mean of N scalar observations. -/
noncomputable def empiricalMean {N : ℕ} (X : Fin N → Ω → ℝ) (ω : Ω) : ℝ :=
  (N : ℝ)⁻¹ * ∑ i, X i ω

theorem empirical_mean_mse {N : ℕ} (hN : 0 < N) (X : Fin N → Ω → ℝ)
    {target variance : ℝ} (hX : ∀ i, MemLp (X i) 2 P)
    (hindep : Pairwise (fun i j => IndepFun (X i) (X j) P))
    (hmean : ∀ i, ∫ ω, X i ω ∂P = target)
    (hvar : ∀ i, ProbabilityTheory.variance (X i) P = variance) :
    (∫ ω, (empiricalMean X ω - target) ^ 2 ∂P) = variance / N := by
  have hNr : (N : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hN)
  have havg : (∫ ω, empiricalMean X ω ∂P) = target := by
    unfold empiricalMean
    rw [integral_const_mul, integral_finsetSum univ (fun i _ => (hX i).integrable (by norm_num))]
    simp only [hmean, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hLp : MemLp (fun ω => ∑ i, X i ω) 2 P := memLp_finsetSum univ (fun i _ => hX i)
  have hmeas : AEMeasurable (empiricalMean X) P := (hLp.const_mul _).aemeasurable
  have hsum := IndepFun.variance_sum (s := (univ : Finset (Fin N)))
    (fun i _ => hX i) (fun _ _ _ _ h => hindep h)
  rw [← havg, ← variance_eq_integral hmeas]
  rw [show empiricalMean X = (fun ω => (N : ℝ)⁻¹ * (∑ i, X i) ω) from
    funext fun _ => by simp only [empiricalMean, Finset.sum_apply]]
  rw [variance_const_mul, hsum]
  simp only [hvar, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- An estimator with the empirical-mean mean squared error needs this many samples.
An unbiased estimator of the same variance satisfies the same bound. -/
theorem sample_lower_bound_of_mse {N : ℕ} (hN : 0 < N) {variance eps mse : ℝ}
    (heps : 0 < eps) (hmodel : mse = variance / (N : ℝ)) (herror : mse ≤ eps) :
    variance / eps ≤ (N : ℝ) := by
  have hNr : 0 < (N : ℝ) := by exact_mod_cast hN
  rw [hmodel, div_le_iff₀ hNr] at herror
  exact (div_le_iff₀ heps).mpr (by rwa [mul_comm])

theorem empirical_mean_sample_lower_bound {N : ℕ} (hN : 0 < N) (X : Fin N → Ω → ℝ)
    {target variance eps : ℝ} (heps : 0 < eps) (hX : ∀ i, MemLp (X i) 2 P)
    (hindep : Pairwise (fun i j => IndepFun (X i) (X j) P))
    (hmean : ∀ i, ∫ ω, X i ω ∂P = target)
    (hvar : ∀ i, ProbabilityTheory.variance (X i) P = variance)
    (herror : (∫ ω, (empiricalMean X ω - target) ^ 2 ∂P) ≤ eps) :
    variance / eps ≤ (N : ℝ) :=
  sample_lower_bound_of_mse hN heps (empirical_mean_mse hN X hX hindep hmean hvar) herror

/-- Squared Euclidean error adds across coordinates. Each coordinate uses N independent
observations of common variance. -/
theorem coordinate_empirical_mean_sample_lower_bound {N d : ℕ} (hN : 0 < N)
    (X : Fin d → Fin N → Ω → ℝ) (target : Fin d → ℝ) {variance eps : ℝ} (heps : 0 < eps)
    (hX : ∀ j i, MemLp (X j i) 2 P)
    (hindep : ∀ j, Pairwise (fun i k => IndepFun (X j i) (X j k) P))
    (hmean : ∀ j i, ∫ ω, X j i ω ∂P = target j)
    (hvar : ∀ j i, ProbabilityTheory.variance (X j i) P = variance)
    (herror : (∫ ω, ∑ j, (empiricalMean (X j) ω - target j) ^ 2 ∂P) ≤ eps) :
    (d : ℝ) * variance / eps ≤ (N : ℝ) := by
  have hint (j : Fin d) : Integrable (fun ω => (empiricalMean (X j) ω - target j) ^ 2) P := by
    have hsum : MemLp (fun ω => ∑ i, X j i ω) 2 P := memLp_finsetSum univ (fun i _ => hX j i)
    apply MemLp.integrable_sq
    exact (hsum.const_mul ((N : ℝ)⁻¹)).sub (memLp_const (target j))
  rw [integral_finsetSum univ (fun j _ => hint j)] at herror
  simp only [empirical_mean_mse hN _ (hX _) (hindep _) (hmean _) (hvar _),
    sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at herror
  apply sample_lower_bound_of_mse hN heps _ herror
  ring

end StatisticalLowerBound

section Minimax

private theorem weighted_squared_error {p0 p1 : ℝ} (hp0 : 0 ≤ p0) (hp1 : 0 ≤ p1)
    (x theta0 theta1 : ℝ) :
    ((theta1 - theta0) ^ 2 / 2) * min p0 p1 ≤
      p0 * (x - theta0) ^ 2 + p1 * (x - theta1) ^ 2 := by
  calc
    _ ≤ ((x - theta0) ^ 2 + (x - theta1) ^ 2) * min p0 p1 :=
      mul_le_mul_of_nonneg_right (by nlinarith [sq_nonneg (2 * x - theta0 - theta1)])
        (le_min hp0 hp1)
    _ ≤ _ := by
      rw [add_mul, mul_comm ((x - theta0) ^ 2), mul_comm ((x - theta1) ^ 2)]
      exact add_le_add (mul_le_mul_of_nonneg_right (min_le_left _ _) (sq_nonneg _))
        (mul_le_mul_of_nonneg_right (min_le_right _ _) (sq_nonneg _))

/-- Le Cam's two-point inequality for squared loss and real densities against a common measure.
The lower integrals also cover measurable estimators with infinite mean squared error. -/
theorem le_cam_two_point {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (p0 p1 est : Ω → ℝ) (theta0 theta1 : ℝ)
    (hp0 : Measurable p0) (hp1 : Measurable p1) (hest : Measurable est)
    (hn0 : ∀ᵐ ω ∂μ, 0 ≤ p0 ω) (hn1 : ∀ᵐ ω ∂μ, 0 ≤ p1 ω) :
    ENNReal.ofReal ((theta1 - theta0) ^ 2 / 4) *
        (∫⁻ ω, ENNReal.ofReal (min (p0 ω) (p1 ω)) ∂μ) ≤
      max (∫⁻ ω, ENNReal.ofReal (p0 ω * (est ω - theta0) ^ 2) ∂μ)
        (∫⁻ ω, ENNReal.ofReal (p1 ω * (est ω - theta1) ^ 2) ∂μ) := by
  let f (ω : Ω) := ENNReal.ofReal (p0 ω * (est ω - theta0) ^ 2)
  let g (ω : Ω) := ENNReal.ofReal (p1 ω * (est ω - theta1) ^ 2)
  let overlap (ω : Ω) := ENNReal.ofReal (min (p0 ω) (p1 ω))
  have hf : Measurable f := (hp0.mul ((hest.sub_const _).pow_const _)).ennreal_ofReal
  have hover : Measurable overlap := (hp0.min hp1).ennreal_ofReal
  have h := lintegral_mono_ae (μ := μ) (f := fun ω =>
    ENNReal.ofReal ((theta1 - theta0) ^ 2 / 2) * overlap ω) (g := fun ω => f ω + g ω)
    (by
      filter_upwards [hn0, hn1] with ω hn0 hn1
      dsimp only [overlap, f, g]
      rw [← ENNReal.ofReal_mul (by positivity),
        ← ENNReal.ofReal_add (mul_nonneg hn0 (sq_nonneg _)) (mul_nonneg hn1 (sq_nonneg _))]
      exact ENNReal.ofReal_le_ofReal (weighted_squared_error hn0 hn1 (est ω) theta0 theta1))
  rw [lintegral_const_mul _ hover, lintegral_add_left hf] at h
  change ENNReal.ofReal ((theta1 - theta0) ^ 2 / 4) * (∫⁻ ω, overlap ω ∂μ) ≤
    max (∫⁻ ω, f ω ∂μ) (∫⁻ ω, g ω ∂μ)
  apply (ENNReal.mul_le_mul_iff_right (a := 2) (by simp) (by simp)).1
  have hdouble : (2 : ℝ≥0∞) * ENNReal.ofReal ((theta1 - theta0) ^ 2 / 4) =
      ENNReal.ofReal ((theta1 - theta0) ^ 2 / 2) := by
    rw [← ENNReal.ofReal_ofNat, ← ENNReal.ofReal_mul (by norm_num : (0 : ℝ) ≤ 2)]
    congr 1
    ring
  rw [← mul_assoc, hdouble, two_mul]
  exact h.trans (add_le_add (le_max_left _ _) (le_max_right _ _))

/-- Product mass for independent finite experiments. -/
noncomputable def productMass {ι : Type*} [Fintype ι] {X : ι → Type*}
    (p : ∀ i, X i → ℝ) (x : ∀ i, X i) : ℝ := ∏ i, p i (x i)

/-- The overlap of normalized finite masses equals one minus their total variation distance. -/
noncomputable def finiteOverlap {X : Type*} [Fintype X] (p0 p1 : X → ℝ) : ℝ :=
  ∑ x, min (p0 x) (p1 x)

theorem finite_overlap_eq_one_sub_total_variation {X : Type*} [Fintype X] (p0 p1 : X → ℝ)
    (h0 : ∑ x, p0 x = 1) (h1 : ∑ x, p1 x = 1) :
    finiteOverlap p0 p1 = 1 - (∑ x, |p0 x - p1 x|) / 2 := by
  have h (x : X) : min (p0 x) (p1 x) = (p0 x + p1 x - |p0 x - p1 x|) / 2 := by
    rcases le_total (p0 x) (p1 x) with hp | hp
    · rw [min_eq_left hp, abs_of_nonpos (sub_nonpos.mpr hp)]
      ring
    · rw [min_eq_right hp, abs_of_nonneg (sub_nonneg.mpr hp)]
      ring
  simp_rw [finiteOverlap, h]
  rw [← sum_div, sum_sub_distrib, sum_add_distrib, h0, h1]
  ring

theorem finite_product_overlap {ι : Type*} [Fintype ι] [DecidableEq ι] {X : ι → Type*}
    [∀ i, Fintype (X i)] (p0 p1 : ∀ i, X i → ℝ)
    (h0 : ∀ i x, 0 ≤ p0 i x) (h1 : ∀ i x, 0 ≤ p1 i x) :
    (∏ i, finiteOverlap (p0 i) (p1 i)) ≤ finiteOverlap (productMass p0) (productMass p1) := by
  classical
  unfold finiteOverlap productMass
  rw [Fintype.prod_sum]
  exact sum_le_sum (fun x _ => le_min
    (prod_le_prod₀ (fun i _ => le_min (h0 i (x i)) (h1 i (x i))) (fun _ _ => min_le_left _ _))
    (prod_le_prod₀ (fun i _ => le_min (h0 i (x i)) (h1 i (x i))) (fun _ _ => min_le_right _ _)))

private theorem finite_two_point_risk_sum {X : Type*} [Fintype X] (p0 p1 est : X → ℝ)
    (theta0 theta1 : ℝ) (h0 : ∀ x, 0 ≤ p0 x) (h1 : ∀ x, 0 ≤ p1 x) :
    (theta1 - theta0) ^ 2 / 2 * finiteOverlap p0 p1 ≤
      (∑ x, p0 x * (est x - theta0) ^ 2) + ∑ x, p1 x * (est x - theta1) ^ 2 := by
  rw [finiteOverlap, mul_sum, ← sum_add_distrib]
  exact sum_le_sum (fun x _ => weighted_squared_error (h0 x) (h1 x) (est x) theta0 theta1)

/-- The sample alphabet encodes zero by none and a nonzero observation by its sign. -/
noncomputable def signedRevealMass (q : ℝ) (s : Bool) : Option Bool → ℝ
  | none => 1 - q
  | some t => if t = s then q else 0

noncomputable def signedRevealValue (a : ℝ) : Option Bool → ℝ
  | none => 0
  | some s => if s then a else -a

noncomputable def signedRevealMean (q a : ℝ) (s : Bool) : ℝ :=
  q * signedRevealValue a (some s)

theorem signed_reveal_moments (q a : ℝ) (s : Bool) :
    (∑ x, signedRevealMass q s x) = 1 ∧
    (∑ x, signedRevealMass q s x * signedRevealValue a x) = signedRevealMean q a s ∧
    (∑ x, signedRevealMass q s x * (signedRevealValue a x - signedRevealMean q a s) ^ 2) =
      q * (1 - q) * a ^ 2 := by
  cases s <;> simp [Fintype.sum_option, signedRevealMass,
    signedRevealValue, signedRevealMean] <;> ring

private theorem signed_reveal_mass_nonneg {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1)
    (s : Bool) (x : Option Bool) : 0 ≤ signedRevealMass q s x := by
  rcases x with _ | x
  · exact sub_nonneg.mpr hq.2
  · exact ite_nonneg hq.1 le_rfl

/-- N independent observations of the signed reveal distribution. -/
noncomputable def signedRevealSamples (N : ℕ) (q : ℝ) (s : Bool)
    (x : Fin N → Option Bool) : ℝ := productMass (fun _ => signedRevealMass q s) x

private theorem signed_reveal_samples_sum (N : ℕ) (q : ℝ) (s : Bool) :
    (∑ x, signedRevealSamples N q s x) = 1 := by
  change (∑ x : Fin N → Option Bool, ∏ i, signedRevealMass q s (x i)) = 1
  rw [← Fintype.prod_sum]
  simp only [(signed_reveal_moments q 0 s).1, prod_const_one]

private theorem signed_reveal_samples_nonneg {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1)
    (s : Bool) {N : ℕ} (x : Fin N → Option Bool) : 0 ≤ signedRevealSamples N q s x := by
  change 0 ≤ ∏ i : Fin N, signedRevealMass q s (x i)
  exact prod_nonneg (fun i _ => signed_reveal_mass_nonneg hq s (x i))

theorem signed_reveal_sample_overlap {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1) (s : Bool) (N : ℕ) :
    (1 - q) ^ N ≤ finiteOverlap (signedRevealSamples N q s) (signedRevealSamples N q (!s)) := by
  have h : finiteOverlap (signedRevealMass q s) (signedRevealMass q (!s)) = 1 - q := by
    cases s <;> simp [finiteOverlap, Fintype.sum_option, signedRevealMass, hq.1]
  change _ ≤ finiteOverlap (productMass (fun _ : Fin N => signedRevealMass q s))
    (productMass (fun _ : Fin N => signedRevealMass q (!s)))
  simpa only [h, prod_const, card_univ, Fintype.card_fin] using
    finite_product_overlap (ι := Fin N) (X := fun _ => Option Bool) (fun _ => signedRevealMass q s)
      (fun _ => signedRevealMass q (!s)) (fun _ => signed_reveal_mass_nonneg hq s)
      (fun _ => signed_reveal_mass_nonneg hq (!s))

noncomputable def revealProbability (N : ℕ) : ℝ := 1 / (2 * N)

/-- Choose the amplitude so both observation laws have the same prescribed variance. -/
noncomputable def revealAmplitude (N : ℕ) (variance : ℝ) : ℝ :=
  Real.sqrt (variance / (revealProbability N * (1 - revealProbability N)))

private theorem reveal_probability_bounds {N : ℕ} (hN : 0 < N) :
    revealProbability N ∈ Ioo (0 : ℝ) 1 := by
  have hNr : (1 : ℝ) ≤ N := by exact_mod_cast hN
  exact ⟨by unfold revealProbability; positivity,
    (div_lt_one (by linarith : (0 : ℝ) < 2 * N)).2 (by linarith)⟩

private theorem reveal_overlap_half {N : ℕ} (hN : 0 < N) :
    (1 : ℝ) / 2 ≤ (1 - revealProbability N) ^ N := by
  have hNr : (N : ℝ) ≠ 0 := by exact_mod_cast hN.ne'
  let q := revealProbability N
  have hb := one_add_mul_le_pow (a := -q) (by linarith [(reveal_probability_bounds hN).2]) N
  have hq : (N : ℝ) * q = 1 / 2 := by dsimp [q, revealProbability]; field_simp
  rw [mul_neg, hq, ← sub_eq_add_neg] at hb
  change 1 / 2 ≤ (1 + -q) ^ N
  linarith only [hb]

theorem signed_reveal_observation_variance {N : ℕ} (hN : 0 < N) {variance : ℝ}
    (hv : 0 ≤ variance) (s : Bool) :
    let q := revealProbability N
    let a := revealAmplitude N variance
    (∑ x, signedRevealMass q s x * (signedRevealValue a x - signedRevealMean q a s) ^ 2) =
      variance := by
  dsimp
  rw [(signed_reveal_moments _ _ _).2.2, revealAmplitude]
  have h := reveal_probability_bounds hN
  have hp := mul_pos h.1 (sub_pos.mpr h.2)
  rw [Real.sq_sqrt (div_nonneg hv hp.le), mul_div_cancel₀ _ hp.ne']

private theorem reveal_risk_scale {N : ℕ} (hN : 0 < N) {variance : ℝ} (hv : 0 ≤ variance) :
    variance / (4 * N) ≤ revealProbability N ^ 2 * revealAmplitude N variance ^ 2 / 2 := by
  let q := revealProbability N
  have h : q ∈ Ioo (0 : ℝ) 1 := reveal_probability_bounds hN
  have hp := mul_pos h.1 (sub_pos.mpr h.2)
  change variance / (4 * N) ≤ q ^ 2 * (Real.sqrt (variance / (q * (1 - q)))) ^ 2 / 2
  rw [Real.sq_sqrt (div_nonneg hv hp.le)]
  have hq : q * variance / 2 = variance / (4 * N) := by dsimp [q, revealProbability]; ring
  rw [← hq]
  apply div_le_div_of_nonneg_right _ (by norm_num)
  rw [← mul_div_assoc, le_div_iff₀ hp]
  have hx := mul_le_mul_of_nonneg_left (sub_le_self (1 : ℝ) h.1.le)
    (mul_nonneg (sq_nonneg q) hv)
  nlinarith only [hx]

/-- A pair of laws of variance sigma² gives risk at least sigma²/(4 N) for every estimator. -/
theorem signed_reveal_minimax_one_dimensional {N : ℕ} (hN : 0 < N) {variance : ℝ}
    (hv : 0 ≤ variance) (est : (Fin N → Option Bool) → ℝ) :
    let q := revealProbability N
    let a := revealAmplitude N variance
    variance / (4 * N) ≤
      max (∑ x, signedRevealSamples N q false x * (est x - signedRevealMean q a false) ^ 2)
        (∑ x, signedRevealSamples N q true x * (est x - signedRevealMean q a true) ^ 2) := by
  intro q a
  let R (s : Bool) := ∑ x, signedRevealSamples N q s x * (est x - signedRevealMean q a s) ^ 2
  have hb := reveal_probability_bounds hN
  have hq : q ∈ Icc (0 : ℝ) 1 := ⟨hb.1.le, hb.2.le⟩
  have hover : 1 / 2 ≤ finiteOverlap (signedRevealSamples N q false) (signedRevealSamples N q true) :=
    (reveal_overlap_half hN).trans (signed_reveal_sample_overlap hq false N)
  have h := finite_two_point_risk_sum (signedRevealSamples N q false) (signedRevealSamples N q true)
    est (signedRevealMean q a false) (signedRevealMean q a true)
    (signed_reveal_samples_nonneg hq false) (signed_reveal_samples_nonneg hq true)
  have hs : (signedRevealMean q a true - signedRevealMean q a false) ^ 2 / 2 =
      2 * (q ^ 2 * a ^ 2) := by simp [signedRevealMean, signedRevealValue]; ring
  rw [hs] at h
  have hhalf := mul_le_mul_of_nonneg_left hover
    (show 0 ≤ 2 * (q ^ 2 * a ^ 2) by positivity)
  change _ ≤ R false + R true at h
  change _ ≤ max (R false) (R true)
  have hmax := add_le_add (le_max_left (R false) (R true)) (le_max_right (R false) (R true))
  have hscale := reveal_risk_scale hN hv
  change variance / (4 * N) ≤ q ^ 2 * a ^ 2 / 2 at hscale
  linarith only [h, hhalf, hmax, hscale]

theorem signed_reveal_minimax_one_dimensional_sample_lower_bound {N : ℕ} (hN : 0 < N)
    {variance eps : ℝ} (hv : 0 ≤ variance) (heps : 0 < eps) (est : (Fin N → Option Bool) → ℝ)
    (herror : ∀ s, (∑ x, signedRevealSamples N (revealProbability N) s x *
      (est x - signedRevealMean (revealProbability N) (revealAmplitude N variance) s) ^ 2) ≤ eps) :
    variance / (4 * eps) ≤ (N : ℝ) := by
  have h := (signed_reveal_minimax_one_dimensional hN hv est).trans (max_le (herror false) (herror true))
  rw [← div_div]
  exact sample_lower_bound_of_mse hN heps (by ring : variance / (4 * N) = (variance / 4) / N) h

noncomputable def signedRevealJointMass {N d : ℕ} (q : ℝ) (s : Fin d → Bool)
    (x : Fin d → Fin N → Option Bool) : ℝ :=
  productMass (fun j => signedRevealSamples N q (s j)) x

theorem signed_reveal_joint_mass_normalized {N d : ℕ} {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1)
    (s : Fin d → Bool) :
    (∀ x : Fin d → Fin N → Option Bool, 0 ≤ signedRevealJointMass q s x) ∧
      (∑ x : Fin d → Fin N → Option Bool, signedRevealJointMass q s x) = 1 := by
  constructor
  · intro x
    change 0 ≤ ∏ j : Fin d, signedRevealSamples N q (s j) (x j)
    exact prod_nonneg (fun j _ => signed_reveal_samples_nonneg hq (s j) (x j))
  · change (∑ x : Fin d → Fin N → Option Bool, ∏ i, signedRevealSamples N q (s i) (x i)) = 1
    rw [← Fintype.prod_sum]
    simp only [signed_reveal_samples_sum, prod_const_one]

noncomputable def signedRevealRisk {N d : ℕ} (variance : ℝ)
    (est : (Fin d → Fin N → Option Bool) → Fin d → ℝ) (s : Fin d → Bool) : ℝ :=
  ∑ x, signedRevealJointMass (revealProbability N) s x *
    ∑ j, (est x j - signedRevealMean (revealProbability N) (revealAmplitude N variance) (s j)) ^ 2

private def flipSign {d : ℕ} (j : Fin d) : (Fin d → Bool) ≃ (Fin d → Bool) :=
  Function.Involutive.toPerm (fun s i => if i = j then !s i else s i) (by
    intro s
    funext i
    by_cases hi : i = j <;> simp [hi])

private theorem flipSign_apply {d : ℕ} (i j : Fin d) (s : Fin d → Bool) :
    flipSign j s i = if i = j then !s i else s i := rfl

private theorem signed_reveal_neighbor_overlap {N d : ℕ} {q : ℝ} (hq : q ∈ Icc (0 : ℝ) 1)
    (s : Fin d → Bool) (j : Fin d) :
    (1 - q) ^ N ≤
      finiteOverlap (signedRevealJointMass (N := N) q s) (signedRevealJointMass q (flipSign j s)) := by
  refine le_trans ?_ (finite_product_overlap
    (fun i => signedRevealSamples N q (s i)) (fun i => signedRevealSamples N q (flipSign j s i))
    (fun i => signed_reveal_samples_nonneg hq (s i))
    (fun i => signed_reveal_samples_nonneg hq (flipSign j s i)))
  rw [prod_eq_single j]
  · simpa [flipSign_apply] using signed_reveal_sample_overlap hq (s j) N
  · intro i _ hij
    simpa [flipSign_apply, hij, finiteOverlap] using signed_reveal_samples_sum N q (s i)
  · simp

/-- The Boolean hypercube argument adds the coordinate testing risks even when each estimated
coordinate uses the entire sample array. -/
theorem signed_reveal_minimax {N d : ℕ} (hN : 0 < N) {variance : ℝ} (hv : 0 ≤ variance)
    (est : (Fin d → Fin N → Option Bool) → Fin d → ℝ) :
    ∃ s, (d : ℝ) * variance / (4 * N) ≤ signedRevealRisk variance est s := by
  let q := revealProbability N
  let a := revealAmplitude N variance
  let M (s : Fin d → Bool) := signedRevealJointMass (N := N) q s
  let R (j : Fin d) (s : Fin d → Bool) :=
    ∑ x, M s x * (est x j - signedRevealMean q a (s j)) ^ 2
  let c := variance / (4 * (N : ℝ))
  let C := (Fintype.card (Fin d → Bool) : ℝ)
  have hb := reveal_probability_bounds hN
  have hq : q ∈ Icc (0 : ℝ) 1 := ⟨hb.1.le, hb.2.le⟩
  have hneighbor (s : Fin d → Bool) (j : Fin d) : 2 * c ≤ R j s + R j (flipSign j s) := by
    have hover := (reveal_overlap_half hN).trans (signed_reveal_neighbor_overlap hq s j)
    have h := finite_two_point_risk_sum (M s) (M (flipSign j s)) (fun x => est x j)
      (signedRevealMean q a (s j)) (signedRevealMean q a (flipSign j s j))
      (signed_reveal_joint_mass_normalized hq s).1
      (signed_reveal_joint_mass_normalized hq (flipSign j s)).1
    change _ ≤ R j s + R j (flipSign j s) at h
    have hs : (signedRevealMean q a (flipSign j s j) - signedRevealMean q a (s j)) ^ 2 / 2 =
        2 * (q ^ 2 * a ^ 2) := by
      rw [flipSign_apply, ite_eq_left rfl]
      cases hj : s j <;> simp [signedRevealMean, signedRevealValue] <;> ring
    rw [hs] at h
    have hhalf := mul_le_mul_of_nonneg_left hover
      (show 0 ≤ 2 * (q ^ 2 * a ^ 2) by positivity)
    have hscale : c ≤ q ^ 2 * a ^ 2 / 2 := reveal_risk_scale hN hv
    linarith only [h, hhalf, hscale]
  have hcoord (j : Fin d) : C * c ≤ ∑ s, R j s := by
    have h := sum_le_sum (s := (univ : Finset (Fin d → Bool))) (fun s _ => hneighbor s j)
    rw [sum_add_distrib, (flipSign j).sum_comp (R j)] at h
    simp only [sum_const, card_univ, nsmul_eq_mul] at h
    change C * (2 * c) ≤ (∑ s, R j s) + ∑ s, R j s at h
    linarith only [h]
  have htotal (s : Fin d → Bool) : signedRevealRisk variance est s = ∑ j, R j s := by
    simp_rw [signedRevealRisk, mul_sum, R, M, q, a]
    exact sum_comm
  have hsum : C * ((d : ℝ) * c) ≤ ∑ s, signedRevealRisk variance est s := by
    simp_rw [htotal]
    rw [sum_comm]
    simpa [mul_comm C, mul_assoc] using
      (sum_le_sum (s := (univ : Finset (Fin d))) (fun j _ => hcoord j))
  by_contra! h
  have hlt := sum_lt_sum_of_nonempty (s := (univ : Finset (Fin d → Bool)))
    ⟨fun _ => false, mem_univ _⟩ (fun s _ => h s)
  exact hlt.not_ge (by simpa [C, c, mul_div_assoc] using hsum)

theorem signed_reveal_minimax_sample_lower_bound {N d : ℕ} (hN : 0 < N)
    {variance eps : ℝ} (hv : 0 ≤ variance) (heps : 0 < eps)
    (est : (Fin d → Fin N → Option Bool) → Fin d → ℝ)
    (herror : ∀ s, signedRevealRisk variance est s ≤ eps) :
    (d : ℝ) * variance / (4 * eps) ≤ N := by
  obtain ⟨s, hs⟩ := signed_reveal_minimax hN hv est
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  apply (div_le_iff₀ (by positivity : 0 < 4 * eps)).2
  have h := (div_le_iff₀ (by positivity : 0 < 4 * (N : ℝ))).mp (hs.trans (herror s))
  linarith only [h, show eps * (4 * (N : ℝ)) = N * (4 * eps) by ring]

end Minimax

section Distillation

variable {Ω H : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable [Fintype H] [Nonempty H]

/-- Two-sided Hoeffding concentration for independent bounded losses with a common mean. -/
theorem bounded_loss_hoeffding {N : ℕ} (hN : 0 < N) (loss : Fin N → Ω → ℝ)
    {B eps risk : ℝ} (hB : 0 < B) (heps : 0 ≤ eps)
    (hmeas : ∀ i, Measurable (loss i)) (hindep : iIndepFun loss P)
    (hbounded : ∀ i, ∀ᵐ ω ∂P, loss i ω ∈ Icc 0 B)
    (hmean : ∀ i, (∫ ω, loss i ω ∂P) = risk) :
    P.real {ω | eps ≤ |empiricalMean loss ω - risk|} ≤
      2 * Real.exp (-2 * N * eps ^ 2 / B ^ 2) := by
  let centered (i : Fin N) (ω : Ω) := loss i ω - risk
  let c := (‖B - (0 : ℝ)‖₊ / 2) ^ 2
  let total (ω : Ω) := ∑ i, centered i ω
  have hNr : 0 < (N : ℝ) := by exact_mod_cast hN
  have hcent : iIndepFun centered P :=
    hindep.comp (fun _ x => x - risk) (fun _ => measurable_id.sub_const _)
  have hsub (i : Fin N) : HasSubgaussianMGF (centered i) c P := by
    simpa only [centered, c, hmean i] using
      hasSubgaussianMGF_of_mem_Icc (hmeas i).aemeasurable (hbounded i)
  have htotal : HasSubgaussianMGF total ((N : ℝ≥0) * c) P := by
    simpa [total, sum_const, nsmul_eq_mul] using
      HasSubgaussianMGF.sum_of_iIndepFun hcent (s := univ) (c := fun _ => c) (fun i _ => hsub i)
  have hscale (ω : Ω) : total ω = (N : ℝ) * (empiricalMean loss ω - risk) := by
    simp only [total, centered, empiricalMean, sum_sub_distrib, sum_const, card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
  have hset : {ω | eps ≤ |empiricalMean loss ω - risk|} =
      {ω | (N : ℝ) * eps ≤ total ω} ∪ {ω | (N : ℝ) * eps ≤ (-total) ω} := by
    ext ω
    simp only [mem_ofPred_eq, Set.mem_union, Pi.neg_apply, hscale, ← mul_neg,
      mul_le_mul_iff_right₀ hNr, le_abs]
  have hparam : -((N : ℝ) * eps) ^ 2 / (2 * ↑((N : ℝ≥0) * c)) =
      -2 * N * eps ^ 2 / B ^ 2 := by
    simp [c, Real.norm_eq_abs, abs_of_pos hB]
    field_simp
  rw [hset]
  refine (measureReal_union_le _ _).trans ?_
  have hnonneg := mul_nonneg hNr.le heps
  have h := add_le_add (htotal.measure_ge_le hnonneg) (htotal.neg.measure_ge_le hnonneg)
  rw [hparam, ← two_mul] at h
  exact h

/-- Solve the finite union bound for N. The exponent and threshold use the same deviation eps. -/
theorem hoeffding_union_threshold {M N : ℕ} (hM : 0 < M) {B eps delta : ℝ}
    (hB : 0 < B) (heps : 0 < eps) (hdelta : 0 < delta)
    (hN : B ^ 2 / (2 * eps ^ 2) * Real.log (2 * M / delta) ≤ (N : ℝ)) :
    (M : ℝ) * (2 * Real.exp (-2 * N * eps ^ 2 / B ^ 2)) ≤ delta := by
  have hMr : 0 < (M : ℝ) := by exact_mod_cast hM
  have hb : 0 < B ^ 2 := sq_pos_of_pos hB
  have he : 0 < 2 * eps ^ 2 := by positivity
  have harg : 0 < 2 * (M : ℝ) / delta := by positivity
  have hlog : Real.log (2 * (M : ℝ) / delta) ≤ 2 * N * eps ^ 2 / B ^ 2 := by
    apply (le_div_iff₀ hb).2
    have h := (div_le_iff₀ he).mp (show B ^ 2 * Real.log (2 * (M : ℝ) / delta) /
        (2 * eps ^ 2) ≤ N by simpa only [div_mul_eq_mul_div] using hN)
    nlinarith only [h]
  have hexp : Real.exp (-2 * N * eps ^ 2 / B ^ 2) ≤ delta / (2 * M) := by
    calc
      _ ≤ Real.exp (-Real.log (2 * (M : ℝ) / delta)) :=
        Real.exp_le_exp.mpr (by linarith only [hlog, show -2 * (N : ℝ) * eps ^ 2 / B ^ 2 =
          -(2 * (N : ℝ) * eps ^ 2 / B ^ 2) by ring])
      _ = _ := by rw [Real.exp_neg, Real.exp_log harg, inv_div]
  have h := (le_div_iff₀ (by positivity : 0 < 2 * (M : ℝ))).mp hexp
  linarith only [h, show (M : ℝ) * (2 * Real.exp (-2 * N * eps ^ 2 / B ^ 2)) =
    Real.exp (-2 * N * eps ^ 2 / B ^ 2) * (2 * M) by ring]

theorem finite_class_deviation_bound (error : H → Ω → ℝ) (hmeas : ∀ θ, Measurable (error θ))
    {N : ℕ} {B eps delta : ℝ} (hB : 0 < B) (heps : 0 < eps) (hdelta : 0 < delta)
    (htail : ∀ θ, P.real {ω | eps ≤ |error θ ω|} ≤ 2 * Real.exp (-2 * N * eps ^ 2 / B ^ 2))
    (hN : B ^ 2 / (2 * eps ^ 2) * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ)) :
    1 - delta ≤ P.real {ω | ∀ θ, |error θ ω| < eps} := by
  let bad (θ : H) := {ω | eps ≤ |error θ ω|}
  have hbad : MeasurableSet (⋃ θ, bad θ) :=
    MeasurableSet.iUnion (fun θ => measurableSet_le measurable_const
      (continuous_abs.measurable.comp (hmeas θ)))
  have hprob : P.real (⋃ θ, bad θ) ≤ delta := by
    calc
      _ ≤ ∑ θ, P.real (bad θ) := measureReal_iUnion_fintype_le bad
      _ ≤ ∑ _θ : H, 2 * Real.exp (-2 * N * eps ^ 2 / B ^ 2) :=
        sum_le_sum (fun θ _ => htail θ)
      _ ≤ delta := by
        simp only [sum_const, card_univ, nsmul_eq_mul]
        exact hoeffding_union_threshold Fintype.card_pos hB heps hdelta hN
  have hset : {ω | ∀ θ, |error θ ω| < eps} = (⋃ θ, bad θ)ᶜ := by
    ext ω
    simp only [bad, mem_ofPred_eq, mem_compl_iff, mem_iUnion, not_exists, not_le]
  rw [hset, measureReal_compl hbad, probReal_univ]
  linarith

/-- With deviations controlled at eps/2, an ordinary empirical minimizer has excess risk
at most eps. Take best to be a population minimizer for the usual excess-risk statement. -/
theorem distillation_erm_excess_risk {N : ℕ} (hNpos : 0 < N)
    (loss : H → Fin N → Ω → ℝ) (risk : H → ℝ) (select : Ω → H) (best : H)
    {B eps delta : ℝ} (hB : 0 < B) (heps : 0 < eps) (hdelta : 0 < delta)
    (hmeas : ∀ θ i, Measurable (loss θ i)) (hindep : ∀ θ, iIndepFun (loss θ) P)
    (hbounded : ∀ θ i, ∀ᵐ ω ∂P, loss θ i ω ∈ Icc 0 B)
    (hmean : ∀ θ i, (∫ ω, loss θ i ω ∂P) = risk θ)
    (herm : ∀ ω θ, empiricalMean (loss (select ω)) ω ≤ empiricalMean (loss θ) ω)
    (hN : 2 * B ^ 2 / eps ^ 2 * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ)) :
    1 - delta ≤ P.real {ω | risk (select ω) - risk best ≤ eps} := by
  have hsample : B ^ 2 / (2 * (eps / 2) ^ 2) * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ) := by
    convert hN using 1
    congr 1
    ring
  have hemp (θ : H) : Measurable (empiricalMean (loss θ)) :=
    (Finset.measurable_sum univ (fun i _ => hmeas θ i)).const_mul _
  have hgood := finite_class_deviation_bound (fun θ ω => empiricalMean (loss θ) ω - risk θ)
    (fun θ => (hemp θ).sub measurable_const) hB (half_pos heps) hdelta
    (fun θ => bounded_loss_hoeffding hNpos (loss θ) hB (half_pos heps).le
      (hmeas θ) (hindep θ) (hbounded θ) (hmean θ)) hsample
  refine hgood.trans (measureReal_mono ?_)
  intro ω (hω : ∀ θ, |empiricalMean (loss θ) ω - risk θ| < eps / 2)
  have hsel := (abs_lt.mp (hω (select ω))).1
  have hbest := (abs_lt.mp (hω best)).2
  change risk (select ω) - risk best ≤ eps
  linarith [herm ω best]

/-- Concentrating the empirical risk difference to the comparator at eps yields the
threshold B²/(2 eps²) log(2 M / delta) directly for excess risk. -/
theorem distillation_paired_excess_risk (empirical : Ω → H → ℝ) (risk : H → ℝ)
    (select : Ω → H) (best : H) (hmeas : ∀ θ, Measurable (fun ω => empirical ω θ))
    (herm : ∀ ω θ, empirical ω (select ω) ≤ empirical ω θ)
    {N : ℕ} {B eps delta : ℝ} (hB : 0 < B) (heps : 0 < eps) (hdelta : 0 < delta)
    (htail : ∀ θ, P.real {ω | eps ≤ |(empirical ω θ - empirical ω best) - (risk θ - risk best)|} ≤
      2 * Real.exp (-2 * N * eps ^ 2 / B ^ 2))
    (hN : B ^ 2 / (2 * eps ^ 2) * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ)) :
    1 - delta ≤ P.real {ω | risk (select ω) - risk best ≤ eps} := by
  have hgood := finite_class_deviation_bound
    (fun θ ω => (empirical ω θ - empirical ω best) - (risk θ - risk best))
    (fun θ => ((hmeas θ).sub (hmeas best)).sub measurable_const) hB heps hdelta htail hN
  refine hgood.trans (measureReal_mono ?_)
  intro ω (hω : ∀ θ, |(empirical ω θ - empirical ω best) - (risk θ - risk best)| < eps)
  have hsel := (abs_lt.mp (hω (select ω))).1
  change risk (select ω) - risk best ≤ eps
  linarith [herm ω best]

/-- A finite cover contributes its approximation error for the population comparator. Use
estimation + approximation ≤ eps to guarantee excess risk at most eps over the larger class. -/
theorem distillation_cover_excess_risk {Θ : Type*} (embed : H → Θ) (risk : Θ → ℝ)
    (best : Θ) (representative : H) (empirical : Ω → H → ℝ) (select : Ω → H)
    (hmeas : ∀ θ, Measurable (fun ω => empirical ω θ))
    (herm : ∀ ω θ, empirical ω (select ω) ≤ empirical ω θ)
    {N : ℕ} {B estimation approximation delta : ℝ}
    (hB : 0 < B) (hest : 0 < estimation) (hdelta : 0 < delta)
    (hcover : risk (embed representative) - risk best ≤ approximation)
    (htail : ∀ θ, P.real {ω | estimation ≤
      |(empirical ω θ - empirical ω representative) -
        (risk (embed θ) - risk (embed representative))|} ≤
      2 * Real.exp (-2 * N * estimation ^ 2 / B ^ 2))
    (hN : B ^ 2 / (2 * estimation ^ 2) * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ)) :
    1 - delta ≤ P.real {ω | risk (embed (select ω)) - risk best ≤ estimation + approximation} := by
  have h := distillation_paired_excess_risk empirical (fun θ => risk (embed θ)) select
    representative hmeas herm hB hest hdelta htail hN
  refine h.trans (measureReal_mono ?_)
  intro ω (hω : risk (embed (select ω)) - risk (embed representative) ≤ estimation)
  change risk (embed (select ω)) - risk best ≤ estimation + approximation
  linarith

end Distillation

section LeastSquares

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- Fixed-design least squares in an orthonormal eigenbasis of the normalized Gram matrix.
The largest normalized eigenvalue is at most one and the smallest is at least 1/kappa.
Projected observation noise has common second moment variance. The error is measured in
squared Euclidean parameter norm, equivalently prediction risk for isotropic test covariates. -/
theorem least_squares_expected_risk {N d : ℕ} (hN : 0 < N) {kappa variance : ℝ}
    (hk : 0 < kappa) (hvariance : 0 ≤ variance) (eigen : Fin d → ℝ)
    (hspectrum : ∀ i, kappa⁻¹ ≤ eigen i ∧ eigen i ≤ 1)
    (noise err : Fin d → Ω → ℝ) (hnoise : ∀ i, MemLp (noise i) 2 P)
    (hmoment : ∀ i, (∫ ω, (noise i ω) ^ 2 ∂P) = variance)
    (hnormal : ∀ i ω, ((N : ℝ) * eigen i) * err i ω =
      Real.sqrt ((N : ℝ) * eigen i) * noise i ω) :
    (∫ ω, ∑ i, (err i ω) ^ 2 ∂P) ≤ kappa * d * variance / N := by
  have hNr : 0 < (N : ℝ) := by exact_mod_cast hN
  have heigen (i : Fin d) : 0 < eigen i := (inv_pos.mpr hk).trans_le (hspectrum i).1
  have hGram (i : Fin d) : 0 < (N : ℝ) * eigen i := mul_pos hNr (heigen i)
  have herror (i : Fin d) (ω : Ω) :
      (err i ω) ^ 2 = ((N : ℝ) * eigen i)⁻¹ * (noise i ω) ^ 2 := by
    have hs := Real.sq_sqrt (hGram i).le
    have hfit : Real.sqrt ((N : ℝ) * eigen i) * err i ω = noise i ω := by
      have h := hnormal i ω
      conv_lhs at h => rw [← hs, pow_two, mul_assoc]
      exact mul_left_cancel₀ (Real.sqrt_pos.2 (hGram i)).ne' h
    apply (eq_inv_mul_iff_mul_eq₀ (hGram i).ne').2
    rw [← hs, ← mul_pow, hfit]
  simp_rw [herror]
  rw [integral_finsetSum univ (fun i _ => (hnoise i).integrable_sq.const_mul _)]
  simp_rw [integral_const_mul, hmoment]
  calc
    _ ≤ ∑ _i : Fin d, (kappa / N) * variance := by
      apply sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_right _ hvariance
      rw [mul_inv, div_eq_mul_inv, mul_comm kappa]
      apply mul_le_mul_of_nonneg_left _ (inv_nonneg.mpr hNr.le)
      simpa using inv_anti₀ (inv_pos.mpr hk) (hspectrum i).1
    _ = _ := by simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

theorem least_squares_sample_complexity {N d : ℕ} (hN : 0 < N) {kappa variance eps : ℝ}
    (hk : 0 < kappa) (hvariance : 0 ≤ variance) (heps : 0 < eps) (eigen : Fin d → ℝ)
    (hspectrum : ∀ i, kappa⁻¹ ≤ eigen i ∧ eigen i ≤ 1)
    (noise err : Fin d → Ω → ℝ) (hnoise : ∀ i, MemLp (noise i) 2 P)
    (hmoment : ∀ i, (∫ ω, (noise i ω) ^ 2 ∂P) = variance)
    (hnormal : ∀ i ω, ((N : ℝ) * eigen i) * err i ω =
      Real.sqrt ((N : ℝ) * eigen i) * noise i ω)
    (hsample : kappa * d * variance / eps ≤ (N : ℝ)) :
    (∫ ω, ∑ i, (err i ω) ^ 2 ∂P) ≤ eps := by
  have hNr : 0 < (N : ℝ) := by exact_mod_cast hN
  apply (least_squares_expected_risk hN hk hvariance eigen hspectrum noise err hnoise hmoment hnormal).trans
  apply (div_le_iff₀ hNr).2
  simpa only [mul_comm eps] using (div_le_iff₀ heps).mp hsample

end LeastSquares

section Ridge

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- First spectral effective dimension for a ridge penalty on the normalized Gram matrix. -/
noncomputable def dEff {d : ℕ} (eigen : Fin d → ℝ) (reg : ℝ) : ℝ :=
  ∑ i, eigen i / (eigen i + reg)

/-- Squared spectral effective dimension, which gives the exact prediction variance. -/
noncomputable def d2 {d : ℕ} (eigen : Fin d → ℝ) (reg : ℝ) : ℝ :=
  ∑ i, (eigen i / (eigen i + reg)) ^ 2

theorem ridge_effective_dimensions {d : ℕ} (eigen : Fin d → ℝ) {reg : ℝ}
    (heigen : ∀ i, 0 ≤ eigen i) (hreg : 0 ≤ reg) :
    d2 eigen reg ≤ dEff eigen reg ∧ dEff eigen reg ≤ d := by
  have hratio (i : Fin d) : eigen i / (eigen i + reg) ≤ 1 := div_le_one_of_le₀
    (le_add_of_nonneg_right hreg) (add_nonneg (heigen i) hreg)
  constructor
  · refine sum_le_sum (fun i _ => ?_)
    rw [pow_two]
    exact mul_le_of_le_one_right (div_nonneg (heigen i) (add_nonneg (heigen i) hreg)) (hratio i)
  · simpa [dEff] using (sum_le_sum (s := univ) (fun i _ => hratio i))

theorem ridge_effective_dimension_strict {d : ℕ} (hd : 0 < d) (eigen : Fin d → ℝ)
    {reg : ℝ} (heigen : ∀ i, 0 ≤ eigen i) (hreg : 0 < reg) :
    dEff eigen reg < d := by
  have h := sum_lt_sum_of_nonempty (s := (univ : Finset (Fin d))) ⟨⟨0, hd⟩, mem_univ _⟩
    (fun i _ => (div_lt_one (add_pos_of_nonneg_of_pos (heigen i) hreg)).mpr
      (lt_add_of_pos_right _ hreg))
  simpa [dEff] using h

/-- At positive penalty, coordinatewise spectral decay strictly reduces the effective dimension
as soon as one eigenvalue decreases strictly. -/
theorem ridge_effective_dimension_lt_of_spectrum_lt {d : ℕ} (lower upper : Fin d → ℝ)
    {reg : ℝ} (hlower : ∀ i, 0 ≤ lower i) (hreg : 0 < reg)
    (horder : ∀ i, lower i ≤ upper i) (hstrict : ∃ i, lower i < upper i) :
    dEff lower reg < dEff upper reg := by
  have hpos (i : Fin d) : 0 < lower i + reg := add_pos_of_nonneg_of_pos (hlower i) hreg
  have hpos' (i : Fin d) : 0 < upper i + reg := (hpos i).trans_le (add_le_add_left (horder i) _)
  apply sum_lt_sum
  · intro i _
    apply (div_le_div_iff₀ (hpos i) (hpos' i)).2
    nlinarith only [mul_nonneg (sub_nonneg.mpr (horder i)) hreg.le]
  · obtain ⟨i, hi⟩ := hstrict
    refine ⟨i, mem_univ _, (div_lt_div_iff₀ (hpos i) (hpos' i)).2 ?_⟩
    nlinarith only [mul_pos (sub_pos.mpr hi) hreg]

theorem ridge_variance_dimension_strict {d : ℕ} (eigen : Fin d → ℝ) {reg : ℝ}
    (heigen : ∀ i, 0 ≤ eigen i) (hreg : 0 < reg) (hpos : ∃ i, 0 < eigen i) :
    d2 eigen reg < dEff eigen reg := by
  obtain ⟨j, hj⟩ := hpos
  have hratio (i : Fin d) : eigen i / (eigen i + reg) < 1 :=
    (div_lt_one (add_pos_of_nonneg_of_pos (heigen i) hreg)).mpr (lt_add_of_pos_right _ hreg)
  apply sum_lt_sum
  · intro i _
    rw [pow_two]
    exact mul_le_of_le_one_right
      (div_nonneg (heigen i) (add_nonneg (heigen i) hreg.le)) (hratio i).le
  · exact ⟨j, mem_univ _, by
      rw [pow_two]
      exact mul_lt_of_lt_one_right (div_pos hj (add_pos hj hreg)) (hratio j)⟩

/-- Prediction risk due to the deterministic shrinkage in the Gram eigenbasis. -/
noncomputable def ridgeBias {d : ℕ} (eigen : Fin d → ℝ) (reg : ℝ) (target : Fin d → ℝ) : ℝ :=
  ∑ i, (reg ^ 2 * eigen i / (eigen i + reg) ^ 2) * (target i) ^ 2

/-- The normalized spectral normal equation uses projected noise with zero mean and common
second moment. Only the individual noise moments enter this prediction-risk identity. -/
theorem ridge_expected_prediction_risk {N d : ℕ} (hN : 0 < N) {variance reg : ℝ}
    (eigen target : Fin d → ℝ) (heigen : ∀ i, 0 ≤ eigen i)
    (hden : ∀ i, 0 < eigen i + reg) (noise fit : Fin d → Ω → ℝ)
    (hnoise : ∀ i, MemLp (noise i) 2 P) (hmean : ∀ i, (∫ ω, noise i ω ∂P) = 0)
    (hmoment : ∀ i, (∫ ω, (noise i ω) ^ 2 ∂P) = variance)
    (hnormal : ∀ i ω, (eigen i + reg) * fit i ω =
      eigen i * target i + Real.sqrt (eigen i / (N : ℝ)) * noise i ω) :
    (∫ ω, ∑ i, eigen i * (fit i ω - target i) ^ 2 ∂P) =
      ridgeBias eigen reg target + (variance / N) * d2 eigen reg := by
  let a (i : Fin d) := -reg * target i / (eigen i + reg)
  let b (i : Fin d) := Real.sqrt (eigen i / (N : ℝ)) / (eigen i + reg)
  have herr (i : Fin d) (ω : Ω) : fit i ω - target i = a i + b i * noise i ω := by
    dsimp [a, b]
    field_simp [(hden i).ne']
    linarith only [hnormal i ω]
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hint (i : Fin d) : Integrable (fun ω => (a i + b i * noise i ω) ^ 2) P :=
    ((memLp_const (a i)).add ((hnoise i).const_mul (b i))).integrable_sq
  have hsq (i : Fin d) :
      (∫ ω, (a i + b i * noise i ω) ^ 2 ∂P) = a i ^ 2 + b i ^ 2 * variance := by
    have hlin := (hnoise i).integrable (by norm_num : (1 : ℝ≥0∞) ≤ 2)
    have hexpand (ω : Ω) : (a i + b i * noise i ω) ^ 2 =
        (a i ^ 2 + (2 * a i * b i) * noise i ω) + b i ^ 2 * (noise i ω) ^ 2 := by ring
    simp_rw [hexpand]
    have hc : Integrable (fun _ : Ω => a i ^ 2) P := integrable_const _
    have hl : Integrable (fun ω => (2 * a i * b i) * noise i ω) P := hlin.const_mul _
    have hq : Integrable (fun ω => b i ^ 2 * (noise i ω) ^ 2) P :=
      (hnoise i).integrable_sq.const_mul _
    have hadd : Integrable (fun ω => a i ^ 2 + (2 * a i * b i) * noise i ω) P := hc.add hl
    rw [integral_add hadd hq, integral_add hc hl, integral_const_mul,
      integral_const_mul, hmean, hmoment]
    simp
  simp_rw [herr]
  rw [integral_finsetSum univ (fun i _ => (hint i).const_mul _)]
  simp_rw [integral_const_mul, hsq]
  rw [ridgeBias, d2, mul_sum, ← sum_add_distrib]
  apply sum_congr rfl
  intro i _
  dsimp [a, b]
  rw [div_pow, div_pow, Real.sq_sqrt (div_nonneg (heigen i) hNr.le)]
  field_simp [(hden i).ne']

theorem ridge_variance_le_effective_dimension {N d : ℕ} (eigen : Fin d → ℝ)
    {reg variance : ℝ} (heigen : ∀ i, 0 ≤ eigen i) (hreg : 0 ≤ reg)
    (hvariance : 0 ≤ variance) :
    (variance / (N : ℝ)) * d2 eigen reg ≤ (variance / (N : ℝ)) * dEff eigen reg :=
  mul_le_mul_of_nonneg_left (ridge_effective_dimensions eigen heigen hreg).1 (by positivity)

theorem ridge_variance_budget_iff {N d : ℕ} (hN : 0 < N) (eigen : Fin d → ℝ)
    {reg variance eps : ℝ} (heps : 0 < eps) :
    (variance / (N : ℝ)) * d2 eigen reg ≤ eps ↔ d2 eigen reg * variance / eps ≤ (N : ℝ) := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  rw [div_mul_eq_mul_div, div_le_iff₀ hNr, div_le_iff₀ heps, mul_comm variance, mul_comm eps]

/-- A sufficient sample size for the variance budget. The exact variance uses d2. -/
theorem ridge_sample_complexity {N d : ℕ} (hN : 0 < N) (eigen : Fin d → ℝ)
    {reg variance eps : ℝ} (heigen : ∀ i, 0 ≤ eigen i) (hreg : 0 ≤ reg)
    (hvariance : 0 ≤ variance) (heps : 0 < eps)
    (hsample : dEff eigen reg * variance / eps ≤ (N : ℝ)) :
    (variance / (N : ℝ)) * d2 eigen reg ≤ eps := by
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  refine (ridge_variance_le_effective_dimension eigen heigen hreg hvariance).trans ?_
  rw [div_mul_eq_mul_div, div_le_iff₀ hNr]
  simpa only [mul_comm variance, mul_comm eps] using (div_le_iff₀ heps).mp hsample

theorem ridge_threshold_strictly_smaller {d : ℕ} (hd : 0 < d) (eigen : Fin d → ℝ)
    {reg kappa variance eps : ℝ} (heigen : ∀ i, 0 ≤ eigen i) (hreg : 0 ≤ reg)
    (hkappa : 1 ≤ kappa) (hvariance : 0 < variance) (heps : 0 < eps)
    (hstrict : 1 < kappa ∨ 0 < reg) :
    dEff eigen reg * variance / eps < kappa * d * variance / eps := by
  have hdr : 0 < (d : ℝ) := by exact_mod_cast hd
  apply div_lt_div_of_pos_right _ heps
  apply mul_lt_mul_of_pos_right _ hvariance
  rcases hstrict with hk | hr
  · exact (ridge_effective_dimensions eigen heigen hreg).2.trans_lt
      (lt_mul_of_one_lt_left hdr hk)
  · exact (ridge_effective_dimension_strict hd eigen heigen hr).trans_le
      (le_mul_of_one_le_left hdr.le hkappa)

end Ridge

end Proofs
