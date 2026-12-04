module

public import Mathlib.LinearAlgebra.Matrix.Rank
public import Mathlib.Probability.Moments.Variance
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic

/-! Identifiability, expected squared estimation error, and finite-class risk bounds. -/

@[expose] public section

open Finset MeasureTheory ProbabilityTheory Set
open scoped Matrix ProbabilityTheory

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

section Distillation

variable {Ω H : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
variable [Fintype H] [Nonempty H]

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
theorem distillation_erm_excess_risk (empirical : Ω → H → ℝ) (risk : H → ℝ)
    (select : Ω → H) (best : H) (hmeas : ∀ θ, Measurable (fun ω => empirical ω θ))
    (herm : ∀ ω θ, empirical ω (select ω) ≤ empirical ω θ)
    {N : ℕ} {B eps delta : ℝ} (hB : 0 < B) (heps : 0 < eps) (hdelta : 0 < delta)
    (htail : ∀ θ, P.real {ω | eps / 2 ≤ |empirical ω θ - risk θ|} ≤
      2 * Real.exp (-2 * N * (eps / 2) ^ 2 / B ^ 2))
    (hN : 2 * B ^ 2 / eps ^ 2 * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ)) :
    1 - delta ≤ P.real {ω | risk (select ω) - risk best ≤ eps} := by
  have hsample : B ^ 2 / (2 * (eps / 2) ^ 2) * Real.log (2 * Fintype.card H / delta) ≤ (N : ℝ) := by
    convert hN using 1
    congr 1
    ring
  have hgood := finite_class_deviation_bound (fun θ ω => empirical ω θ - risk θ)
    (fun θ => (hmeas θ).sub measurable_const) hB (half_pos heps) hdelta htail hsample
  refine hgood.trans (measureReal_mono ?_)
  intro ω (hω : ∀ θ, |empirical ω θ - risk θ| < eps / 2)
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

end Proofs
