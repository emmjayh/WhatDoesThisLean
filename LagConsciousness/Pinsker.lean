/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Pollard
public import Mathlib.InformationTheory.KullbackLeibler.Basic
public import Mathlib.MeasureTheory.Measure.TotalVariation.Basic
public import Mathlib.MeasureTheory.Integral.MeanInequalities
public import Mathlib.Analysis.SpecialFunctions.Pow.NNReal
public import Mathlib.MeasureTheory.Measure.Decomposition.RadonNikodym

/-!
# Pinsker's inequality for Mathlib's Kullback-Leibler divergence

Mathlib v4.36 has a complete KL divergence API and a complete total-variation API,
but no inequality relating them.  This file proves the sharp Pinsker bound

`(etvDist μ ν) ^ 2 ≤ 2 * klDiv μ ν`

for probability measures, where `etvDist` is the unnormalized `L¹` total variation
distance.  The proof follows Pollard's pointwise bound

`3 (x - 1)^2 / (2x + 4) ≤ klFun x`

together with Cauchy-Schwarz/Hölder for `lintegral`.  Working entirely in `ℝ≥0∞`
avoids every `Integrable` side condition: if an intermediate lintegral is `⊤`, the
inequality remains true.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped ENNReal

namespace LagConsciousness

/-- Auxiliary: `(x ^ (1/2)) ^ 2 = x` in `ℝ≥0∞`. -/
private lemma rpow_half_sq (x : ℝ≥0∞) : (x ^ (1 / 2 : ℝ)) ^ 2 = x := by
  rw [← ENNReal.rpow_natCast, ← ENNReal.rpow_mul]
  norm_num

/-- **Pinsker's inequality**, unnormalized `L¹` form.

For probability measures `μ`, `ν`,
`(etvDist μ ν) ^ 2 ≤ 2 * klDiv μ ν`.
Equivalently, writing `TV δ = etvDist / 2` for the usual `[0,1]`-valued total
variation distance, `2 * δ ^ 2 ≤ klDiv μ ν`. -/
theorem etvDist_sq_le_two_klDiv {Ω : Type*} [MeasurableSpace Ω]
    (μ ν : Measure Ω) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] :
    (etvDist μ ν) ^ 2 ≤ 2 * klDiv μ ν := by
  by_cases h : μ ≪ ν
  · let f : Ω → ℝ := fun x => (μ.rnDeriv ν x).toReal
    let w : Ω → ℝ := fun x => (2 / 3 : ℝ) * f x + 4 / 3
    let F : Ω → ℝ≥0∞ := fun x => ENNReal.ofReal (|1 - f x| / Real.sqrt (w x))
    let G : Ω → ℝ≥0∞ := fun x => ENNReal.ofReal (Real.sqrt (w x))
    have hf_nonneg : ∀ x, 0 ≤ f x := fun x => ENNReal.toReal_nonneg
    have hw_pos : ∀ x, 0 < w x := by
      intro x
      dsimp [w]
      positivity
    have hsqrt_ne : ∀ x, Real.sqrt (w x) ≠ 0 := fun x =>
      (Real.sqrt_pos.mpr (hw_pos x)).ne'
    have hf_meas_real : Measurable f := by
      dsimp [f]
      exact ENNReal.measurable_toReal.comp (Measure.measurable_rnDeriv μ ν)
    have hw_meas : Measurable w := by
      dsimp [w]
      fun_prop
    have hF_meas : AEMeasurable F ν := by
      apply ENNReal.measurable_ofReal.comp_aemeasurable
      have h1m : Measurable (fun x : Ω => (1 : ℝ) - f x) :=
        measurable_const.sub hf_meas_real
      have hcont_abs : Continuous fun x : ℝ => |x| := by fun_prop
      exact (Measurable.div (hcont_abs.measurable.comp h1m)
        (Real.continuous_sqrt.measurable.comp hw_meas)).aemeasurable
    have hG_meas : AEMeasurable G ν := by
      apply ENNReal.measurable_ofReal.comp_aemeasurable
      exact (Real.continuous_sqrt.measurable.comp hw_meas).aemeasurable
    -- Cauchy-Schwarz / Hölder for `lintegral`, with conjugate exponents `2, 2`.
    have hholder := ENNReal.lintegral_mul_le_Lp_mul_Lq ν (p := 2) (q := 2)
      (Real.HolderConjugate.two_two) hF_meas hG_meas
    -- Pointwise factorization: `F * G = ‖1 - f‖ₑ`.
    have hFG : ∀ x, F x * G x = ‖1 - f x‖ₑ := by
      intro x
      rw [Real.eNorm_eq_ofReal_abs]
      dsimp [F, G]
      rw [← ENNReal.ofReal_mul (by positivity)]
      congr 1
      exact div_mul_cancel₀ _ (hsqrt_ne x)
    -- Pointwise first factor: `F ^ 2 = ofReal (3 (f - 1)^2 / (2f + 4))`.
    have hF_sq : ∀ x, F x ^ (2 : ℝ) =
        ENNReal.ofReal (3 * (f x - 1) ^ 2 / (2 * f x + 4)) := by
      intro x
      dsimp [F, w]
      rw [ENNReal.rpow_two,
        ← ENNReal.ofReal_pow (by positivity :
          0 ≤ |1 - f x| / Real.sqrt ((2 / 3 : ℝ) * f x + 4 / 3))]
      congr 1
      have hw : 0 < (2 / 3 : ℝ) * f x + 4 / 3 := by positivity
      rw [div_pow, Real.sq_sqrt hw.le, sq_abs]
      field_simp
      ring_nf
    -- Pointwise second factor: `G ^ 2 = ofReal w`.
    have hG_sq : ∀ x, G x ^ (2 : ℝ) = ENNReal.ofReal (w x) := by
      intro x
      dsimp [G]
      rw [ENNReal.rpow_two,
        ← ENNReal.ofReal_pow (Real.sqrt_nonneg ((2 / 3 : ℝ) * f x + 4 / 3))]
      congr 1
      exact Real.sq_sqrt (hw_pos x).le
    -- The KL term is exactly the lintegral of `klFun ∘ f`.
    have hA_le : ∫⁻ x, F x ^ (2 : ℝ) ∂ν ≤ klDiv μ ν := by
      rw [klDiv_eq_lintegral_klFun_of_ac h]
      refine lintegral_mono fun x => ?_
      rw [hF_sq x]
      exact ENNReal.ofReal_le_ofReal (pollard_bound (hf_nonneg x))
    -- `∫⁻ f dν = μ univ`, via the a.e. finiteness of the Radon-Nikodym derivative.
    have hf_rn : (fun x => ENNReal.ofReal (f x)) =ᵐ[ν] μ.rnDeriv ν := by
      filter_upwards [Measure.rnDeriv_lt_top μ ν] with x hx
      exact ENNReal.ofReal_toReal hx.ne
    have hf_lintegral : ∫⁻ x, ENNReal.ofReal (f x) ∂ν = μ Set.univ := by
      rw [lintegral_congr_ae hf_rn]
      exact Measure.lintegral_rnDeriv h
    -- The second factor evaluates to `2`.
    have hof_meas : Measurable (fun x => ENNReal.ofReal (f x)) :=
      ENNReal.measurable_ofReal.comp hf_meas_real
    have hB_eq : ∫⁻ x, G x ^ (2 : ℝ) ∂ν = 2 := by
      calc ∫⁻ x, G x ^ (2 : ℝ) ∂ν
          = ∫⁻ x, ENNReal.ofReal (w x) ∂ν := lintegral_congr hG_sq
        _ = ∫⁻ x, (ENNReal.ofReal (2 / 3 : ℝ) * ENNReal.ofReal (f x) +
              ENNReal.ofReal (4 / 3 : ℝ)) ∂ν := by
            refine lintegral_congr fun x => ?_
            dsimp [w]
            rw [ENNReal.ofReal_add (by positivity) (by norm_num),
              ENNReal.ofReal_mul (by norm_num)]
        _ = ENNReal.ofReal (2 / 3 : ℝ) * (∫⁻ x, ENNReal.ofReal (f x) ∂ν) +
              ENNReal.ofReal (4 / 3 : ℝ) * ν Set.univ := by
            have hc_meas : Measurable (fun x : Ω =>
                ENNReal.ofReal (2 / 3 : ℝ) * ENNReal.ofReal (f x)) :=
              measurable_const.mul hof_meas
            rw [lintegral_add_left
              (f := fun x : Ω => ENNReal.ofReal (2 / 3 : ℝ) * ENNReal.ofReal (f x))
              (g := fun _ : Ω => ENNReal.ofReal (4 / 3 : ℝ)) hc_meas]
            rw [lintegral_const_mul (r := ENNReal.ofReal (2 / 3 : ℝ))
              (f := fun x : Ω => ENNReal.ofReal (f x)) hof_meas]
            rw [lintegral_const]
        _ = 2 := by
            rw [hf_lintegral]
            simp only [measure_univ, mul_one]
            rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
            norm_num
    -- Square the Hölder inequality and collapse the half powers.
    have hsquare : (∫⁻ x, F x * G x ∂ν) ^ 2 ≤
        (∫⁻ x, F x ^ (2 : ℝ) ∂ν) * (∫⁻ x, G x ^ (2 : ℝ) ∂ν) := by
      calc (∫⁻ x, F x * G x ∂ν) ^ 2
          ≤ ((∫⁻ x, F x ^ (2 : ℝ) ∂ν) ^ (1 / 2 : ℝ) *
              (∫⁻ x, G x ^ (2 : ℝ) ∂ν) ^ (1 / 2 : ℝ)) ^ 2 :=
            ENNReal.pow_le_pow_left hholder
        _ = (∫⁻ x, F x ^ (2 : ℝ) ∂ν) *
              (∫⁻ x, G x ^ (2 : ℝ) ∂ν) := by
            rw [mul_pow, rpow_half_sq, rpow_half_sq]
    -- Identify the left-hand side with `etvDist`.
    have hL : ∫⁻ x, F x * G x ∂ν = etvDist μ ν := by
      calc ∫⁻ x, F x * G x ∂ν
          = ∫⁻ x, ‖1 - f x‖ₑ ∂ν := lintegral_congr hFG
        _ = etvDist μ ν := (etvDist_eq_lintegral_eNorm_rnDeriv_of_ac h).symm
    rw [hL] at hsquare
    calc (etvDist μ ν) ^ 2
        ≤ (∫⁻ x, F x ^ (2 : ℝ) ∂ν) * (∫⁻ x, G x ^ (2 : ℝ) ∂ν) := hsquare
      _ ≤ klDiv μ ν * 2 := by
          rw [hB_eq]
          gcongr
      _ = 2 * klDiv μ ν := by ring
  · rw [klDiv_of_not_ac h]
    simp

/-- **Pinsker's inequality** in Mathlib's real-valued `tvDist` normalization.

Mathlib's `tvDist` is the unnormalized `L¹` distance (values in `[0,2]` for
probability measures), so the sharp bound reads `tvDist² ≤ 2 * klDiv`. -/
theorem tvDist_sq_le_two_klDiv {Ω : Type*} [MeasurableSpace Ω]
    (μ ν : Measure Ω) [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] :
    ENNReal.ofReal ((tvDist μ ν) ^ 2) ≤ 2 * klDiv μ ν := by
  calc ENNReal.ofReal ((tvDist μ ν) ^ 2)
      = (ENNReal.ofReal (tvDist μ ν)) ^ 2 := by
          rw [ENNReal.ofReal_pow (tvDist_nonneg)]
    _ = (etvDist μ ν) ^ 2 := by rw [ofReal_tvDist]
    _ ≤ 2 * klDiv μ ν := etvDist_sq_le_two_klDiv μ ν

end LagConsciousness
