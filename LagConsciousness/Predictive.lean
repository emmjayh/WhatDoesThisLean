/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Continuous
public import LagConsciousness.Coupled

/-!
# Predictive coding: forward models, autopilot, and the diffusion floor

The basic theory uses a zero-order hold: the agent compares reality `E(s)` with
the delayed model `M(s - τ)`.  Brains instead run a forward model
`F : Measure Ω → Measure Ω` (the `τ`-step predictor `F_τ`) and reconcile against
`F (M(s - τ))`.

This file keeps the three predictive regimes separate:

* **Identity reduction** `F = id`: the predictive definition reduces exactly to
  the zero-order-hold `activeConsciousness`, hence to the `τ³` law.
* **Autopilot / habituation**: if the forward model matches reality on the
  window, predictive active work is exactly `0` — even when the post-update
  model `M(s)` is arbitrary.
* **Irreducible diffusion floor**: if the residual total variation across the
  constant lag horizon `τ` satisfies `D τ ≤ etvDist²` pointwise, then Pinsker
  gives `KL ≥ D τ / 2` at every instant, and integrating over `[t - τ, t]`
  yields `C ≥ k D τ² / 2`.

The diffusion statement uses Mathlib's unnormalized `etvDist` (`L¹` total
variation), so the constant is exactly `1/2 D τ` per step and `1/2 k D τ²` after
integration.
-/

@[expose] public section

open MeasureTheory InformationTheory Set
open scoped ENNReal NNReal

namespace LagConsciousness

/-! ## Discrete predictive model -/

/-- Predictive gap: KL between reality at `s` and the forward-model prediction
`F (M (s - τ))`. -/
noncomputable def predictiveGap {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  klDiv (e.E s) (F (a.M (s - a.τ)))

/-- Predictive active work: the error after forward prediction minus the error of
the reconciled post-update model `M s`. -/
noncomputable def predictiveActiveWork {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  klDiv (e.E s) (F (a.M (s - a.τ))) - klDiv (e.E s) (a.M s)

/-- Discrete predictive active consciousness over the specious present. -/
noncomputable def predictiveActiveConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, predictiveActiveWork F a e s

/-! ## Continuous predictive model -/

/-- Continuous-time predictive gap. -/
noncomputable def continuousPredictiveGap {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (s : ℝ) : ℝ≥0∞ :=
  klDiv (e.E s) (F (a.M (s - a.τ)))

/-- Continuous-time predictive active work. -/
noncomputable def continuousPredictiveActiveWork {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (s : ℝ) : ℝ≥0∞ :=
  klDiv (e.E s) (F (a.M (s - a.τ))) - klDiv (e.E s) (a.M s)

/-- Continuous predictive active consciousness over `[t - τ, t]`. -/
noncomputable def continuousPredictiveActiveConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (t : ℝ) : ℝ≥0∞ :=
  a.k * ∫⁻ s in Set.Icc (t - a.τ) t, continuousPredictiveActiveWork F a e s ∂volume

/-! ## Regime 1: identity reduction -/

/-- With `F = id`, the predictive definition is exactly the zero-order-hold
`activeConsciousness`, and therefore inherits the `τ³` scaling law. -/
theorem predictive_id_eq_active {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    predictiveActiveConsciousness (id : Measure Ω → Measure Ω) a e t =
      activeConsciousness a e t := by
  simp [predictiveActiveConsciousness, activeConsciousness, predictiveActiveWork, activeWork,
    divergenceReduction, epistemicGap]

/-- Continuous identity reduction. -/
theorem continuous_predictive_id_eq_active {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) :
    continuousPredictiveActiveConsciousness (id : Measure Ω → Measure Ω) a e t =
      continuousActiveConsciousness a e t := by
  simp [continuousPredictiveActiveConsciousness, continuousActiveConsciousness,
    continuousPredictiveActiveWork, continuousActiveWork, continuousDivergenceReduction,
    continuousEpistemicGap]

/-! ## Regime 2: autopilot / habituation -/

/-- If the forward model matches reality on the whole window, predictive active
work is exactly zero.  No assumption on the post-update model `M s` is needed:
the pointwise term is `0 - x = 0` in `ℝ≥0∞`. -/
theorem autopilot_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hauto : ∀ s ∈ Finset.Icc (t - a.τ) t, F (a.M (s - a.τ)) = e.E s) :
    predictiveActiveConsciousness F a e t = 0 := by
  have hzero : ∀ s ∈ Finset.Icc (t - a.τ) t, predictiveActiveWork F a e s = 0 := by
    intro s hs
    rw [predictiveActiveWork, hauto s hs]
    simp
  simp [predictiveActiveConsciousness, Finset.sum_eq_zero hzero]

/-- Continuous autopilot theorem. -/
theorem continuous_autopilot_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (t : ℝ)
    (hauto : ∀ s ∈ Set.Icc (t - a.τ) t, F (a.M (s - a.τ)) = e.E s) :
    continuousPredictiveActiveConsciousness F a e t = 0 := by
  have hzero : ∀ s ∈ Set.Icc (t - a.τ) t, continuousPredictiveActiveWork F a e s = 0 := by
    intro s hs
    rw [continuousPredictiveActiveWork, hauto s hs]
    simp
  rw [continuousPredictiveActiveConsciousness]
  rw [MeasureTheory.setLIntegral_eq_zero measurableSet_Icc hzero]
  simp

/-! ## Predictive rock sanity check -/

/-- A frozen agent with a trivial predictor (`F (M 0) = M 0`) has zero
predictive consciousness, however large the raw gap. -/
theorem predictive_rock_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂)
    (hF : F (a.M 0) = a.M 0) :
    predictiveActiveConsciousness F a e t = 0 := by
  have hzero : ∀ s, predictiveActiveWork F a e s = 0 := by
    intro s
    have h1 : a.M (s - a.τ) = a.M 0 := hfrozen (s - a.τ) 0
    have h2 : a.M s = a.M 0 := hfrozen s 0
    simp [predictiveActiveWork, h1, h2, hF]
  simp [predictiveActiveConsciousness, hzero]

/-- Continuous predictive rock theorem. -/
theorem continuous_predictive_rock_has_zero_consciousness {Ω : Type*}
    [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (t : ℝ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂)
    (hF : F (a.M 0) = a.M 0) :
    continuousPredictiveActiveConsciousness F a e t = 0 := by
  have hzero : ∀ s, continuousPredictiveActiveWork F a e s = 0 := by
    intro s
    have h1 : a.M (s - a.τ) = a.M 0 := hfrozen (s - a.τ) 0
    have h2 : a.M s = a.M 0 := hfrozen s 0
    simp [continuousPredictiveActiveWork, h1, h2, hF]
  simp [continuousPredictiveActiveConsciousness, hzero]

/-! ## Regime 3: irreducible diffusion floor -/

/-- **Diffusion floor.**  If the forward-model residual has unnormalized total
variation squared at least `D τ` across the constant lag horizon `τ`, then every
instant contributes at least `D τ / 2` nats of KL.  For an optimal post-update
tracker, integrating over the specious present of length `τ` gives

`C ≥ k * D * τ² / 2`.
-/
theorem continuous_predictive_diffusion_floor {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) [PreservesProbability F]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) (D : ℝ≥0∞)
    (htrack : ∀ s, a.M s = e.E s)
    (hTV : ∀ s ∈ Set.Icc (t - a.τ) t,
      D * ENNReal.ofReal a.τ ≤ (etvDist (e.E s) (F (a.M (s - a.τ)))) ^ 2) :
    a.k * (D * (ENNReal.ofReal a.τ) ^ 2 / 2) ≤
      continuousPredictiveActiveConsciousness F a e t := by
  have hpoint : ∀ s ∈ Set.Icc (t - a.τ) t,
      D * ENNReal.ofReal a.τ / 2 ≤ continuousPredictiveActiveWork F a e s := by
    intro s hs
    have htv := hTV s hs
    have hpin := etvDist_sq_le_two_klDiv (e.E s) (F (a.M (s - a.τ)))
    have hle : D * ENNReal.ofReal a.τ ≤
        2 * klDiv (e.E s) (F (a.M (s - a.τ))) :=
      le_trans htv hpin
    have hdiv : D * ENNReal.ofReal a.τ / 2 ≤
        klDiv (e.E s) (F (a.M (s - a.τ))) := by
      rw [ENNReal.div_le_iff_le_mul (Or.inl (by norm_num : (2 : ℝ≥0∞) ≠ 0))
        (Or.inl (by norm_num : (2 : ℝ≥0∞) ≠ ∞))]
      rw [mul_comm (klDiv (e.E s) (F (a.M (s - a.τ)))) 2]
      exact hle
    rw [continuousPredictiveActiveWork, htrack s]
    simp only [klDiv_self, tsub_zero]
    exact hdiv
  have hInt : ∫⁻ s in Set.Icc (t - a.τ) t, D * ENNReal.ofReal a.τ / 2 ∂volume ≤
      ∫⁻ s in Set.Icc (t - a.τ) t, continuousPredictiveActiveWork F a e s ∂volume :=
    setLIntegral_mono' measurableSet_Icc hpoint
  have hconst : ∫⁻ _ in Set.Icc (t - a.τ) t,
      D * ENNReal.ofReal a.τ / 2 ∂volume =
      (D * ENNReal.ofReal a.τ / 2) * ENNReal.ofReal a.τ := by
    rw [setLIntegral_const, Real.volume_Icc]
    congr 1
    rw [sub_sub_cancel]
  calc a.k * (D * (ENNReal.ofReal a.τ) ^ 2 / 2)
      = a.k * ((D * ENNReal.ofReal a.τ / 2) * ENNReal.ofReal a.τ) := by
          rw [ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul]
          ring_nf
    _ ≤ a.k * ∫⁻ s in Set.Icc (t - a.τ) t,
          continuousPredictiveActiveWork F a e s ∂volume := by
          rw [← hconst]
          gcongr
    _ = continuousPredictiveActiveConsciousness F a e t := rfl

end LagConsciousness
