/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Pinsker
public import Mathlib.MeasureTheory.Integral.Lebesgue.Basic
public import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# Continuous-time lift and the cubic scaling law

Time is `ℝ`, the lag is a positive real `τ`, and the specious present is the
interval `[t - τ, t]`.  Sums over `Finset.Icc` are replaced by Lebesgue integrals
(`lintegral`) with respect to `volume`; the pointwise active-work formula is the
same net divergence reduction as in `Dynamics.lean`.

The main quantitative result is `continuous_cubic_scaling`: if an optimal causal
tracker faces an environment drifting at unnormalized `etvDist` speed `v`
(twice the usual `[0,1]`-valued total-variation speed), then

`C(t, τ) ≥ k * v² * τ³ / 2`.

Thus reconciliation cost scales cubically with the processing lag, not linearly.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-- A continuous-time agent with a delayed predictive model. -/
structure ContinuousAgent (Ω : Type*) [MeasurableSpace Ω] where
  M : ℝ → Measure Ω
  isProb : ∀ t, IsProbabilityMeasure (M t)
  τ : ℝ
  τ_pos : 0 < τ
  k : ℝ≥0∞
  k_pos : 0 < k

/-- Continuous-time external reality. -/
structure ContinuousEnvironment (Ω : Type*) [MeasurableSpace Ω] where
  E : ℝ → Measure Ω
  isProb : ∀ t, IsProbabilityMeasure (E t)

instance instIsProbabilityMeasureContinuousAgentM {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (t : ℝ) : IsProbabilityMeasure (a.M t) := a.isProb t

instance instIsProbabilityMeasureContinuousEnvironmentE {Ω : Type*} [MeasurableSpace Ω]
    (e : ContinuousEnvironment Ω) (t : ℝ) : IsProbabilityMeasure (e.E t) := e.isProb t

/-- Continuous-time instantaneous epistemic gap. -/
noncomputable def continuousEpistemicGap {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (s : ℝ) : ℝ≥0∞ :=
  klDiv (e.E s) (a.M (s - a.τ))

/-- Continuous-time net divergence reduction achieved by the model update. -/
noncomputable def continuousDivergenceReduction {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (s : ℝ) : ℝ≥0∞ :=
  continuousEpistemicGap a e s - klDiv (e.E s) (a.M s)

/-- Continuous-time information cost of moving the model (diagnostic, not part of
consciousness). -/
noncomputable def continuousModelUpdateCost {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (_e : ContinuousEnvironment Ω) (s : ℝ) : ℝ≥0∞ :=
  klDiv (a.M s) (a.M (s - a.τ))

/-- Continuous-time instantaneous active reconciliation work: net reduction only.
Wasted motion contributes nothing. -/
noncomputable def continuousActiveWork {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (s : ℝ) : ℝ≥0∞ :=
  continuousDivergenceReduction a e s

/-- Active consciousness in continuous time: `k` times the Lebesgue integral of
active work over the specious present `[t - τ, t]`. -/
noncomputable def continuousActiveConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) : ℝ≥0∞ :=
  a.k * ∫⁻ s in Set.Icc (t - a.τ) t, continuousActiveWork a e s ∂volume

theorem continuousActiveConsciousness_nonneg {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) :
    0 ≤ continuousActiveConsciousness a e t :=
  zero_le

/-- If the model does not move across the lag, active work vanishes pointwise. -/
theorem continuousActiveWork_eq_zero_of_model_eq {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (s : ℝ)
    (hmove : a.M (s - a.τ) = a.M s) :
    continuousActiveWork a e s = 0 := by
  simp [continuousActiveWork, continuousDivergenceReduction, continuousEpistemicGap, hmove]

/-- **Continuous Rock Problem.** A frozen model performs no active work over any
interval, so its continuous active consciousness is zero. -/
theorem continuous_rock_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂) :
    continuousActiveConsciousness a e t = 0 := by
  have hzero : ∀ s, continuousActiveWork a e s = 0 := fun s =>
    continuousActiveWork_eq_zero_of_model_eq a e s (hfrozen (s - a.τ) s)
  simp [continuousActiveConsciousness, hzero]

/-- **Continuous Noise-Generator Problem.** If every update fails to reduce the
predictive error, active consciousness vanishes. -/
theorem continuous_thrashing_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (hthrash : ∀ s, klDiv (e.E s) (a.M (s - a.τ)) ≤ klDiv (e.E s) (a.M s)) :
    continuousActiveConsciousness a e t = 0 := by
  have hzero : ∀ s, continuousActiveWork a e s = 0 := by
    intro s
    rw [continuousActiveWork, continuousDivergenceReduction]
    exact tsub_eq_zero_of_le (hthrash s)
  simp [continuousActiveConsciousness, hzero]

/-- **Zero-lag collapse, continuous time.** When `τ = 0` the specious present is
the singleton `{t}`, a null set for Lebesgue measure, so the integrated work is
zero. -/
theorem continuous_zero_lag_active_collapse {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (hτ : a.τ = 0) :
    continuousActiveConsciousness a e t = 0 := by
  have hset : Set.Icc (t - a.τ) t = {t} := by simp [hτ]
  have hvol : volume (Set.Icc (t - a.τ) t) = 0 := by simp [hset]
  rw [continuousActiveConsciousness]
  have hzero : ∫⁻ s in Set.Icc (t - a.τ) t, continuousActiveWork a e s ∂volume = 0 :=
    MeasureTheory.setLIntegral_measure_zero _ _ hvol
  rw [hzero, mul_zero]

/-- **Static-world vanishing, continuous time.** A stationary environment and a
converged model make the active work vanish pointwise, hence the integral is zero. -/
theorem continuous_static_world_active_vanishes {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (hstat : ∀ s, e.E s = e.E 0) (hconv : ∀ s, a.M s = e.E 0) :
    continuousActiveConsciousness a e t = 0 := by
  have hzero : ∀ s, continuousActiveWork a e s = 0 := by
    intro s
    simp [continuousActiveWork, continuousDivergenceReduction, continuousEpistemicGap,
      hstat, hconv]
  simp [continuousActiveConsciousness, hzero]

/-- A perfect tracker's continuous reduction is the full environmental drift. -/
theorem continuous_tracker_divergenceReduction {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (s : ℝ)
    (htrack : ∀ u, a.M u = e.E u) :
    continuousDivergenceReduction a e s = klDiv (e.E s) (e.E (s - a.τ)) := by
  have hbefore : continuousEpistemicGap a e s = klDiv (e.E s) (e.E (s - a.τ)) := by
    simp [continuousEpistemicGap, htrack]
  have hpost : klDiv (e.E s) (a.M s) = 0 := by
    simp [htrack]
  simp [continuousDivergenceReduction, hbefore, hpost]

/-- **Cubic scaling law.** Suppose an optimal causal tracker (`M s = E s`) faces
an environment whose unnormalized `etvDist` distance across the lag is at least
`v * τ` everywhere in the specious present.  Here `v` is twice the normalized
`[0,1]`-valued TV speed used in `Bounds.lean`; the two conventions differ by the
factor `2` in `etvDist = 2 * sup_A |μ A - ν A|`.  Then Pinsker's inequality gives
instantaneous KL divergence at least `(v τ)² / 2`; integrating over the window of
length `τ` and multiplying by `k` yields the cubic lower bound

`C(t, τ) ≥ k * v² * τ³ / 2`.

Doubling the lag multiplies the lower bound on reconciliation work by eight. -/
theorem continuous_cubic_scaling {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) (v : ℝ≥0∞)
    (htrack : ∀ s, a.M s = e.E s)
    (hdrift : ∀ s ∈ Set.Icc (t - a.τ) t,
      v * ENNReal.ofReal a.τ ≤ etvDist (e.E s) (e.E (s - a.τ))) :
    a.k * (v ^ 2 * (ENNReal.ofReal a.τ) ^ 3 / 2) ≤
      continuousActiveConsciousness a e t := by
  let τe : ℝ≥0∞ := ENNReal.ofReal a.τ
  let δ : ℝ≥0∞ := v * τe
  have hpoint : ∀ s ∈ Set.Icc (t - a.τ) t, δ ^ 2 / 2 ≤ continuousActiveWork a e s := by
    intro s hs
    have htv : δ ≤ etvDist (e.E s) (e.E (s - a.τ)) := hdrift s hs
    have hpin : (etvDist (e.E s) (e.E (s - a.τ))) ^ 2 ≤
        2 * klDiv (e.E s) (e.E (s - a.τ)) :=
      etvDist_sq_le_two_klDiv (e.E s) (e.E (s - a.τ))
    have hδ2 : δ ^ 2 ≤ 2 * klDiv (e.E s) (e.E (s - a.τ)) :=
      le_trans (ENNReal.pow_le_pow_left htv) hpin
    have hdiv : δ ^ 2 / 2 ≤ klDiv (e.E s) (e.E (s - a.τ)) := by
      rw [ENNReal.div_le_iff_le_mul (Or.inl (by norm_num : (2 : ℝ≥0∞) ≠ 0))
        (Or.inl (by norm_num : (2 : ℝ≥0∞) ≠ ∞))]
      rwa [mul_comm]
    rw [continuousActiveWork, continuous_tracker_divergenceReduction a e s htrack]
    exact hdiv
  have hInt : ∫⁻ s in Set.Icc (t - a.τ) t, δ ^ 2 / 2 ∂volume ≤
      ∫⁻ s in Set.Icc (t - a.τ) t, continuousActiveWork a e s ∂volume :=
    setLIntegral_mono' measurableSet_Icc hpoint
  have hconst : ∫⁻ _ in Set.Icc (t - a.τ) t, δ ^ 2 / 2 ∂volume =
      (δ ^ 2 / 2) * τe := by
    rw [setLIntegral_const, Real.volume_Icc]
    congr 1
    dsimp [τe]
    rw [sub_sub_cancel]
  calc a.k * (v ^ 2 * (ENNReal.ofReal a.τ) ^ 3 / 2)
      = a.k * ((δ ^ 2 / 2) * τe) := by
          dsimp [δ, τe]
          rw [ENNReal.div_eq_inv_mul, ENNReal.div_eq_inv_mul]
          ring_nf
    _ ≤ a.k * ∫⁻ s in Set.Icc (t - a.τ) t, continuousActiveWork a e s ∂volume := by
          rw [← hconst]
          gcongr
    _ = continuousActiveConsciousness a e t := rfl

end LagConsciousness
