/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Dynamics
public import Mathlib.MeasureTheory.Measure.TotalVariation.Basic
public import Mathlib.MeasureTheory.VectorMeasure.Variation.Basic
public import Mathlib.MeasureTheory.VectorMeasure.Operations
public import Mathlib.MeasureTheory.VectorMeasure.Decomposition.Jordan

/-!
# Zeno back-action: a causally lagged observer-effect coupling

This file formalizes Regime 1 of the simulation sweep:

`E_{t+1} = (1 - α) • T(E_t) + α • M(t - τ)`

with `α : ℝ≥0`, `α ≤ 1`, and `T` preserving probability measures.  The
coefficients are written as `ℝ≥0` scalars coerced to `ℝ≥0∞`, so no truncated
subtraction ever appears in a measure.

The causal indexing is explicit: the back-action at time `t` uses
`M(t - τ)`, the delayed model available before reconciling `E_t`.  For an
optimal tracker `M(s) = E(s)`, the coupling becomes
`E_{t+1} = (1 - α) • T(E_t) + α • E_{t-τ}`.

The main results are the `α = 1` boundary freeze for full history (the
full-history hypothesis forces `E_0 = ... = E_τ` through `ℕ`-truncated
subtraction), the after-lag period-`τ + 1` echo orbit, the convex
total-variation drift bound, and the zero-lag suppression theorem, which is an
**equality**.
-/

@[expose] public section

open MeasureTheory
open scoped ENNReal NNReal

namespace LagConsciousness

/-- The Zeno back-action step: a convex combination of the drifted environment
and the delayed model.  `α ≤ 1` is required for probability preservation, but
the definition itself makes sense for any `α : ℝ≥0`. -/
noncomputable def zenoStep {Ω : Type*} [MeasurableSpace Ω]
    (α : ℝ≥0) (μ ν : Measure Ω) : Measure Ω :=
  ((1 - α : ℝ≥0) : ℝ≥0∞) • μ + (α : ℝ≥0∞) • ν

/-- `T` preserves probability measures.  This is a typeclass so that the
probability instance for `T μ` is available automatically. -/
class PreservesProbability {Ω : Type*} [MeasurableSpace Ω]
    (T : Measure Ω → Measure Ω) : Prop where
  isProbability : ∀ μ, IsProbabilityMeasure μ → IsProbabilityMeasure (T μ)

instance instIsProbabilityMeasureMap {Ω : Type*} [MeasurableSpace Ω]
    (T : Measure Ω → Measure Ω) [PreservesProbability T] (μ : Measure Ω)
    [IsProbabilityMeasure μ] : IsProbabilityMeasure (T μ) :=
  PreservesProbability.isProbability μ inferInstance

/-- Full-history Zeno coupling, including the initial transient. -/
def IsZenoCoupled {Ω : Type*} [MeasurableSpace Ω] (α : ℝ≥0)
    (T : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) : Prop :=
  ∀ t, e.E (t + 1) = zenoStep α (T (e.E t)) (a.M (t - a.τ))

/-- Zeno coupling from a chosen time `t₀` onward. -/
def IsZenoCoupledFrom {Ω : Type*} [MeasurableSpace Ω] (α : ℝ≥0)
    (T : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t₀ : ℕ) : Prop :=
  ∀ t ≥ t₀, e.E (t + 1) = zenoStep α (T (e.E t)) (a.M (t - a.τ))

/-- Zeno coupling after the initial lag window. -/
def IsZenoCoupledAfterLag {Ω : Type*} [MeasurableSpace Ω] (α : ℝ≥0)
    (T : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) : Prop :=
  IsZenoCoupledFrom α T a e a.τ

/-- Convex combinations of probability measures are probability measures. -/
theorem zenoStep_isProbabilityMeasure {Ω : Type*} [MeasurableSpace Ω]
    (α : ℝ≥0) (hα : α ≤ 1) (μ ν : Measure Ω)
    [IsProbabilityMeasure μ] [IsProbabilityMeasure ν] :
    IsProbabilityMeasure (zenoStep α μ ν) := by
  constructor
  have h : (zenoStep α μ ν) Set.univ =
      ((1 - α : ℝ≥0) : ℝ≥0∞) + (α : ℝ≥0∞) := by
    simp [zenoStep, measure_univ]
  rw [h, ← ENNReal.coe_add, tsub_add_cancel_of_le hα, ENNReal.coe_one]

/-- At `α = 0` the Zeno step is the uncoupled drift `T(μ)`. -/
theorem zeno_alpha_zero {Ω : Type*} [MeasurableSpace Ω]
    (μ ν : Measure Ω) : zenoStep 0 μ ν = μ := by
  simp [zenoStep]

/-- At `α = 1` the Zeno step forgets the drift and returns the delayed model. -/
theorem zeno_alpha_one {Ω : Type*} [MeasurableSpace Ω]
    (μ ν : Measure Ω) : zenoStep 1 μ ν = ν := by
  simp [zenoStep]

/-- `zenoStep α μ ν` is the `ℝ≥0`-scalar convex combination used in the
total-variation estimates. -/
theorem zenoStep_eq_nnreal {Ω : Type*} [MeasurableSpace Ω]
    (α : ℝ≥0) (μ ν : Measure Ω) :
    zenoStep α μ ν = (1 - α) • μ + α • ν := by
  rw [zenoStep, Measure.coe_nnreal_smul, Measure.coe_nnreal_smul]

/-! ## Total-variation estimates -/

/-- Convexity of the total-variation distance in its first argument. -/
theorem etvDist_convex_combination {Ω : Type*} [MeasurableSpace Ω]
    (a b : ℝ≥0) (h : a + b = 1) (μ ν ρ : Measure Ω)
    [IsFiniteMeasure μ] [IsFiniteMeasure ν] [IsFiniteMeasure ρ] :
    etvDist (a • μ + b • ν) ρ ≤
      (a : ℝ≥0∞) * etvDist μ ρ + (b : ℝ≥0∞) * etvDist ν ρ := by
  have hdecomp : a • μ.toSignedMeasure + b • ν.toSignedMeasure - ρ.toSignedMeasure =
      a • (μ.toSignedMeasure - ρ.toSignedMeasure) +
        b • (ν.toSignedMeasure - ρ.toSignedMeasure) := by
    rw [smul_sub, smul_sub]
    have hR : ρ.toSignedMeasure = a • ρ.toSignedMeasure + b • ρ.toSignedMeasure := by
      rw [← add_smul, h, one_smul]
    conv_lhs => rw [hR]
    abel
  rw [etvDist_eq_etvDist_toSignedMeasure, etvDist_eq_etvDist_toSignedMeasure,
    etvDist_eq_etvDist_toSignedMeasure]
  rw [Measure.toSignedMeasure_add, Measure.toSignedMeasure_smul, Measure.toSignedMeasure_smul]
  rw [VectorMeasure.etvDist, VectorMeasure.etvDist, VectorMeasure.etvDist, hdecomp]
  calc
    (a • (μ.toSignedMeasure - ρ.toSignedMeasure) +
        b • (ν.toSignedMeasure - ρ.toSignedMeasure)).variation Set.univ
        ≤ (VectorMeasure.variation (a • (μ.toSignedMeasure - ρ.toSignedMeasure)) +
            VectorMeasure.variation (b • (ν.toSignedMeasure - ρ.toSignedMeasure))) Set.univ :=
          VectorMeasure.variation_add_le Set.univ
    _ = VectorMeasure.variation (a • (μ.toSignedMeasure - ρ.toSignedMeasure)) Set.univ +
          VectorMeasure.variation (b • (ν.toSignedMeasure - ρ.toSignedMeasure)) Set.univ := by
          rw [add_apply]
    _ = (a : ℝ≥0∞) * (μ.toSignedMeasure - ρ.toSignedMeasure).variation Set.univ +
          (b : ℝ≥0∞) * (ν.toSignedMeasure - ρ.toSignedMeasure).variation Set.univ := by
          rw [NNReal.smul_def, NNReal.smul_def,
            VectorMeasure.variation_smul, VectorMeasure.variation_smul]
          simp

/-- Exact zero-lag homogeneity: when the second convex component is `ρ` itself,
the `b`-term vanishes and the inequality is an equality. -/
theorem etvDist_smul_add_smul_self {Ω : Type*} [MeasurableSpace Ω]
    (a b : ℝ≥0) (h : a + b = 1) (μ ρ : Measure Ω)
    [IsFiniteMeasure μ] [IsFiniteMeasure ρ] :
    etvDist (a • μ + b • ρ) ρ = (a : ℝ≥0∞) * etvDist μ ρ := by
  have hdecomp : a • μ.toSignedMeasure + b • ρ.toSignedMeasure - ρ.toSignedMeasure =
      a • (μ.toSignedMeasure - ρ.toSignedMeasure) := by
    calc
      a • μ.toSignedMeasure + b • ρ.toSignedMeasure - ρ.toSignedMeasure =
          a • μ.toSignedMeasure + b • ρ.toSignedMeasure - (a + b) • ρ.toSignedMeasure := by
            rw [h, one_smul]
      _ = a • μ.toSignedMeasure + b • ρ.toSignedMeasure -
            (a • ρ.toSignedMeasure + b • ρ.toSignedMeasure) := by rw [add_smul]
      _ = a • μ.toSignedMeasure - a • ρ.toSignedMeasure := by abel
      _ = a • (μ.toSignedMeasure - ρ.toSignedMeasure) := by rw [smul_sub]
  rw [etvDist_eq_etvDist_toSignedMeasure, etvDist_eq_etvDist_toSignedMeasure]
  rw [Measure.toSignedMeasure_add, Measure.toSignedMeasure_smul, Measure.toSignedMeasure_smul]
  rw [VectorMeasure.etvDist, VectorMeasure.etvDist, hdecomp]
  rw [NNReal.smul_def, VectorMeasure.variation_smul]
  simp

/-- **Single-step convex drift control** for the Zeno coupling. -/
theorem zeno_etvDist_step_bound {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω) (t : ℕ)
    (α : ℝ≥0) (hα : α ≤ 1) [PreservesProbability T]
    (hcoup : e.E (t + 1) = zenoStep α (T (e.E t)) (a.M (t - a.τ))) :
    etvDist (e.E (t + 1)) (e.E t) ≤
      ((1 - α : ℝ≥0) : ℝ≥0∞) * etvDist (T (e.E t)) (e.E t) +
        (α : ℝ≥0∞) * etvDist (a.M (t - a.τ)) (e.E t) := by
  have hconv := etvDist_convex_combination (1 - α) α
    (tsub_add_cancel_of_le hα) (T (e.E t)) (a.M (t - a.τ)) (e.E t)
  rw [hcoup, zenoStep_eq_nnreal]
  exact hconv

/-- **Zero-lag Zeno suppression**, as an equality: for a lagged-zero optimal
tracker, the delayed-model component is `E_t` itself and drops out exactly. -/
theorem zeno_zero_lag_suppression {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω) (t : ℕ)
    (α : ℝ≥0) (hα : α ≤ 1) [PreservesProbability T]
    (hcoup : e.E (t + 1) = zenoStep α (T (e.E t)) (a.M (t - a.τ)))
    (hτ : a.τ = 0) (htrack : a.M t = e.E t) :
    etvDist (e.E (t + 1)) (e.E t) =
      ((1 - α : ℝ≥0) : ℝ≥0∞) * etvDist (T (e.E t)) (e.E t) := by
  rw [hcoup, zenoStep_eq_nnreal, hτ, Nat.sub_zero, htrack]
  exact etvDist_smul_add_smul_self (1 - α) α (tsub_add_cancel_of_le hα)
    (T (e.E t)) (e.E t)

/-! ## The `α = 1` boundary freeze and after-lag echo -/

/-- Full-history `α = 1` coupling forces a constant initial lag window.  For
`t ≤ τ`, the back-action reads `E_{t+1} = M (t - τ) = E_0` because `t - τ`
truncates to `0` in `ℕ`; hence `E_0 = E_1 = ... = E_τ`.  This is the boundary
condition behind `zeno_alpha_one_freeze`, and it is *not* implied by
`IsZenoCoupledAfterLag`. -/
theorem zeno_alpha_one_initial_constant {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω)
    (hcoup : IsZenoCoupled 1 T a e)
    (htrack : ∀ s, a.M s = e.E s) :
    ∀ t ≤ a.τ, e.E t = e.E 0 := by
  intro t ht
  induction t with
  | zero => rfl
  | succ n _ih =>
      have hc := hcoup n
      rw [zeno_alpha_one, htrack (n - a.τ)] at hc
      rw [hc, Nat.sub_eq_zero_of_le (by omega : n ≤ a.τ)]

/-- **Boundary freeze under full history.**  Given the constant initial segment
forced by `zeno_alpha_one_initial_constant`, full-history `α = 1` coupling with
an optimal tracker keeps the environment at `E_0`, so consciousness vanishes.
This is a boundary-condition collapse, not a generic dynamical freeze: after the
lag, a non-constant initial history echoes with period `τ + 1`
(`zeno_alpha_one_periodic`) and sustains positive consciousness at return times
(`zeno_alpha_one_echo_positive`).  The genuine fixed-point case is `τ = 0`
(`zeno_alpha_one_zero_lag`). -/
theorem zeno_alpha_one_freeze {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω)
    (hcoup : IsZenoCoupled 1 T a e)
    (htrack : ∀ s, a.M s = e.E s) :
    (∀ t, e.E t = e.E 0) ∧ (∀ t, activeConsciousness a e t = 0) := by
  have hE : ∀ t, e.E t = e.E 0 := by
    intro t
    induction t using Nat.strong_induction_on with
    | ind t ih =>
      cases t with
      | zero => rfl
      | succ n =>
        have hc := hcoup n
        rw [zeno_alpha_one, htrack (n - a.τ)] at hc
        rw [hc]
        exact ih (n - a.τ) (Nat.lt_succ_of_le (Nat.sub_le n a.τ))
  refine ⟨hE, fun t => ?_⟩
  exact static_world_active_vanishes a e t hE (fun s => by rw [htrack s, hE s])

/-- **Genuine zero-lag fixed point.**  At `τ = 0`, tail coupling is full
coupling but there is no truncated initial window: `E_{t+1} = E_t`, so the
collapse to `E_0` is a true fixed point rather than a `ℕ`-truncation artifact. -/
theorem zeno_alpha_one_zero_lag {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω)
    (hcoup : IsZenoCoupledAfterLag 1 T a e)
    (htrack : ∀ s, a.M s = e.E s) (hτ : a.τ = 0) :
    (∀ t, e.E t = e.E 0) ∧ (∀ t, activeConsciousness a e t = 0) := by
  exact zeno_alpha_one_freeze a e T
    (fun t => hcoup t (by simp [hτ])) htrack

/-- **Periodic echo orbit.**  After the lag, `α = 1` coupling with an optimal
tracker makes the environment periodic with period `τ + 1`. -/
theorem zeno_alpha_one_periodic {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω)
    (hcoup : IsZenoCoupledAfterLag 1 T a e)
    (htrack : ∀ s, a.M s = e.E s) :
    ∀ s, e.E (s + (a.τ + 1)) = e.E s := by
  intro s
  have hc := hcoup (s + a.τ) (by omega)
  rw [zeno_alpha_one, htrack (s + a.τ - a.τ), Nat.add_sub_cancel] at hc
  simpa [Nat.add_assoc] using hc

/-- **Self-sustaining lag loop.**  Under the periodic echo orbit, a non-constant
initial history sustains positive active consciousness at every return time
`τ + n(τ + 1)`, even though `T` has no effect at `α = 1`. -/
theorem zeno_alpha_one_echo_positive {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω)
    (hcoup : IsZenoCoupledAfterLag 1 T a e)
    (htrack : ∀ s, a.M s = e.E s)
    (_hτpos : 0 < a.τ)
    (hne : e.E a.τ ≠ e.E 0) :
    ∀ n : ℕ, 0 < activeConsciousness a e (a.τ + n * (a.τ + 1)) := by
  have hper := zeno_alpha_one_periodic a e T hcoup htrack
  have hper_mul : ∀ s n : ℕ, e.E (s + n * (a.τ + 1)) = e.E s := by
    intro s n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Nat.succ_mul, ← Nat.add_assoc, hper, ih]
  intro n
  have hdrift : e.E (a.τ + n * (a.τ + 1)) ≠
      e.E ((a.τ + n * (a.τ + 1)) - a.τ) := by
    have hsub : (a.τ + n * (a.τ + 1)) - a.τ = n * (a.τ + 1) := by omega
    have hE0 : e.E (n * (a.τ + 1)) = e.E 0 := by
      simpa using hper_mul 0 n
    rw [hper_mul a.τ n, hsub, hE0]
    exact hne
  exact active_tracker_positive a e _ htrack hdrift

/-! ## Back-action is not consciousness -/

/-- Even a frozen rock that actively perturbs the environment through a Zeno
coupling has zero active consciousness: `C` measures reconciliation work, not
the physical fact of back-action. -/
theorem coupled_rock_still_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (T : Measure Ω → Measure Ω) (t : ℕ)
    (α : ℝ≥0) (_hα_pos : 0 < α)
    (_hcoup : e.E (t + 1) = zenoStep α (T (e.E t)) (a.M (t - a.τ)))
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂)
    (_hback : T (e.E t) ≠ a.M 0 → e.E (t + 1) ≠ T (e.E t)) :
    activeConsciousness a e t = 0 :=
  rock_has_zero_consciousness a e t hfrozen

end LagConsciousness
