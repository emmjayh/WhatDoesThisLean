/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import Mathlib.InformationTheory.KullbackLeibler.Basic
public import Mathlib.Order.Interval.Finset.Nat

/-!
# Delayed predictive models and the raw epistemic gap

This file sets up the basic objects of the Lag-as-Consciousness formalization:

* `Agent Ω` is an agent with a time-indexed predictive model `M : ℕ → Measure Ω`,
  a processing lag `τ : ℕ`, and a thermodynamic scale `k : ℝ≥0∞`.
* `Environment Ω` is reality, a time-indexed family of probability measures.
* `epistemicGap a e t` is Mathlib's Kullback-Leibler divergence
  `klDiv (E t) (M (t - τ))` between reality and the delayed model.
* `rawDivergenceWindow a e t` integrates the gap over the specious present
  `[t - τ, t]`.

The results here are the baseline sanity checks: nonnegativity, zero-lag
collapse, vanishing in a static converged world, and positivity under mismatch
or causal drift.  The Rock Problem is solved in `Dynamics.lean`.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-- An agent with a delayed predictive model of the environment.

`M t` is the agent's predictive distribution at time `t`, `τ` is the irreducible
processing lag, and `k` is the thermodynamic scaling constant converting
information (nats) into consciousness/work units. -/
structure Agent (Ω : Type*) [MeasurableSpace Ω] where
  M : ℕ → Measure Ω
  isProb : ∀ t, IsProbabilityMeasure (M t)
  τ : ℕ
  k : ℝ≥0∞
  k_pos : 0 < k

/-- External reality as a time-indexed family of probability measures. -/
structure Environment (Ω : Type*) [MeasurableSpace Ω] where
  E : ℕ → Measure Ω
  isProb : ∀ t, IsProbabilityMeasure (E t)

instance instIsProbabilityMeasureAgentM {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (t : ℕ) : IsProbabilityMeasure (a.M t) := a.isProb t

instance instIsProbabilityMeasureEnvironmentE {Ω : Type*} [MeasurableSpace Ω]
    (e : Environment Ω) (t : ℕ) : IsProbabilityMeasure (e.E t) := e.isProb t

/-- Instantaneous epistemic gap between reality at `t` and the agent's delayed model. -/
noncomputable def epistemicGap {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  klDiv (e.E t) (a.M (t - a.τ))

/-- Baseline (raw) divergence integrated over the specious present `[t - τ, t]`. -/
noncomputable def rawDivergenceWindow {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, epistemicGap a e s

theorem rawDivergence_nonneg {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    0 ≤ rawDivergenceWindow a e t :=
  zero_le

theorem zero_lag_collapse {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hτ : a.τ = 0) (hsync : a.M t = e.E t) :
    rawDivergenceWindow a e t = 0 := by
  simp [rawDivergenceWindow, epistemicGap, hτ, hsync]

theorem static_world_vanishes {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hstat : ∀ s, e.E s = e.E 0) (hconv : ∀ s, a.M s = e.E 0) :
    rawDivergenceWindow a e t = 0 := by
  simp [rawDivergenceWindow, epistemicGap, hstat, hconv]

theorem mismatch_implies_positive {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t s : ℕ)
    (hs : s ∈ Finset.Icc (t - a.τ) t)
    (hne : e.E s ≠ a.M (s - a.τ)) :
    0 < rawDivergenceWindow a e t := by
  unfold rawDivergenceWindow
  apply ENNReal.mul_pos a.k_pos.ne'
  intro hsum
  have hzero : epistemicGap a e s = 0 := by
    have hle : epistemicGap a e s ≤
        ∑ x ∈ Finset.Icc (t - a.τ) t, epistemicGap a e x :=
      Finset.single_le_sum (f := epistemicGap a e) (fun _ _ => zero_le) hs
    rw [hsum] at hle
    exact le_antisymm hle zero_le
  rw [epistemicGap, klDiv_eq_zero_iff] at hzero
  exact hne hzero

theorem causal_drift_implies_positive {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (htrack : ∀ s, a.M s = e.E s)
    (hdrift : e.E t ≠ e.E (t - a.τ)) :
    0 < rawDivergenceWindow a e t := by
  apply mismatch_implies_positive a e t t
  · exact Finset.right_mem_Icc.mpr (Nat.sub_le t a.τ)
  · rw [htrack]
    exact hdrift

end LagConsciousness
