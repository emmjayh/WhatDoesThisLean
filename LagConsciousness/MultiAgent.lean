/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Coupled

/-!
# Two-agent coupling: shared reality and the mutual echo chamber

This file formalizes the two regimes explored in `simulation/multi_agent_sim.py`.

## Shared environment

```
E_{t+1} = (1 - α_A - α_B) • T(E_t) + α_A • M^A(t - τ_A) + α_B • M^B(t - τ_B)
```

with `α_A + α_B ≤ 1`.  The causal indexing uses each agent's delayed model.

## Mutual echo chamber

After the initial lag window,

```
E^A_{t+1} = M^B(t - τ_B),    E^B_{t+1} = M^A(t - τ_A).
```

For optimal trackers this has *a* period `τ_A + τ_B + 2` (the simulation detects
it for every tested pair; the theorem does not assert minimality), while a
constant common initial state collapses to a fixed point.  The period theorem is
restricted to `s ≥ t₀` so asymmetric lags do not unwind into the uncoupled
initial history.
-/

@[expose] public section

open MeasureTheory InformationTheory Set
open scoped ENNReal NNReal

namespace LagConsciousness

/-! ## Three-component total-variation estimates -/

set_option maxHeartbeats 4000000 in
-- The three-component signed-measure decomposition is elaboration-heavy.
/-- Convexity of `etvDist` in its first argument for three components. -/
theorem etvDist_convex_combination_three {Ω : Type*} [MeasurableSpace Ω]
    (a b c : ℝ≥0) (h : a + b + c = 1) (μ ν ρ σ : Measure Ω)
    [IsFiniteMeasure μ] [IsFiniteMeasure ν] [IsFiniteMeasure ρ] [IsFiniteMeasure σ] :
    etvDist (a • μ + b • ν + c • ρ) σ ≤
      (a : ℝ≥0∞) * etvDist μ σ + (b : ℝ≥0∞) * etvDist ν σ +
        (c : ℝ≥0∞) * etvDist ρ σ := by
  have hdecomp :
      a • μ.toSignedMeasure + b • ν.toSignedMeasure + c • ρ.toSignedMeasure -
          σ.toSignedMeasure =
        a • (μ.toSignedMeasure - σ.toSignedMeasure) +
          b • (ν.toSignedMeasure - σ.toSignedMeasure) +
          c • (ρ.toSignedMeasure - σ.toSignedMeasure) := by
    rw [smul_sub, smul_sub, smul_sub]
    have hS : σ.toSignedMeasure =
        a • σ.toSignedMeasure + b • σ.toSignedMeasure + c • σ.toSignedMeasure := by
      rw [← add_smul, ← add_smul, h, one_smul]
    conv_lhs => rw [hS]
    abel
  rw [etvDist_eq_etvDist_toSignedMeasure, etvDist_eq_etvDist_toSignedMeasure,
    etvDist_eq_etvDist_toSignedMeasure, etvDist_eq_etvDist_toSignedMeasure]
  rw [Measure.toSignedMeasure_add, Measure.toSignedMeasure_add,
    Measure.toSignedMeasure_smul, Measure.toSignedMeasure_smul,
    Measure.toSignedMeasure_smul]
  rw [VectorMeasure.etvDist, VectorMeasure.etvDist, VectorMeasure.etvDist,
    VectorMeasure.etvDist, hdecomp]
  calc
    (a • (μ.toSignedMeasure - σ.toSignedMeasure) +
        b • (ν.toSignedMeasure - σ.toSignedMeasure) +
        c • (ρ.toSignedMeasure - σ.toSignedMeasure)).variation Set.univ
        ≤ (VectorMeasure.variation
              (a • (μ.toSignedMeasure - σ.toSignedMeasure) +
                b • (ν.toSignedMeasure - σ.toSignedMeasure)) +
            VectorMeasure.variation
              (c • (ρ.toSignedMeasure - σ.toSignedMeasure))) Set.univ :=
          VectorMeasure.variation_add_le Set.univ
    _ = VectorMeasure.variation
          (a • (μ.toSignedMeasure - σ.toSignedMeasure) +
            b • (ν.toSignedMeasure - σ.toSignedMeasure)) Set.univ +
          VectorMeasure.variation
            (c • (ρ.toSignedMeasure - σ.toSignedMeasure)) Set.univ := by
          rw [add_apply]
    _ ≤ (VectorMeasure.variation (a • (μ.toSignedMeasure - σ.toSignedMeasure)) +
          VectorMeasure.variation (b • (ν.toSignedMeasure - σ.toSignedMeasure))) Set.univ +
          VectorMeasure.variation (c • (ρ.toSignedMeasure - σ.toSignedMeasure)) Set.univ := by
          have hv := VectorMeasure.variation_add_le
            (μ := a • (μ.toSignedMeasure - σ.toSignedMeasure))
            (ν := b • (ν.toSignedMeasure - σ.toSignedMeasure)) Set.univ
          exact add_le_add hv le_rfl
    _ = VectorMeasure.variation (a • (μ.toSignedMeasure - σ.toSignedMeasure)) Set.univ +
          VectorMeasure.variation (b • (ν.toSignedMeasure - σ.toSignedMeasure)) Set.univ +
          VectorMeasure.variation (c • (ρ.toSignedMeasure - σ.toSignedMeasure)) Set.univ := by
          rw [add_apply]
    _ = (a : ℝ≥0∞) * (μ.toSignedMeasure - σ.toSignedMeasure).variation Set.univ +
          (b : ℝ≥0∞) * (ν.toSignedMeasure - σ.toSignedMeasure).variation Set.univ +
          (c : ℝ≥0∞) * (ρ.toSignedMeasure - σ.toSignedMeasure).variation Set.univ := by
          simp only [NNReal.smul_def, VectorMeasure.variation_smul]
          simp

/-- Exact three-component collapse: when the last two components are the
reference measure `ρ` itself, they vanish and the inequality is an equality. -/
theorem etvDist_three_smul_add_self {Ω : Type*} [MeasurableSpace Ω]
    (a b c : ℝ≥0) (h : a + b + c = 1) (μ ρ : Measure Ω)
    [IsFiniteMeasure μ] [IsFiniteMeasure ρ] :
    etvDist (a • μ + b • ρ + c • ρ) ρ = (a : ℝ≥0∞) * etvDist μ ρ := by
  have hdecomp : a • μ.toSignedMeasure + b • ρ.toSignedMeasure +
        c • ρ.toSignedMeasure - ρ.toSignedMeasure =
      a • (μ.toSignedMeasure - ρ.toSignedMeasure) := by
    calc
      a • μ.toSignedMeasure + b • ρ.toSignedMeasure + c • ρ.toSignedMeasure -
          ρ.toSignedMeasure =
          a • μ.toSignedMeasure + b • ρ.toSignedMeasure + c • ρ.toSignedMeasure -
            (a + b + c) • ρ.toSignedMeasure := by rw [h, one_smul]
      _ = a • μ.toSignedMeasure + b • ρ.toSignedMeasure + c • ρ.toSignedMeasure -
            (a • ρ.toSignedMeasure + b • ρ.toSignedMeasure +
              c • ρ.toSignedMeasure) := by rw [add_smul, add_smul]
      _ = a • μ.toSignedMeasure - a • ρ.toSignedMeasure := by abel
      _ = a • (μ.toSignedMeasure - ρ.toSignedMeasure) := by rw [smul_sub]
  rw [etvDist_eq_etvDist_toSignedMeasure, etvDist_eq_etvDist_toSignedMeasure]
  rw [Measure.toSignedMeasure_add, Measure.toSignedMeasure_add,
    Measure.toSignedMeasure_smul, Measure.toSignedMeasure_smul,
    Measure.toSignedMeasure_smul]
  rw [VectorMeasure.etvDist, VectorMeasure.etvDist, hdecomp]
  rw [NNReal.smul_def, VectorMeasure.variation_smul]
  simp

/-! ## Shared-environment Zeno coupling -/

/-- Three-way convex combination used by the shared-environment Zeno rule. -/
noncomputable def twoAgentZenoStep {Ω : Type*} [MeasurableSpace Ω]
    (αA αB : ℝ≥0) (μT μA μB : Measure Ω) : Measure Ω :=
  ((1 - (αA + αB) : ℝ≥0) : ℝ≥0∞) • μT + (αA : ℝ≥0∞) • μA +
    (αB : ℝ≥0∞) • μB

/-- Shared-environment Zeno coupling from time `t₀`, including the convexity
constraint `α_A + α_B ≤ 1`. -/
def IsTwoAgentZenoCoupledFrom {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω) : Prop :=
  αA + αB ≤ 1 ∧
    ∀ t ≥ t₀,
      e.E (t + 1) = twoAgentZenoStep αA αB (T (e.E t))
        (a.M (t - a.τ)) (b.M (t - b.τ))

/-- Full-history shared-environment coupling. -/
def IsTwoAgentZenoCoupled {Ω : Type*} [MeasurableSpace Ω]
    (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω) : Prop :=
  IsTwoAgentZenoCoupledFrom 0 αA αB T a b e

/-- Shared-environment coupling after the initial lag window. -/
def IsTwoAgentZenoCoupledAfterLag {Ω : Type*} [MeasurableSpace Ω]
    (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω) : Prop :=
  IsTwoAgentZenoCoupledFrom (max a.τ b.τ) αA αB T a b e

/-- Convex combinations of three probability measures are probability measures. -/
theorem twoAgentZenoStep_isProbabilityMeasure {Ω : Type*} [MeasurableSpace Ω]
    (αA αB : ℝ≥0) (hα : αA + αB ≤ 1) (μT μA μB : Measure Ω)
    [IsProbabilityMeasure μT] [IsProbabilityMeasure μA] [IsProbabilityMeasure μB] :
    IsProbabilityMeasure (twoAgentZenoStep αA αB μT μA μB) := by
  constructor
  have h : (twoAgentZenoStep αA αB μT μA μB) Set.univ =
      ((1 - (αA + αB) : ℝ≥0) : ℝ≥0∞) + (αA : ℝ≥0∞) + (αB : ℝ≥0∞) := by
    simp [twoAgentZenoStep, measure_univ]
  have hcoeff : ((1 - (αA + αB) : ℝ≥0) : ℝ≥0∞) + (αA : ℝ≥0∞) +
      (αB : ℝ≥0∞) = 1 := by
    rw [← ENNReal.coe_add, ← ENNReal.coe_add]
    congr 1
    calc
      (1 - (αA + αB) : ℝ≥0) + αA + αB = (1 - (αA + αB)) + (αA + αB) := by ring
      _ = 1 := tsub_add_cancel_of_le hα
  rw [h, hcoeff]

/-- Setting `α_B = 0` recovers the single-agent Zeno step. -/
theorem twoAgentZenoStep_alphaB_zero {Ω : Type*} [MeasurableSpace Ω]
    (αA : ℝ≥0) (μT μA μB : Measure Ω) :
    twoAgentZenoStep αA 0 μT μA μB = zenoStep αA μT μA := by
  simp [twoAgentZenoStep, zenoStep]

/-- With both couplings zero the step is the uncoupled drift. -/
theorem twoAgentZenoStep_both_zero {Ω : Type*} [MeasurableSpace Ω]
    (μT μA μB : Measure Ω) : twoAgentZenoStep 0 0 μT μA μB = μT := by
  simp [twoAgentZenoStep]

/-- Single-step convex total-variation bound for the shared-environment coupling. -/
theorem twoAgent_zeno_etvDist_step_bound {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω) [PreservesProbability T]
    (h : IsTwoAgentZenoCoupledFrom t₀ αA αB T a b e)
    (t : ℕ) (ht : t ≥ t₀) :
    etvDist (e.E (t + 1)) (e.E t) ≤
      ((1 - (αA + αB) : ℝ≥0) : ℝ≥0∞) * etvDist (T (e.E t)) (e.E t) +
        (αA : ℝ≥0∞) * etvDist (a.M (t - a.τ)) (e.E t) +
        (αB : ℝ≥0∞) * etvDist (b.M (t - b.τ)) (e.E t) := by
  have hα := h.1
  have hcoup := h.2 t ht
  have hcoeff : (1 - (αA + αB) : ℝ≥0) + αA + αB = 1 := by
    calc
      (1 - (αA + αB) : ℝ≥0) + αA + αB = (1 - (αA + αB)) + (αA + αB) := by ring
      _ = 1 := tsub_add_cancel_of_le hα
  have hconv := etvDist_convex_combination_three
    (1 - (αA + αB)) αA αB hcoeff
    (T (e.E t)) (a.M (t - a.τ)) (b.M (t - b.τ)) (e.E t)
  rw [hcoup]
  simpa only [twoAgentZenoStep, Measure.coe_nnreal_smul] using hconv

/-- With a zero-lag fast tracker, the `α_A` term vanishes. -/
theorem twoAgent_fast_anchor_bound {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω) [PreservesProbability T]
    (h : IsTwoAgentZenoCoupledFrom t₀ αA αB T a b e)
    (t : ℕ) (ht : t ≥ t₀) (hτ : a.τ = 0) (htrack : a.M t = e.E t) :
    etvDist (e.E (t + 1)) (e.E t) ≤
      ((1 - (αA + αB) : ℝ≥0) : ℝ≥0∞) * etvDist (T (e.E t)) (e.E t) +
        (αB : ℝ≥0∞) * etvDist (b.M (t - b.τ)) (e.E t) := by
  have hstep := twoAgent_zeno_etvDist_step_bound t₀ αA αB T a b e h t ht
  rw [hτ, Nat.sub_zero, htrack] at hstep
  simpa using hstep

/-- With both zero-lag trackers, the coupling is an exact equality. -/
theorem twoAgent_both_zero_lag_suppression {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω) [PreservesProbability T]
    (h : IsTwoAgentZenoCoupledFrom t₀ αA αB T a b e)
    (t : ℕ) (ht : t ≥ t₀) (hτA : a.τ = 0) (hτB : b.τ = 0)
    (htrackA : a.M t = e.E t) (htrackB : b.M t = e.E t) :
    etvDist (e.E (t + 1)) (e.E t) =
      ((1 - (αA + αB) : ℝ≥0) : ℝ≥0∞) * etvDist (T (e.E t)) (e.E t) := by
  have hα := h.1
  have hcoup := h.2 t ht
  have hcoeff : (1 - (αA + αB) : ℝ≥0) + αA + αB = 1 := by
    calc
      (1 - (αA + αB) : ℝ≥0) + αA + αB = (1 - (αA + αB)) + (αA + αB) := by ring
      _ = 1 := tsub_add_cancel_of_le hα
  rw [hcoup]
  rw [twoAgentZenoStep, Measure.coe_nnreal_smul, Measure.coe_nnreal_smul,
    Measure.coe_nnreal_smul]
  simp only [hτA, hτB, Nat.sub_zero, htrackA, htrackB]
  exact etvDist_three_smul_add_self (1 - (αA + αB)) αA αB hcoeff
    (T (e.E t)) (e.E t)

/-- A frozen Agent B still has zero active consciousness while pulling on the
shared environment. -/
theorem twoAgent_coupled_rock_still_zero {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (αA αB : ℝ≥0) (T : Measure Ω → Measure Ω)
    (a b : Agent Ω) (e : Environment Ω)
    (_h : IsTwoAgentZenoCoupledFrom t₀ αA αB T a b e)
    (_hαB : 0 < αB)
    (hfrozen : ∀ s₁ s₂, b.M s₁ = b.M s₂)
    (t : ℕ) :
    activeConsciousness b e t = 0 :=
  rock_has_zero_consciousness b e t hfrozen

/-! ## Mutual echo chamber -/

/-- Mutual echo coupling from time `t₀`. -/
def IsMutualEchoFrom {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (a b : Agent Ω) (eA eB : Environment Ω) : Prop :=
  ∀ t ≥ t₀,
    eA.E (t + 1) = b.M (t - b.τ) ∧ eB.E (t + 1) = a.M (t - a.τ)

/-- Mutual echo after the initial lag window. -/
def IsMutualEchoAfterLag {Ω : Type*} [MeasurableSpace Ω]
    (a b : Agent Ω) (eA eB : Environment Ω) : Prop :=
  IsMutualEchoFrom (max a.τ b.τ) a b eA eB

/-- **Common-init freeze.**  Mutual echo from `t = 0` with a common initial
state and optimal trackers collapses both worlds to that state, and both
consciousness values vanish.  The common initial state is necessary: without
it, zero lags can swap with period two. -/
theorem mutual_echo_common_init_freeze {Ω : Type*} [MeasurableSpace Ω]
    (a b : Agent Ω) (eA eB : Environment Ω)
    (h : IsMutualEchoFrom 0 a b eA eB)
    (htrackA : ∀ s, a.M s = eA.E s)
    (htrackB : ∀ s, b.M s = eB.E s)
    (hinit : eA.E 0 = eB.E 0) :
    (∀ t, eA.E t = eA.E 0 ∧ eB.E t = eA.E 0) ∧
      (∀ t, activeConsciousness a eA t = 0 ∧ activeConsciousness b eB t = 0) := by
  have hE : ∀ t, eA.E t = eA.E 0 ∧ eB.E t = eA.E 0 := by
    intro t
    induction t using Nat.strong_induction_on with
    | ind t ih =>
      rcases t with _ | n
      · exact ⟨rfl, hinit.symm⟩
      · have hc := h n (Nat.zero_le n)
        constructor
        · rw [hc.1, htrackB (n - b.τ)]
          exact (ih (n - b.τ) (Nat.lt_succ_of_le (Nat.sub_le n b.τ))).2
        · rw [hc.2, htrackA (n - a.τ)]
          exact (ih (n - a.τ) (Nat.lt_succ_of_le (Nat.sub_le n a.τ))).1
  refine ⟨hE, fun t => ?_⟩
  constructor
  · exact static_world_active_vanishes a eA t (fun s => (hE s).1)
      (fun s => by rw [htrackA s, (hE s).1])
  · have hE_B : ∀ s, eB.E s = eB.E 0 := fun s => by
      rw [(hE s).2, hinit]
    exact static_world_active_vanishes b eB t hE_B
      (fun s => by rw [htrackB s, hE_B s])

/-- **Echo period.**  Mutual echo from `t₀` has period `τ_A + τ_B + 2` for all
`s ≥ t₀`, for optimal trackers.  Restricting to `s ≥ t₀` prevents asymmetric
lags from unwinding into the uncoupled initial history.  This proves that
`τ_A + τ_B + 2` is *a* period, not that it is the minimal period: constant
initial histories have minimal period `1`, and symmetric histories can have
proper divisors.  A minimal-period claim would need a non-degeneracy hypothesis. -/
theorem mutual_echo_period {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (a b : Agent Ω) (eA eB : Environment Ω)
    (h : IsMutualEchoFrom t₀ a b eA eB)
    (htrackA : ∀ s, a.M s = eA.E s)
    (htrackB : ∀ s, b.M s = eB.E s) :
    ∀ s ≥ t₀,
      eA.E (s + (a.τ + b.τ + 2)) = eA.E s ∧
        eB.E (s + (a.τ + b.τ + 2)) = eB.E s := by
  intro s hs
  have hA := (h (s + a.τ + b.τ + 1) (by omega)).1
  have hB := (h (s + a.τ) (by omega)).2
  have hA' := (h (s + b.τ) (by omega)).1
  have hB' := (h (s + a.τ + b.τ + 1) (by omega)).2
  constructor
  · calc
      eA.E (s + (a.τ + b.τ + 2))
          = b.M ((s + a.τ + b.τ + 1) - b.τ) := by
            simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hA
      _ = b.M (s + a.τ + 1) := by rw [show s + a.τ + b.τ + 1 - b.τ = s + a.τ + 1 by omega]
      _ = eB.E (s + a.τ + 1) := by rw [htrackB]
      _ = a.M ((s + a.τ) - a.τ) := hB
      _ = a.M s := by rw [show s + a.τ - a.τ = s by omega]
      _ = eA.E s := htrackA s
  · calc
      eB.E (s + (a.τ + b.τ + 2))
          = a.M ((s + a.τ + b.τ + 1) - a.τ) := by
            simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using hB'
      _ = a.M (s + b.τ + 1) := by rw [show s + a.τ + b.τ + 1 - a.τ = s + b.τ + 1 by omega]
      _ = eA.E (s + b.τ + 1) := by rw [htrackA]
      _ = b.M ((s + b.τ) - b.τ) := hA'
      _ = b.M s := by rw [show s + b.τ - b.τ = s by omega]
      _ = eB.E s := htrackB s

/-- Iterating the echo period. -/
private lemma mutual_echo_period_iterate {Ω : Type*} [MeasurableSpace Ω]
    (t₀ : ℕ) (a b : Agent Ω) (eA eB : Environment Ω)
    (h : IsMutualEchoFrom t₀ a b eA eB)
    (htrackA : ∀ s, a.M s = eA.E s)
    (htrackB : ∀ s, b.M s = eB.E s)
    (n : ℕ) (s : ℕ) (hs : s ≥ t₀) :
    eA.E (s + n * (a.τ + b.τ + 2)) = eA.E s ∧
      eB.E (s + n * (a.τ + b.τ + 2)) = eB.E s := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hs' : s + n * (a.τ + b.τ + 2) ≥ t₀ := by omega
    have hp := mutual_echo_period t₀ a b eA eB h htrackA htrackB
      (s + n * (a.τ + b.τ + 2)) hs'
    constructor
    · calc
        eA.E (s + (n + 1) * (a.τ + b.τ + 2))
            = eA.E ((s + n * (a.τ + b.τ + 2)) + (a.τ + b.τ + 2)) := by
              congr 1
              ring
        _ = eA.E (s + n * (a.τ + b.τ + 2)) := hp.1
        _ = eA.E s := ih.1
    · calc
        eB.E (s + (n + 1) * (a.τ + b.τ + 2))
            = eB.E ((s + n * (a.τ + b.τ + 2)) + (a.τ + b.τ + 2)) := by
              congr 1
              ring
        _ = eB.E (s + n * (a.τ + b.τ + 2)) := hp.2
        _ = eB.E s := ih.2

/-- **Echo sustains consciousness (Agent A).**  If Agent A has a non-constant
lagged history at some `t₁ ≥ t₀ + τ_A`, the echo orbit keeps its active
consciousness strictly positive at every return time. -/
theorem mutual_echo_sustains_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (t₀ t₁ : ℕ) (a b : Agent Ω) (eA eB : Environment Ω)
    (h : IsMutualEchoFrom t₀ a b eA eB)
    (htrackA : ∀ s, a.M s = eA.E s)
    (htrackB : ∀ s, b.M s = eB.E s)
    (ht₁ : t₁ ≥ t₀ + a.τ)
    (hne : eA.E t₁ ≠ eA.E (t₁ - a.τ)) :
    ∀ n : ℕ, 0 < activeConsciousness a eA (t₁ + n * (a.τ + b.τ + 2)) := by
  intro n
  have hP : (t₁ + n * (a.τ + b.τ + 2)) - a.τ =
      (t₁ - a.τ) + n * (a.τ + b.τ + 2) := by omega
  have hper_t₁ := mutual_echo_period_iterate t₀ a b eA eB h htrackA htrackB
    n t₁ (by omega)
  have hper_prev := mutual_echo_period_iterate t₀ a b eA eB h htrackA htrackB
    n (t₁ - a.τ) (by omega)
  have hdrift : eA.E (t₁ + n * (a.τ + b.τ + 2)) ≠
      eA.E ((t₁ + n * (a.τ + b.τ + 2)) - a.τ) := by
    rw [hP, hper_t₁.1, hper_prev.1]
    exact hne
  exact active_tracker_positive a eA _ htrackA hdrift

/-- **Echo sustains consciousness (Agent B).**  Symmetric version. -/
theorem mutual_echo_sustains_consciousness_B {Ω : Type*} [MeasurableSpace Ω]
    (t₀ t₁ : ℕ) (a b : Agent Ω) (eA eB : Environment Ω)
    (h : IsMutualEchoFrom t₀ a b eA eB)
    (htrackA : ∀ s, a.M s = eA.E s)
    (htrackB : ∀ s, b.M s = eB.E s)
    (ht₁ : t₁ ≥ t₀ + b.τ)
    (hne : eB.E t₁ ≠ eB.E (t₁ - b.τ)) :
    ∀ n : ℕ, 0 < activeConsciousness b eB (t₁ + n * (a.τ + b.τ + 2)) := by
  intro n
  have hP : (t₁ + n * (a.τ + b.τ + 2)) - b.τ =
      (t₁ - b.τ) + n * (a.τ + b.τ + 2) := by omega
  have hper_t₁ := mutual_echo_period_iterate t₀ a b eA eB h htrackA htrackB
    n t₁ (by omega)
  have hper_prev := mutual_echo_period_iterate t₀ a b eA eB h htrackA htrackB
    n (t₁ - b.τ) (by omega)
  have hdrift : eB.E (t₁ + n * (a.τ + b.τ + 2)) ≠
      eB.E ((t₁ + n * (a.τ + b.τ + 2)) - b.τ) := by
    rw [hP, hper_t₁.2, hper_prev.2]
    exact hne
  exact active_tracker_positive b eB _ htrackB hdrift

end LagConsciousness
