/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Dynamics

/-!
# An interim cap functional (superseded by `Anchored.lean`)

`Adversarial.lean` shows that the original self-referenced drop
`klDiv (E s) (M (s - τ)) - klDiv (E s) (M s)` is vulnerable to a
**sabotage reset**: an agent can deliberately hold a terrible model `Mbad` at
`s - 1`, reset to reality at `s`, and bank the full gap `klDiv (E s) Mbad`.

This file defines an interim v2 work functional with two surgical changes:

1. **Exogenous baseline + path churn.**  Improvement is measured relative to a
   fixed prior `π` (the uninformed/static model), and the information cost of
   the model update `klDiv (M s) (M (s - 1))` is subtracted.  Deliberately
   wrecking the model therefore costs more than the reset can recover.
2. **Residual-error cap + bounded reward.**  An update only counts if the
   post-update model beats a residual-error cap `κ`, and the reward per step is
   capped by `κ`.  A sluggish EMA cannot produce an unbounded single-step drop.

The update is also gated by `M s ≠ M (s - 1)` and `τ > 0`, preserving the
frozen-rock and zero-lag vanishing invariants.

The key bounded-sabotage result is `v2_sabotage_cannot_reach_any_bound`: every
agent's v2 consciousness is bounded by `k * κ * (τ + 1)`, independent of how bad
a model it held one step earlier.  The old attack's "reach any bound below
`klDiv (E t) Mbad`" is therefore impossible.

**Static-world twitch (why this variant is not final).**  In a static world
`E s = E 0`, take a prior `π` far from `E 0` and let `M s` oscillate by a tiny
`δ` around `E 0`.  Then `M s ≠ M (s - 1)`, the post-update error is `O(δ²) ≤ κ`,
and the churn is also `O(δ²)`, so `v2Work` is close to the full cap `κ` on every
step even though the world does not move and the model predicts nothing.
Consequently `v2_static_world_vanishes` needs the converged-model hypothesis
`∀ s, M s = E 0`; it is not an unconditional static-world theorem.  The final
reality-anchored functional closes this exploit unconditionally
(`anchored_static_world_zero` in `Anchored.lean`), because its `min` contains the
zero reality-vs-itself term `klDiv (E s) (E (s - τ))` when `E` is constant.
This file is retained as a documented intermediate design, not as the
recommended definition.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-- Improvement of the post-update model over a fixed exogenous prior `π`. -/
noncomputable def v2Improvement {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (s : ℕ) : ℝ≥0∞ :=
  klDiv (e.E s) π - klDiv (e.E s) (a.M s)

/-- Information cost of moving the model from `M (s - 1)` to `M s`. -/
noncomputable def v2Churn {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (s : ℕ) : ℝ≥0∞ :=
  klDiv (a.M s) (a.M (s - 1))

/-- v2 instantaneous work.  The update is gated by a nonzero lag, an actual model
change, and a residual-error cap; the reward is the prior-relative improvement,
capped by `κ` and reduced by the model-churn cost. -/
noncomputable def v2Work {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (s : ℕ) : ℝ≥0∞ := by
  classical
  exact
    if a.τ = 0 ∨ a.M s = a.M (s - 1) ∨ ¬ (klDiv (e.E s) (a.M s) ≤ κ) then
      0
    else
      min (v2Improvement a e π s) κ - v2Churn a s

/-- v2 active consciousness over the specious present. -/
noncomputable def v2ActiveConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, v2Work a e π κ s

theorem v2ActiveConsciousness_nonneg {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t : ℕ) :
    0 ≤ v2ActiveConsciousness a e π κ t :=
  zero_le

/-- Each v2 step is capped by `κ`: no unbounded single-step drop survives. -/
theorem v2Work_le_cap {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (s : ℕ) :
    v2Work a e π κ s ≤ κ := by
  unfold v2Work
  split_ifs with h
  · exact zero_le
  · exact le_trans tsub_le_self (min_le_right _ _)

/-- The whole v2 window is bounded by `k * κ * (τ + 1)`, independent of the
prior, the environment, or any deliberately bad model. -/
theorem v2ActiveConsciousness_le_cap {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t : ℕ) :
    v2ActiveConsciousness a e π κ t ≤ a.k * (κ * ((a.τ + 1 : ℕ) : ℝ≥0∞)) := by
  unfold v2ActiveConsciousness
  gcongr
  calc
    ∑ s ∈ Finset.Icc (t - a.τ) t, v2Work a e π κ s
        ≤ ∑ _s ∈ Finset.Icc (t - a.τ) t, κ :=
          Finset.sum_le_sum (fun s _hs => v2Work_le_cap a e π κ s)
    _ = ((Finset.Icc (t - a.τ) t).card : ℝ≥0∞) * κ := by
          rw [Finset.sum_const, nsmul_eq_mul]
    _ = κ * ((Finset.Icc (t - a.τ) t).card : ℝ≥0∞) := by rw [mul_comm]
    _ ≤ κ * ((a.τ + 1 : ℕ) : ℝ≥0∞) := by
          gcongr
          rw [Nat.card_Icc]
          omega

/-- **Sabotage is bounded.**  No agent — including the sabotage-reset agent of
`Adversarial.lean` — can reach a bound above `k * κ * (τ + 1)`. -/
theorem v2_sabotage_cannot_reach_any_bound {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ B : ℝ≥0∞) (t : ℕ)
    (hB : a.k * (κ * ((a.τ + 1 : ℕ) : ℝ≥0∞)) < B) :
    ¬ B ≤ v2ActiveConsciousness a e π κ t := by
  intro h
  exact (not_le_of_gt hB) (h.trans (v2ActiveConsciousness_le_cap a e π κ t))

/-- **Sabotage step is zero.**  If the model-churn cost is at least the capped
prior-relative improvement, the update contributes exactly zero.  Deliberately
wrecking `M` therefore cannot be converted into v2 work by a reset. -/
theorem v2_sabotage_step_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (s : ℕ)
    (hchurn : min (v2Improvement a e π s) κ ≤ v2Churn a s) :
    v2Work a e π κ s = 0 := by
  unfold v2Work
  split_ifs
  · rfl
  · exact tsub_eq_zero_of_le hchurn

/-- A frozen model performs no v2 work: the update gate is closed. -/
theorem v2_rock_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t : ℕ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂) :
    v2ActiveConsciousness a e π κ t = 0 := by
  have hzero : ∀ s, v2Work a e π κ s = 0 := by
    intro s
    have hmove : a.M s = a.M (s - 1) := hfrozen s (s - 1)
    simp [v2Work, hmove]
  simp [v2ActiveConsciousness, hzero]

/-- Zero lag collapses the v2 functional as well. -/
theorem v2_zero_lag_collapse {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t : ℕ)
    (hτ : a.τ = 0) :
    v2ActiveConsciousness a e π κ t = 0 := by
  have hzero : ∀ s, v2Work a e π κ s = 0 := by
    intro s
    simp [v2Work, hτ]
  simp [v2ActiveConsciousness, hzero]

/-- A converged (hence frozen) model in a static world has zero v2 consciousness.
The `hconv` hypothesis is essential: without it, a model that twitches by a tiny
`δ` around `E 0` stays under the cap while paying only `O(δ²)` churn, so the
static-world twitch described in the module header can collect nearly the full
cap.  The unconditional static-world theorem is `anchored_static_world_zero`. -/
theorem v2_static_world_vanishes {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t : ℕ)
    (_hstat : ∀ s, e.E s = e.E 0) (hconv : ∀ s, a.M s = e.E 0) :
    v2ActiveConsciousness a e π κ t = 0 := by
  have hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂ := fun s₁ s₂ => by
    rw [hconv s₁, hconv s₂]
  exact v2_rock_has_zero_consciousness a e π κ t hfrozen

/-- **Non-trivial tracking is still rewarded.**  If a tracker's lagged model
actually changes at `s`, the post-update error is within the cap, and the churn
cost is strictly below the capped prior-relative improvement, then the v2
consciousness is strictly positive at every window containing `s`. -/
theorem v2_tracker_positive {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (π : Measure Ω) (κ : ℝ≥0∞) (t s : ℕ)
    (htrack : ∀ r, a.M r = e.E r)
    (hτpos : 0 < a.τ)
    (hs : s ∈ Finset.Icc (t - a.τ) t)
    (hne : e.E s ≠ e.E (s - 1))
    (hgain : klDiv (a.M s) (a.M (s - 1)) <
      min (klDiv (e.E s) π) κ) :
    0 < v2ActiveConsciousness a e π κ t := by
  have hneM : a.M s ≠ a.M (s - 1) := by
    intro hEq
    apply hne
    rw [← htrack s, ← htrack (s - 1), hEq]
  have hpost : klDiv (e.E s) (a.M s) ≤ κ := by
    rw [htrack s]
    simp
  have hgate : ¬ (a.τ = 0 ∨ a.M s = a.M (s - 1) ∨
      ¬ (klDiv (e.E s) (a.M s) ≤ κ)) := by
    rw [not_or, not_or]
    exact ⟨ne_of_gt hτpos, hneM, not_not.mpr hpost⟩
  have hwork : 0 < v2Work a e π κ s := by
    unfold v2Work
    by_cases h : a.τ = 0 ∨ a.M s = a.M (s - 1) ∨
        ¬ (klDiv (e.E s) (a.M s) ≤ κ)
    · exact (hgate h).elim
    · simp only [h, ite_false]
      have hgain' : v2Churn a s < min (v2Improvement a e π s) κ := by
        simpa [v2Churn, v2Improvement, htrack s] using hgain
      rw [pos_iff_ne_zero]
      intro hzero
      exact (not_le_of_gt hgain') ((tsub_eq_zero_iff_le).mp hzero)
  have hsum : 0 < ∑ r ∈ Finset.Icc (t - a.τ) t, v2Work a e π κ r :=
    lt_of_lt_of_le hwork
      (Finset.single_le_sum (f := fun r => v2Work a e π κ r) (fun _ _ => zero_le) hs)
  exact ENNReal.mul_pos a.k_pos.ne' hsum.ne'

end LagConsciousness
