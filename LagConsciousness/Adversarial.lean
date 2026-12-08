/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Dynamics

/-!
# Adversarial corollaries

Two formal counterexamples to natural interpretations of `activeConsciousness`.

* `perfect_delayed_prediction_has_zero_consciousness`: if the delayed model
  already equals reality throughout the specious present, the pre-update error
  is zero, so the truncated reduction is zero.  A perfect delayed predictor is
  indistinguishable from a thrashing agent under the basic definition.

* `sabotage_reset_reaches_any_bound`: a single reset from a deliberately bad
  model `Mbad` at time `t - 1` to reality at time `t` contributes the full gap
  `klDiv (E t) Mbad` to the window.  Because the other window terms are
  nonnegative, `activeConsciousness` is at least any prescribed bound below
  that gap.  The definition has no memory of how `Mbad` was produced.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-- A perfect delayed predictor has zero active consciousness: if
`M (s - τ) = E s` on the whole specious present, then the pre-update error is
zero at every instant, so the pointwise truncated reduction is zero. -/
theorem perfect_delayed_prediction_has_zero_consciousness
    {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hpred : ∀ s ∈ Finset.Icc (t - a.τ) t, a.M (s - a.τ) = e.E s) :
    activeConsciousness a e t = 0 := by
  have hzero : ∀ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s = 0 := by
    intro s hs
    rw [activeWork, divergenceReduction, epistemicGap, hpred s hs]
    simp
  simp [activeConsciousness, Finset.sum_eq_zero hzero]

/-- A sabotage-reset step.  Put a bad probability measure `Mbad` at time
`t - 1` and reality `E t` at time `t`.  The instantaneous active work at `t` is
exactly `klDiv (E t) Mbad`, and the window sum is at least that term.  Hence an
agent can reach any bound `B` below the KL gap of a bad model it was willing to
hold one step earlier. -/
theorem sabotage_reset_reaches_any_bound
    {Ω : Type*} [MeasurableSpace Ω]
    (e : Environment Ω) (t : ℕ) (ht : 1 ≤ t)
    (Mbad : Measure Ω) [IsProbabilityMeasure Mbad]
    (B : ℝ≥0∞) (hB : B < klDiv (e.E t) Mbad) :
    ∃ a : Agent Ω, B ≤ activeConsciousness a e t := by
  let M : ℕ → Measure Ω := fun s => if s = t - 1 then Mbad else e.E s
  have hMprob : ∀ s, IsProbabilityMeasure (M s) := by
    intro s
    dsimp [M]
    split_ifs with hs
    · subst hs
      infer_instance
    · infer_instance
  let a : Agent Ω :=
    { M := M
      isProb := hMprob
      τ := 1
      k := 1
      k_pos := by norm_num }
  refine ⟨a, ?_⟩
  have hwork : activeWork a e t = klDiv (e.E t) Mbad := by
    have htm1 : t ≠ t - 1 := by omega
    have hpred : a.M (t - a.τ) = Mbad := by
      dsimp [a, M]
      simp
    have hpost : a.M t = e.E t := by
      dsimp [a, M]
      simp [htm1]
    simp [activeWork, divergenceReduction, epistemicGap, hpred, hpost]
  have hmem : t ∈ Finset.Icc (t - a.τ) t := by
    rw [Finset.mem_Icc]
    exact ⟨by omega, le_rfl⟩
  have hle : activeWork a e t ≤
      ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s :=
    Finset.single_le_sum (f := activeWork a e) (fun _ _ => zero_le) hmem
  have hC : activeConsciousness a e t =
      ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s := by
    simp [activeConsciousness, a]
  rw [hC]
  have hBle : B ≤ activeWork a e t := by
    rw [hwork]
    exact le_of_lt hB
  exact le_trans hBle hle

end LagConsciousness
