/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Basic

/-!
# Active reconciliation: divergence reduction, rocks, and noise generators

The raw gap of `Basic.lean` measures mismatch, not awareness.  This file defines
the *net divergence reduction* achieved by a model update and integrates it over
the specious present.  A frozen rock and a thrashing noise generator both score
zero; a perfect causal tracker scores the full environmental drift.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-! # Active reconciliation work: solving the Rock Problem

The raw epistemic gap `klDiv (E s) (M (s - τ))` is large for any frozen system whose
model happens to disagree with reality, including a rock.  Consciousness, however,
is not mismatch but *work*: the amount by which an actual model update reduces the
mismatch.

We therefore define the instantaneous activity as the net divergence reduction

`divergenceReduction a e s = klDiv (E s) (M (s - τ)) - klDiv (E s) (M s)`

with truncated subtraction in `ℝ≥0∞`.  The truncation is semantically essential:

* a frozen rock has `M (s - τ) = M s`, so the reduction is `0`;
* a *thrashing* agent whose update makes things worse has
  `klDiv (E s) (M s) ≥ klDiv (E s) (M (s - τ))`, so the truncated difference is
  also `0` (wasted motion is not consciousness);
* a perfect causal tracker has `M s = E s`, so the reduction equals the full
  environmental drift `klDiv (E s) (E (s - τ))`.

The information cost `klDiv (M s) (M (s - τ))` of moving the model is recorded
separately as `modelUpdateCost`.  It is a diagnostic of effort, deliberately *not*
added to consciousness: otherwise a random noise generator would score positively.
-/

/-- Reduction of predictive error achieved by updating from the lagged model
`M (s - τ)` to the current model `M s`, measured against reality `E s`.

Uses truncated subtraction in `ℝ≥0∞`; if both errors are infinite the reduction
reads `0` (no *measurable* improvement).  If the update makes the error worse the
value is also `0`. -/
noncomputable def divergenceReduction {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  epistemicGap a e s - klDiv (e.E s) (a.M s)

/-- Information-theoretic cost of moving the model from `M (s - τ)` to `M s`.
This is a diagnostic of update effort, not a component of consciousness. -/
noncomputable def modelUpdateCost {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (_e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  klDiv (a.M s) (a.M (s - a.τ))

/-- Instantaneous active reconciliation work: the net reduction of predictive
error achieved by the model update.  Wasted motion contributes nothing. -/
noncomputable def activeWork {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  divergenceReduction a e s

/-- Active consciousness: thermodynamic scaling times the net divergence
reduction accumulated over the specious present `[t - τ, t]`. -/
noncomputable def activeConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s

theorem activeConsciousness_nonneg {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    0 ≤ activeConsciousness a e t :=
  zero_le

/-- If the model did not move across the lag, there is no achieved reduction. -/
theorem activeWork_eq_zero_of_model_eq {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ)
    (hmove : a.M (s - a.τ) = a.M s) :
    activeWork a e s = 0 := by
  simp [activeWork, divergenceReduction, epistemicGap, hmove]

/-- **Rock Problem.** A frozen agent, whose model never changes, performs no
reconciliation work and therefore has zero active consciousness, no matter how
large its raw epistemic gap is. -/
theorem rock_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂) :
    activeConsciousness a e t = 0 := by
  have hzero : ∀ s, activeWork a e s = 0 := fun s =>
    activeWork_eq_zero_of_model_eq a e s (hfrozen (s - a.τ) s)
  simp [activeConsciousness, hzero]

/-- **Noise-Generator Problem.** If every update fails to reduce the predictive
error (it is a "thrashing" update, possibly making the error strictly worse),
then the net reduction is zero at every instant and active consciousness vanishes.
Mere motion of the model is not awareness. -/
theorem thrashing_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hthrash : ∀ s, klDiv (e.E s) (a.M (s - a.τ)) ≤ klDiv (e.E s) (a.M s)) :
    activeConsciousness a e t = 0 := by
  have hzero : ∀ s, activeWork a e s = 0 := by
    intro s
    rw [activeWork, divergenceReduction]
    exact tsub_eq_zero_of_le (hthrash s)
  simp [activeConsciousness, hzero]

/-- With zero processing lag the model has nothing to reconcile: the update is the
identity, so the reduction vanishes. -/
theorem zero_lag_active_collapse {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hτ : a.τ = 0) :
    activeConsciousness a e t = 0 := by
  have hzero : ∀ s, activeWork a e s = 0 := by
    intro s
    exact activeWork_eq_zero_of_model_eq a e s (by simp [hτ])
  simp [activeConsciousness, hzero]

/-- In a static world with a converged agent every error is zero, hence active
consciousness vanishes. -/
theorem static_world_active_vanishes {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hstat : ∀ s, e.E s = e.E 0) (hconv : ∀ s, a.M s = e.E 0) :
    activeConsciousness a e t = 0 := by
  have hzero : ∀ s, activeWork a e s = 0 := by
    intro s
    simp [activeWork, divergenceReduction, epistemicGap, hstat, hconv]
  simp [activeConsciousness, hzero]

/-- A perfect tracker's instantaneous reduction at `t` is the full drift
divergence between reality at `t` and at `t - τ`. -/
theorem tracker_divergenceReduction {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (htrack : ∀ s, a.M s = e.E s) :
    divergenceReduction a e t = klDiv (e.E t) (e.E (t - a.τ)) := by
  have hbefore : epistemicGap a e t = klDiv (e.E t) (e.E (t - a.τ)) := by
    simp [epistemicGap, htrack]
  have hpost : klDiv (e.E t) (a.M t) = 0 := by
    simp [htrack]
  simp [divergenceReduction, hbefore, hpost]

/-- **Causal Drift Positivity.** If reality changes across the lag window and the
agent tracks it perfectly, the update achieves a strictly positive divergence
reduction; hence active consciousness is strictly positive. -/
theorem active_tracker_positive {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (htrack : ∀ s, a.M s = e.E s)
    (hdrift : e.E t ≠ e.E (t - a.τ)) :
    0 < activeConsciousness a e t := by
  have hkl : 0 < klDiv (e.E t) (e.E (t - a.τ)) := by
    rw [pos_iff_ne_zero]
    intro h
    exact hdrift (klDiv_eq_zero_iff.mp h)
  have hterm : 0 < activeWork a e t := by
    rw [activeWork, tracker_divergenceReduction a e t htrack]
    exact hkl
  have hmem : t ∈ Finset.Icc (t - a.τ) t :=
    Finset.right_mem_Icc.mpr (Nat.sub_le t a.τ)
  have hle : activeWork a e t ≤
      ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s :=
    Finset.single_le_sum (f := activeWork a e) (fun _ _ => zero_le) hmem
  have hsum : 0 < ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s :=
    lt_of_lt_of_le hterm hle
  exact ENNReal.mul_pos a.k_pos.ne' hsum.ne'

/-! ## Signed diagnostic

The nonnegative `activeConsciousness` is the right object for the vanishing
theorems, but its pointwise truncation acts as a ratchet for mean-zero noise.
The following unclamped, real-valued diagnostic records the *signed* net
reduction.  It is deliberately not a replacement for `activeConsciousness`:
`.toReal` is only lossless under the explicit finiteness hypotheses below. -/

/-- Unclamped signed divergence reduction at time `s`. -/
noncomputable def signedDivergenceReduction {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ :=
  (klDiv (e.E s) (a.M (s - a.τ))).toReal - (klDiv (e.E s) (a.M s)).toReal

/-- Unclamped signed active consciousness over the specious present. -/
noncomputable def signedActiveConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ :=
  a.k.toReal * ∑ s ∈ Finset.Icc (t - a.τ) t, signedDivergenceReduction a e s

/-- A frozen model has zero signed diagnostic, regardless of the raw gap. -/
theorem signed_rock_has_zero_consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂) :
    signedActiveConsciousness a e t = 0 := by
  have hzero : ∀ s, signedDivergenceReduction a e s = 0 := by
    intro s
    have hmove : a.M (s - a.τ) = a.M s := hfrozen (s - a.τ) s
    simp [signedDivergenceReduction, hmove]
  simp [signedActiveConsciousness, hzero]

/-- Zero lag collapses the signed diagnostic as well. -/
theorem signed_zero_lag_collapse {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) (hτ : a.τ = 0) :
    signedActiveConsciousness a e t = 0 := by
  have hzero : ∀ s, signedDivergenceReduction a e s = 0 := by
    intro s
    simp [signedDivergenceReduction, hτ]
  simp [signedActiveConsciousness, hzero]

/-- A non-improving (thrashing) updater has nonpositive signed net work, provided
both KL terms are finite so that `.toReal` is order-preserving. -/
theorem signed_thrashing_nonpos {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hthrash : ∀ s, klDiv (e.E s) (a.M (s - a.τ)) ≤ klDiv (e.E s) (a.M s))
    (hfin : ∀ s, klDiv (e.E s) (a.M (s - a.τ)) ≠ ⊤ ∧
      klDiv (e.E s) (a.M s) ≠ ⊤) :
    signedActiveConsciousness a e t ≤ 0 := by
  have hterm : ∀ s, signedDivergenceReduction a e s ≤ 0 := by
    intro s
    have hle : (klDiv (e.E s) (a.M (s - a.τ))).toReal ≤
        (klDiv (e.E s) (a.M s)).toReal :=
      (ENNReal.toReal_le_toReal (hfin s).1 (hfin s).2).2 (hthrash s)
    simp only [signedDivergenceReduction]
    linarith
  have hsum : ∑ s ∈ Finset.Icc (t - a.τ) t, signedDivergenceReduction a e s ≤ 0 :=
    Finset.sum_nonpos (fun s _hs => hterm s)
  exact mul_nonpos_of_nonneg_of_nonpos ENNReal.toReal_nonneg hsum

/-- For an optimal tracker with finite gaps and finite `k`, the signed diagnostic
is exactly the unclamped version of `activeConsciousness`. -/
theorem signed_optimal_tracker_eq_active {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (htrack : ∀ s, a.M s = e.E s)
    (hfin : ∀ s, klDiv (e.E s) (e.E (s - a.τ)) ≠ ⊤)
    (hk : a.k ≠ ⊤) :
    ENNReal.ofReal (signedActiveConsciousness a e t) = activeConsciousness a e t := by
  have hterm : ∀ s, signedDivergenceReduction a e s =
      (klDiv (e.E s) (e.E (s - a.τ))).toReal := by
    intro s
    simp [signedDivergenceReduction, htrack]
  have hsum : ∑ s ∈ Finset.Icc (t - a.τ) t, signedDivergenceReduction a e s =
      ∑ s ∈ Finset.Icc (t - a.τ) t,
        (klDiv (e.E s) (e.E (s - a.τ))).toReal := by
    exact Finset.sum_congr rfl (fun s _hs => hterm s)
  have hAw : ∀ s, activeWork a e s = klDiv (e.E s) (e.E (s - a.τ)) := by
    intro s
    rw [activeWork, tracker_divergenceReduction a e s htrack]
  have hactive : activeConsciousness a e t =
      a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, klDiv (e.E s) (e.E (s - a.τ)) := by
    simp [activeConsciousness, hAw]
  rw [signedActiveConsciousness, hsum, hactive]
  rw [ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hk]
  congr 1
  rw [ENNReal.ofReal_sum_of_nonneg (fun s _hs => ENNReal.toReal_nonneg)]
  exact Finset.sum_congr rfl (fun s _hs => ENNReal.ofReal_toReal (hfin s))

end LagConsciousness
