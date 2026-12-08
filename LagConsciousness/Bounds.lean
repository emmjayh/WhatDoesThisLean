/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Pinsker
public import LagConsciousness.Dynamics

/-!
# Quantitative drift lower bound

Combining the net divergence reduction of `Dynamics.lean` with Pinsker's
inequality (`Pinsker.lean`), a perfect causal tracker facing total-variation
drift `ε` across the lag must expend at least `2 k ε²` units of active
consciousness at the current instant.

Mathlib's `tvDist` is the unnormalized `L¹` total variation (`2 * sup_A |μ A - ν A|`).
Accordingly the hypothesis below is `2 ε ≤ tvDist`, i.e. `ε` is the usual
`[0,1]`-valued total variation distance.  The sharp Pinsker bound
`tvDist² ≤ 2 klDiv` then gives `2 ε² ≤ klDiv`.  `Continuous.lean` instead states
its drift hypothesis directly in unnormalized `etvDist` units, so its speed `v`
corresponds to a normalized-drift distance `2 ε = v τ` across one lag.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-- **Quantitative drift lower bound.** If reality at time `t` differs from
reality at `t - τ` by at least `ε` in normalized total variation, and the agent
tracks reality perfectly, then its active consciousness at `t` is at least
`2 k ε²`. -/
theorem drift_velocity_lower_bound {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) (ε : ℝ)
    (hε : 0 ≤ ε)
    (htrack : ∀ s, a.M s = e.E s)
    (hdrift : 2 * ε ≤ tvDist (e.E t) (e.E (t - a.τ))) :
    a.k * ENNReal.ofReal (2 * ε ^ 2) ≤ activeConsciousness a e t := by
  have htv_nonneg : 0 ≤ tvDist (e.E t) (e.E (t - a.τ)) := tvDist_nonneg
  have hsq_tv : (2 * ε) ^ 2 ≤ (tvDist (e.E t) (e.E (t - a.τ))) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hdrift 2
  have hpin := tvDist_sq_le_two_klDiv (e.E t) (e.E (t - a.τ))
  have h4 : ENNReal.ofReal ((2 * ε) ^ 2) ≤
      2 * klDiv (e.E t) (e.E (t - a.τ)) :=
    le_trans (ENNReal.ofReal_le_ofReal hsq_tv) hpin
  have h4' : ENNReal.ofReal ((2 * ε) ^ 2) =
      2 * ENNReal.ofReal (2 * ε ^ 2) := by
    rw [show (2 * ε) ^ 2 = 2 * (2 * ε ^ 2) by ring]
    rw [ENNReal.ofReal_mul (by norm_num)]
    norm_num
  have hXle : ENNReal.ofReal (2 * ε ^ 2) ≤
      klDiv (e.E t) (e.E (t - a.τ)) := by
    have h2 : 2 * ENNReal.ofReal (2 * ε ^ 2) ≤
        2 * klDiv (e.E t) (e.E (t - a.τ)) := by
      rwa [← h4']
    exact (ENNReal.mul_le_mul_iff_right (by norm_num : (2 : ℝ≥0∞) ≠ 0)
      (by norm_num : (2 : ℝ≥0∞) ≠ ∞)).mp h2
  have hterm : klDiv (e.E t) (e.E (t - a.τ)) ≤
      ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s := by
    have hmem : t ∈ Finset.Icc (t - a.τ) t :=
      Finset.right_mem_Icc.mpr (Nat.sub_le t a.τ)
    have hsingle : activeWork a e t ≤
        ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s :=
      Finset.single_le_sum (f := activeWork a e) (fun _ _ => zero_le) hmem
    rwa [activeWork, tracker_divergenceReduction a e t htrack] at hsingle
  calc a.k * ENNReal.ofReal (2 * ε ^ 2)
      ≤ a.k * klDiv (e.E t) (e.E (t - a.τ)) := by gcongr
    _ ≤ a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, activeWork a e s := by gcongr
    _ = activeConsciousness a e t := rfl

end LagConsciousness
