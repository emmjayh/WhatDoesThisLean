/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Anchored

/-!
# The v3 reference-anchored functional

`Anchored.lean` caps the delayed-model error by the one-lag reality ceiling
`klDiv (E s) (E (s - τ))`.  That closes the sabotage-reset and thermostat
exploits, but it leaves a **blind oscillator** open: a deterministic agent with
zero sensory input can alternate between the uniform prior `U` and a garbage
spike, scoring the ceiling minus `KL(E_s ‖ U)` on the `U` blocks once the stale
reality is worse than `U`.

The v3 functional adds a fixed reference model `Ebar` (the stationary marginal,
or the uniform prior `U` on the symmetric ring) to the anchor:

```
v3Anchor a e Ebar s =
  min (klDiv (E s) (E (s - τ))) (klDiv (E s) Ebar)

v3Work a e Ebar s =
  min (v3Anchor a e Ebar s) (klDiv (E s) (M (s - τ))) - klDiv (E s) (M s)
```

Consequences proved here:

* `v3Work ≤ anchoredWork`, hence `v3Consciousness ≤ anchoredConsciousness`;
* `v3Work ≤ klDiv (E s) Ebar`, so the fixed-reference baseline caps v3;
* if the one-lag ceiling is below the reference error (inside the coherence
  time), v3 reduces **identically** to v2, pointwise and over the window;
* if the post-update model equals the reference, v3 work is exactly zero
  (`v3_blind_reference_zero`); more generally, a step is zero when the model is
  the reference or its post-update error is at least the anchor
  (`v3Work_zero_of_reference_or_bad`), which covers both phases of the blind
  oscillator;
* static worlds, frozen rocks, and zero lag still vanish.

The signed diagnostic is kept separate (`signedV3Work`,
`signedV3Consciousness`).  Rare lucky i.i.d. draws can still make the clamped
`v3Work` positive even when the expectation is negative; the signed version is
the diagnostic that distinguishes luck from tracking.
-/

@[expose] public section

open MeasureTheory InformationTheory
open scoped BigOperators ENNReal

namespace LagConsciousness

/-! ## Definitions -/

/-- The v3 anchor: the smaller of the one-lag reality ceiling and the fixed
reference model's error. -/
noncomputable def v3Anchor {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ) : ℝ≥0∞ :=
  min (klDiv (e.E s) (e.E (s - a.τ))) (klDiv (e.E s) Ebar)

/-- v3 instantaneous work: the reference-capped anchor, further capped by the
delayed model, minus the post-update error. -/
noncomputable def v3Work {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ) : ℝ≥0∞ :=
  min (v3Anchor a e Ebar s) (klDiv (e.E s) (a.M (s - a.τ))) -
    klDiv (e.E s) (a.M s)

/-- v3 consciousness over the specious present. -/
noncomputable def v3Consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, v3Work a e Ebar s

/-- The fixed-reference baseline: the full error against `Ebar`. -/
noncomputable def v3ReferenceBaseline {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, klDiv (e.E s) Ebar

/-- Signed v3 work, without the `max(0, ·)` clamp. -/
noncomputable def signedV3Work {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ) : ℝ :=
  (min (v3Anchor a e Ebar s) (klDiv (e.E s) (a.M (s - a.τ)))).toReal -
    (klDiv (e.E s) (a.M s)).toReal

/-- Signed v3 consciousness. -/
noncomputable def signedV3Consciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ) : ℝ :=
  a.k.toReal * ∑ s ∈ Finset.Icc (t - a.τ) t, signedV3Work a e Ebar s

/-! ## Structural bounds -/

/-- Adding the reference term can only lower instantaneous work. -/
theorem v3Work_le_anchoredWork {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ) :
    v3Work a e Ebar s ≤ anchoredWork a e s := by
  unfold v3Work anchoredWork v3Anchor
  exact tsub_le_tsub_right (min_le_min (min_le_left _ _) le_rfl) _

/-- Adding the reference term can only lower windowed consciousness. -/
theorem v3Consciousness_le_anchoredConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ) :
    v3Consciousness a e Ebar t ≤ anchoredConsciousness a e t := by
  unfold v3Consciousness anchoredConsciousness
  apply mul_le_mul_right
  apply Finset.sum_le_sum
  intro s _hs
  exact v3Work_le_anchoredWork a e Ebar s

/-- The reference baseline caps instantaneous v3 work. -/
theorem v3Work_le_reference {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ) :
    v3Work a e Ebar s ≤ klDiv (e.E s) Ebar := by
  calc
    v3Work a e Ebar s ≤ min (v3Anchor a e Ebar s)
        (klDiv (e.E s) (a.M (s - a.τ))) := tsub_le_self
    _ ≤ v3Anchor a e Ebar s := min_le_left _ _
    _ ≤ klDiv (e.E s) Ebar := min_le_right _ _

/-- The fixed-reference baseline caps windowed v3 consciousness. -/
theorem v3Consciousness_le_referenceBaseline {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ) :
    v3Consciousness a e Ebar t ≤ v3ReferenceBaseline a e Ebar t := by
  unfold v3Consciousness v3ReferenceBaseline
  apply mul_le_mul_right
  apply Finset.sum_le_sum
  intro s _hs
  exact v3Work_le_reference a e Ebar s

/-! ## Coherence-time reduction -/

/-- Inside the coherence time (the one-lag ceiling is no larger than the
reference error), v3 work is exactly v2 work. -/
theorem v3Work_eq_anchored_of_coherence {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ)
    (h : klDiv (e.E s) (e.E (s - a.τ)) ≤ klDiv (e.E s) Ebar) :
    v3Work a e Ebar s = anchoredWork a e s := by
  unfold v3Work anchoredWork v3Anchor
  rw [min_eq_left h]

/-- Inside the coherence time on the whole window, v3 consciousness is exactly
v2 consciousness, hence inherits the local cubic law. -/
theorem v3Consciousness_eq_anchored_of_coherence {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ)
    (h : ∀ s ∈ Finset.Icc (t - a.τ) t,
      klDiv (e.E s) (e.E (s - a.τ)) ≤ klDiv (e.E s) Ebar) :
    v3Consciousness a e Ebar t = anchoredConsciousness a e t := by
  unfold v3Consciousness anchoredConsciousness
  congr 1
  apply Finset.sum_congr rfl
  intro s hs
  exact v3Work_eq_anchored_of_coherence a e Ebar s (h s hs)

/-! ## Blind-reference and inherited vanishing theorems -/

/-- A v3 step is zero if the post-update model is the reference, or if its
post-update error is already at least the v3 anchor (e.g. a garbage spike). -/
theorem v3Work_zero_of_reference_or_bad {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ)
    (h : a.M s = Ebar ∨ v3Anchor a e Ebar s ≤ klDiv (e.E s) (a.M s)) :
    v3Work a e Ebar s = 0 := by
  rcases h with href | hbad
  · have hle : min (v3Anchor a e Ebar s)
        (klDiv (e.E s) (a.M (s - a.τ))) ≤ klDiv (e.E s) Ebar :=
      le_trans (min_le_left _ _) (min_le_right _ _)
    rw [v3Work, href]
    exact tsub_eq_zero_of_le hle
  · unfold v3Work
    exact tsub_eq_zero_of_le (le_trans (min_le_left _ _) hbad)

/-- A blind-oscillator window is zero when every step is either the reference or
a garbage step whose post-update error already exceeds the v3 anchor.  This is
the formal version of the alternating `U`/garbage schedule. -/
theorem v3_blind_oscillator_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ)
    (h : ∀ s ∈ Finset.Icc (t - a.τ) t,
      a.M s = Ebar ∨ v3Anchor a e Ebar s ≤ klDiv (e.E s) (a.M s)) :
    v3Consciousness a e Ebar t = 0 := by
  have hzero : ∀ s ∈ Finset.Icc (t - a.τ) t, v3Work a e Ebar s = 0 :=
    fun s hs => v3Work_zero_of_reference_or_bad a e Ebar s (h s hs)
  rw [v3Consciousness, Finset.sum_eq_zero hzero, mul_zero]

/-- If the post-update model is the reference on every step of the window, v3
consciousness is exactly zero.  This is the blind oscillator's `U`-block. -/
theorem v3_blind_reference_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ)
    (href : ∀ s ∈ Finset.Icc (t - a.τ) t, a.M s = Ebar) :
    v3Consciousness a e Ebar t = 0 :=
  v3_blind_oscillator_zero a e Ebar t (fun s hs => Or.inl (href s hs))

/-- A blind agent whose post-update model is the reference has nonpositive
signed v3 work at that step. -/
theorem signedV3_blind_reference_nonpos {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (s : ℕ)
    (href : a.M s = Ebar)
    (hfin : klDiv (e.E s) Ebar ≠ ⊤) :
    signedV3Work a e Ebar s ≤ 0 := by
  unfold signedV3Work
  rw [href]
  have hle : min (v3Anchor a e Ebar s)
      (klDiv (e.E s) (a.M (s - a.τ))) ≤ klDiv (e.E s) Ebar :=
    le_trans (min_le_left _ _) (min_le_right _ _)
  have hreal := ENNReal.toReal_mono hfin hle
  linarith

/-- A frozen model still has zero v3 consciousness. -/
theorem v3_rock_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂) :
    v3Consciousness a e Ebar t = 0 := by
  have hanc := anchored_rock_zero a e t hfrozen
  have hle := v3Consciousness_le_anchoredConsciousness a e Ebar t
  rw [hanc] at hle
  exact le_antisymm hle zero_le

/-- Zero lag still collapses v3 consciousness. -/
theorem v3_zero_lag_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ)
    (hτ : a.τ = 0) :
    v3Consciousness a e Ebar t = 0 := by
  have hanc := anchored_zero_lag_zero a e t hτ
  have hle := v3Consciousness_le_anchoredConsciousness a e Ebar t
  rw [hanc] at hle
  exact le_antisymm hle zero_le

/-- A static world still has zero v3 consciousness, for every reference. -/
theorem v3_static_world_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (Ebar : Measure Ω) (t : ℕ)
    (hstat : ∀ s, e.E s = e.E 0) :
    v3Consciousness a e Ebar t = 0 := by
  have hanc := anchored_static_world_zero a e t hstat
  have hle := v3Consciousness_le_anchoredConsciousness a e Ebar t
  rw [hanc] at hle
  exact le_antisymm hle zero_le

end LagConsciousness
