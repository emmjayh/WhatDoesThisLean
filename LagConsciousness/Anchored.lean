/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Predictive

/-!
# The v2 reality-anchored functional

`anchoredWork` caps the agent's delayed-model error by the **uncontrollable
one-lag ceiling** `klDiv (E s) (E (s - τ))`:

```
anchoredWork a e s =
  min (klDiv (E s) (E (s - τ))) (klDiv (E s) (M (s - τ))) - klDiv (E s) (M s)
```

Consequences:

* the pure-delay thermostat scores exactly `0`;
* a sabotage reset is capped by the one-lag ceiling, so it cannot exceed the
  optimal tracker's baseline;
* a static world has ceiling `0`, so *every* agent scores `0`;
* an optimal tracker has `anchoredWork = divergenceReduction`, so it inherits
  the Pinsker bound, the cubic law, the metabolic optimum, and the Zeno /
  multi-agent theorems through `anchored_eq_active_of_optimal`.

The capture ratio `ρ = C_anchored / optimalBaseline` is in `[0,1]`.
-/

@[expose] public section

open MeasureTheory InformationTheory Set
open scoped BigOperators ENNReal NNReal

namespace LagConsciousness

/-! ## Definitions -/

/-- Reality-anchored instantaneous work. -/
noncomputable def anchoredWork {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  min (klDiv (e.E s) (e.E (s - a.τ))) (klDiv (e.E s) (a.M (s - a.τ))) -
    klDiv (e.E s) (a.M s)

/-- Discounted anchored consciousness over the specious present. -/
noncomputable def anchoredConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, anchoredWork a e s

/-- The optimal nowcaster baseline: the full one-lag ceiling. -/
noncomputable def anchoredOptimalBaseline {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, klDiv (e.E s) (e.E (s - a.τ))

/-- Capture ratio `ρ`. -/
noncomputable def captureRatio {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  anchoredConsciousness a e t / anchoredOptimalBaseline a e t

/-- Continuous-time anchored work. -/
noncomputable def continuousAnchoredWork {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (s : ℝ) : ℝ≥0∞ :=
  min (klDiv (e.E s) (e.E (s - a.τ))) (klDiv (e.E s) (a.M (s - a.τ))) -
    klDiv (e.E s) (a.M s)

/-- Continuous-time anchored consciousness. -/
noncomputable def continuousAnchoredConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) : ℝ≥0∞ :=
  a.k * ∫⁻ s in Set.Icc (t - a.τ) t, continuousAnchoredWork a e s ∂volume

/-- Predictive anchored work.  The forward model is applied both to reality and
to the delayed model; the delayed-model term is capped by the reality ceiling. -/
noncomputable def predictiveAnchoredWork {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ≥0∞ :=
  min (klDiv (e.E s) (F (e.E (s - a.τ))))
      (klDiv (e.E s) (F (a.M (s - a.τ)))) - klDiv (e.E s) (a.M s)

/-- Predictive anchored consciousness. -/
noncomputable def predictiveAnchoredConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ≥0∞ :=
  a.k * ∑ s ∈ Finset.Icc (t - a.τ) t, predictiveAnchoredWork F a e s

/-- Continuous-time predictive anchored work. -/
noncomputable def continuousPredictiveAnchoredWork {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (s : ℝ) : ℝ≥0∞ :=
  min (klDiv (e.E s) (F (e.E (s - a.τ))))
      (klDiv (e.E s) (F (a.M (s - a.τ)))) - klDiv (e.E s) (a.M s)

/-- Continuous-time predictive anchored consciousness. -/
noncomputable def continuousPredictiveAnchoredConsciousness {Ω : Type*}
    [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω)
    (t : ℝ) : ℝ≥0∞ :=
  a.k * ∫⁻ s in Set.Icc (t - a.τ) t,
    continuousPredictiveAnchoredWork F a e s ∂volume

/-- Signed anchored work. -/
noncomputable def signedAnchoredWork {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ) : ℝ :=
  min (klDiv (e.E s) (e.E (s - a.τ))).toReal
      (klDiv (e.E s) (a.M (s - a.τ))).toReal -
    (klDiv (e.E s) (a.M s)).toReal

/-- Signed anchored consciousness. -/
noncomputable def signedAnchoredConsciousness {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) : ℝ :=
  a.k.toReal * ∑ s ∈ Finset.Icc (t - a.τ) t, signedAnchoredWork a e s

/-! ## Structural inheritance -/

/-- Anchored work is never larger than the old net reduction. -/
theorem anchoredWork_le_divergenceReduction {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (s : ℕ) :
    anchoredWork a e s ≤ divergenceReduction a e s := by
  unfold anchoredWork divergenceReduction epistemicGap
  exact tsub_le_tsub_right (min_le_right _ _) _

/-- Anchored consciousness is never larger than the v1 active consciousness. -/
theorem anchoredConsciousness_le_active {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    anchoredConsciousness a e t ≤ activeConsciousness a e t := by
  unfold anchoredConsciousness activeConsciousness
  gcongr
  simpa [activeWork] using anchoredWork_le_divergenceReduction a e s

/-- For an optimal tracker the anchored functional equals the old functional. -/
theorem anchored_eq_active_of_optimal {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (htrack : ∀ s, a.M s = e.E s) :
    anchoredConsciousness a e t = activeConsciousness a e t := by
  have hwork : ∀ s, anchoredWork a e s = activeWork a e s := by
    intro s
    simp [anchoredWork, activeWork, divergenceReduction, epistemicGap, htrack, min_self]
  simp [anchoredConsciousness, activeConsciousness, hwork]

/-- Continuous tracker: anchored equals active. -/
theorem continuous_anchored_eq_active_of_optimal {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (htrack : ∀ s, a.M s = e.E s) :
    continuousAnchoredConsciousness a e t = continuousActiveConsciousness a e t := by
  have hwork : ∀ s, continuousAnchoredWork a e s = continuousActiveWork a e s := by
    intro s
    simp [continuousAnchoredWork, continuousActiveWork, continuousDivergenceReduction,
      continuousEpistemicGap, htrack, min_self]
  simp [continuousAnchoredConsciousness, continuousActiveConsciousness, hwork]

/-! ## Vanishing theorems -/

/-- A frozen model has zero anchored work. -/
theorem anchored_rock_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hfrozen : ∀ s₁ s₂, a.M s₁ = a.M s₂) :
    anchoredConsciousness a e t = 0 := by
  have hzero : ∀ s, anchoredWork a e s = 0 := by
    intro s
    have hmove : a.M (s - a.τ) = a.M s := hfrozen (s - a.τ) s
    rw [anchoredWork, hmove]
    exact tsub_eq_zero_of_le (min_le_right _ _)
  simp [anchoredConsciousness, hzero]

/-- A non-improving update has zero anchored work. -/
theorem anchored_thrashing_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hthrash : ∀ s, klDiv (e.E s) (a.M (s - a.τ)) ≤ klDiv (e.E s) (a.M s)) :
    anchoredConsciousness a e t = 0 := by
  have hzero : ∀ s, anchoredWork a e s = 0 := by
    intro s
    rw [anchoredWork]
    exact tsub_eq_zero_of_le (le_trans (min_le_right _ _) (hthrash s))
  simp [anchoredConsciousness, hzero]

/-- Zero lag has zero anchored work. -/
theorem anchored_zero_lag_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) (hτ : a.τ = 0) :
    anchoredConsciousness a e t = 0 := by
  have hzero : ∀ s, anchoredWork a e s = 0 := by
    intro s
    rw [anchoredWork, hτ, Nat.sub_zero]
    exact tsub_eq_zero_of_le (min_le_right _ _)
  simp [anchoredConsciousness, hzero]

/-- **Strong static-world vanishing.**  If reality is constant, the one-lag
ceiling is zero for *every* agent, with no converged-model hypothesis. -/
theorem anchored_static_world_zero {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hstat : ∀ s, e.E s = e.E 0) :
    anchoredConsciousness a e t = 0 := by
  have hceil : ∀ s, klDiv (e.E s) (e.E (s - a.τ)) = 0 := by
    intro s
    rw [hstat s, hstat (s - a.τ), klDiv_self]
  have hzero : ∀ s, anchoredWork a e s = 0 := by
    intro s
    rw [anchoredWork, hceil s]
    simp
  simp [anchoredConsciousness, hzero]

/-! ## Anti-exploit theorems -/

/-- **Ceiling bound (sabotage cap).**  Every agent is bounded by the one-lag
nowcaster ceiling, independent of any deliberately bad model.  This is a cap on
banked work, not a zero-work guarantee; see the blind-oscillator diagnostic. -/
theorem anchored_le_optimal_ceiling {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    anchoredConsciousness a e t ≤ anchoredOptimalBaseline a e t := by
  unfold anchoredConsciousness anchoredOptimalBaseline
  gcongr
  exact le_trans tsub_le_self (min_le_left _ _)

/-- Continuous ceiling bound. -/
theorem continuous_anchored_le_optimal_ceiling {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) :
    continuousAnchoredConsciousness a e t ≤
      a.k * ∫⁻ s in Set.Icc (t - a.τ) t,
        klDiv (e.E s) (e.E (s - a.τ)) ∂volume := by
  unfold continuousAnchoredConsciousness
  gcongr
  exact le_trans tsub_le_self (min_le_left _ _)

/-- **Thermostat and sluggish-EMA collapse.**  If the post-update model is at
least as inaccurate as the one-lag ceiling throughout the window, anchored
consciousness is zero.  The pure delay `M s = E (s - τ)` satisfies this. -/
theorem delayed_thermostat_zero_anchored {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (h : ∀ s ∈ Finset.Icc (t - a.τ) t,
      klDiv (e.E s) (e.E (s - a.τ)) ≤ klDiv (e.E s) (a.M s)) :
    anchoredConsciousness a e t = 0 := by
  have hsum : ∑ s ∈ Finset.Icc (t - a.τ) t, anchoredWork a e s = 0 := by
    apply Finset.sum_eq_zero
    intro s hs
    rw [anchoredWork]
    exact tsub_eq_zero_of_le (le_trans (min_le_left _ _) (h s hs))
  simp [anchoredConsciousness, hsum]

/-- **Right-side-up accuracy gradient.**  In the causal non-clairvoyant regime,
a more accurate post-update model cannot have *smaller* anchored
consciousness: `C a₂ ≤ C a₁` when `a₁` has the lower post-update KL. -/
theorem anchored_monotone_in_accuracy {Ω : Type*} [MeasurableSpace Ω]
    (a₁ a₂ : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hτ : a₁.τ = a₂.τ) (hk : a₁.k = a₂.k)
    (hacc : ∀ s ∈ Finset.Icc (t - a₁.τ) t,
      klDiv (e.E s) (a₁.M s) ≤ klDiv (e.E s) (a₂.M s))
    (hcausal : ∀ s ∈ Finset.Icc (t - a₁.τ) t,
      klDiv (e.E s) (e.E (s - a₁.τ)) ≤ klDiv (e.E s) (a₁.M (s - a₁.τ))) :
    anchoredConsciousness a₂ e t ≤ anchoredConsciousness a₁ e t := by
  unfold anchoredConsciousness
  simp only [anchoredWork]
  rw [← hk, ← hτ]
  apply mul_le_mul_right
  apply Finset.sum_le_sum
  intro s hs
  rw [min_eq_left (hcausal s hs)]
  calc
    min (klDiv (e.E s) (e.E (s - a₁.τ))) (klDiv (e.E s) (a₂.M (s - a₁.τ))) -
        klDiv (e.E s) (a₂.M s)
        ≤ klDiv (e.E s) (e.E (s - a₁.τ)) - klDiv (e.E s) (a₂.M s) :=
          tsub_le_tsub_right (min_le_left _ _) _
    _ ≤ klDiv (e.E s) (e.E (s - a₁.τ)) - klDiv (e.E s) (a₁.M s) :=
          tsub_le_tsub_left (hacc s hs) _

/-- The capture ratio is at most one, under a nonzero finite denominator
(`h0`, `htop`).  Finiteness is not cosmetic: in `ℝ≥0∞`, `⊤ / ⊤ = 0`, so an
optimal tracker with an infinite baseline would receive `ρ = 0`, not `1`. -/
theorem captureRatio_le_one {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (h0 : anchoredOptimalBaseline a e t ≠ 0)
    (htop : anchoredOptimalBaseline a e t ≠ ⊤) :
    captureRatio a e t ≤ 1 := by
  rw [captureRatio, ENNReal.div_le_iff_le_mul (Or.inl h0) (Or.inl htop)]
  simpa using anchored_le_optimal_ceiling a e t

/-! ## Predictive anchored functional -/

/-- With `F = id`, predictive anchored work is anchored work. -/
theorem predictiveAnchored_id {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    predictiveAnchoredConsciousness (id : Measure Ω → Measure Ω) a e t =
      anchoredConsciousness a e t := by
  simp [predictiveAnchoredConsciousness, anchoredConsciousness,
    predictiveAnchoredWork, anchoredWork]

/-- If the forward model predicts reality from the *environment's* delayed state,
predictive anchored work is zero, even for an arbitrary model `M`. -/
theorem predictiveAnchored_autopilot_zero {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (hauto : ∀ s ∈ Finset.Icc (t - a.τ) t, F (e.E (s - a.τ)) = e.E s) :
    predictiveAnchoredConsciousness F a e t = 0 := by
  have hzero : ∀ s ∈ Finset.Icc (t - a.τ) t,
      predictiveAnchoredWork F a e s = 0 := by
    intro s hs
    rw [predictiveAnchoredWork, hauto s hs]
    simp
  simp [predictiveAnchoredConsciousness, Finset.sum_eq_zero hzero]

/-- Predictive sabotage ceiling: the forward-model prediction term bounds the
anchored work. -/
theorem predictiveAnchored_le_ceiling {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) (a : Agent Ω) (e : Environment Ω) (t : ℕ) :
    predictiveAnchoredConsciousness F a e t ≤
      a.k * ∑ s ∈ Finset.Icc (t - a.τ) t,
        klDiv (e.E s) (F (e.E (s - a.τ))) := by
  unfold predictiveAnchoredConsciousness
  gcongr
  exact le_trans tsub_le_self (min_le_left _ _)

/-- Continuous predictive diffusion floor.  Both the reality-prediction and the
model-prediction branches must have unnormalized TV residual squared at least
`D * τ`; then each contributes at least `D * τ / 2` nats, and the tracker
integrates to `k * D * τ² / 2`.  Both TV hypotheses are necessary: the predictor
term is capped by `min`, so bounding only the environmental branch does not bound
the minimum. -/
theorem continuous_predictiveAnchored_diffusion_floor {Ω : Type*} [MeasurableSpace Ω]
    (F : Measure Ω → Measure Ω) [PreservesProbability F]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ) (D : ℝ≥0∞)
    (htrack : ∀ s, a.M s = e.E s)
    (hTV₁ : ∀ s ∈ Set.Icc (t - a.τ) t,
      D * ENNReal.ofReal a.τ ≤ (etvDist (e.E s) (F (e.E (s - a.τ)))) ^ 2)
    (hTV₂ : ∀ s ∈ Set.Icc (t - a.τ) t,
      D * ENNReal.ofReal a.τ ≤ (etvDist (e.E s) (F (a.M (s - a.τ)))) ^ 2) :
    a.k * (D * (ENNReal.ofReal a.τ) ^ 2 / 2) ≤
      continuousPredictiveAnchoredConsciousness F a e t := by
  have hpoint : ∀ s ∈ Set.Icc (t - a.τ) t,
      D * ENNReal.ofReal a.τ / 2 ≤ continuousPredictiveAnchoredWork F a e s := by
    intro s hs
    have hdiv (μ : Measure Ω) [IsProbabilityMeasure μ]
        (htv : D * ENNReal.ofReal a.τ ≤ (etvDist (e.E s) μ) ^ 2) :
        D * ENNReal.ofReal a.τ / 2 ≤ klDiv (e.E s) μ := by
      have hpin := etvDist_sq_le_two_klDiv (e.E s) μ
      have hle : D * ENNReal.ofReal a.τ ≤ 2 * klDiv (e.E s) μ :=
        le_trans htv hpin
      rw [ENNReal.div_le_iff_le_mul (Or.inl (by norm_num : (2 : ℝ≥0∞) ≠ 0))
        (Or.inl (by norm_num : (2 : ℝ≥0∞) ≠ ∞))]
      rw [mul_comm (klDiv (e.E s) μ) 2]
      exact hle
    have h1 := hdiv (F (e.E (s - a.τ))) (hTV₁ s hs)
    have h2 := hdiv (F (a.M (s - a.τ))) (hTV₂ s hs)
    rw [continuousPredictiveAnchoredWork, htrack s]
    simp only [klDiv_self, tsub_zero]
    exact le_min h1 h2
  have hInt : ∫⁻ s in Set.Icc (t - a.τ) t,
        D * ENNReal.ofReal a.τ / 2 ∂volume ≤
      ∫⁻ s in Set.Icc (t - a.τ) t,
        continuousPredictiveAnchoredWork F a e s ∂volume :=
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
          continuousPredictiveAnchoredWork F a e s ∂volume := by
          rw [← hconst]
          gcongr
    _ = continuousPredictiveAnchoredConsciousness F a e t := rfl

/-! ## Signed anchored diagnostic -/

/-- Under the thermostat condition and finiteness, signed anchored
consciousness is nonpositive. -/
theorem signedAnchored_thermostat_nonpos {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (h : ∀ s ∈ Finset.Icc (t - a.τ) t,
      klDiv (e.E s) (e.E (s - a.τ)) ≤ klDiv (e.E s) (a.M s))
    (hfin : ∀ s, klDiv (e.E s) (e.E (s - a.τ)) ≠ ⊤ ∧
      klDiv (e.E s) (a.M (s - a.τ)) ≠ ⊤ ∧
      klDiv (e.E s) (a.M s) ≠ ⊤) :
    signedAnchoredConsciousness a e t ≤ 0 := by
  have hterm : ∀ s ∈ Finset.Icc (t - a.τ) t, signedAnchoredWork a e s ≤ 0 := by
    intro s hs
    have hle : min (klDiv (e.E s) (e.E (s - a.τ)))
        (klDiv (e.E s) (a.M (s - a.τ))) ≤ klDiv (e.E s) (a.M s) :=
      le_trans (min_le_left _ _) (h s hs)
    have hmin_ne : min (klDiv (e.E s) (e.E (s - a.τ)))
        (klDiv (e.E s) (a.M (s - a.τ))) ≠ ⊤ :=
      ne_top_of_le_ne_top (hfin s).1 (min_le_left _ _)
    have hreal : (min (klDiv (e.E s) (e.E (s - a.τ)))
        (klDiv (e.E s) (a.M (s - a.τ)))).toReal ≤
        (klDiv (e.E s) (a.M s)).toReal :=
      (ENNReal.toReal_le_toReal hmin_ne (hfin s).2.2).2 hle
    rw [ENNReal.toReal_min (hfin s).1 (hfin s).2.1] at hreal
    unfold signedAnchoredWork
    linarith
  have hsum : ∑ s ∈ Finset.Icc (t - a.τ) t, signedAnchoredWork a e s ≤ 0 :=
    Finset.sum_nonpos hterm
  exact mul_nonpos_of_nonneg_of_nonpos ENNReal.toReal_nonneg hsum

/-- For an optimal tracker, the signed anchored diagnostic is the real version
of the nonnegative anchored functional. -/
theorem signedAnchored_optimal_eq {Ω : Type*} [MeasurableSpace Ω]
    (a : Agent Ω) (e : Environment Ω) (t : ℕ)
    (htrack : ∀ s, a.M s = e.E s)
    (hfin : ∀ s, klDiv (e.E s) (e.E (s - a.τ)) ≠ ⊤)
    (hk : a.k ≠ ⊤) :
    ENNReal.ofReal (signedAnchoredConsciousness a e t) =
      anchoredConsciousness a e t := by
  have hterm : ∀ s, signedAnchoredWork a e s =
      (klDiv (e.E s) (e.E (s - a.τ))).toReal := by
    intro s
    simp [signedAnchoredWork, htrack, min_self, klDiv_self]
  have hsum : ∑ s ∈ Finset.Icc (t - a.τ) t, signedAnchoredWork a e s =
      ∑ s ∈ Finset.Icc (t - a.τ) t,
        (klDiv (e.E s) (e.E (s - a.τ))).toReal := by
    exact Finset.sum_congr rfl (fun s _hs => hterm s)
  have hactive : anchoredConsciousness a e t =
      a.k * ∑ s ∈ Finset.Icc (t - a.τ) t,
        klDiv (e.E s) (e.E (s - a.τ)) := by
    have hwork : ∀ s, anchoredWork a e s = klDiv (e.E s) (e.E (s - a.τ)) := by
      intro s
      simp [anchoredWork, htrack, min_self, klDiv_self]
    simp [anchoredConsciousness, hwork]
  rw [signedAnchoredConsciousness, hsum, hactive]
  rw [ENNReal.ofReal_mul ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hk]
  congr 1
  rw [ENNReal.ofReal_sum_of_nonneg (fun s _hs => ENNReal.toReal_nonneg)]
  exact Finset.sum_congr rfl (fun s _hs => ENNReal.ofReal_toReal (hfin s))

end LagConsciousness
