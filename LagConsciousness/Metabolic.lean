/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Continuous
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Convex.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real

/-!
# The metabolic trade-off: why not evolve zero lag?

The cubic scaling law lower-bounds the window-integrated reconciliation work by

`W_rec(τ) = (1/2) k v² τ³`.

Dividing by the window duration `τ` gives the time-averaged reconciliation power
required by a lagged tracker in a moving world:

`P_rec(τ) = (1/2) k v² τ²`.

Physically reducing latency is not free: hardware/metabolic power is modelled as

`P_hw(τ) = γ τ^{-β}`   (`γ > 0`, `β > 0`),

which blows up as `τ → 0`.  Minimizing

`P_tot(τ) = γ τ^{-β} + (1/2) k v² τ²`

therefore produces a unique strictly positive optimal lag

`τ* = (β γ / (k v²))^{1/(β+2)}`.

The formalization proves positivity of `τ*`, its global minimality on `(0, ∞)`,
and strict positivity of the reconciliation power at `τ*`.  Zero lag is not
free; it is infinitely expensive.
-/

@[expose] public section

open Set MeasureTheory
open scoped ENNReal

namespace LagConsciousness

/-- Hardware/metabolic power cost of maintaining lag `τ`. -/
noncomputable def metabolicHardwarePower (γ β τ : ℝ) : ℝ :=
  γ * τ ^ (-β)

/-- Time-averaged reconciliation power lower bound: window work
`(1/2) k v² τ³` divided by the window duration `τ`. -/
noncomputable def metabolicReconciliationPower (k v τ : ℝ) : ℝ :=
  (1 / 2 : ℝ) * k * v ^ 2 * τ ^ 2

/-- Total power: hardware cost plus reconciliation cost. -/
noncomputable def metabolicTotalPower (γ β k v τ : ℝ) : ℝ :=
  metabolicHardwarePower γ β τ + metabolicReconciliationPower k v τ

/-- The unique positive minimizer of the total power. -/
noncomputable def metabolicOptimalLag (γ β k v : ℝ) : ℝ :=
  (β * γ / (k * v ^ 2)) ^ (1 / (β + 2))

/-- First derivative of the total power on `(0, ∞)`. -/
noncomputable def metabolicTotalPowerDeriv (γ β k v τ : ℝ) : ℝ :=
  -β * γ * τ ^ (-β - 1) + k * v ^ 2 * τ

/-- Second derivative of the total power on `(0, ∞)`. -/
noncomputable def metabolicTotalPowerSecondDeriv (γ β k v τ : ℝ) : ℝ :=
  β * (β + 1) * γ * τ ^ (-β - 2) + k * v ^ 2

private lemma hasDerivAt_metabolicTotalPower {γ β k v τ : ℝ} (hτ : 0 < τ) :
    HasDerivAt (metabolicTotalPower γ β k v) (metabolicTotalPowerDeriv γ β k v τ) τ := by
  have h1 : HasDerivAt (fun t : ℝ => t ^ (-β)) ((-β) * τ ^ (-β - 1)) τ :=
    Real.hasDerivAt_rpow_const (Or.inl hτ.ne')
  have h1' := h1.const_mul γ
  have h2 : HasDerivAt (fun t : ℝ => t ^ (2 : ℕ)) (2 * τ) τ := by
    convert hasDerivAt_pow 2 τ using 1
    ring
  have h2' := h2.const_mul ((1 / 2 : ℝ) * k * v ^ 2)
  have h := h1'.add h2'
  have hfun : ((fun y : ℝ => γ * y ^ (-β)) +
      fun y : ℝ => (1 / 2 : ℝ) * k * v ^ 2 * y ^ 2) =
      metabolicTotalPower γ β k v := by
    funext y
    simp [metabolicTotalPower, metabolicHardwarePower, metabolicReconciliationPower]
  rw [hfun] at h
  refine h.congr_deriv ?_
  unfold metabolicTotalPowerDeriv
  ring

private lemma hasDerivAt_metabolicTotalPowerDeriv {γ β k v τ : ℝ} (hτ : 0 < τ) :
    HasDerivAt (metabolicTotalPowerDeriv γ β k v)
      (metabolicTotalPowerSecondDeriv γ β k v τ) τ := by
  have h1 : HasDerivAt (fun t : ℝ => t ^ (-β - 1)) ((-β - 1) * τ ^ (-β - 1 - 1)) τ :=
    Real.hasDerivAt_rpow_const (Or.inl hτ.ne')
  have h1' := h1.const_mul (-β * γ)
  have h2 : HasDerivAt (fun t : ℝ => t) 1 τ := hasDerivAt_id τ
  have h2' := h2.const_mul (k * v ^ 2)
  have h := h1'.add h2'
  have hfun : ((fun y : ℝ => -β * γ * y ^ (-β - 1)) +
      fun y : ℝ => k * v ^ 2 * y) = metabolicTotalPowerDeriv γ β k v := by
    funext y
    simp [metabolicTotalPowerDeriv]
  rw [hfun] at h
  refine h.congr_deriv ?_
  unfold metabolicTotalPowerSecondDeriv
  have hexp : -β - 1 - 1 = -β - 2 := by ring
  rw [hexp]
  ring

private lemma metabolicTotalPowerSecondDeriv_nonneg {γ β k v τ : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) (hτ : 0 < τ) :
    0 ≤ metabolicTotalPowerSecondDeriv γ β k v τ := by
  have hpow : 0 < τ ^ (-β - 2) := Real.rpow_pos_of_pos hτ _
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  unfold metabolicTotalPowerSecondDeriv
  positivity

private lemma continuousOn_metabolicTotalPower {γ β k v : ℝ} :
    ContinuousOn (metabolicTotalPower γ β k v) (Set.Ioi 0) := by
  have h1 : ContinuousOn (fun t : ℝ => t ^ (-β)) (Set.Ioi 0) :=
    continuousOn_id.rpow_const (fun x hx => Or.inl hx.ne')
  have h2 : ContinuousOn (fun t : ℝ => t ^ (2 : ℕ)) (Set.Ioi 0) := by fun_prop
  unfold metabolicTotalPower metabolicHardwarePower metabolicReconciliationPower
  exact (continuousOn_const.mul h1).add (continuousOn_const.mul h2)

private lemma convexOn_metabolicTotalPower {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    ConvexOn ℝ (Set.Ioi 0) (metabolicTotalPower γ β k v) := by
  refine convexOn_of_hasDerivWithinAt2_nonneg (D := Set.Ioi 0)
    (f := metabolicTotalPower γ β k v)
    (f' := metabolicTotalPowerDeriv γ β k v)
    (f'' := metabolicTotalPowerSecondDeriv γ β k v)
    (convex_Ioi 0) continuousOn_metabolicTotalPower ?_ ?_ ?_
  · intro x hx
    exact (hasDerivAt_metabolicTotalPower (by simpa using hx)).hasDerivWithinAt
  · intro x hx
    exact (hasDerivAt_metabolicTotalPowerDeriv (by simpa using hx)).hasDerivWithinAt
  · intro x hx
    exact metabolicTotalPowerSecondDeriv_nonneg hγ hβ hk hv (by simpa using hx)

/-- The optimal lag is strictly positive whenever `γ, β, k > 0` and `v ≠ 0`. -/
theorem metabolicOptimalLag_pos {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    0 < metabolicOptimalLag γ β k v := by
  unfold metabolicOptimalLag
  apply Real.rpow_pos_of_pos
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  positivity

private lemma metabolicOptimalLag_rpow {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    (metabolicOptimalLag γ β k v) ^ (β + 2) = β * γ / (k * v ^ 2) := by
  unfold metabolicOptimalLag
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  have hbase : 0 < β * γ / (k * v ^ 2) := by positivity
  rw [← Real.rpow_mul hbase.le]
  have hβ2 : β + 2 ≠ 0 := by positivity
  rw [show 1 / (β + 2) * (β + 2) = 1 by field_simp]
  rw [Real.rpow_one]

private lemma metabolicTotalPowerDeriv_optimal {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    metabolicTotalPowerDeriv γ β k v (metabolicOptimalLag γ β k v) = 0 := by
  let τ := metabolicOptimalLag γ β k v
  have hτ : 0 < τ := metabolicOptimalLag_pos hγ hβ hk hv
  have hv2 : v ^ 2 ≠ 0 := pow_ne_zero 2 hv
  have hk0 : k ≠ 0 := hk.ne'
  have hpow : τ ^ (β + 2) = β * γ / (k * v ^ 2) :=
    metabolicOptimalLag_rpow hγ hβ hk hv
  have h1 : τ ^ (-β - 1) * τ ^ (β + 1) = 1 := by
    rw [← Real.rpow_add hτ]
    rw [show -β - 1 + (β + 1) = 0 by ring]
    rw [Real.rpow_zero]
  have h2 : τ * τ ^ (β + 1) = τ ^ (β + 2) := by
    have h := Real.rpow_add hτ 1 (β + 1)
    rw [Real.rpow_one] at h
    rw [← h]
    congr 1
    ring
  have hmul : metabolicTotalPowerDeriv γ β k v τ * τ ^ (β + 1) = 0 := by
    calc
      metabolicTotalPowerDeriv γ β k v τ * τ ^ (β + 1)
          = -β * γ * (τ ^ (-β - 1) * τ ^ (β + 1)) +
              k * v ^ 2 * (τ * τ ^ (β + 1)) := by
            unfold metabolicTotalPowerDeriv
            ring
      _ = -β * γ * 1 + k * v ^ 2 * τ ^ (β + 2) := by rw [h1, h2]
      _ = -β * γ + k * v ^ 2 * (β * γ / (k * v ^ 2)) := by
            rw [hpow]
            ring
      _ = 0 := by
            have hc : k * v ^ 2 * (β * γ / (k * v ^ 2)) = β * γ := by
              field_simp [hk0, hv2]
            rw [hc]
            ring
  have hpos : τ ^ (β + 1) ≠ 0 := (Real.rpow_pos_of_pos hτ _).ne'
  exact (mul_eq_zero.mp hmul).resolve_right hpos

/-- The total power is minimized at `τ*` over all positive lags. -/
theorem metabolic_optimal_lag_isMin {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    IsMinOn (metabolicTotalPower γ β k v) (Set.Ioi 0)
      (metabolicOptimalLag γ β k v) := by
  refine ConvexOn.isMinOn_of_rightDeriv_eq_zero
    (convexOn_metabolicTotalPower hγ hβ hk hv) ?_ ?_
  · simpa using metabolicOptimalLag_pos hγ hβ hk hv
  · have hτ : 0 < metabolicOptimalLag γ β k v :=
      metabolicOptimalLag_pos hγ hβ hk hv
    have hd : HasDerivAt (metabolicTotalPower γ β k v)
        (metabolicTotalPowerDeriv γ β k v (metabolicOptimalLag γ β k v))
        (metabolicOptimalLag γ β k v) := hasDerivAt_metabolicTotalPower hτ
    rw [hd.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ioi _)]
    exact metabolicTotalPowerDeriv_optimal hγ hβ hk hv

/-- The total power at the optimum is strictly positive. -/
theorem metabolic_total_power_positive {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    0 < metabolicTotalPower γ β k v (metabolicOptimalLag γ β k v) := by
  have hτ : 0 < metabolicOptimalLag γ β k v := metabolicOptimalLag_pos hγ hβ hk hv
  have hpow : 0 < (metabolicOptimalLag γ β k v) ^ (-β) :=
    Real.rpow_pos_of_pos hτ _
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  unfold metabolicTotalPower metabolicHardwarePower metabolicReconciliationPower
  positivity

/-- **Consciousness is strictly positive at the optimal lag.**  The trade-off
does not permit `τ = 0`; every finite-energy organism is trapped at `τ* > 0`,
where the reconciliation-power lower bound is strictly positive. -/
theorem metabolic_consciousness_positive {γ β k v : ℝ}
    (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < k) (hv : v ≠ 0) :
    0 < metabolicReconciliationPower k v (metabolicOptimalLag γ β k v) := by
  have hτ : 0 < metabolicOptimalLag γ β k v := metabolicOptimalLag_pos hγ hβ hk hv
  have hv2 : 0 < v ^ 2 := sq_pos_of_ne_zero hv
  unfold metabolicReconciliationPower
  positivity

/-! ## Wiring the optimum back to consciousness

The calculus above only says where the total power is minimized.  The following
theorems plug `τ*` into the already verified continuous cubic law.  They are the
actual punchline: a finite-energy organism forced to operate at `τ* > 0` has
strictly positive active consciousness in any world with nonzero TV drift.
-/

/-- **Optimal-lag consciousness.**  If a continuous agent runs at the metabolic
optimum `τ*` (with its thermodynamic scale `k` and the world's drift speed `v`
matching the metabolic parameters), tracks reality perfectly, and faces TV drift
at least `v τ*` across the specious present, then its active consciousness is
strictly positive.  This is `continuous_cubic_scaling` instantiated at `τ*`. -/
theorem metabolic_optimal_lag_forces_positive_consciousness
    {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (γ β kR vR : ℝ) (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < kR) (hv : 0 < vR)
    (hk_eq : a.k = ENNReal.ofReal kR)
    (hτ_eq : a.τ = metabolicOptimalLag γ β kR vR)
    (htrack : ∀ s, a.M s = e.E s)
    (hdrift : ∀ s ∈ Set.Icc (t - a.τ) t,
      ENNReal.ofReal vR * ENNReal.ofReal a.τ ≤ etvDist (e.E s) (e.E (s - a.τ))) :
    0 < continuousActiveConsciousness a e t := by
  have hτpos : 0 < a.τ := by
    rw [hτ_eq]
    exact metabolicOptimalLag_pos hγ hβ hk (ne_of_gt hv)
  have hcubic := continuous_cubic_scaling a e t (ENNReal.ofReal vR) htrack hdrift
  have hL : 0 < a.k * ((ENNReal.ofReal vR) ^ 2 * (ENNReal.ofReal a.τ) ^ 3 / 2) := by
    have hvE : 0 < ENNReal.ofReal vR := ENNReal.ofReal_pos.mpr hv
    have hτE : 0 < ENNReal.ofReal a.τ := ENNReal.ofReal_pos.mpr hτpos
    have hprod : 0 < (ENNReal.ofReal vR) ^ 2 * (ENNReal.ofReal a.τ) ^ 3 :=
      ENNReal.mul_pos (pow_ne_zero 2 hvE.ne') (pow_ne_zero 3 hτE.ne')
    have hdiv : 0 < (ENNReal.ofReal vR) ^ 2 * (ENNReal.ofReal a.τ) ^ 3 / 2 :=
      ENNReal.div_pos hprod.ne' (by norm_num : (2 : ℝ≥0∞) ≠ ∞)
    have hkE : 0 < a.k := by
      rw [hk_eq]
      exact ENNReal.ofReal_pos.mpr hk
    exact ENNReal.mul_pos hkE.ne' hdiv.ne'
  exact lt_of_lt_of_le hL hcubic

/-- **Metabolic trade-off punchline.**  The total power is globally minimized at
the strictly positive lag `τ*`, and at that lag the agent has strictly positive
active consciousness.  Zero lag is not an evolutionary escape: it is infinitely
expensive. -/
theorem metabolic_tradeoff_forces_positive_consciousness
    {Ω : Type*} [MeasurableSpace Ω]
    (a : ContinuousAgent Ω) (e : ContinuousEnvironment Ω) (t : ℝ)
    (γ β kR vR : ℝ) (hγ : 0 < γ) (hβ : 0 < β) (hk : 0 < kR) (hv : 0 < vR)
    (hk_eq : a.k = ENNReal.ofReal kR)
    (hτ_eq : a.τ = metabolicOptimalLag γ β kR vR)
    (htrack : ∀ s, a.M s = e.E s)
    (hdrift : ∀ s ∈ Set.Icc (t - a.τ) t,
      ENNReal.ofReal vR * ENNReal.ofReal a.τ ≤ etvDist (e.E s) (e.E (s - a.τ))) :
    IsMinOn (metabolicTotalPower γ β kR vR) (Set.Ioi 0)
      (metabolicOptimalLag γ β kR vR) ∧
    0 < continuousActiveConsciousness a e t :=
  ⟨metabolic_optimal_lag_isMin hγ hβ hk (ne_of_gt hv),
    metabolic_optimal_lag_forces_positive_consciousness a e t γ β kR vR
      hγ hβ hk hv hk_eq hτ_eq htrack hdrift⟩

end LagConsciousness
