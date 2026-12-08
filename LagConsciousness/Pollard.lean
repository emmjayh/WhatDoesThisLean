/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import Mathlib.InformationTheory.KullbackLeibler.KLFun
public import Mathlib.Analysis.Convex.Deriv

/-! # Pollard's pointwise bound for `klFun`

We prove the pointwise inequality
`3 * (x - 1) ^ 2 / (2 * x + 4) ≤ klFun x` for all `x ≥ 0`.
-/

@[expose] public section

open Real

namespace LagConsciousness

/-- The difference between `klFun` and Pollard's quadratic rational lower bound. -/
noncomputable def pollardG (x : ℝ) : ℝ :=
  InformationTheory.klFun x - (3 / 2 : ℝ) * ((x - 1) ^ 2 / (x + 2))

/-- The derivative of `pollardG` on `(0, ∞)`. -/
noncomputable def pollardG' (x : ℝ) : ℝ :=
  Real.log x - (3 / 2 : ℝ) * ((x - 1) * (x + 5) / (x + 2) ^ 2)

/-- The second derivative of `pollardG` on `(0, ∞)`. -/
noncomputable def pollardG'' (x : ℝ) : ℝ :=
  (x - 1) ^ 2 * (x + 8) / (x * (x + 2) ^ 3)

private lemma hasDerivAt_pollardG_rat {x : ℝ} (hx : 0 < x) :
    HasDerivAt (fun y : ℝ => (3 / 2 : ℝ) * ((y - 1) ^ 2 / (y + 2)))
      ((3 / 2 : ℝ) * ((x - 1) * (x + 5) / (x + 2) ^ 2)) x := by
  have hnum : HasDerivAt (fun y : ℝ => (y - 1) ^ 2) (2 * (x - 1)) x := by
    have h1 : HasDerivAt (fun y : ℝ => y - 1) 1 x := (hasDerivAt_id x).sub_const 1
    convert h1.pow 2 using 1
    ring
  have hden : HasDerivAt (fun y : ℝ => y + 2) 1 x := (hasDerivAt_id x).add_const 2
  have hx2 : x + 2 ≠ 0 := by positivity
  have h := (hnum.div hden hx2).const_mul (3 / 2 : ℝ)
  refine h.congr_deriv ?_
  field_simp [hx2]
  ring

private lemma hasDerivAt_pollardG' {x : ℝ} (hx : 0 < x) :
    HasDerivAt pollardG' (pollardG'' x) x := by
  have hlog : HasDerivAt Real.log x⁻¹ x := Real.hasDerivAt_log (ne_of_gt hx)
  have hrat :
      HasDerivAt (fun y : ℝ => (3 / 2 : ℝ) * ((y - 1) * (y + 5) / (y + 2) ^ 2))
        (27 / (x + 2) ^ 3) x := by
    have hnum : HasDerivAt (fun y : ℝ => (y - 1) * (y + 5)) (2 * x + 4) x := by
      have h1 : HasDerivAt (fun y : ℝ => y - 1) 1 x := (hasDerivAt_id x).sub_const 1
      have h2 : HasDerivAt (fun y : ℝ => y + 5) 1 x := (hasDerivAt_id x).add_const 5
      have h := h1.mul h2
      convert h using 1
      ring
    have hden : HasDerivAt (fun y : ℝ => (y + 2) ^ 2) (2 * (x + 2)) x := by
      have h1 : HasDerivAt (fun y : ℝ => y + 2) 1 x := (hasDerivAt_id x).add_const 2
      convert h1.pow 2 using 1
      ring
    have hx2 : x + 2 ≠ 0 := by positivity
    have h := (hnum.div hden (pow_ne_zero 2 hx2)).const_mul (3 / 2 : ℝ)
    refine h.congr_deriv ?_
    field_simp [hx2]
    ring
  have h := hlog.sub hrat
  refine h.congr_deriv ?_
  unfold pollardG''
  have hx0 : x ≠ 0 := ne_of_gt hx
  have hx2 : x + 2 ≠ 0 := by positivity
  field_simp [hx0, hx2]
  ring

private lemma pollardG''_nonneg {x : ℝ} (hx : 0 < x) : 0 ≤ pollardG'' x := by
  unfold pollardG''
  positivity

private lemma hasDerivAt_pollardG {x : ℝ} (hx : 0 < x) :
    HasDerivAt pollardG (pollardG' x) x := by
  have hkl : HasDerivAt InformationTheory.klFun (Real.log x) x :=
    InformationTheory.hasDerivAt_klFun (ne_of_gt hx)
  have hrat := hasDerivAt_pollardG_rat hx
  exact hkl.sub hrat

private lemma continuousOn_pollardG : ContinuousOn pollardG (Set.Ioi 0) := by
  have hkl : ContinuousOn (fun x : ℝ => InformationTheory.klFun x) (Set.Ioi 0) :=
    InformationTheory.continuous_klFun.continuousOn
  have hnum : ContinuousOn (fun x : ℝ => (x - 1) ^ 2) (Set.Ioi 0) := by fun_prop
  have hden : ContinuousOn (fun x : ℝ => x + 2) (Set.Ioi 0) := by fun_prop
  have hden_ne : ∀ x ∈ Set.Ioi 0, (fun y : ℝ => y + 2) x ≠ 0 := by
    intro x hx
    have hx' : 0 < x := hx
    positivity
  have hdiv : ContinuousOn (fun x : ℝ => (x - 1) ^ 2 / (x + 2)) (Set.Ioi 0) :=
    hnum.div hden hden_ne
  have hrat : ContinuousOn (fun x : ℝ => (3 / 2 : ℝ) * ((x - 1) ^ 2 / (x + 2)))
      (Set.Ioi 0) := continuousOn_const.mul hdiv
  exact hkl.sub hrat

private lemma convexOn_pollardG : ConvexOn ℝ (Set.Ioi 0) pollardG := by
  refine convexOn_of_hasDerivWithinAt2_nonneg (f := pollardG) (f' := pollardG')
    (f'' := pollardG'') (convex_Ioi 0) continuousOn_pollardG ?_ ?_ ?_
  · intro x hx
    have hx' : 0 < x := by simpa using hx
    exact (hasDerivAt_pollardG hx').hasDerivWithinAt
  · intro x hx
    have hx' : 0 < x := by simpa using hx
    exact (hasDerivAt_pollardG' hx').hasDerivWithinAt
  · intro x hx
    have hx' : 0 < x := by simpa using hx
    exact pollardG''_nonneg hx'

private lemma isMinOn_pollardG : IsMinOn pollardG (Set.Ioi 0) 1 := by
  refine ConvexOn.isMinOn_of_rightDeriv_eq_zero convexOn_pollardG ?_ ?_
  · simp
  · have hd : HasDerivAt pollardG (pollardG' 1) 1 := hasDerivAt_pollardG (by norm_num)
    have h1 : pollardG' 1 = 0 := by
      simp [pollardG']
    rw [hd.hasDerivWithinAt.derivWithin (uniqueDiffWithinAt_Ioi 1), h1]

theorem pollard_bound {x : ℝ} (hx : 0 ≤ x) :
    3 * (x - 1) ^ 2 / (2 * x + 4) ≤ InformationTheory.klFun x := by
  rcases eq_or_lt_of_le hx with rfl | hxpos
  · simp [InformationTheory.klFun_apply]
    norm_num
  · have hmin : pollardG 1 ≤ pollardG x := isMinOn_pollardG hxpos
    have hg1 : pollardG 1 = 0 := by
      unfold pollardG
      simp [InformationTheory.klFun]
    have hnonneg : 0 ≤ pollardG x := by simpa [hg1] using hmin
    unfold pollardG at hnonneg
    have hB : 3 * (x - 1) ^ 2 / (2 * x + 4) =
        (3 / 2 : ℝ) * ((x - 1) ^ 2 / (x + 2)) := by
      field_simp
      ring
    rw [hB]
    linarith

end LagConsciousness
