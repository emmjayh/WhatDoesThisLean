/-
Copyright (c) 2026 Lag-as-Consciousness contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Lag-as-Consciousness contributors
-/
module

public import LagConsciousness.Basic
public import LagConsciousness.Dynamics
public import LagConsciousness.Pollard
public import LagConsciousness.Pinsker
public import LagConsciousness.Bounds
public import LagConsciousness.Continuous
public import LagConsciousness.Coupled
public import LagConsciousness.Metabolic
public import LagConsciousness.Predictive
public import LagConsciousness.Adversarial
public import LagConsciousness.MultiAgent
public import LagConsciousness.V2
public import LagConsciousness.Anchored
public import LagConsciousness.V3

/-!
# Lag-as-Consciousness

A zero-`sorry` formalization of consciousness as the thermodynamic and
information-theoretic work required to reconcile a delayed internal predictive
model with a non-stationary external environment over a temporal lag `τ`.

* `Basic.lean`: raw epistemic gap and baseline vanishing/positivity theorems.
* `Dynamics.lean`: net divergence reduction, solving the Rock Problem and the
  Noise-Generator Problem.
* `Pollard.lean`: the pointwise bound `3(x-1)²/(2x+4) ≤ klFun x`.
* `Pinsker.lean`: Pinsker's inequality `etvDist² ≤ 2 klDiv`.
* `Bounds.lean`: the quantitative drift lower bound `C ≥ 2 k ε²`.
* `Continuous.lean`: the continuous-time lift and the cubic scaling law
  `C ≥ k v² τ³ / 2`.
* `Anchored.lean`: the reality-anchored v2 functional and its sabotage/
  thermostat theorems.
* `V3.lean`: the reference-anchored v3 functional, which closes the blind
  oscillator and reduces to v2 inside the coherence time.
-/
