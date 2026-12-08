# Lag-as-Consciousness

A zero-`sorry` Lean 4 + Mathlib formalization of consciousness as the
information-theoretic **reconciliation work** required to close the temporal gap
between a delayed internal predictive model and a non-stationary external world.

The formalization deliberately bypasses qualia.  It treats awareness as physical
agency: the divergence reduction actually achieved when an agent updates its model
across an irreducible processing lag `τ > 0`.

## Build

```bash
lake exe cache get
lake build
```

Toolchain: `leanprover/lean4:v4.36.0`, Mathlib `v4.36.0`.

## Model

Reality and the agent are time-indexed families of probability measures on a
measurable space `Ω`:

```lean
structure Environment (Ω) [MeasurableSpace Ω] where
  E : ℕ → Measure Ω
  isProb : ∀ t, IsProbabilityMeasure (E t)

structure Agent (Ω) [MeasurableSpace Ω] where
  M : ℕ → Measure Ω
  isProb : ∀ t, IsProbabilityMeasure (M t)
  τ : ℕ
  k : ℝ≥0∞
  k_pos : 0 < k
```

The instantaneous epistemic gap is Mathlib's measure-theoretic KL divergence

```
epistemicGap a e t = klDiv (e.E t) (a.M (t - a.τ)).
```

The specious present is the window `[t - τ, t]`.

## Solving the Rock Problem

Raw KL mismatch is not consciousness: a rock with a frozen, mismatched model has a
large `epistemicGap` but does no reconciliation.  `Dynamics.lean` therefore defines
the **net divergence reduction**

```
divergenceReduction a e s =
  klDiv (e.E s) (a.M (s - a.τ)) - klDiv (e.E s) (a.M s)
```

using truncated subtraction in `ℝ≥0∞`, and integrates it:

```
activeConsciousness a e t = k * ∑ s ∈ Finset.Icc (t - a.τ) t, divergenceReduction a e s.
```

Consequences, all proved:

| Theorem | Meaning |
|---|---|
| `rock_has_zero_consciousness` | a frozen model has `C = 0`, however large its raw gap |
| `thrashing_has_zero_consciousness` | a non-improving / divergence-worsening updater has `C = 0` |
| `zero_lag_active_collapse` | `τ = 0 ⇒ C = 0` |
| `static_world_active_vanishes` | stationary world + converged model `⇒ C = 0` |
| `active_tracker_positive` | perfect tracking of a drifting world `⇒ C > 0` |

The model-update *cost* `klDiv (M s) (M (s - τ))` is kept as the diagnostic
`modelUpdateCost`, but is deliberately **not** added to consciousness: otherwise a
random noise generator would score positively.  Wasted motion is not awareness.

## Pinsker's inequality

Mathlib v4.36 has both `InformationTheory.klDiv` and `MeasureTheory.etvDist`, but no
inequality relating them.  `Pinsker.lean` proves the sharp bound

```
(etvDist μ ν)^2 ≤ 2 * klDiv μ ν
```

for probability measures.  The proof uses Pollard's pointwise bound

```
3 (x - 1)^2 / (2x + 4) ≤ klFun x        (x ≥ 0)
```

(`Pollard.lean`, by convexity/calculus of `klFun x = x log x + 1 - x`) together
with Cauchy–Schwarz/Hölder for `lintegral`.  Working in `ℝ≥0∞` throughout avoids
every `Integrable` side condition: if a lintegral is `⊤`, the inequality is still
true.

In Mathlib's normalization, `tvDist` is the unnormalized `L¹` total variation
(`2 * sup_A |μ A - ν A|`), so the bound is equivalently `tvDist² ≤ 2 klDiv`.

## Quantitative drift bound

`Bounds.lean` combines the two ingredients.  If a perfect tracker faces normalized
total-variation drift at least `ε` across the lag, then

```
2 * k * ε² ≤ activeConsciousness a e t
```

(`drift_velocity_lower_bound`).

Here `ε` is normalized total variation (`[0,1]`-valued).  The continuous section
below instead uses the unnormalized `etvDist` speed `v`, with `ε = v τ / 2`
across a lag; the factor `2` is the only convention change.

## Continuous time and the cubic scaling law

`Continuous.lean` replaces `ℕ` by `ℝ`, the `Finset` sum by a Lebesgue integral over
`Set.Icc (t - τ) t`, and reproves the vanishing theorems.  Its main result is

```
continuous_cubic_scaling :
  a.k * (v^2 * (ofReal a.τ)^3 / 2) ≤ continuousActiveConsciousness a e t
```

for an optimal causal tracker facing unnormalized `etvDist` drift speed `v`
(twice the usual `[0,1]`-valued total-variation speed).  `Bounds.lean` states the
same pointwise bound as `2 k ε²` in normalized units, with `ε = v τ / 2`;
`Continuous.lean` uses `v` directly in unnormalized `etvDist` units.  Doubling the
processing lag increases the lower bound on reconciliation work by a factor of
eight, until tracking breaks down.

## Signed diagnostic

`Dynamics.lean` also defines the unclamped real-valued diagnostic

```
signedDivergenceReduction a e s =
  (klDiv (E s) (M (s - τ))).toReal - (klDiv (E s) (M s)).toReal
signedActiveConsciousness a e t = a.k.toReal * ∑ s ∈ [t-τ,t], signedDivergenceReduction a e s
```

proved invariants:

| Theorem | Meaning |
|---|---|
| `signed_rock_has_zero_consciousness` | frozen model `⇒ 0` |
| `signed_zero_lag_collapse` | `τ = 0 ⇒ 0` |
| `signed_thrashing_nonpos` | non-improving updates + finite KLs `⇒ ≤ 0` |
| `signed_optimal_tracker_eq_active` | optimal tracker + finite gap + finite `k` `⇒ ofReal (signed C) = activeConsciousness` |

The finiteness hypotheses are explicit because `.toReal` is only lossless away
from `⊤`.  The equality in the last row transfers the Pinsker lower bound and
the `τ³`/`v²` scaling laws to the signed diagnostic.

## Zeno back-action

`Coupled.lean` formalizes the causally lagged observer-effect rule

```
zenoStep α μ ν = ((1 - α : ℝ≥0) : ℝ≥0∞) • μ + (α : ℝ≥0∞) • ν
E_{t+1} = zenoStep α (T (E_t)) (M (t - τ))
```

with `α ≤ 1`, `T` preserving probability measures, and the back-action using
the delayed model `M (t - τ)`.  The predicates `IsZenoCoupled` (full history),
`IsZenoCoupledFrom t₀`, and `IsZenoCoupledAfterLag` make the causal indexing
explicit.

Main results:

* `zenoStep_isProbabilityMeasure`: convex combinations of probability measures
  are probability measures.
* `zeno_alpha_zero`: `α = 0` recovers the uncoupled drift `T (E_t)`.
* `zeno_alpha_one_initial_constant`: full-history `α = 1` coupling already forces
  the constant initial segment `E_0 = E_1 = ... = E_τ`, because `t - τ`
  truncates to `0` for `t ≤ τ`.  This is a `ℕ`-boundary condition, not a
  dynamical prediction.
* `zeno_alpha_one_freeze`: under that constant initial history, full-history
  `α = 1` coupling with an optimal tracker keeps the world at `E_0` and gives
  `C = 0`.  Read it as a **boundary freeze**, not a generic dynamical collapse.
* `zeno_alpha_one_zero_lag`: at `τ = 0` there is no truncated window;
  `E_{t+1} = E_t`, a genuine fixed-point collapse.
* `zeno_alpha_one_periodic`: after the lag, with non-constant initial history,
  `α = 1` gives the periodic echo `E (s + (τ + 1)) = E s`.
* `zeno_alpha_one_echo_positive`: with `τ > 0` and `E τ ≠ E 0`, the echo orbit
  sustains `0 < activeConsciousness` at every return time `τ + n(τ + 1)`.
* `zeno_etvDist_step_bound`: the single-step convex total-variation bound
  `etvDist (E_{t+1}, E_t) ≤ (1-α) etvDist (T E_t, E_t) + α etvDist (M_{t-τ}, E_t)`.
* `zeno_zero_lag_suppression`: at `τ = 0` with a perfect tracker, the bound is
  an **equality**:
  `etvDist (E_{t+1}, E_t) = (1-α) etvDist (T E_t, E_t)`.
* `coupled_rock_still_zero`: a frozen rock still has `C = 0` even when the Zeno
  coupling actively perturbs the environment.

## Predictive coding: identity, autopilot, and the diffusion floor

`Predictive.lean` replaces the zero-order hold with a forward model
`F : Measure Ω → Measure Ω` (the `τ`-step predictor `F_τ`).  It keeps the three
regimes separate:

| Theorem | Regime |
|---|---|
| `predictive_id_eq_active` / `continuous_predictive_id_eq_active` | `F = id` reduces exactly to `activeConsciousness`, hence to the `τ³` law |
| `autopilot_has_zero_consciousness` / `continuous_autopilot_has_zero_consciousness` | if `F (M (s-τ)) = E s` on the window, predictive work is exactly `0`, even with arbitrary post-update `M s` |
| `predictive_rock_has_zero_consciousness` / `continuous_predictive_rock_has_zero_consciousness` | frozen model + trivial predictor `F (M 0) = M 0` ⇒ `0` |
| `continuous_predictive_diffusion_floor` | **both** the reality-prediction and model-prediction branches satisfy `D τ ≤ etvDist²` ⇒ `C ≥ k D τ² / 2`; one branch alone does not bound the `min` |

The diffusion floor uses Mathlib’s unnormalized `etvDist` (`L¹` total variation):
`etvDist² ≤ 2 klDiv` gives `klDiv ≥ D τ / 2` per instant, and integrating over
`[t-τ, t]` gives `C ≥ k D τ² / 2`.  The horizon is the constant `a.τ`, not
`s - t₀`.  The theorem takes **two** TV hypotheses (`hTV₁` for the
reality-prediction branch, `hTV₂` for the model-prediction branch) because the
predictor term is capped by a `min`; bounding only the environmental branch
would leave the model branch free.

## Metabolic trade-off: why not evolve `τ = 0`?

`Metabolic.lean` closes the evolutionary loophole.  Hardware power is modelled by
`γ τ^{-β}` (`γ, β > 0`), which blows up as `τ → 0`.  The cubic law lower-bounds
the **window-integrated work** by `(1/2) k v² τ³`; dividing by the window duration
`τ` gives the time-averaged reconciliation power `(1/2) k v² τ²`.  The total

```
P_tot(τ) = γ τ^{-β} + (1/2) k v² τ²
```

has the unique positive minimizer

```
τ* = (β γ / (k v²))^{1/(β+2)}.
```

Proved:

| Theorem | Meaning |
|---|---|
| `metabolicOptimalLag_pos` | `τ* > 0` |
| `metabolic_optimal_lag_isMin` | `τ*` globally minimizes `P_tot` on `(0, ∞)` |
| `metabolic_total_power_positive` | `P_tot(τ*) > 0` |
| `metabolic_consciousness_positive` | reconciliation power at `τ*` is strictly positive |
| `metabolic_optimal_lag_forces_positive_consciousness` | **wires `τ*` into `continuous_cubic_scaling`** to prove `0 < continuousActiveConsciousness` |
| `metabolic_tradeoff_forces_positive_consciousness` | combines the minimization and the positive-consciousness conclusion |

The last two are the punchline: this is not a standalone calculus lemma.  The
agent's `k` is tied to the metabolic `k` by `a.k = ofReal k`, and `a.τ` is tied
to `τ*`; the drift hypothesis is exactly that of `continuous_cubic_scaling`.
Zero lag is not an evolutionary escape — it is infinitely expensive.

## Multi-agent coupling

`MultiAgent.lean` formalizes both simulated regimes.

**Shared environment.** `twoAgentZenoStep αA αB μT μA μB` is the three-way
convex combination, with `αA + αB ≤ 1`.  Proved:

* `twoAgentZenoStep_isProbabilityMeasure`
* `twoAgentZenoStep_alphaB_zero` / `twoAgentZenoStep_both_zero`
* `twoAgent_zeno_etvDist_step_bound` — the three-term TV convexity bound
* `twoAgent_fast_anchor_bound` — a zero-lag fast tracker removes the `αA` term
* `twoAgent_both_zero_lag_suppression` — exact equality when both trackers have
  zero lag
* `twoAgent_coupled_rock_still_zero` — a frozen Agent B still has `C = 0`

**Mutual echo chamber.** `IsMutualEchoFrom t₀ a b eA eB` and
`IsMutualEchoAfterLag` encode the direct coupling.  Proved:

* `mutual_echo_common_init_freeze` — common initial state + trackers ⇒ both
  worlds collapse to that state and both `C` vanish
* `mutual_echo_period` — for `s ≥ t₀`, `τ_A + τ_B + 2` is **a** period; the
  theorem does not assert minimality (constant initial histories have minimal
  period `1`, and symmetric histories can have proper divisors)
* `mutual_echo_sustains_consciousness` / `_B` — a non-constant lagged history
  forces `0 < C` at every return time for Agent A / Agent B

The simulation detects the recurrence (`(2,2) → 6`, `(2,12) → 16`, `(12,12) → 26`),
the common-init fixed point, and the two-agent shared-environment trade-off
(selective stabilization at `τ_B = 12`; 7.4% fast-agent inflation at
`τ_B = 20, α_B = 0.5`).

## v2 Reality-Anchored Functional (`Anchored.lean`)

The final v2 functional uses the **uncontrollable one-lag ceiling** as its
reality anchor:

```
anchoredWork = min (KL(E_s ‖ E_{s-τ})) (KL(E_s ‖ M_{s-τ})) - KL(E_s ‖ M_s)
anchoredConsciousness = k * Σ_{s ∈ [t-τ,t]} anchoredWork
ρ = anchoredConsciousness / (k * Σ KL(E_s ‖ E_{s-τ}))
```

This is the exploit-closing construction for the sabotage-reset and thermostat
family: the delayed model's error is capped by how wrong reality is against
itself one lag earlier, so a sabotage-reset cannot bank more than the nowcaster
ceiling; the pure-delay thermostat cancels to zero; and a static world has
ceiling zero for *every* agent.  It is not a universal adversarial baseline; the
blind-oscillator caveat below shows why a marginal/uniform term is still needed.

Proved in `Anchored.lean`:

| Theorem | Meaning |
|---|---|
| `anchoredWork_le_divergenceReduction` | v2 work ≤ v1 net reduction; `anchoredConsciousness ≤ activeConsciousness` |
| `anchored_eq_active_of_optimal` | optimal tracker ⇒ v2 = v1, inheriting Pinsker, `drift_velocity_lower_bound`, the cubic law, the metabolic optimum, and Zeno/echo results |
| `anchored_rock_zero`, `anchored_thrashing_zero`, `anchored_zero_lag_zero` | all v1 vanishing invariants hold |
| `anchored_static_world_zero` | **stronger:** constant reality ⇒ zero for every agent, no converged-model hypothesis |
| `anchored_le_optimal_ceiling` | **ceiling bound:** every agent ≤ the one-lag nowcaster ceiling; this caps sabotage but does not force zero work (see the blind oscillator) |
| `delayed_thermostat_zero_anchored` | pure delay / sluggish thermostat ⇒ exactly `0` |
| `anchored_monotone_in_accuracy` | causal non-clairvoyant regime: better post-update model ⇒ no **smaller** v2 work (`C(a₂) ≤ C(a₁)`) |
| `captureRatio_le_one` | `ρ ≤ 1` under a nonzero, **finite** denominator (`h0`, `htop`); in `ℝ≥0∞`, `⊤ / ⊤ = 0`, so finiteness is needed for an optimal tracker to receive `ρ = 1` |
| `predictiveAnchored_id`, `predictiveAnchored_autopilot_zero`, `predictiveAnchored_le_ceiling` | predictive v2 inherits identity, autopilot, and the ceiling |
| `continuous_predictiveAnchored_diffusion_floor` | **both** reality- and model-prediction TV residuals satisfy `D τ ≤ etvDist²` ⇒ `C ≥ k D τ² / 2`; one branch alone does not bound the `min` |
| `signedAnchored_thermostat_nonpos`, `signedAnchored_optimal_eq` | signed diagnostic collapses thermostats and is lossless for trackers |

### Adversarial v2 benchmark (`simulation/adversarial_v2_sim.py`)

Exact same parameters/seeds as `adversarial_sim.py`, replacing `C` with
`C_anchored` and `η` with `ρ`:

| benchmark | v1 result | v2 anchored result |
|---|---|---|
| Gaussian lead, `β ≤ 0` | positive / unbounded thermostat premium | **0** |
| Gaussian lead, `β ∈ [0,1]` | `3-2β` shape, thermostat beats nowcaster | **`τ c β(2-β)`**, exact match, unique peak `β=1`; `ρ ∈ [0,1]` |
| Sluggish EMA (`α=0.01…0.9`) | `C → ∞` as `α → 0` | **`C_anchored = 0`** for every `α`; signed `→ -∞` |
| Adaptive world model, `σ_s=0.1` | better `W` lowers `C` | **better `W` raises `C`**: `0.0458 (W=2) → 0.1727 (W=64)`; EMA stays `0` |
| Sabotage reset, `ε=0.3,1e-4,1e-8` | `C` diverges `~ log(1/ε)` | **`C_anchored = 0`**; signed `-4.84, -37.0, -74.0` (static ceiling is zero) |
| Sabotage reset, **moving** ring (nonzero ceiling) | `C` diverges | ratio `0.4979` at `ε=1e-4,1e-8` (≤0.5); `ε=0.3` gives `0.5031` because **11.49%** of sabotage steps still satisfy `KL(E_s‖B) < KL(E_s‖E_{s-τ})` and score mean work `0.00851`, not because of window alignment; signed `-28.9, -64.8` |
| i.i.d. noise, `τ=1..12` | ratchet positive | `C_anchored=0` for `τ≤4`; positive for `τ≥5`; `C_signed` stays negative through `τ=9`, turning positive at `τ=10` |
| Blind oscillator (uniform/garbage, zero input) | blind agent can score on noise | **positive from `τ=6`**: `1.303, 3.733, 7.068` at `τ=6,7,8`; blocked by v3’s reference term (see below) |
| Divergence swap | thermostat premium `2^p-1` | **thermostat `C=0` for every divergence**; optimal tracker slopes `1.98–2.00` (`p=1`), `2.94–2.99` (`p=2`), `4.99` (`p=4`) |

**Window normalization.** `C` in these tables is the trapezoidal integral over
`[t-τ, t]` (length `τ`), matching the continuous Lean theorem.  The Gaussian
theory column therefore carries `τ`, not `τ+1`; the literal discrete
`Finset.Icc` sum has `τ+1` points (the endpoint correction is why the raw
integer-sum fit in `simulation/README.md` is `2.6786` rather than `3`).  The
theory column is `τ c β(2-β)` for `0 ≤ β ≤ 1`, `τ c (3-2β)` for `1 < β < 1.5`,
and `0` beyond, with `c = v²/(2σ²)`; the `β=1.25` row is `0.2048`, not `0`.

Full tables: `simulation/ADVERSARIAL_V2.md`, `simulation/adversarial_v2/`.

**Honest scope.** The anchored functional closes the thermostat and
sabotage-reset attacks, but not every adversarial baseline: the blind oscillator
still scores under v2, which is why v3 adds a marginal/uniform term.  Nor does
the anchored functional make `τ³` a KL-specific law. The exponent is
the homogeneity of the chosen divergence: `τ^(p+1)` for a divergence behaving
like `δ^p`. KL is the `p = 2` member and supplies the Pinsker/Landauer anchor
(`etvDist² ≤ 2 KL`); the cubic exponent itself is not evidence of a uniquely
KL-based theory. The v2 results should be read with that distinction.

**Coherence-time crossover (i.i.d. noise).** On the `κ=8, v=0.12` ring, the
exact von Mises KL is `κ (I₁(κ)/I₀(κ)) (1 - cos(vτ))`; with
`I₁(8)/I₀(8) ≈ 0.9355`, this is `≈1.857` nats at `τ=6` and `≈2.488` at `τ=7`.
It crosses the `≈1.991`-nat mean KL of a random Dirichlet draw between `τ=6`
and `τ=7`. Past that coherence time, the stale reality `E_{s-τ}` is a worse
anchor than diffuse high-entropy noise, so random draws legitimately beat it in
expectation; this is a real information-theoretic boundary, not a bug.

The boundary is not specific to random draws. A deterministic blind agent with
zero sensory input that alternates between the uniform prior `U` and a garbage
spike every `τ` steps scores `KL(E_s‖E_{s-τ}) - KL(E_s‖U) > 0` on the `U` blocks
once the ceiling exceeds `KL(E_s‖U)`. On this ring `KL(E_s‖U) ≈ 1.424`, so the
blind oscillator starts scoring at `τ=6` (`C ≈ 1.303`), earlier than the
Dirichlet crossing; see `simulation/ADVERSARIAL_V2.md`. The v3 functional in
`V3.lean` does exactly this: adding the stationary marginal/uniform baseline to
the `min` blocks the oscillator and leaves v2 unchanged inside the coherence
time.

## v3 reference-anchored functional (`V3.lean`)

The v3 anchor adds a fixed reference model `Ebar` — the stationary marginal, or
the uniform prior `U` on the symmetric ring — to the `min`:

```
v3Anchor = min (KL(E_s ‖ E_{s-τ})) (KL(E_s ‖ Ebar))
v3Work   = min v3Anchor (KL(E_s ‖ M_{s-τ})) - KL(E_s ‖ M_s)
```

Proved:

| Theorem | Meaning |
|---|---|
| `v3Work_le_anchoredWork`, `v3Consciousness_le_anchoredConsciousness` | adding the reference term can only lower work |
| `v3Work_le_reference`, `v3Consciousness_le_referenceBaseline` | the fixed-reference baseline caps v3 |
| `v3Work_eq_anchored_of_coherence`, `v3Consciousness_eq_anchored_of_coherence` | if the one-lag ceiling is below the reference error on the window, v3 = v2 **exactly**, inheriting the local cubic law |
| `v3Work_zero_of_reference_or_bad` | a step is zero if the model is the reference **or** its post-update error is at least the v3 anchor (the garbage-spike case) |
| `v3_blind_oscillator_zero` | a window where every step is reference-or-garbage has zero v3 consciousness (the full alternating schedule) |
| `v3_blind_reference_zero` | if the model equals the reference on every step, v3 consciousness is zero (the `U`-block case) |
| `signedV3_blind_reference_nonpos` | the signed diagnostic at a reference step is nonpositive |
| `v3_rock_zero`, `v3_zero_lag_zero`, `v3_static_world_zero` | inherited vanishing invariants |

On the benchmark’s alternating `U`/garbage schedule, `v3_blind_oscillator_zero`
applies directly; `v3_blind_reference_zero` is the `U`-only special case.  The
signed diagnostic is `signedV3Work` / `signedV3Consciousness`: it removes the
`max(0, ·)` clamp and is the statistic used in the benchmark.

**Benchmark** (`simulation/adversarial_v3_sim.py`,
`simulation/ADVERSARIAL_V3.md`):

* The deterministic blind oscillator is **zero at every `τ=1..12`** (max
  per-step work exactly `0`).
* For i.i.d. Dirichlet draws, the **signed** v3 expectation is negative at every
  `τ` (`-1.937` at `τ=1` through `-6.908` at `τ=12`).  The reference error is
  `1.42378` and the i.i.d. floor is `1.99087`, so `1.424 - 1.991 = -0.567 < 0`
  before the ceiling is applied.  The clamped `C_v3` still has rare positive
  spikes (`6.8%` of steps at `τ=6`), so the signed diagnostic is retained.
* With an optimal tracker, v3 equals v2 identically through `τ=5`; the local
  log-log slope is `2.9833`.  It departs at `τ=6`, when the one-lag ceiling
  `1.85696` exceeds `KL(E_s‖U) = 1.42378`.

## Interim cap variant (`V2.lean`, superseded)

`Adversarial.lean` records the sabotage-reset and perfect-delayed-prediction
counterexamples.  `V2.lean` is a separate functional, leaving the main
definition and all existing theorems untouched:

```
v2Improvement = klDiv (E s) π - klDiv (E s) (M s)         -- exogenous prior π
v2Churn       = klDiv (M s) (M (s - 1))                   -- path churn
v2Work        = if τ = 0 ∨ M s = M (s-1) ∨ post-error > κ
                then 0
                else min v2Improvement κ - v2Churn
```

**Status: superseded and not static-world safe.**  In a static world
`E_s = E_0`, take a prior `π` far from `E_0` and let `M_s` oscillate by a tiny
`δ` around `E_0`.  Then `M_s ≠ M_{s-1}`, the post-update error is `O(δ²) ≤ κ`,
and the churn is also `O(δ²)`, so `v2Work` is close to the full cap `κ` on every
step even though the world does not move.  Hence `v2_static_world_vanishes`
requires the converged-model hypothesis `∀ s, M_s = E_0`; it is not an
unconditional static-world theorem.  `Anchored.lean` closes this exploit
unconditionally via `anchored_static_world_zero`, which is why `V2.lean` is
retained only as an intermediate design.

The two surgical changes are exactly:

1. **Exogenous baseline + churn penalty** instead of the self-referenced
   `M (s - τ)` baseline.  Deliberately wrecking the model now costs
   `klDiv (M s) (M (s-1))`.
2. **Residual-error cap `κ`** on the post-update model and a reward capped by
   `κ`.  No unbounded single-step drop survives; a sluggish EMA cannot blow up.

What the cap proves (and what it does not):

| Theorem | Result |
|---|---|
| `v2_sabotage_cannot_reach_any_bound` | every agent is bounded by `k * κ * (τ + 1)`, independent of any bad model held earlier |
| `v2_sabotage_step_zero` | if churn ≥ the capped prior improvement, the reset contributes exactly `0` |
| `v2Work_le_cap` | each v2 step is `≤ κ` (no unbounded single-step drop) |
| `v2ActiveConsciousness_le_cap` | the whole window is `≤ k * κ * (τ + 1)` |
| `v2_rock_has_zero_consciousness` | frozen model ⇒ `0` |
| `v2_zero_lag_collapse` | `τ = 0` ⇒ `0` |
| `v2_static_world_vanishes` | converged static model ⇒ `0`; `hconv` is essential, otherwise the twitch collects the cap |
| `v2_tracker_positive` | non-trivial tracking with capped improvement > churn ⇒ `0 < C` |

The cap defeats the old unbounded sabotage-reset construction: the v2 window is
finite and independent of the sabotage model.  It does **not** survive the
static-world twitch, so it is retained as an intermediate design and
counterexample, not as the recommended functional.  The final anchored
functional is in `Anchored.lean`.

## Verification

Zero `sorry`, zero custom axioms, no silenced linter/typeclass errors.
**104 headline theorems** are audited.

```bash
# Axiom audit on every headline theorem
lake env lean scripts/AxiomCheck.lean
```

Every audited theorem depends only on
`propext`, `Classical.choice`, and `Quot.sound`; there is no `sorryAx`.

## Simulation

`simulation/consciousness_sim.py` runs four agents (lagged tracker, zero-lag oracle,
frozen rock, noise generator) against a moving finite distribution and numerically
checks the `τ³` and `v²` scaling regimes.  See `simulation/README.md` and
`simulation/plots/`.

Measured exponents (deterministic run, `n=40`, `κ=8`):

| quantity | measured exponent | R² |
|---|---|---|
| `C` vs `τ`, endpoint-corrected window | **2.9782** | 1.0000 |
| `C` vs `v` (fixed `τ=8`) | **1.9948** | 1.0000 |

The literal integer sum over `[t-τ, t]` has `τ+1` points and fits exponent
`2.6786`; the continuous-window analogue (trapezoidal endpoint correction) fits
`2.9782`, matching the Lean cubic law.  The four-agent table confirms the
vanishing theorems numerically: the frozen rock has mean raw gap `7.72` but
active work `0`, and the non-improving noise generator has mean raw gap `1.95` but
active work `0`.  An i.i.d. noise diagnostic that occasionally improves by luck
has nonzero active work (`0.247`), which is precisely why
`thrashing_has_zero_consciousness` is stated for *non-improving* updates
(`∀ s, KL(E_s ‖ M_{s-τ}) ≤ KL(E_s ‖ M_s)`) rather than arbitrary random sequences.

### Adversarial audit (`adversarial_sim.py`)

A deliberate attempt to break the theory is in `simulation/ADVERSARIAL.md`.
The exact Gaussian benchmark shows that a pure-delay thermostat scores
`C = 3 * C_opt` and `η = 3`, while a perfect one-lag-ahead predictor scores
`C = 0` (and a negative signed diagnostic); the perfect predictor and the
frozen rock are therefore indistinguishable under `C`.  A slower EMA thermostat
scores more, not less; `η` diverges as the gain goes to zero.  An adaptive world model
that learns the drift scores *lower* than the thermostat and approaches the
nowcaster floor as its estimate improves; a perfect predictor scores zero, so
there is no qualitative thermostat/world-model threshold.  A sabotage-reset agent makes `C_active` grow without bound, while
`C_signed` cancels the exploit but goes negative for a perfect predictor.
Swapping KL for JS or squared Hellinger preserves the local `τ³`, `v²`
exponents; Wasserstein-1, Hellinger, and total variation give `τ²`, `v`.  The
exact ladder is `C ~ τ^(p+1)` for a divergence with local homogeneity `p`, so
the cubic law is a quadratic-divergence law rather than a KL-specific
geometric law.  The Lean corollaries
`perfect_delayed_prediction_has_zero_consciousness` and
`sabotage_reset_reaches_any_bound` are in `LagConsciousness/Adversarial.lean`.

### Two-agent results (`multi_agent_sim.py`)

Shared environment with `τ_A = 2` and coupling
`E_{t+1} = (1-α_A-α_B) T(E_t) + α_A E_{t-τ_A} + α_B E_{t-τ_B}`:

* `τ_B = 12`: at `α_A = 0`, `α_B = 0.1–0.5`, the slow agent's `C_B` falls to
  `0.5–0.7%` of its solo baseline while the fast agent retains `54–65%` of its
  own `C_A` — selective stabilization, not a global freeze.
* `τ_B = 20`, `α_A = 0`, `α_B = 0.5`: the slow agent is stabilized
  (`C_B` ratio `0.006`) but the fast agent's `C_A` is **inflated by 7.4%** over
  its solo baseline.  This is the stale-pull inflation effect, and it is mild.
* Strong symmetric coupling (`α_A + α_B → 1`) often stabilizes the whole shared
  environment (drift → 0), a global Zeno stabilization rather than
  selective stabilization.

Mutual echo chamber (`E^A_{t+1} = E^B_{t-τ_B}`,
`E^B_{t+1} = E^A_{t-τ_A}` after the initial lag window):

* The simulation’s detected recurrence is **`τ_A + τ_B + 2`** in every pair
  tested (e.g. `(2,2) → 6`, `(2,12) → 16`, `(12,12) → 26`); the theorem
  guarantees this as *a* period, not necessarily the minimal period.
* Starting from a constant common state at `t = 0` collapses to a fixed point
  (verified), while non-constant initial histories produce the periodic echo
  orbit.
* `C_A` and `C_B` remain positive over the cycle; the slower agent generally
  has the larger reconciliation cost (e.g. `(2,12)`: `C_A = 1.46`,
  `C_B = 14.53`).

Files: `simulation/multi_agent_sim.py`, `multi_agent_results.csv`,
`multi_agent_echo.csv`, `plots/multi_agent_shared.png`,
`plots/multi_agent_echo.png`.

## Layout

```
LagConsciousness/
├── Basic.lean       -- core structures, epistemicGap, baseline theorems
├── Dynamics.lean    -- net divergence reduction, Rock and Noise-Generator solutions
├── Pollard.lean     -- pointwise bound 3(x-1)²/(2x+4) ≤ klFun x
├── Pinsker.lean     -- etvDist² ≤ 2 klDiv
├── Bounds.lean      -- quantitative normalized-TV drift bound 2kε²
├── Continuous.lean  -- continuous-time lift and cubic scaling law
├── Coupled.lean     -- Zeno back-action, boundary freeze/after-lag echo, TV control
├── Metabolic.lean   -- τ* trade-off and positive consciousness at the optimum
├── Predictive.lean  -- forward models, autopilot, diffusion floor
├── Adversarial.lean -- perfect-predictor and sabotage-reset corollaries
├── MultiAgent.lean  -- shared-environment Zeno rule and mutual echo chamber
├── V2.lean          -- interim prior/churn/cap variant (superseded, twitch-vulnerable)
├── Anchored.lean    -- reality-anchored v2 functional and adversarial closure
└── V3.lean          -- reference-anchored v3, blind-oscillator closure, coherence reduction
```
