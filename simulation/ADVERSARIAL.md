# Adversarial audit of Lag-as-Consciousness

This is a deliberate attempt to break the theory, not to confirm it.  The
numerical harness is `simulation/adversarial_sim.py`; it writes the tables and
figures under `simulation/adversarial/`.  The two formal corollaries added to
the Lean development are in `LagConsciousness/Adversarial.lean`.

## TL;DR

1. **The thermostat attack succeeds, and it is not a tiny residual.**
   In the exact Gaussian benchmark the `alpha=1` EMA (a pure delay) scores
   **3x** the theory's "optimal tracker"; a slower `alpha=0.1` EMA scores
   **5.25x**, and a perfect predictor scores **0**.  `C` and `eta` diverge as
   the gain goes to zero.  The framework does not separate a thermostat from an
   adaptive world model; for a well-estimated world model it ranks the
   thermostat *above* the world model.  An adaptive model that learns the
   drift has its `C` reduced toward the nowcaster floor; a perfect predictor
   reaches zero.  A poorly-estimated world model can score above the
   thermostat, so the ordering is continuous in estimation error, not a
   qualitative distinction between model classes.

2. **The cubic law is a quadratic-divergence law, not a KL law.**
   Replacing KL by Jensen-Shannon, squared Hellinger, or chi-squared preserves
   the local exponents `C ~ tau^3`, `C ~ v^2`.  Replacing it by Wasserstein-1,
   unsquared Hellinger, or total variation drops the exponents to `tau^2`,
   `v^1`.  An exact Gaussian ladder gives `C ~ tau^(p+1)`, where `p` is the
   local homogeneity of the divergence: `p=1 -> tau^2`, `p=2 -> tau^3`,
   `p=4 -> tau^5`.  The exponent is set by the divergence's Taylor order and
   the window length, not by a deep property of KL.

3. **The nonnegative truncation is exploitable.**
   A sabotage-reset agent that alternates between a deliberately terrible
   model and the truth banks arbitrarily large positive work: `C` grows like
   `log(1/epsilon)` as the bad model is made worse.  The unclamped signed
   diagnostic cancels the exploit, but it then makes a perfect predictor
   negative.  No single scalar is both sabotage-proof and prediction-rewarding.

4. **The two attacks interact.**
   The thermostat premium at `beta=0` relative to `beta=1` is `2^p - 1`:
   `1x` for W1/TV/Hellinger, `3x` for KL/JS/Hellinger-squared, `15x` for a
   quartic divergence.  The "dumb thermostat is more conscious than the
   nowcaster" premium is not KL-specific; it is amplified by higher-order
   divergences and disappears for linear metrics (the perfect predictor is
   still zero there).

## 1. Thermostat / PID attack

### Setup

The environment is a scalar Gaussian random variable on a line,

```
E_t = N(mu_t, sigma^2),        mu_t = mu_0 + v t,
```

and the agent's model is `M_t = N(x_t, sigma^2)` with the same width.  For
Gaussian distributions with equal variances the KL is exact:

```
KL(N(mu, sigma^2) || N(nu, sigma^2)) = (mu - nu)^2 / (2 sigma^2).
```

The one-parameter lead-gain family is

```
x_t = mu_{t - tau} + beta * v * tau,
```

where `mu_{t-tau}` is the lagged sensor reading.  The parameter `beta` is the
predictive lead in units of the drift across one lag:

* `beta = 0`: pure delay line, the dumbest possible thermostat;
* `beta = 1`: zero-lag nowcaster, exactly the theory's "optimal tracker"
  (`M_t = E_t`);
* `beta = 3/2`: the zero-work threshold;
* `beta = 2`: perfect one-lag-ahead predictor (`M_t = E_{t+tau}`, so
  `M_{t-tau} = E_t`), the "autopilot" of `Predictive.lean`.

Writing `c = v^2 tau^2 / (2 sigma^2)`, the exact per-step quantities are

```
before gap   = c (beta - 2)^2
after gap    = c (beta - 1)^2
work         = c [(beta - 2)^2 - (beta - 1)^2] = c (3 - 2 beta)
cost         = c
C_active     = tau * c * max(0, 3 - 2 beta)
C_signed     = tau * c * (3 - 2 beta)
eta          = work / cost = 3 - 2 beta     (0 when the work is truncated)
```

These are not asymptotic approximations: for the Gaussian model they are
exact.  The simulation uses `v = 0.02`, `sigma = 0.5`, `tau = 8`, so
`c = 0.0512`.

### Exact results

| agent | `beta_eff` | `C_active` | `C_signed` | raw gap | `eta` |
|---|---:|---:|---:|---:|---:|
| lead `beta=-2` | -2.000 | 2.8672 | 2.8672 | 0.8192 | 7.00 |
| lead `beta=-1` | -1.000 | 2.0480 | 2.0480 | 0.4608 | 5.00 |
| lead `beta=-0.5` | -0.500 | 1.6384 | 1.6384 | 0.3200 | 4.00 |
| **pure delay, `beta=0`** | 0.000 | **1.2288** | 1.2288 | 0.2048 | **3.00** |
| lead `beta=0.5` | 0.500 | 0.8192 | 0.8192 | 0.1152 | 2.00 |
| **"optimal tracker", `beta=1`** | 1.000 | **0.4096** | 0.4096 | 0.0512 | **1.00** |
| lead `beta=1.25` | 1.250 | 0.2048 | 0.2048 | 0.0288 | 0.50 |
| **zero-work threshold, `beta=1.5`** | 1.500 | **0.0000** | 0.0000 | 0.0128 | **0.00** |
| lead `beta=1.75` | 1.750 | 0.0000 | -0.2048 | 0.0032 | 0.00 |
| **perfect predictor, `beta=2`** | 2.000 | **0.0000** | **-0.4096** | 0.0000 | **0.00** |
| lead `beta=3` | 3.000 | 0.0000 | -1.2288 | 0.0512 | 0.00 |
| EMA `alpha=0.05` | -2.375 | 3.1249 | 3.1249 | 0.9696 | 7.77 |
| EMA `alpha=0.10` | -1.125 | 2.1479 | 2.1479 | 0.4997 | 5.25 |
| EMA `alpha=0.20` | -0.500 | 1.6384 | 1.6384 | 0.3200 | 4.00 |
| EMA `alpha=0.50` | -0.125 | 1.3312 | 1.3312 | 0.2312 | 3.25 |
| EMA `alpha=1.00` | 0.000 | 1.2288 | 1.2288 | 0.2048 | 3.00 |
| frozen rock | -- | 0.0000 | 0.0000 | 48.4868 | 0.00 |
| zero-lag oracle | -- | 0.0000 | 0.0000 | 0.0000 | 0.00 |

`C_active` is the trapezoidal window value; the literal `(tau+1)`-point sum is
`C_disc`, reported in `adversarial/thermostat_lead.csv`.  The simulation agrees
with the closed form to numerical precision (for `beta=0`, `work=0.15360000`
vs theory `0.15360000`; for `beta=1`, `0.05120000` vs `0.05120000`).

### What this means

The ordering is the opposite of what a theory of adaptive world-modeling
should produce:

* the dumb thermometer (`beta=0`) is the **most conscious** agent;
* the theory's `optimal tracker` (`beta=1`) is a midpoint;
* the perfect predictor (`beta=2`) is **unconscious**, and under the signed
  diagnostic it is *negative*;
* the zero-lag oracle, which knows reality exactly, is also zero: perfect
  information is unconscious;
* the perfect predictor and the frozen rock both score exactly zero, so the
  headline scalar cannot distinguish the best epistemic agent from a rock;
* the frozen rock is zero, but for the wrong reason: it does no work.

The raw gap decreases monotonically with `beta` (from `4c` to `0` on
`0 <= beta <= 2`), and `C_active` decreases monotonically with it over
`0 <= beta <= 3/2`.  In that positive-work range `C` is a monotone increasing
function of the pre-update prediction error.  Since `C` is presented as
consciousness, the value judgment is backwards: the agent with the smallest
prediction error has the smallest consciousness.

**Answer to the thermostat question.**  There is no principled separation in
the definition.  `C` is a functional of the model path; a thermostat and a
world model are both measure-valued paths.  The only separation the framework
offers is the raw gap (prediction error), which is a diagnostic, not `C`.  You
must either (a) accept graded functionalism where thermostats have positive
lag-work—but note that the work is not tiny and can exceed the "optimal
tracker's"—or (b) add an independent model-class/model-quality condition and
stop treating `C` alone as consciousness.

The EMA thermostat makes the same point without the oracle lead: as the gain
`alpha` decreases, the thermostat becomes slower and *more* conscious.  The
closed form is

```
e* = v (1/alpha - 1 + tau)              (steady-state lag error)
work = (v^2 tau^2 + 2 v tau e*) / (2 sigma^2)
eta = 1 + 2 e* / (v tau) -> infinity   as alpha -> 0.
```

The efficiency `eta` is not a rescue.  It is a ratio of error reduction to
model movement, not a thermodynamic efficiency: it ignores the information
supplied by the sensor.  A pure delay line has `eta = 3`; a sluggish thermostat
has `eta > 3` and unbounded as `alpha -> 0`; a perfect predictor has `eta = 0`.
With Wasserstein-1 the triangle inequality gives `eta <= 1`, so the `eta > 1`
anomaly is itself a KL artifact (see Section 4).

### Is the "optimal tracker" a predictor?

No.  `M_t = E_t` is a zero-lag *nowcaster*: it knows the current state, not the
future.  Its delayed model `M_{t-tau} = E_{t-tau}` is a stale nowcast, so it
gets credit for correcting the staleness.  A genuine forward model has
`M_{t-tau} ~ E_t`, which makes the pre-update error zero and therefore `C = 0`.
This is exactly the `autopilot_has_zero_consciousness` theorem in
`Predictive.lean`, now seen in the basic definition as well: a perfect delayed
predictor satisfies the hypothesis of `thrashing_has_zero_consciousness`
(`0 <= KL(E_s || M_s)`), so the framework classifies it with the thrashing
noise generator.

The Lean corollary is

```lean
theorem perfect_delayed_prediction_has_zero_consciousness
    (hpred : ∀ s ∈ Finset.Icc (t - a.τ) t, a.M (s - a.τ) = e.E s) :
    activeConsciousness a e t = 0
```

(`LagConsciousness/Adversarial.lean`).

## 2. Adaptive world model under sensor noise

The adaptive agent estimates the drift from a rolling window of `W` noisy
lagged observations and compensates the sensor lag:

```
y_t = mu_{t-tau} + noise
v_hat_t = (y_t - y_{t-W}) / W
x_t = y_t + v_hat_t * tau.
```

This is a two-parameter (level, velocity) filter; the thermostat is the
one-parameter special case.  With `v=0.02`, `tau=8`, `12` seeds, and
`C_cont` averaged after the estimator window has filled:

| sensor `sigma_s` | agent | `C_cont` | raw gap | `eta` |
|---:|---|---:|---:|---:|
| 0.00 | EMA `alpha=0.10` | 2.1479 | 0.4997 | 5.25 |
| 0.00 | world model, `W=2` | 0.4096 | 0.0512 | 1.00 |
| 0.00 | world model, `W=64` | 0.4096 | 0.0512 | 1.00 |
| 0.00 | oracle `tau`-ahead predictor | **0.0000** | 0.0000 | 0.00 |
| 0.05 | EMA `alpha=0.10` | 2.1529 | 0.5017 | 5.23 |
| 0.05 | world model, `W=2` | 1.3324 | 0.2452 | 0.38 |
| 0.05 | world model, `W=64` | 0.4163 | 0.0578 | 0.82 |
| 0.05 | oracle predictor | 0.0000 | 0.0000 | 0.00 |
| 0.10 | EMA `alpha=0.10` | 2.1580 | 0.5042 | 5.16 |
| 0.10 | world model, `W=2` | 4.3104 | 0.8263 | 0.33 |
| 0.10 | world model, `W=64` | 0.4821 | 0.0764 | 0.60 |
| 0.10 | oracle predictor | 0.0000 | 0.0000 | 0.00 |

The world model's `C` falls as the velocity estimate improves, approaching the
nowcaster floor; the thermostat stays near `2.15`.  The perfect predictor is
exactly zero.  There is no qualitative threshold separating "thermostat" from
"world model": `C` varies continuously with estimation error, and it is
*lower* for the better model.  This is graded functionalism, but the gradient
is inverted relative to model quality: learning the drift is punished, not
rewarded.  At high sensor noise and short windows the world model can even
score *worse* than the thermostat (`4.31 > 2.15` at `W=2`, `sigma_s=0.1`),
which only confirms that `C` is measuring estimation error rather than a
qualitative kind of agency.  The framework has no threshold at which a
one-parameter filter becomes a "real" world model; it has a continuous score
that improves as the filter's state estimate improves.

## 3. Sabotage-reset: the truncation is exploitable

The pointwise truncation `max(0, before - after)` banks improvements and
discards regressions.  An agent can exploit this by deliberately holding a
terrible model for one block, then resetting to the truth:

```
M_s = B_epsilon   on "bad" blocks,
M_s = E           on "good" blocks,
B_epsilon = (1 - epsilon) delta_opposite + epsilon E.
```

As `epsilon -> 0`, `B_epsilon` puts almost no mass where `E` lives, so
`KL(E || B_epsilon) -> infinity`.  On a static ring (`n=40`, `kappa=8`,
`tau=8`):

| `epsilon` | `KL(E||B)` | `C_active` | `C_signed` | `C_disc` | cost | `eta` |
|---:|---:|---:|---:|---:|---:|---:|
| 3e-1 | 1.204 | 4.795 | -0.041 | 5.397 | 6.478 | 0.094 |
| 1e-1 | 2.303 | 9.171 | -0.079 | 10.322 | 8.937 | 0.130 |
| 3e-2 | 3.507 | 13.966 | -0.120 | 15.719 | 10.254 | 0.172 |
| 1e-2 | 4.605 | 18.342 | -0.158 | 20.644 | 11.022 | 0.210 |
| 3e-3 | 5.809 | 23.137 | -0.199 | 26.042 | 11.707 | 0.250 |
| 1e-3 | 6.908 | 27.513 | -0.237 | 30.966 | 12.284 | 0.283 |
| 1e-4 | 9.210 | 36.683 | -0.316 | 41.289 | 13.453 | 0.344 |
| 1e-5 | 11.513 | 45.854 | -0.395 | 51.611 | 14.612 | 0.396 |
| 1e-6 | 13.816 | 55.025 | -0.474 | 61.933 | 15.770 | 0.441 |
| 1e-8 | 18.421 | 73.367 | -0.632 | 82.577 | 18.086 | 0.512 |

`C_active` grows without bound as the bad model is made worse.  The signed
diagnostic cancels the exploit: its magnitude stays below `1%` of `C_active`
and it is negative.  But the signed diagnostic is the one that makes the
perfect predictor negative (`C_signed = -0.4096` in Section 1), so it is not a
free fix.  The formal corollary is

```lean
theorem sabotage_reset_reaches_any_bound
    (ht : 1 ≤ t) (Mbad : Measure Ω) [IsProbabilityMeasure Mbad]
    (B : ℝ≥0∞) (hB : B < klDiv (e.E t) Mbad) :
    ∃ a : Agent Ω, B ≤ activeConsciousness a e t
```

(`LagConsciousness/Adversarial.lean`).  The agent's model is `Mbad` at `t-1`
and `e.E t` at `t`; no other assumption is used.  The definition has no memory
of the sabotage, so the reset is indistinguishable from a genuine correction.

## 4. Divergence swap

Short answer: `tau^3` is a **quadratic-divergence law**, not a KL law and not a
universal information-geometric law.  It is shared locally by every smooth
`f`-divergence and disappears for transport or linear metrics.  The invariant
is the local homogeneity `p`, not the exponent `3`.

### Drift scaling

On the ring environment (`n=40`, `kappa=8`, `v=0.06`, optimal tracker
`M=E`), the endpoint-corrected window `C_cont` is fitted against `tau` and `v`.
The "local" columns use `v*tau <= 0.36` and `v <= 0.03`, isolating the leading
term before bounded divergences saturate.

| divergence | local `p` | `tau` slope (local) | `v` slope (local) | `tau` slope (full) | `v` slope (full) |
|---|---:|---:|---:|---:|---:|
| KL | 2 | **2.9946** | **1.9980** | 2.9836 | 1.9944 |
| Jensen-Shannon | 2 | **2.9445** | **1.9789** | 2.8507 | 1.9433 |
| squared Hellinger | 2 | **2.9682** | **1.9883** | 2.9074 | 1.9672 |
| Hellinger | 1 | **1.9841** | **0.9941** | 1.9537 | 0.9836 |
| Wasserstein-1 (circle) | 1 | **2.0000** | **1.0000** | 1.9999 | 1.0000 |
| total variation | 1 | **1.9786** | **0.9922** | 1.9386 | 0.9780 |

The local exponents confirm the prediction: smooth `f`-divergences share the
quadratic Fisher curvature and preserve `tau^3`, `v^2`; W1, Hellinger, and TV
are linear in the shift and give `tau^2`, `v`.  The full-range fits for
JS/H^2/H/TV are slightly below the local values because those divergences are
bounded and saturate at larger shifts.  KL is unbounded and stays closest to
the cubic law over the whole range.

The circle W1 implementation uses the exact cycle-flow formula
`min_c sum_i |H_i - c| * dtheta`, where `H` is the cumulative difference and
`c` is a median.  It was checked against a linear-programming transport solver
on random 8-bin distributions (maximum absolute error `3e-16`).

### Exact Gaussian exponent ladder

To remove the ring's higher-order terms, the same test was run on the exact
Gaussian line with mean shift `delta = v*tau`:

| divergence | local `p` | measured `tau` slope | `R^2` |
|---|---:|---:|---:|
| TV | 1 | 1.9973 | 1.0000 |
| Hellinger | 1 | 1.9980 | 1.0000 |
| TV² | 2 | 2.9946 | 1.0000 |
| squared Hellinger | 2 | 2.9960 | 1.0000 |
| Jensen-Shannon | 2 | 2.9921 | 1.0000 |
| KL | 2 | 3.0000 | 1.0000 |
| TV⁴ | 4 | 4.9893 | 1.0000 |
| KL² | 4 | 5.0000 | 1.0000 |

The law is

```
C_D(tau) ~ tau^(p+1)   when D(delta) ~ delta^p and delta ~ v tau,
C_D(v)   ~ v^p.
```

For a diffusive lag shift `delta ~ sqrt(D tau)` the same bookkeeping gives
`C ~ tau^(1 + p/2)`.  A direct von Mises check with `delta = sqrt(0.02 tau)`
gives:

| divergence | predicted | measured |
|---|---:|---:|
| KL | 2 | 1.9905 |
| squared Hellinger | 2 | 1.9459 |
| Hellinger | 1.5 | 1.4730 |
| Wasserstein-1 | 1.5 | 1.4999 |
| total variation | 1.5 | 1.4645 |

So W1 drops the exponent by `1/2` in the diffusive regime, not by `1`.  The
"drop by 1" statement is correct for the drift regime, where the shift itself
is linear in `tau`.

### Interaction with the thermostat attack

The lead-family efficiency `eta_D = work_D / cost_D` for several divergences
on the exact Gaussian line (`v=0.02`, `tau=8`):

| `beta` | KL | JS | H² | H | W1 | TV | KL² | TV⁴ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 3.0000 | 2.8562 | 2.9243 | 0.9810 | 1.0000 | 0.9748 | 15.0000 | 14.2081 |
| 0.5 | 2.0000 | 1.9630 | 1.9809 | 0.9928 | 1.0000 | 0.9905 | 5.0000 | 4.8929 |
| 1.0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 1.5 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| 2.0 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

At `beta=0` the small-shift thermostat premium relative to `beta=1` is
`2^p - 1`: `1x` for the linear metrics, `3x` for the quadratic divergences,
`15x` for the quartic ones.  The finite-shift table is close (W1 exactly `1`,
KL exactly `3`, KL² exactly `15`; JS/H² and TV⁴ are slightly below because the
shift is not infinitesimal).  The perfect predictor is zero for every
divergence.  So the
"thermostat is more conscious" anomaly is not a KL quirk; it is a consequence
of the divergence's homogeneity.  Higher-order divergences make the dumb
thermostat look even better, while transport metrics make the thermostat and
the nowcaster indistinguishable (`eta=1` for both).

## 5. What survives, and what would fix it

The *mathematics* is not in doubt: the rock, zero-lag, static-world, and
thrashing vanishing theorems are correct; Pinsker's inequality is correct; the
cubic lower bound for KL is correct; the formal counterexamples above build
without `sorry`.  The problem is interpretation.

What survives:

* The raw epistemic gap is a sensible measure of predictive error.
* The net reduction is a sensible measure of error correction.
* The rock problem is real: raw gap alone does not distinguish a rock from a
  tracker.
* The qualitative "zero lag is not free" conclusion survives a divergence
  swap, because any `p > 0` makes the reconciliation cost vanish as
  `tau -> 0`; the hardware cost assumption is what produces an interior
  optimum.  But the advertised `tau^3` and the quantitative `tau*` do not
  survive: they are `p`-dependent.  For W1, `P_rec ~ k v tau`, so
  `tau* = (beta gamma / (k v))^(1/(beta+1))` instead of the KL formula
  `(beta gamma / (k v^2))^(1/(beta+2))`.

What does not survive:

* **No thermostat/world-model separation.**  The basic definition has no model
  class, no predictive-sufficiency condition, and no action/counterfactual
  term.  A one-parameter filter and a two-parameter filter are the same kind of
  object; `C` is a continuous function of their estimation error.  The
  predictive definition makes it worse: the better the forward model, the
  lower `C`, and a perfect forward model has `C = 0`.
* **The ranking is backwards.**  In the positive-work range of the lead
  family, `C` is monotone increasing in the pre-update prediction error.  The
  perfect predictor has zero error and zero `C`; the pure delay has the
  largest error and the largest `C`.  A theory of consciousness that awards
  the thermostat three times the "optimal tracker" and infinitely more than
  the perfect predictor is not measuring adaptive world-modeling.
* **A rock and a perfect predictor are indistinguishable.**  Both have
  `C = 0`.  The raw gap separates them, but `C` does not; the signed diagnostic
  makes the predictor negative instead.  The headline scalar cannot tell the
  best epistemic agent from a frozen rock.
* **`eta` is not an efficiency.**  It is `work / modelUpdateCost`, and the
  denominator ignores the information supplied by the sensor.  It is `3` for
  a pure delay, unbounded for a sluggish thermostat, and `0` for a perfect
  predictor.  With W1 the triangle inequality bounds it by `1`, so the `eta>1`
  anomaly is a KL artifact.
* **The nonnegative truncation is exploitable.**  Sabotage-reset gives
  unbounded `C`.  The signed diagnostic cancels that exploit but makes the
  perfect predictor negative.  There is no single scalar that is both
  sabotage-proof and prediction-rewarding.
* **The cubic law is dimensional, not KL-specific.**  Any divergence with
  local homogeneity `p` gives `C ~ tau^(p+1)`; the cubic law is the `p=2`
  member.  The "deep" property is local quadraticity (Fisher curvature), which
  KL shares with every smooth `f`-divergence.  The choice of KL is not
  identified by the exponent.  To distinguish KL from JS or H² one needs the
  amplitude or the large-drift behavior (JS/H² saturate), not the exponent.
* **`k` is a free scale.**  `C` is linear in `k`, so a thermostat with a large
  enough `k` outranks any agent with a smaller `k`.  The metabolic section ties
  `k` to a power, but the consciousness definition itself does not calibrate
  it.

Possible repairs, in increasing order of severity:

1. **Report power, not the extensive window sum.**  Use `C/tau` (or a proper
   time-averaged rate) so that a longer specious present does not automatically
   accumulate more "consciousness".  For KL this gives `tau^2`, for W1 `tau`,
   and the dimensional artifact disappears.  The metabolic section already
   implicitly divides by `tau`; the headline definition does not.
2. **Add an independent model-quality axis.**  Report held-out predictive
   log-score, calibration, or forecast error alongside `C`.  Do not call `C`
   "consciousness" without it.  The theory currently has the raw gap as a
   diagnostic but treats `C` as the headline.
3. **Define a model class.**  Require the model to be a sufficient statistic
   for the environment's future, or to support action-conditioned/counterfactual
   predictions.  A one-state thermostat fails; a world model with the right
   state passes.  The current definition has no such requirement.
4. **Make the score prediction-rewarding.**  A perfect predictor should not be
   classified with a thrashing noise generator.  The `autopilot` theorem is
   mathematically correct but conceptually self-defeating: it defines the ideal
   epistemic agent as unconscious.
5. **Use a sabotage-proof signed functional.**  The signed diagnostic is a
   start, but it needs a causal-history or counterfactual penalty so that
   deliberately worsening the model is not free.  The perfect-predictor
   negativity is the other half of the same problem.

The most defensible reading of the current theory is therefore **graded
functionalist lag-work**: `C` measures how much predictive error a lagged
updater corrects, not how good its world model is.  That is a coherent quantity,
and the vanishing theorems are real.  But it is not a separation between
thermostats and adaptive world models, and the cubic law is a property of
quadratic divergences and window length, not of consciousness.

## Reproduction

From `D:\Lean\lag_consciousness`:

```
python simulation/adversarial_sim.py
```

Outputs:

```
simulation/adversarial/thermostat_lead.csv
simulation/adversarial/thermostat_lead.png
simulation/adversarial/adaptive_world_model.csv
simulation/adversarial/adaptive_world_model.png
simulation/adversarial/sabotage.csv
simulation/adversarial/sabotage.png
simulation/adversarial/divergence_swap.csv
simulation/adversarial/divergence_exponents.png
simulation/adversarial/lead_divergence.csv
simulation/adversarial/lead_divergence.png
```

Lean:

```
lake build
lake env lean scripts/AxiomCheck.lean
```

The two new theorems depend only on `propext`, `Classical.choice`, and
`Quot.sound`.
