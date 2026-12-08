# Lag-as-Consciousness: numerical simulation

A self-contained numerical check of the zero-`sorry` definitions and scaling
claims in `LagConsciousness/Dynamics.lean` and
`LagConsciousness/Continuous.lean`.

## Model

The world is a ring of `n = 40` bins with bin centres
`theta_i = 2*pi*i/n`.  The environment is a discretised von Mises distribution

```
E_t(i)  proportional to  exp(kappa * cos(theta_i - mu_t)),
mu_t = mu_0 + v*t,
```

so the mean rotates by `v` radians per step.  All KL divergences use natural
logarithms.  The simulation implements exactly

```
epistemicGap(t, tau)        = KL(E_t || M_{t-tau})
divergenceReduction(t, tau) = max(0, KL(E_t || M_{t-tau}) - KL(E_t || M_t))
activeConsciousness(t, tau) = k * sum_{s=t-tau}^{t} divergenceReduction(s, tau)
```

with `k = 1`, `n = 40`, `kappa = 8`, `v = 0.12` rad/step, `T = 400` steps, and
seed `20261207`.  `t - tau` saturates at zero, matching `Nat` subtraction.
The run is deterministic.

## Reproduce

From `D:\Lean\lag_consciousness`:

```
python simulation/consciousness_sim.py
```

The script takes about 2 s and writes `results.csv`, `fits.csv`, and the
three plots under `plots/`.  `--help` lists all knobs (`--v`, `--kappa`, `--T`,
`--env-noise`, `--no-plots`, ...).  If matplotlib is unavailable, the CSV
results are still written and a warning is printed.

Lag-sweep averages start at `max(20, 2*tau+10)` so that every window term has
`s - tau >= 0` and the steady-state identities below are exact.  Agent means
use `t >= 20`.

## Measured scaling exponents

Fit range for the lag sweep: `tau = 1..6`, where `v*tau <= 0.72` rad and the
tracker remains coherent.  Fit range for the drift sweep: `v <= 0.054`,
`tau = 8`.

| quantity | measured exponent | R^2 |
|---|---|---|
| `C` vs `tau`, endpoint-corrected window | **2.9782** | 1.0000 |
| `C` vs `tau`, literal integer sum | **2.6786** | 0.9997 |
| `C` vs `v` (fixed `tau = 8`) | **1.9948** | 1.0000 |

The corrected lag exponent is `2.978`, i.e. the cubic law.  The fitted
amplitude in `C_cont ~ A*tau^3` is `A = 0.05290`, versus the small-lag
von Mises prediction `kappa*v^2/2 = 0.05760` (ratio `0.918`; the 6.5% ring
discretisation error accounts for most of the difference).

Breakdown of the cubic regime:

* literal sum: `tau_break = 14` (first local log-log slope below `2.5`);
* endpoint-corrected: `tau_break = 15`.

Beyond this point the von Mises curvature `1 - cos(v*tau)` is no longer
quadratic and the curve falls below the `tau^3` reference (at `tau = 20` the
local slope is about `1.94` for the literal sum and `1.99` for the corrected
window).

### Why two lag curves?

The literal finite sum over `s = t-tau, ..., t` contains `tau+1` terms.  For a
rigidly rotating environment every term equals `D(tau) = KL(E_0 || E_tau)`, so

```
C_disc(tau) = (tau+1) * D(tau),
```

and the extra endpoint term depresses the small-`tau` log-log slope; the
asymptotic exponent is still 3.  The `C_cont` curve uses endpoint
half-weights (a trapezoidal approximation of the Lebesgue integral in
`Continuous.lean`), giving `tau * D(tau)` and removing this finite-window
artifact.  The cubic scaling theorem is an integral statement, so `C_cont`
is the appropriate numerical counterpart for verifying `tau^3`; `C_disc` is
the literal discrete definition from `Dynamics.lean`.  Both series are in
`results.csv` and both are plotted in `plots/C_vs_tau.png`.

## Agents (`tau = 10`, means for `t >= 20`)

| agent | mean raw gap | mean active work | mean C |
|---|---|---|---|
| `optimal_tracker` | 4.77077 | 4.77077 | 52.47842 |
| `zero_lag_oracle` (`tau = 0`) | 0.00000 | 0.00000 | 0.00000 |
| `frozen_rock` (`M_t = E_0`) | 7.71944 | 0.00000 | 0.00000 |
| `noise_generator` | 1.94913 | 0.00000 | 0.00000 |

The rock and the noise generator have a large raw epistemic gap but zero
active work: the truncated reduction is zero at every step.

The `noise_generator` is a *thrashing* noise path: each fresh random
Dirichlet proposal is accepted only if it fails to reduce the KL against the
delayed model.  This is exactly the `hthrash` hypothesis of
`thrashing_has_zero_consciousness`; consequently its `C(t)` is exactly zero
for every `t`, including the initial window.  For comparison, the script also
runs an unconstrained i.i.d. Dirichlet path as a diagnostic.  It violates
`hthrash` (roughly half of its random moves reduce the KL by chance) and gets
`C = 2.71278`, `raw gap = 2.02461`, `active work = 0.24721`.  This is not a
counterexample to the Lean theorem: the theorem's hypothesis is essential.
That diagnostic is recorded in `results.csv` as `iid_noise_diagnostic`.

## Files

```
simulation/consciousness_sim.py      simulation code
simulation/results.csv               lag sweep, drift sweep, agent means, agent time series
simulation/fits.csv                  fitted slopes, intercepts, R^2
simulation/run_output.txt            console output of the default run
simulation/plots/C_vs_tau.png        log-log C vs tau, tau^3 reference, local exponent
simulation/plots/C_vs_v.png          log-log C vs v with a v^2 reference
simulation/plots/agents.png          C(t) for the four agents, plus raw gap vs work
```

No Lean files were modified.

---

# Ratchet check (`ratchet_check.py`)

The pointwise truncation `max(0, G_before - G_after)` is a ratchet for i.i.d.
noise: lucky steps are banked, unlucky steps are clamped to zero.  We compared
it with the window-signed estimator

```
C_signed(t, tau) = k * max(0, sum_{s=t-tau}^{t} (G_before(s) - G_after(s)))
```

on five agents, with `T = 2000`, five seeds, `tau = 10`, and the same ring
environment as the main simulation.  Means are over the second half of the
trajectory, aggregated across seeds.

| agent | `C_point` | `C_signed` | `modelUpdateCost` | `eta` | `eta_signed` |
|---|---:|---:|---:|---:|---:|
| optimal tracker | 52.478 | 52.478 | 4.771 | 1.000 | 1.000 |
| zero-lag oracle | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| frozen rock | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| non-improving noise | 0.000 | 0.000 | 1.021 | 0.000 | **-0.400** |
| i.i.d. noise | 2.637 | **0.808** | 0.988 | 0.243 | **0.0026** |

The signed estimator cuts the i.i.d. artifact by 69% and makes the
efficiency diagnostic essentially zero.  The remaining `C_signed` is the
positive-part bias of a mean-zero random walk: at `tau = 10` the *unclamped*
signed window mean is `-0.100 +/- 0.094`, statistically consistent with zero,
while the clamped positive part is still `0.808`.  The clamped positive part
grows sublinearly (fitted exponent `0.83` over `tau = 1..6`) rather than
vanishing; the per-step value is `0.808 / 10 = 0.081`, versus `0.264` for the
pointwise ratchet.

For the optimal tracker, `C_signed = C_point` and both preserve the scaling
laws: `tau` slope **2.9782** (R² 1.0000) and `v` slope **1.9951** (R² 1.0000).
The i.i.d. pointwise `C` is linear in `tau` (slope 0.9923), the signature of
the ratchet; the signed window grows only sublinearly.

**Recommendation.**  The clean ratchet-free object is the *unclamped* signed
net work, not `max(0, sum)`.  A `signedActiveConsciousness : ℝ` (with
finiteness hypotheses on the two KL divergences) should be added to
`Dynamics.lean` as a diagnostic: rock `= 0`, tracker `> 0`, non-improving
noise `<= 0`, i.i.d. noise mean `= 0`.  The existing `ℝ≥0∞`-valued
`activeConsciousness` should remain the main definition; it is what the
vanishing theorems need.

Raw tables: `ratchet_results.csv` (per agent/seed), `ratchet_scaling.csv`
(`tau` and `v` fits).

---

# Coupled back-action sweep (`coupled_sim.py`)

Three observer-effect regimes were simulated on the `n = 40` ring with the
**causal indexing rule** that the back-action uses `M(t - tau)`, never the
current oracle model.  For the optimal tracker `M_t = E_t`, so the delayed
model is `E_{t-tau}` (and `E_0` for `t < tau`).

Grid: `tau in {0,1,2,4,8,12,16,24}`, `alpha in {0,0.05,0.1,0.2,0.4,0.6,0.8,0.95}`,
`T = 600`, `v0 = 0.12`, `v_cap = 1.5`, three seeds for the stochastic
collapse regime.

## Regime 1 — Zeno pull

```
E_{t+1} = (1-alpha) T(E_t) + alpha M(t - tau)
```

* `alpha >= 0.4` locks the drift for every `tau >= 1` (`locked/Zeno`), with
  drift reduced to 1–8% of the uncoupled baseline.
* `alpha = 0.05–0.2` shows the predicted intermediate behavior: drift is
  strongly suppressed at small `tau`, and lag-induced **oscillatory** windows
  appear at `tau = 2–8` (and at `alpha = 0.2, tau = 24`).  Peak coefficient of
  variation reaches `0.95`.
* The `C` vs `tau` exponent drops from **2.965** (uncoupled, `alpha = 0`) to
  **1.4–2.3** for `alpha > 0`: the coupling makes the effective drift itself
  lag-dependent, so the clean cubic law is broken by the back-action.

## Regime 2 — Measurement kickback

```
v_{t+1} = v0 + alpha * KL(M_t || M_{t-tau}),     E_{t+1} = rotate(E_t, v_{t+1})
```

First runaway lag `tau_c(alpha)` (runaway = speed saturates at `v_cap`, or
per-step TV drift exceeds 3x the uncoupled baseline):

| `alpha` | 0.05 | 0.10 | 0.20 | 0.40 | 0.60 | 0.80 | 0.95 |
|---|---|---|---|---|---|---|---|
| `tau_c` | 4 | 4 | 2 | 2 | 1 | 1 | 1 |

The boundary is sharp in the sense that the speed jumps to the cap
(`v = 1.5`) for `alpha >= 0.6` already at `tau = 1`.  The large-`tau` corner is
re-entrant: for `alpha = 0.05` the cells `tau = 16, 24` return to stable
finite tracking, and `alpha = 0.10` is stable at `tau = 16` but runaway again
at `tau = 24`.  This is a genuine non-monotonicity, not a threshold artifact.

## Regime 3 — Sampled weak collapse

```
x_t ~ E_t,    E_{t+1} = T((1-alpha) E_t + alpha K(x_t))
```

* The cubic exponent is **preserved** in the coherent small-`tau` regime:
  fitted slopes `3.39–3.60` for `tau <= 8`.
* The all-`tau` exponent stays near 3 (`2.93–3.57`), with the strongest
  collapse (`alpha = 0.95`) showing a slight sub-cubic correction at large
  `tau`.
* The amplitude shifts upward strongly: at `tau = 24`, mean `C` rises from
  `353` (`alpha = 0`) to `8187` (`alpha = 0.95`), while the environment's
  per-step TV drift rises only from `0.265` to `0.629`.  Collapse sharpens the
  distribution, increasing the per-step KL without changing the cubic window
  scaling.

## Formalization recommendation

**Formalize Regime 1 (Zeno) first.**  It has the cleanest algebra and the
sharpest non-trivial dichotomy:

* `alpha = 0`: uncoupled drift, for which the existing cubic law applies.
* `alpha = 1` and a perfect tracker: `E_{t+1} = M(t - tau) = E_{t - tau}`,
  hence `E_{t + tau + 1} = E_t`.  The world is periodic with period `tau + 1`
  (a fixed point when `tau = 0`), so drift is replaced by a periodic orbit.
* `0 < alpha < 1`: a convex-combination/triangle-inequality bound controls the
  coupled drift by `(1-alpha)` times the uncoupled drift plus `alpha` times the
  delayed-model mismatch.  This is a clean, provable dichotomy between
  tracking, periodic locking, and Zeno suppression.

Regime 2 has a sharp empirical threshold but its re-entrant large-`tau` window
and speed saturation make a clean theorem harder.  Regime 3 is stochastic and
would require a measure-theoretic random-kernel formalization.  The Zeno rule
is the best next target for `Coupled.lean`.

Raw tables: `coupled_results.csv` (aggregated), `coupled_raw.csv` (per seed),
`coupled_scaling.csv` (exponents).  Heatmaps/scaling curves:
`plots/coupled_zeno.png`, `plots/coupled_kickback.png`,
`plots/coupled_collapse.png`.

---

# Adversarial audit (`adversarial_sim.py`)

A deliberate attempt to break the theory rather than confirm it.  Full report:
`simulation/ADVERSARIAL.md`.

Headline results (exact Gaussian benchmark, `v=0.02`, `tau=8`):

* A pure-delay thermostat scores `C = 3 * C_opt` and `eta = 3`, where
  `C_opt` is the theory's "optimal tracker".  A perfect one-lag-ahead
  predictor scores `C = 0` (and a negative signed diagnostic).  A slower EMA
  thermostat scores more, not less; `eta` diverges as the gain goes to zero.
* A two-parameter adaptive world model that learns the drift scores *lower*
  than the thermostat and approaches the nowcaster floor as its estimate
  improves; a perfect predictor scores zero.  There is no qualitative
  thermostat/world-model threshold; `C` is continuous in estimation error.
* A sabotage-reset agent that alternates between a deliberately bad model and
  the truth makes `C_active` grow without bound (`~ log(1/epsilon)`), while
  `C_signed` cancels the exploit and goes negative for a perfect predictor.
* Swapping KL for JS or squared Hellinger preserves the local `tau^3`, `v^2`
  exponents.  Wasserstein-1, Hellinger, and total variation give `tau^2`,
  `v`.  The exact Gaussian ladder is `C ~ tau^(p+1)`, where `p` is the local
  homogeneity of the divergence: `p=1 -> tau^2`, `p=2 -> tau^3`,
  `p=4 -> tau^5`.  The cubic law is a quadratic-divergence law, not a
  KL-specific geometric law.
* The thermostat premium is `2^p - 1`: `1x` for W1/TV/H, `3x` for KL/JS/H^2,
  `15x` for a quartic divergence.

Run:

```
python simulation/adversarial_sim.py
```

Outputs are under `simulation/adversarial/`.  The Lean corollaries
`perfect_delayed_prediction_has_zero_consciousness` and
`sabotage_reset_reaches_any_bound` are in
`LagConsciousness/Adversarial.lean`.
