# Adversarial v2 audit: anchored reality work

`anchoredWork = min(KL(E_s || E_{s-tau}), KL(E_s || M_{s-tau})) - KL(E_s || M_s)`

## Gaussian lead family

| beta | C_anchored | C_signed | rho | theory anchored |
|---:|---:|---:|---:|---:|
| -0.50 | 0.00000 | -0.51200 | 0.0000 | 0.00000 |
| 0.00 | 0.00000 | 0.00000 | 0.0000 | 0.00000 |
| 0.25 | 0.17920 | 0.17920 | 0.4375 | 0.17920 |
| 0.50 | 0.30720 | 0.30720 | 0.7500 | 0.30720 |
| 0.75 | 0.38400 | 0.38400 | 0.9375 | 0.38400 |
| 1.00 | 0.40960 | 0.40960 | 1.0000 | 0.40960 |
| 1.25 | 0.20480 | 0.20480 | 0.5000 | 0.20480 |
| 1.50 | 0.00000 | -0.00000 | 0.0000 | 0.00000 |
| 2.00 | 0.00000 | -0.40960 | 0.0000 | 0.00000 |

The benchmark `C` is the trapezoidal integral over `[t-tau, t]` (length `tau`), so the Gaussian theory carries a factor `tau`, not `tau+1`.  The Lean discrete sum over `Finset.Icc (t-tau) t` has `tau+1` points; the extra endpoint is why the literal integer sum fits exponent `2.6786` until endpoint-corrected.
The theory column is `tau*c*beta*(2-beta)` on `0 <= beta <= 1`, `tau*c*(3-2*beta)` on `1 < beta < 1.5`, and `0` beyond (the anchored work is clamped at zero).

## Sluggish EMA

| alpha | C_anchored | C_signed | rho |
|---:|---:|---:|---:|
| 0.01 | 0.00000 | -51.39583 | 0.0000 |
| 0.05 | 0.00000 | -4.20360 | 0.0000 |
| 0.10 | 0.00000 | -1.43895 | 0.0000 |
| 0.30 | 0.00000 | -0.27378 | 0.0000 |
| 0.50 | 0.00000 | -0.10880 | 0.0000 |
| 0.90 | 0.00000 | -0.01146 | 0.0000 |

## Adaptive world model (sigma_s=0.1)

| agent | C_anchored | C_signed | rho |
|---|---:|---:|---:|
| ema_alpha_0.10 | 0.00000 | -1.46577 | 0.0000 |
| world_model_W_02 | 0.04578 | -5.83636 | 0.1118 |
| world_model_W_04 | 0.07365 | -1.65669 | 0.1798 |
| world_model_W_08 | 0.09955 | -0.47110 | 0.2430 |
| world_model_W_16 | 0.13062 | -0.10651 | 0.3189 |
| world_model_W_32 | 0.15402 | 0.03102 | 0.3760 |
| world_model_W_64 | 0.17272 | 0.09104 | 0.4217 |

## Sabotage reset (static ring)

| epsilon | KL(E||B) | C_anchored | C_signed |
|---:|---:|---:|---:|
| 3.0e-01 | 1.20397 | 0.00000 | -4.83653 |
| 1.0e-04 | 9.21034 | 0.00000 | -36.99925 |
| 1.0e-08 | 18.42068 | 0.00000 | -73.99850 |

## Sabotage reset (moving ring, nonzero ceiling)

| epsilon | C_anchored | C_optimal | ratio | C_signed | sabotage steps positive |
|---:|---:|---:|---:|---:|---:|
| 3.0e-01 | 3.40314 | 6.76393 | 0.5031 | 2.29842 | 11.49% |
| 1.0e-04 | 3.36747 | 6.76393 | 0.4979 | -28.87689 | 0.00% |
| 1.0e-08 | 3.36747 | 6.76393 | 0.4979 | -64.78182 | 0.00% |

At `epsilon=0.3`, 11.49% of sabotage steps have `KL(E_s || B) < KL(E_s || E_{s-tau})` and score mean work `0.00851` (mean after `1.1147` vs ceiling `0.8455`).  That is the entire `0.5031` vs `0.4979` excess.  It is not a window-alignment or parity effect: the sabotage block parity is identical at every `epsilon`.

## i.i.d. noise

| tau | C_anchored | C_signed | ceiling | iid floor |
|---:|---:|---:|---:|---:|
| 1 | 0.00000 | -1.93719 | 0.05380 | 1.99087 |
| 2 | 0.00000 | -3.55337 | 0.21445 | 1.99087 |
| 3 | 0.00000 | -4.53480 | 0.47961 | 1.99087 |
| 4 | 0.00000 | -4.58299 | 0.84549 | 1.99087 |
| 5 | 0.01892 | -3.43670 | 1.30682 | 1.99087 |
| 6 | 0.46020 | -1.42383 | 1.85696 | 1.99087 |
| 7 | 1.41094 | -0.25046 | 2.48800 | 1.99087 |
| 8 | 1.84141 | -0.03371 | 3.19087 | 1.99087 |
| 9 | 2.08549 | -0.00856 | 3.95546 | 1.99087 |
| 10 | 2.33739 | 0.01164 | 4.77077 | 1.99087 |
| 11 | 2.55716 | 0.03672 | 5.62506 | 1.99087 |
| 12 | 2.81780 | 0.06077 | 6.50607 | 1.99087 |

The `ceiling` column is the numerically exact discretised KL.  The closed-form von Mises expression is `kappa * (I1(kappa)/I0(kappa)) * (1 - cos(v*tau))`; with `I1(8)/I0(8) ~= 0.9355`, `tau=6` gives `1.857` nats, not the cruder `kappa*(1-cos)` value `2.0`.

## Blind oscillator (uniform / garbage alternation)

| tau | C_anchored | ceiling | KL(E||U) | U-block positive |
|---:|---:|---:|---:|---:|
| 1 | 0.00000 | 0.05380 | 1.42378 | 0.0% |
| 2 | 0.00000 | 0.21445 | 1.42378 | 0.0% |
| 3 | 0.00000 | 0.47961 | 1.42378 | 0.0% |
| 4 | 0.00000 | 0.84549 | 1.42378 | 0.0% |
| 5 | 0.00000 | 1.30682 | 1.42378 | 0.0% |
| 6 | 1.30301 | 1.85696 | 1.42378 | 100.0% |
| 7 | 3.73330 | 2.48800 | 1.42378 | 100.0% |
| 8 | 7.06838 | 3.19087 | 1.42378 | 100.0% |
| 9 | 11.36471 | 3.95546 | 1.42378 | 100.0% |
| 10 | 16.73493 | 4.77077 | 1.42378 | 100.0% |
| 11 | 23.16588 | 5.62506 | 1.42378 | 100.0% |
| 12 | 30.33110 | 6.50607 | 1.42378 | 100.0% |

This is a deterministic agent with zero sensory input: it alternates between the uniform prior `U` and a garbage spike every `tau` steps.  On `U`-blocks the delayed model is the spike, so `before` is huge and the `min` is the one-lag ceiling; the step scores `KL(E_s || E_{s-tau}) - KL(E_s || U)` whenever that is positive.  On this ring `KL(E_s || U) ~= 1.424`, so scoring begins at `tau=6`, earlier than the random-Dirichlet crossing (between `tau=6` and `7`).  A third baseline `KL(E_s || U)` (or the stationary marginal) is needed to block this blind oscillator.

## Divergence swap

| D | p | local tau slope | R2 | thermostat C |
|---|---:|---:|---:|---:|
| TV | 1 | 1.9786 | 1.0000 | 0.00000 |
| H | 1 | 1.9841 | 1.0000 | 0.00000 |
| W1 | 1 | 2.0000 | 1.0000 | 0.00000 |
| JS | 2 | 2.9445 | 0.9999 | 0.00000 |
| H2 | 2 | 2.9682 | 1.0000 | 0.00000 |
| KL | 2 | 2.9946 | 1.0000 | 0.00000 |
| KL2 | 4 | 4.9891 | 1.0000 | 0.00000 |
