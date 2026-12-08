# Adversarial v3 audit: reference-anchored work

`v3Work = min(KL(E_s || E_{s-tau}), KL(E_s || Ebar), KL(E_s || M_{s-tau})) - KL(E_s || M_s)`, with `Ebar = U`.

## i.i.d. noise

| tau | C_v3 | signed v3 | positive steps | reference | after | C_anchored |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.00000 | -1.93719 | 0.00% | 1.42378 | 1.99087 | 0.00000 |
| 2 | 0.00000 | -3.55337 | 0.00% | 1.42378 | 1.99087 | 0.00000 |
| 3 | 0.00000 | -4.53480 | 0.00% | 1.42378 | 1.99087 | 0.00000 |
| 4 | 0.00000 | -4.58299 | 0.02% | 1.42378 | 1.99087 | 0.00000 |
| 5 | 0.01892 | -3.43670 | 3.22% | 1.42378 | 1.99087 | 0.01892 |
| 6 | 0.05706 | -3.45403 | 6.82% | 1.42378 | 1.99087 | 0.46020 |
| 7 | 0.06459 | -4.02943 | 6.70% | 1.42378 | 1.99087 | 1.41094 |
| 8 | 0.07463 | -4.60531 | 6.74% | 1.42378 | 1.99087 | 1.84141 |
| 9 | 0.08388 | -5.17986 | 6.80% | 1.42378 | 1.99087 | 2.08549 |
| 10 | 0.09432 | -5.75549 | 6.76% | 1.42378 | 1.99087 | 2.33739 |
| 11 | 0.10452 | -6.33221 | 6.72% | 1.42378 | 1.99087 | 2.55716 |
| 12 | 0.11277 | -6.90826 | 6.70% | 1.42378 | 1.99087 | 2.81780 |

The signed v3 expectation is negative at **every** tau.  The clamped `C_v3` still has rare positive spikes (the positive-step fraction column), which is why the signed diagnostic is retained: it separates lucky i.i.d. draws from genuine tracking.  The reference error is `1.42378` and the i.i.d. error floor is `1.99087`, so the simple bound gives `1.424 - 1.991 = -0.567 < 0` before the one-lag ceiling is even applied.

## Blind oscillator

| tau | C_v3 | signed v3 | max work | positive steps |
|---:|---:|---:|---:|---:|
| 1 | 0.00000 | -12.99744 | 0.000e+00 | 0.0% |
| 2 | 0.00000 | -25.67359 | 0.000e+00 | 0.0% |
| 3 | 0.00000 | -37.76331 | 0.000e+00 | 0.0% |
| 4 | 0.00000 | -48.81977 | 0.000e+00 | 0.0% |
| 5 | 0.00000 | -58.75157 | 0.000e+00 | 0.0% |
| 6 | 0.00000 | -69.58136 | 0.000e+00 | 0.0% |
| 7 | 0.00000 | -81.18887 | 0.000e+00 | 0.0% |
| 8 | 0.00000 | -92.95863 | 0.000e+00 | 0.0% |
| 9 | 0.00000 | -105.04369 | 0.000e+00 | 0.0% |
| 10 | 0.00000 | -116.36028 | 0.000e+00 | 0.0% |
| 11 | 0.00000 | -127.65985 | 0.000e+00 | 0.0% |
| 12 | 0.00000 | -139.94244 | 0.000e+00 | 0.0% |

The deterministic uniform/garbage oscillator is zero on every step: on the `U` blocks the reference term equals the post-update error, so `v3Work <= 0`; on the garbage blocks the post-update error is huge.  This is the exploit that motivated v3.

## Coherence-time reduction

| tau | ceiling | reference | C_anchored | C_v3 | coherent |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.05380 | 1.42378 | 0.05380 | 0.05380 | True |
| 2 | 0.21445 | 1.42378 | 0.42889 | 0.42889 | True |
| 3 | 0.47961 | 1.42378 | 1.43884 | 1.43884 | True |
| 4 | 0.84549 | 1.42378 | 3.38196 | 3.38196 | True |
| 5 | 1.30682 | 1.42378 | 6.53409 | 6.53409 | True |
| 6 | 1.85696 | 1.42378 | 11.14176 | 8.54268 | False |
| 7 | 2.48800 | 1.42378 | 17.41603 | 9.96646 | False |
| 8 | 3.19087 | 1.42378 | 25.52699 | 11.39024 | False |
| 9 | 3.95546 | 1.42378 | 35.59914 | 12.81402 | False |
| 10 | 4.77077 | 1.42378 | 47.70765 | 14.23780 | False |
| 11 | 5.62506 | 1.42378 | 61.87570 | 15.66158 | False |
| 12 | 6.50607 | 1.42378 | 78.07283 | 17.08536 | False |

While the ceiling is below the reference error, v3 equals anchored work identically; the local log-log slope is `2.9833` over the coherent range `tau=1..5`.
The first departure is at `tau=6`, where the one-lag ceiling `1.85696` exceeds `KL(E_s || U) = 1.42378`.
