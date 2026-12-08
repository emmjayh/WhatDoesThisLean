#!/usr/bin/env python3
"""Numerical exploration of the Lag-as-Consciousness theory.

This script instantiates the zero-sorry Lean definitions in
``LagConsciousness/Dynamics.lean`` and ``LagConsciousness/Continuous.lean``:

    epistemicGap(t, tau)          = KL(E_t || M_{t-tau})
    divergenceReduction(t, tau)   = max(0, KL(E_t || M_{t-tau}) - KL(E_t || M_t))
    activeConsciousness(t, tau)   = k * sum_{s=t-tau}^{t} divergenceReduction(s, tau)

with probability vectors on a ring of ``n`` bins and natural logarithms.

World
-----
A discretised von Mises distribution on the ring,

    E_t(i) proportional to exp(kappa * cos(theta_i - mu_t)),
    theta_i = 2*pi*i/n,   mu_t = mu_0 + v*t,

so the mean rotates by ``v`` radians per step.  ``--env-noise`` adds an
optional independent angular jitter to each mean.

Agents
------
optimal_tracker : M_t = E_t (perfect current tracker; delayed model is E_{t-tau})
zero_lag_oracle : tau = 0, M_t = E_t (must give C = 0)
frozen_rock     : M_t = E_0 for all t (must give C = 0)
noise_generator : random probability vectors, constrained to be non-improving
                  (the ``hthrash`` hypothesis of the Lean theorem), so C = 0
                  while the raw epistemic gap is large

A plain i.i.d. Dirichlet noise path (no non-improving constraint) is also
computed as a diagnostic.  It violates ``hthrash`` and therefore has a small
positive truncated work; see the README.

Two window estimators are reported:

* ``C_disc``: the literal finite sum over the tau+1 integer times
  [t-tau, ..., t], exactly as in Dynamics.lean.  For a steadily rotating
  world this equals (tau+1) * KL(E_t || E_{t-tau}), so the extra endpoint
  term lowers the small-tau log-log slope below 3.
* ``C_cont``: the trapezoidal (endpoint half-weight) window, the discrete
  analogue of the Lebesgue integral in Continuous.lean.  For a steadily
  rotating world this equals tau * KL(E_t || E_{t-tau}), so it exhibits the
  cubic law C proportional to tau^3 without the finite-sum artifact.

The cubic scaling theorem in Continuous.lean is an integral statement, hence
``C_cont`` is the natural numerical counterpart for verifying the tau^3 law.

Usage
-----
    python simulation/consciousness_sim.py
    python simulation/consciousness_sim.py --v 0.10 --tau-max 24 --no-plots

All randomness is seeded; the default run is deterministic.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception as exc:  # pragma: no cover - depends on the environment
    HAVE_MPL = False
    MPL_ERROR = repr(exc)

# ---------------------------------------------------------------------------
# Core information geometry
# ---------------------------------------------------------------------------

KL_FLOOR = 1e-300


def ring_centers(n: int) -> np.ndarray:
    """Bin centres on the unit circle."""
    return 2.0 * np.pi * np.arange(n, dtype=float) / n


def von_mises_pmf(mu: float, kappa: float, n: int, theta: np.ndarray | None = None) -> np.ndarray:
    """Discretised von Mises density, normalised on the n bins."""
    if theta is None:
        theta = ring_centers(n)
    logits = kappa * np.cos(theta - mu)
    logits -= np.max(logits)  # stable softmax
    w = np.exp(logits)
    return w / np.sum(w)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) in nats for two probability vectors."""
    p = np.asarray(p, dtype=float)
    q = np.maximum(np.asarray(q, dtype=float), KL_FLOOR)
    terms = np.where(p > 0.0, p * np.log(p / q), 0.0)
    return float(np.sum(terms))


def kl_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Row-wise KL(P[i] || Q[i]) in nats."""
    Q = np.maximum(np.asarray(Q, dtype=float), KL_FLOOR)
    P = np.asarray(P, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0.0, P * np.log(P / Q), 0.0)
    return np.sum(terms, axis=1)


def environment_path(
    T: int,
    n: int,
    kappa: float,
    v: float,
    mu0: float = 0.0,
    env_noise: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return an array of shape (T, n) with the environment at each step."""
    theta = ring_centers(n)
    E = np.empty((T, n), dtype=float)
    for t in range(T):
        mu = mu0 + v * t
        if env_noise > 0.0:
            if rng is None:
                raise ValueError("env_noise > 0 requires an RNG")
            mu += float(rng.normal(0.0, env_noise))
        E[t] = von_mises_pmf(mu, kappa, n, theta)
    return E


# ---------------------------------------------------------------------------
# Agent model paths
# ---------------------------------------------------------------------------


def model_tracker(E: np.ndarray) -> np.ndarray:
    """Perfect current tracker M_t = E_t."""
    return E.copy()


def model_frozen(E: np.ndarray) -> np.ndarray:
    """Frozen rock M_t = E_0."""
    return np.broadcast_to(E[0], E.shape).copy()


def model_iid_noise(E: np.ndarray, rng: np.random.Generator, alpha: float = 1.0) -> np.ndarray:
    """Plain i.i.d. Dirichlet noise; no improvement constraint (diagnostic)."""
    return rng.dirichlet(np.full(E.shape[1], alpha, dtype=float), size=E.shape[0])


def model_thrashing_noise(
    E: np.ndarray,
    tau: int,
    rng: np.random.Generator,
    alpha: float = 1.0,
    max_tries: int = 200,
    safety: float = 1e-10,
) -> np.ndarray:
    """Random model vectors whose every update is non-improving.

    At each t >= 1 a random proposal is accepted only if

        KL(E_t || M_t) >= KL(E_t || M_{t-tau}) + safety,

    i.e. the update does not reduce predictive error (``hthrash``).  If no
    proposal qualifies after ``max_tries``, the model simply does not move.
    Consequently divergenceReduction(t, tau) = 0 at every step (including
    t < tau, where t - tau saturates at 0), while the raw gap
    KL(E_t || M_{t-tau}) remains large.  This is exactly the hypothesis of
    ``thrashing_has_zero_consciousness`` in Dynamics.lean.
    """
    T, n = E.shape
    M = np.empty((T, n), dtype=float)
    M[0] = rng.dirichlet(np.full(n, alpha, dtype=float))

    # Enforce hthrash from t = 1 onward.  For t < tau Lean's t - tau
    # saturates at 0, so the comparison is against M_0; for t >= tau it is
    # against M_{t-tau}.  Thus every window term is non-negative-reduction
    # zero, and C(t, tau) = 0 for every t (including the initial ramp).
    for t in range(1, T):
        delayed = M[max(t - tau, 0)]
        delayed_kl = kl(E[t], delayed)
        chosen = None
        for _ in range(max_tries):
            candidate = rng.dirichlet(np.full(n, alpha, dtype=float))
            if kl(E[t], candidate) >= delayed_kl + safety:
                chosen = candidate
                break
        M[t] = delayed.copy() if chosen is None else chosen
    return M


# ---------------------------------------------------------------------------
# Active consciousness
# ---------------------------------------------------------------------------


def step_statistics(E: np.ndarray, M: np.ndarray, tau: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (raw_gap, post_update_gap, active_work) at every step.

    At time s the delayed model is M[max(s-tau, 0)], matching Nat subtraction
    in Lean (t - tau saturates at 0).
    """
    idx = np.maximum(np.arange(len(E)) - tau, 0)
    raw = kl_rows(E, M[idx])
    post = kl_rows(E, M)
    work = np.maximum(0.0, raw - post)
    return raw, post, work


def window_sum(x: np.ndarray, tau: int) -> np.ndarray:
    """Literal finite sum over s in [t-tau, t], with 0 for t-tau < 0."""
    T = len(x)
    prefix = np.concatenate(([0.0], np.cumsum(x)))
    lo = np.maximum(np.arange(T) - tau, 0)
    return prefix[np.arange(T) + 1] - prefix[lo]


def window_trapezoid(x: np.ndarray, tau: int) -> np.ndarray:
    """Trapezoidal integral analogue over [t-tau, t] (zero when tau = 0)."""
    T = len(x)
    if tau == 0:
        return np.zeros(T, dtype=float)
    prefix = np.concatenate(([0.0], np.cumsum(x)))
    out = np.zeros(T, dtype=float)
    for t in range(T):
        lo = max(t - tau, 0)
        if t == lo:
            out[t] = 0.0
        else:
            out[t] = 0.5 * x[lo] + (prefix[t] - prefix[lo + 1]) + 0.5 * x[t]
    return out


def active_consciousness(
    E: np.ndarray, M: np.ndarray, tau: int, k: float = 1.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (C_disc, C_cont, raw_gap, active_work)."""
    raw, _post, work = step_statistics(E, M, tau)
    return k * window_sum(work, tau), k * window_trapezoid(work, tau), raw, work


def mean_after(x: np.ndarray, start: int) -> float:
    start = max(0, min(start, len(x) - 1))
    return float(np.mean(x[start:]))


# ---------------------------------------------------------------------------
# Fits
# ---------------------------------------------------------------------------


def loglog_fit(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    lx = np.log(np.asarray(x, dtype=float)[mask])
    ly = np.log(np.asarray(y, dtype=float)[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r2": float(r2),
        "n_points": int(np.sum(mask)),
    }


def fixed_power_reference(x: np.ndarray, y: np.ndarray, mask: np.ndarray, power: int) -> tuple[np.ndarray, float]:
    """Least-squares amplitude A for y = A*x^power over the masked points."""
    lx = np.log(np.asarray(x, dtype=float)[mask])
    ly = np.log(np.asarray(y, dtype=float)[mask])
    log_a = float(np.mean(ly - power * lx))
    return np.exp(log_a) * np.asarray(x, dtype=float) ** power, float(np.exp(log_a))


def first_crossing(x: np.ndarray, y: np.ndarray, threshold: float) -> int | None:
    for xi, yi in zip(x, y):
        if yi < threshold:
            return int(xi)
    return None


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


def run(args: argparse.Namespace) -> dict:
    base = Path(__file__).resolve().parent
    outdir = Path(args.outdir).resolve() if args.outdir else base
    plotdir = outdir / "plots"
    outdir.mkdir(parents=True, exist_ok=True)
    plotdir.mkdir(parents=True, exist_ok=True)

    n = args.n
    kappa = args.kappa
    v = args.v
    T = args.T
    k = args.k
    seed = args.seed
    tau_agent = args.tau_agent

    rng_env = np.random.default_rng(seed)
    rng_noise = np.random.default_rng(seed + 1)
    rng_iid = np.random.default_rng(seed + 2)

    print("Lag-as-Consciousness numerical simulation")
    print(f"  n={n}  kappa={kappa:g}  v={v:g} rad/step  T={T}  k={k:g}")
    print(f"  seed={seed}  env_noise={args.env_noise:g} rad  outdir={outdir}")

    # ---- Environment used by the lag sweep and the agent comparison ----
    E = environment_path(
        T, n, kappa, v, env_noise=args.env_noise, rng=rng_env
    )

    # ---- 1. Lag sweep for the optimal tracker ----
    taus = np.arange(1, args.tau_max + 1, dtype=int)
    C_disc = np.empty(len(taus))
    C_cont = np.empty(len(taus))
    raw_mean = np.empty(len(taus))
    work_mean = np.empty(len(taus))

    for j, tau in enumerate(taus):
        cd, cc, raw, work = active_consciousness(E, E, int(tau), k)
        # Start after 2*tau so every window term has s - tau >= 0 and the
        # steady-state identities C_disc = (tau+1)*D and C_cont = tau*D hold.
        start = max(20, 2 * int(tau) + 10)
        C_disc[j] = mean_after(cd, start)
        C_cont[j] = mean_after(cc, start)
        raw_mean[j] = mean_after(raw, start)
        work_mean[j] = mean_after(work, start)

    # Coherent small-lag fit range: v*tau <= 0.72 rad.
    fit_mask = (taus >= 1) & (v * taus <= 0.72)
    if np.sum(fit_mask) < 3:
        fit_mask = taus <= min(6, args.tau_max)
    fit_disc = loglog_fit(taus, C_disc, fit_mask)
    fit_cont = loglog_fit(taus, C_cont, fit_mask)

    ref_tau3, amp_tau3 = fixed_power_reference(taus, C_cont, fit_mask, 3)
    amp_theory = 0.5 * k * kappa * v * v
    amp_ratio = amp_tau3 / amp_theory if amp_theory > 0 else float("nan")

    local_slope_disc = np.gradient(np.log(C_disc), np.log(taus))
    local_slope_cont = np.gradient(np.log(C_cont), np.log(taus))
    tau_break = first_crossing(taus, local_slope_disc, 2.5)
    tau_break_cont = first_crossing(taus, local_slope_cont, 2.5)

    # Analytic von Mises check: KL(E_mu || E_{mu+delta}) = kappa*(1-cos(delta)).
    analytic_kL = kappa * (1.0 - np.cos(v * taus))
    rel_err = np.abs(raw_mean - analytic_kL) / np.maximum(analytic_kL, 1e-300)

    print("\nLag sweep (optimal tracker):")
    print("  tau   C_disc      C_cont      local_slope_disc  local_slope_cont")
    for j, tau in enumerate(taus):
        print(
            f"  {tau:3d}   {C_disc[j]:10.5f}  {C_cont[j]:10.5f}"
            f"      {local_slope_disc[j]:.3f}             {local_slope_cont[j]:.3f}"
        )

    print("\n  Fit range: tau = 1..%d (v*tau <= 0.72 rad)" % int(taus[fit_mask][-1]))
    print(
        f"  tau^3 exponent, literal discrete sum : {fit_disc['slope']:.4f}"
        f"  (R^2 = {fit_disc['r2']:.4f})"
    )
    print(
        f"  tau^3 exponent, endpoint-corrected   : {fit_cont['slope']:.4f}"
        f"  (R^2 = {fit_cont['r2']:.4f})"
    )
    print(
        f"  fitted amplitude A in C_cont = A*tau^3: {amp_tau3:.5f}"
        f"  vs k*kappa*v^2/2 = {amp_theory:.5f}  (ratio {amp_ratio:.3f})"
    )
    print(
        f"  breakdown tau (literal local slope < 2.5): {tau_break}"
        f"   (corrected: {tau_break_cont})"
    )
    print(f"  max relative error vs analytic von Mises KL: {np.max(rel_err):.3%}")

    # ---- 2. Drift-speed sweep at fixed lag ----
    if args.tau_max < 8:
        raise SystemExit("--tau-max must be at least 8 for the drift-speed sweep")
    tau_v = 8
    vs = np.geomspace(0.005, v, 25)
    C_v_disc = np.empty(len(vs))
    C_v_cont = np.empty(len(vs))
    for j, vj in enumerate(vs):
        Ej = environment_path(
            T, n, kappa, float(vj), env_noise=args.env_noise, rng=rng_env
        )
        cd, cc, _raw, _work = active_consciousness(Ej, Ej, tau_v, k)
        start = 30
        C_v_disc[j] = mean_after(cd, start)
        C_v_cont[j] = mean_after(cc, start)

    v_fit_mask = vs <= 0.06
    if np.sum(v_fit_mask) < 3:
        v_fit_mask = vs <= 0.5 * v
    fit_v = loglog_fit(vs, C_v_disc, v_fit_mask)
    ref_v2, amp_v2 = fixed_power_reference(vs, C_v_disc, v_fit_mask, 2)

    print(f"\nDrift-speed sweep (tau={tau_v}):")
    print(
        f"  v^2 exponent: {fit_v['slope']:.4f} (R^2 = {fit_v['r2']:.4f},"
        f" v <= {float(vs[v_fit_mask][-1]):.3f})"
    )
    print(f"  fitted amplitude B in C = B*v^2: {amp_v2:.5f}")

    # ---- 3. Four agents ----
    M_noise = model_thrashing_noise(E, tau_agent, rng_noise)
    M_iid = model_iid_noise(E, rng_iid)

    agents = {
        "optimal_tracker": (E, tau_agent, "tab:blue", "-"),
        "zero_lag_oracle": (E, 0, "tab:orange", "--"),
        "frozen_rock": (model_frozen(E), tau_agent, "tab:gray", "-."),
        "noise_generator": (M_noise, tau_agent, "tab:red", ":"),
    }

    agent_data: dict[str, dict[str, np.ndarray]] = {}
    for name, (M, tau, _color, _style) in agents.items():
        cd, cc, raw, work = active_consciousness(E, M, tau, k)
        agent_data[name] = {
            "C_disc": cd,
            "C_cont": cc,
            "raw": raw,
            "work": work,
            "tau": np.array([tau]),
        }

    # Unconstrained i.i.d. noise diagnostic.
    cd_iid, cc_iid, raw_iid, work_iid = active_consciousness(E, M_iid, tau_agent, k)

    print("\nAgent means (t >= 20):")
    print("  agent                 tau   mean raw gap   mean active work   mean C_disc")
    agent_means = {}
    for name, data in agent_data.items():
        start = 20
        r = mean_after(data["raw"], start)
        w = mean_after(data["work"], start)
        c = mean_after(data["C_disc"], start)
        agent_means[name] = (r, w, c)
        tau_val = int(data["tau"][0])
        print(f"  {name:<20s} {tau_val:3d}   {r:12.5f}   {w:15.5f}   {c:12.5f}")

    start = 20
    iid_raw = mean_after(raw_iid, start)
    iid_work = mean_after(work_iid, start)
    iid_C = mean_after(cd_iid, start)
    print(
        f"  {'iid_noise_diagnostic':<20s} {tau_agent:3d}   {iid_raw:12.5f}"
        f"   {iid_work:15.5f}   {iid_C:12.5f}   (hthrash fails)"
    )

    # ---- 4. CSV output ----
    results_path = outdir / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "kind",
                "agent",
                "tau",
                "v",
                "t",
                "C_disc",
                "C_cont",
                "raw_gap",
                "active_work",
                "note",
            ]
        )

        for j, tau in enumerate(taus):
            writer.writerow(
                [
                    "tau_sweep",
                    "optimal_tracker",
                    int(tau),
                    f"{v:.8g}",
                    "",
                    f"{C_disc[j]:.12g}",
                    f"{C_cont[j]:.12g}",
                    f"{raw_mean[j]:.12g}",
                    f"{work_mean[j]:.12g}",
                    "time_averaged",
                ]
            )

        for j, vj in enumerate(vs):
            writer.writerow(
                [
                    "v_sweep",
                    "optimal_tracker",
                    tau_v,
                    f"{vj:.12g}",
                    "",
                    f"{C_v_disc[j]:.12g}",
                    f"{C_v_cont[j]:.12g}",
                    "",
                    "",
                    "time_averaged",
                ]
            )

        for name, data in agent_data.items():
            tau_val = int(data["tau"][0])
            for t in range(T):
                writer.writerow(
                    [
                        "agent_timeseries",
                        name,
                        tau_val,
                        f"{v:.8g}",
                        t,
                        f"{data['C_disc'][t]:.12g}",
                        f"{data['C_cont'][t]:.12g}",
                        f"{data['raw'][t]:.12g}",
                        f"{data['work'][t]:.12g}",
                        "",
                    ]
                )

        for name, (r, w, c) in agent_means.items():
            tau_val = int(agent_data[name]["tau"][0])
            writer.writerow(
                [
                    "agent_summary",
                    name,
                    tau_val,
                    f"{v:.8g}",
                    "",
                    f"{c:.12g}",
                    "",
                    f"{r:.12g}",
                    f"{w:.12g}",
                    "mean_t_ge_20",
                ]
            )

        writer.writerow(
            [
                "agent_summary",
                "iid_noise_diagnostic",
                tau_agent,
                f"{v:.8g}",
                "",
                f"{iid_C:.12g}",
                "",
                f"{iid_raw:.12g}",
                f"{iid_work:.12g}",
                "hthrash_fails",
            ]
        )

    fits_path = outdir / "fits.csv"
    with fits_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["fit", "slope", "intercept", "r2", "n_points", "range", "note"])
        writer.writerow(
            [
                "C_tau_literal",
                f"{fit_disc['slope']:.12g}",
                f"{fit_disc['intercept']:.12g}",
                f"{fit_disc['r2']:.12g}",
                fit_disc["n_points"],
                f"tau=1..{int(taus[fit_mask][-1])}",
                "literal discrete sum (tau+1 endpoints)",
            ]
        )
        writer.writerow(
            [
                "C_tau_endpoint_corrected",
                f"{fit_cont['slope']:.12g}",
                f"{fit_cont['intercept']:.12g}",
                f"{fit_cont['r2']:.12g}",
                fit_cont["n_points"],
                f"tau=1..{int(taus[fit_mask][-1])}",
                "trapezoidal continuous-window analogue",
            ]
        )
        writer.writerow(
            [
                "C_v_squared",
                f"{fit_v['slope']:.12g}",
                f"{fit_v['intercept']:.12g}",
                f"{fit_v['r2']:.12g}",
                fit_v["n_points"],
                f"v=0.005..{float(vs[v_fit_mask][-1]):.3f}",
                "tau=8, coherent drift regime",
            ]
        )

    # ---- 5. Plots ----
    plot_paths = []
    if HAVE_MPL and not args.no_plots:
        # C vs tau, with a local-exponent panel
        fig, (ax, ax_slope) = plt.subplots(
            2,
            1,
            figsize=(8.2, 8.0),
            sharex=True,
            gridspec_kw={"height_ratios": [2.1, 1.0]},
        )
        ax.loglog(
            taus,
            C_disc,
            "o-",
            color="tab:blue",
            lw=2,
            label=f"literal sum (fit slope {fit_disc['slope']:.2f})",
        )
        ax.loglog(
            taus,
            C_cont,
            "s--",
            color="tab:green",
            lw=1.8,
            label=f"endpoint-corrected (fit slope {fit_cont['slope']:.2f})",
        )
        ax.loglog(
            taus,
            ref_tau3,
            "k:",
            lw=1.6,
            label=rf"reference $\propto \tau^3$ (A={amp_tau3:.4f})",
        )
        ax.axvspan(
            float(taus[fit_mask][0]),
            float(taus[fit_mask][-1]),
            color="0.5",
            alpha=0.12,
            label="cubic fit range",
        )
        if tau_break is not None:
            ax.axvline(
                tau_break,
                color="tab:red",
                ls="--",
                alpha=0.65,
                label=f"breakdown $\\tau \\approx {tau_break}$",
            )
        ax.set_ylabel(r"time-averaged active consciousness $C$")
        ax.set_title(r"Optimal tracker: $C$ vs $\tau$ (log-log)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper left")

        ax_slope.semilogx(
            taus,
            local_slope_cont,
            "s--",
            color="tab:green",
            lw=1.6,
            label="endpoint-corrected",
        )
        ax_slope.semilogx(
            taus,
            local_slope_disc,
            "o-",
            color="tab:blue",
            lw=1.6,
            label="literal sum",
        )
        ax_slope.axhline(3.0, color="k", ls=":", lw=1.3, label=r"$\tau^3$ (slope 3)")
        ax_slope.axhline(2.5, color="tab:red", ls="--", lw=1.0, alpha=0.6)
        if tau_break is not None:
            ax_slope.axvline(tau_break, color="tab:red", ls="--", alpha=0.65)
        ax_slope.set_xlabel(r"processing lag $\tau$ (steps)")
        ax_slope.set_ylabel("local log-log slope")
        ax_slope.set_ylim(1.7, 3.12)
        ax_slope.set_xticks([1, 2, 5, 10, 20])
        ax_slope.set_xticklabels(["1", "2", "5", "10", "20"])
        ax_slope.grid(True, which="both", alpha=0.25)
        ax_slope.legend(fontsize=8.2, loc="lower left")
        fig.tight_layout()
        p = plotdir / "C_vs_tau.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        plot_paths.append(p)

        # C vs v
        fig, ax = plt.subplots(figsize=(8.0, 5.6))
        ax.loglog(
            vs,
            C_v_disc,
            "o-",
            color="tab:blue",
            lw=2,
            label=f"simulation (slope {fit_v['slope']:.2f})",
        )
        ax.loglog(
            vs,
            ref_v2,
            "k:",
            lw=1.6,
            label=rf"reference $\propto v^2$ (B={amp_v2:.4f})",
        )
        ax.axvspan(
            float(vs[v_fit_mask][0]),
            float(vs[v_fit_mask][-1]),
            color="0.5",
            alpha=0.12,
            label="quadratic fit range",
        )
        ax.set_xlabel(r"drift speed $v$ (rad/step)")
        ax.set_ylabel(r"time-averaged active consciousness $C$")
        ax.set_title(rf"Optimal tracker: $C$ vs $v$ at $\tau={tau_v}$ (log-log)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=9)
        fig.tight_layout()
        p = plotdir / "C_vs_v.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        plot_paths.append(p)

        # Four agents: C(t) and raw gap / active work
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(12.5, 5.3), gridspec_kw={"width_ratios": [1.55, 1.0]}
        )
        t_axis = np.arange(T)
        for name, (M, tau, color, style) in agents.items():
            ax1.plot(
                t_axis,
                agent_data[name]["C_disc"],
                style,
                color=color,
                lw=2,
                label=f"{name} (tau={tau})",
            )
        ax1.set_xlabel("step t")
        ax1.set_ylabel(r"$C(t,\tau)$ (literal discrete sum)")
        ax1.set_title(r"Active consciousness of four agents ($\tau=10$)")
        ax1.set_xlim(0, min(T - 1, 200))
        ax1.grid(True, alpha=0.25)
        ax1.legend(fontsize=8.5, loc="upper right")
        ax1.text(
            0.98,
            0.07,
            "zero-lag, rock and noise: C = 0",
            transform=ax1.transAxes,
            ha="right",
            fontsize=9,
            color="0.35",
        )

        names = list(agents.keys())
        xpos = np.arange(len(names))
        raw_vals = [agent_means[name][0] for name in names]
        work_vals = [agent_means[name][1] for name in names]
        width = 0.38
        ax2.bar(
            xpos - width / 2,
            raw_vals,
            width,
            color="tab:purple",
            alpha=0.8,
            label="mean raw gap",
        )
        ax2.bar(
            xpos + width / 2,
            work_vals,
            width,
            color="tab:blue",
            alpha=0.8,
            label="mean active work",
        )
        for i, (r, w) in enumerate(zip(raw_vals, work_vals)):
            ax2.text(i - width / 2, r + 0.08, f"{r:.2f}", ha="center", fontsize=7.5)
            ax2.text(
                i + width / 2,
                max(w, 0.0) + 0.08,
                f"{w:.2f}",
                ha="center",
                fontsize=7.5,
            )
        ax2.set_xticks(xpos)
        ax2.set_xticklabels(
            ["tracker", "zero-lag", "rock", "noise"], rotation=15, fontsize=8.5
        )
        ax2.set_ylabel("nats per step (mean, t >= 20)")
        ax2.set_title("Raw mismatch vs reconciliation work")
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(fontsize=8.5)
        fig.tight_layout()
        p = plotdir / "agents.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        plot_paths.append(p)
    elif not HAVE_MPL:
        print(f"\nWARNING: matplotlib unavailable ({MPL_ERROR}); CSV results were still saved.")

    # ---- Print output paths ----
    print("\nOutput files:")
    print(f"  {results_path}")
    print(f"  {fits_path}")
    for p in plot_paths:
        print(f"  {p}")
    if not plot_paths:
        print("  (no plots written)")

    print("\nDone.")
    return {
        "fit_disc": fit_disc,
        "fit_cont": fit_cont,
        "fit_v": fit_v,
        "tau_break": tau_break,
        "tau_break_cont": tau_break_cont,
        "amp_tau3": amp_tau3,
        "amp_theory": amp_theory,
        "amp_ratio": amp_ratio,
        "C_disc": C_disc,
        "C_cont": C_cont,
        "taus": taus,
        "agent_means": agent_means,
        "iid": (iid_raw, iid_work, iid_C),
        "paths": [results_path, fits_path] + plot_paths,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=40, help="number of ring bins")
    parser.add_argument("--kappa", type=float, default=8.0, help="von Mises concentration")
    parser.add_argument("--v", type=float, default=0.12, help="drift speed (rad/step)")
    parser.add_argument("--tau-max", type=int, default=20, help="largest lag in the sweep")
    parser.add_argument("--tau-agent", type=int, default=10, help="lag used for the agent comparison")
    parser.add_argument("--T", type=int, default=400, help="number of simulated steps")
    parser.add_argument("--k", type=float, default=1.0, help="thermodynamic scale k")
    parser.add_argument("--seed", type=int, default=20261207, help="numpy seed")
    parser.add_argument(
        "--env-noise",
        type=float,
        default=0.0,
        help="std of iid angular jitter added to the environment mean (radians)",
    )
    parser.add_argument("--outdir", type=str, default="", help="output directory")
    parser.add_argument("--no-plots", action="store_true", help="skip matplotlib output")
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
