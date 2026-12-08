#!/usr/bin/env python3
"""Adversarial probes for the Lag-as-Consciousness framework.

This script intentionally tries to break the theory rather than confirm it.
It implements three families of counterexamples:

1. Thermostat / PID attack
   -------------------------
   A one-parameter exponential-moving-average (EMA) thermostat tracks a
   linearly drifting scalar with a sensor lag ``tau``.  We also study the
   one-parameter "lead gain" family

       x_t = mu_{t-tau} + beta * v * tau

   whose members range from a pure delay line (beta = 0, the dumbest possible
   thermostat), through the theory's "optimal tracker" (beta = 1, a zero-lag
   nowcaster), to a perfect one-lag-ahead predictor (beta = 2).  For Gaussian
   observations with equal variances the KL has the exact closed form

       KL(N(mu, s^2) || N(nu, s^2)) = (mu - nu)^2 / (2 s^2),

   so every counterexample below is analytic, not a numerical accident.

2. Sabotage-reset attack
   -----------------------
   A model that deliberately alternates between a terrible distribution and
   the truth banks arbitrarily large positive work under the pointwise
   truncation.  The unclamped signed diagnostic cancels the exploit, but it
   then makes a perfect predictor negative.

3. Divergence-swap attack
   ------------------------
   Replace KL by Jensen-Shannon, squared Hellinger, Hellinger, Wasserstein-1,
   total variation, chi-squared, and powers of KL/TV.  The measured exponent
   of C vs tau is p + 1, where p is the local homogeneity of the divergence
   in the distribution shift.  Thus tau^3 is not a KL-specific geometric law;
   it is the p = 2 member of a family.  Wasserstein-1 and unsquared Hellinger
   have p = 1 and give tau^2.  The diffusion (sqrt(tau) shift) regime gives
   tau^2 for quadratic divergences and tau^{3/2} for W1.

All outputs are written under ``simulation/adversarial/`` by default.

Usage
-----
    python simulation/adversarial_sim.py
    python simulation/adversarial_sim.py --no-plots
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import consciousness_sim as sim  # noqa: E402

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception as exc:  # pragma: no cover
    HAVE_MPL = False
    MPL_ERROR = repr(exc)


# ---------------------------------------------------------------------------
# Generic divergences on row-stacked probability vectors
# ---------------------------------------------------------------------------

FLOOR = 1e-300


def kl_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Row-wise KL(P || Q) in nats."""
    P = np.asarray(P, dtype=float)
    Q = np.maximum(np.asarray(Q, dtype=float), FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(P > 0.0, P * np.log(P / Q), 0.0)
    return np.sum(terms, axis=1)


def js_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (natural log)."""
    M = 0.5 * (np.asarray(P, float) + np.asarray(Q, float))
    return 0.5 * kl_rows(P, M) + 0.5 * kl_rows(Q, M)


def bc_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Bhattacharyya coefficient sum_i sqrt(P_i Q_i)."""
    return np.sum(np.sqrt(np.maximum(P, 0.0) * np.maximum(Q, 0.0)), axis=1)


def hellinger_sq_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Squared Hellinger distance 1 - BC (an f-divergence, p = 2)."""
    return np.maximum(0.0, 1.0 - bc_rows(P, Q))


def hellinger_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Hellinger distance sqrt(1 - BC) (a metric, p = 1)."""
    return np.sqrt(hellinger_sq_rows(P, Q))


def tv_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Total variation distance 1/2 sum |P - Q| (a metric, p = 1)."""
    return 0.5 * np.sum(np.abs(np.asarray(P, float) - np.asarray(Q, float)), axis=1)


def chi2_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Pearson chi-squared divergence sum (P-Q)^2 / Q (p = 2)."""
    Q = np.maximum(np.asarray(Q, float), 1e-12)
    return np.sum((np.asarray(P, float) - Q) ** 2 / Q, axis=1)


def w1_circle_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Exact W1 on the discrete circle with geodesic cost.

    For distributions on a cycle, the optimal flow on edge i is H_i - c,
    where H_i is the cumulative difference and c is any median of H.  The
    cost is sum_i |H_i - c| * dtheta.  This is checked against a linear
    program in the accompanying report.
    """
    P = np.asarray(P, float)
    Q = np.asarray(Q, float)
    n = P.shape[1]
    H = np.cumsum(P - Q, axis=1)
    c = np.median(H, axis=1, keepdims=True)
    return np.sum(np.abs(H - c), axis=1) * (2.0 * np.pi / n)


def w1_line_rows(P: np.ndarray, Q: np.ndarray, dx: float) -> np.ndarray:
    """Exact W1 on a uniform line grid with cost |x_i - x_j|."""
    H = np.cumsum(np.asarray(P, float) - np.asarray(Q, float), axis=1)[:, :-1]
    return np.sum(np.abs(H), axis=1) * dx


# Divergence registry.  ``p`` is the local homogeneity in the shift:
# D(delta) ~ |delta|^p for small shifts.
DIVERGENCES: dict[str, tuple[object, int, str]] = {
    "KL": (kl_rows, 2, "Kullback-Leibler"),
    "JS": (js_rows, 2, "Jensen-Shannon"),
    "H2": (hellinger_sq_rows, 2, "squared Hellinger"),
    "H": (hellinger_rows, 1, "Hellinger"),
    "W1": (w1_circle_rows, 1, "Wasserstein-1 (circle)"),
    "TV": (tv_rows, 1, "total variation"),
    "chi2": (chi2_rows, 2, "chi-squared"),
    "KL2": (lambda P, Q: kl_rows(P, Q) ** 2, 4, "KL squared"),
    "TV2": (lambda P, Q: tv_rows(P, Q) ** 2, 2, "TV squared"),
    "TV4": (lambda P, Q: tv_rows(P, Q) ** 4, 4, "TV fourth power"),
}


def divergence_rows(kind: str, P: np.ndarray, Q: np.ndarray, dx: float = 1.0) -> np.ndarray:
    if kind == "W1line":
        return w1_line_rows(P, Q, dx)
    if kind not in DIVERGENCES:
        raise KeyError(kind)
    return DIVERGENCES[kind][0](P, Q)  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Generic window statistics
# ---------------------------------------------------------------------------


def agent_stats(
    E: np.ndarray,
    M: np.ndarray,
    tau: int,
    kind: str = "KL",
    k: float = 1.0,
    dx: float = 1.0,
) -> dict[str, np.ndarray]:
    """Return per-step and windowed statistics for an agent.

    ``before`` is D(E_s || M_{s-tau}), ``after`` is D(E_s || M_s),
    ``delta = before - after`` (signed), ``work = max(0, delta)`` (the
    pointwise truncation used by ``activeConsciousness``), and ``cost`` is
    D(M_s || M_{s-tau}) (model-update cost in the same divergence).
    """
    E = np.asarray(E, float)
    M = np.asarray(M, float)
    T = len(E)
    idx = np.maximum(np.arange(T) - tau, 0)
    before = divergence_rows(kind, E, M[idx], dx)
    after = divergence_rows(kind, E, M, dx)
    delta = before - after
    work = np.maximum(0.0, delta)
    cost = divergence_rows(kind, M, M[idx], dx)
    cost_kl = kl_rows(M, M[idx])

    C_disc = k * sim.window_sum(work, tau)
    C_cont = k * sim.window_trapezoid(work, tau)
    signed_disc = k * sim.window_sum(delta, tau)
    signed_cont = k * sim.window_trapezoid(delta, tau)
    return {
        "before": before,
        "after": after,
        "delta": delta,
        "work": work,
        "cost": cost,
        "cost_kl": cost_kl,
        "C_disc": C_disc,
        "C_cont": C_cont,
        "signed_disc": signed_disc,
        "signed_cont": signed_cont,
    }


def summarize(
    stats: dict[str, np.ndarray], start: int, tau: int
) -> dict[str, float]:
    """Time-averaged summary of an agent's statistics."""
    sl = slice(start, None)
    work = float(np.mean(stats["work"][sl]))
    delta = float(np.mean(stats["delta"][sl]))
    cost = float(np.mean(stats["cost"][sl]))
    cost_kl = float(np.mean(stats["cost_kl"][sl]))
    eta = work / cost if cost > 0.0 else 0.0
    eta_signed = delta / cost if cost > 0.0 else 0.0
    eta_kl = work / cost_kl if cost_kl > 0.0 else 0.0
    return {
        "C_disc": float(np.mean(stats["C_disc"][sl])),
        "C_cont": float(np.mean(stats["C_cont"][sl])),
        "signed_disc": float(np.mean(stats["signed_disc"][sl])),
        "signed_cont": float(np.mean(stats["signed_cont"][sl])),
        "raw_gap": float(np.mean(stats["before"][sl])),
        "post_gap": float(np.mean(stats["after"][sl])),
        "work": work,
        "delta": delta,
        "cost": cost,
        "cost_kl": cost_kl,
        "eta": eta,
        "eta_signed": eta_signed,
        "eta_kl": eta_kl,
    }


# ---------------------------------------------------------------------------
# Gaussian line environment
# ---------------------------------------------------------------------------


def line_grid(half_width: float, dx: float) -> np.ndarray:
    n = int(round(2.0 * half_width / dx)) + 1
    return np.linspace(-half_width, half_width, n)


def gaussian_pmf_rows(mu: np.ndarray, sigma: float, grid: np.ndarray) -> np.ndarray:
    """Row-wise discretised N(mu_t, sigma^2) on a uniform grid."""
    mu = np.atleast_1d(np.asarray(mu, float))
    z = (grid[None, :] - mu[:, None]) / sigma
    logp = -0.5 * z * z
    logp -= np.max(logp, axis=1, keepdims=True)
    p = np.exp(logp)
    p /= np.sum(p, axis=1, keepdims=True)
    return p


def ema_centers(mu_lagged: np.ndarray, alpha: float, x0: float) -> np.ndarray:
    """One-parameter EMA thermostat: x_t = (1-a) x_{t-1} + a y_t."""
    x = np.empty_like(mu_lagged)
    x[0] = x0
    for t in range(1, len(mu_lagged)):
        x[t] = (1.0 - alpha) * x[t - 1] + alpha * mu_lagged[t]
    return x


def lead_centers(mu_lagged: np.ndarray, beta: float, v: float, tau: int) -> np.ndarray:
    """Lead-gain family x_t = mu_{t-tau} + beta * v * tau."""
    return mu_lagged + beta * v * tau


# ---------------------------------------------------------------------------
# Experiment 1: thermostat / PID / lead family
# ---------------------------------------------------------------------------


def run_thermostat(args: argparse.Namespace, outdir: Path) -> list[dict]:
    T = args.T
    tau = args.tau_agent
    v = args.v_line
    sigma = args.sigma_model
    grid = line_grid(args.line_half_width, args.line_dx)
    dx = float(grid[1] - grid[0])

    mu = v * np.arange(T, dtype=float)
    mu_lagged = mu[np.maximum(np.arange(T) - tau, 0)]
    E = gaussian_pmf_rows(mu, sigma, grid)

    betas = [-2.0, -1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 3.0]
    alphas = [0.05, 0.1, 0.2, 0.5, 1.0]

    agents: dict[str, tuple[np.ndarray, dict[str, float]]] = {}
    c = v * v * tau * tau / (2.0 * sigma * sigma)

    def add(name: str, centers: np.ndarray, meta: dict[str, float]) -> None:
        M = gaussian_pmf_rows(centers, sigma, grid)
        agents[name] = (M, meta)

    for beta in betas:
        centers = lead_centers(mu_lagged, beta, v, tau)
        work_th = c * (3.0 - 2.0 * beta)
        add(
            f"lead_beta_{beta:+.2f}",
            centers,
            {
                "family": "lead",
                "beta": beta,
                "alpha": float("nan"),
                "work_theory": work_th,
                "eta_theory": (3.0 - 2.0 * beta) if work_th > 0 else 0.0,
                "C_theory": tau * max(0.0, work_th),
                "signed_C_theory": tau * work_th,
            },
        )

    for alpha in alphas:
        centers = ema_centers(mu_lagged, alpha, x0=mu[0])
        e_star = v * (1.0 / alpha - 1.0 + tau)
        work_th = (v * v * tau * tau + 2.0 * v * tau * e_star) / (2.0 * sigma * sigma)
        eta_th = 1.0 + 2.0 * e_star / (v * tau)
        add(
            f"ema_alpha_{alpha:.2f}",
            centers,
            {
                "family": "ema",
                "beta": float("nan"),
                "alpha": alpha,
                "work_theory": work_th,
                "eta_theory": eta_th,
                "C_theory": tau * max(0.0, work_th),
                "signed_C_theory": tau * work_th,
            },
        )

    # A frozen rock and an oracle with zero sensor lag, for reference.
    add(
        "frozen_rock",
        np.full(T, mu[0]),
        {
            "family": "rock",
            "beta": float("nan"),
            "alpha": float("nan"),
            "work_theory": 0.0,
            "eta_theory": 0.0,
            "C_theory": 0.0,
            "signed_C_theory": 0.0,
        },
    )
    add(
        "zero_lag_oracle",
        mu,
        {
            "family": "oracle",
            "beta": 1.0,
            "alpha": float("nan"),
            "work_theory": 0.0,
            "eta_theory": 0.0,
            "C_theory": 0.0,
            "signed_C_theory": 0.0,
        },
    )

    start = max(50, 4 * tau)
    rows: list[dict] = []
    print("\n[1] Thermostat / lead-gain family (Gaussian line, exact KL)")
    print(
        f"    v={v:g}  sigma={sigma:g}  tau={tau}  T={T}  "
        f"c = v^2 tau^2/(2 sigma^2) = {c:.6g}"
    )
    print(
        f"{'agent':22s} {'beta_eff':>9s} {'C_cont':>11s} {'C_signed':>11s} "
        f"{'raw_gap':>10s} {'work':>10s} {'cost':>10s} {'eta':>8s} {'eta_th':>8s}"
    )
    for name, (M, meta) in agents.items():
        tau_eff = 0 if meta["family"] == "oracle" else tau
        stats = agent_stats(E, M, tau_eff, kind="KL", k=args.k, dx=dx)
        s = summarize(stats, start, tau_eff)
        # Empirical lead gain: x_t = mu_t + (beta-1) v tau.
        if meta["family"] in ("lead", "oracle"):
            beta_eff = meta["beta"]
        elif meta["family"] == "ema":
            # x_t = mu_t + (beta_eff - 1) v tau in steady state.
            alpha = meta["alpha"]
            e_star = v * (1.0 / alpha - 1.0 + tau)
            beta_eff = 1.0 - e_star / (v * tau)
        else:
            beta_eff = float("nan")
        row = {
            "experiment": "thermostat",
            "agent": name,
            "family": meta["family"],
            "alpha": meta["alpha"],
            "beta": meta["beta"],
            "beta_eff": beta_eff,
            "tau": tau,
            "v": v,
            "sigma": sigma,
            "k": args.k,
            "work_theory": meta["work_theory"],
            "eta_theory": meta["eta_theory"],
            "C_theory": meta["C_theory"],
            "signed_C_theory": meta["signed_C_theory"],
            **s,
        }
        rows.append(row)
        print(
            f"{name:22s} {beta_eff:9.3f} {s['C_cont']:11.5f} {s['signed_cont']:11.5f} "
            f"{s['raw_gap']:10.5f} {s['work']:10.5f} {s['cost']:10.5f} "
            f"{s['eta']:8.4f} {meta['eta_theory']:8.4f}"
        )

    # Analytic checks: the Gaussian KL identity makes these exact.
    print("\n    Analytic checks (per-step work, KL):")
    for beta in (0.0, 1.0, 1.5, 2.0):
        row = next(r for r in rows if r["agent"] == f"lead_beta_{beta:+.2f}")
        print(
            f"      beta={beta:+.2f}: work_num={row['work']:.8f}  "
            f"work_theory={row['work_theory']:.8f}  "
            f"eta_num={row['eta']:.6f}  eta_theory={row['eta_theory']:.6f}"
        )
    for alpha in (0.1, 1.0):
        row = next(r for r in rows if r["agent"] == f"ema_alpha_{alpha:.2f}")
        print(
            f"      EMA alpha={alpha:.2f}: work_num={row['work']:.8f}  "
            f"work_theory={row['work_theory']:.8f}  "
            f"eta_num={row['eta']:.6f}  eta_theory={row['eta_theory']:.6f}"
        )

    # Save CSV.
    path = outdir / "thermostat_lead.csv"
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Plot.
    if HAVE_MPL and not args.no_plots:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

        lead_rows = [r for r in rows if r["family"] == "lead"]
        lead_rows.sort(key=lambda r: r["beta"])
        b = np.array([r["beta"] for r in lead_rows])
        C = np.array([r["C_cont"] for r in lead_rows])
        Cs = np.array([r["signed_cont"] for r in lead_rows])
        raw = np.array([r["raw_gap"] for r in lead_rows])

        ax1.plot(b, C, "o-", color="tab:blue", lw=2, label=r"$C_{\rm active}$ (truncated)")
        ax1.plot(b, Cs, "s--", color="tab:green", lw=1.8, label=r"$C_{\rm signed}$ (unclamped)")
        ax1.plot(b, raw, "^:", color="tab:purple", lw=1.6, label="raw gap before update")
        ax1.axvline(0.0, color="tab:cyan", ls="--", lw=1.2, label=r"dumb thermostat / pure delay ($\beta=0$)")
        ax1.axvline(1.0, color="tab:orange", ls="--", lw=1.2, label=r"theory 'optimal tracker' ($\beta=1$)")
        ax1.axvline(1.5, color="tab:red", ls="--", lw=1.2, label=r"zero-work threshold ($\beta=3/2$)")
        ax1.axvline(2.0, color="k", ls="--", lw=1.2, label=r"perfect predictor ($\beta=2$)")
        ax1.set_xlabel(r"lead gain $\beta$  (0 = pure delay, 1 = nowcast, 2 = one lag ahead)")
        ax1.set_ylabel("nats (time-averaged)")
        ax1.set_title("Thermostat attack: consciousness vs predictive lead")
        ax1.grid(True, alpha=0.25)
        ax1.legend(fontsize=7.8, loc="upper right")

        alpha_rows = [r for r in rows if r["family"] == "ema"]
        alpha_rows.sort(key=lambda r: r["alpha"])
        a = np.array([r["alpha"] for r in alpha_rows])
        Ca = np.array([r["C_cont"] for r in alpha_rows])
        eta = np.array([r["eta"] for r in alpha_rows])
        ax2.semilogx(a, Ca, "o-", color="tab:red", lw=2, label=r"$C_{\rm active}$")
        ax2.semilogx(a, eta, "s--", color="tab:blue", lw=1.8, label=r"$\eta$")
        ax2.axhline(1.0, color="0.4", ls=":", lw=1.0, label=r"$\eta=1$ (optimal tracker)")
        ax2.invert_xaxis()
        ax2.set_xlabel(r"EMA gain $\alpha$ (smaller = slower thermostat)")
        ax2.set_ylabel(r"$C$ (nats) and $\eta$ (dimensionless)")
        ax2.set_title(r"One-parameter thermostat: slower is 'more conscious'")
        ax2.grid(True, which="both", alpha=0.25)
        ax2.legend(fontsize=8.5)

        fig.tight_layout()
        p = outdir / "thermostat_lead.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print(f"    wrote {p}")

    return rows


# ---------------------------------------------------------------------------
# Experiment 2: adaptive world model vs thermostat under sensor noise
# ---------------------------------------------------------------------------


def run_adaptive(args: argparse.Namespace, outdir: Path) -> list[dict]:
    T = args.T
    tau = args.tau_agent
    v = args.v_line
    sigma = args.sigma_model
    grid = line_grid(args.line_half_width, args.line_dx)
    dx = float(grid[1] - grid[0])
    mu = v * np.arange(T, dtype=float)
    mu_lagged = mu[np.maximum(np.arange(T) - tau, 0)]
    E = gaussian_pmf_rows(mu, sigma, grid)

    windows = [2, 4, 8, 16, 32, 64]
    sigmas_sensor = [0.0, 0.05, 0.10]
    seeds = list(range(args.seed, args.seed + args.adaptive_seeds))
    start = max(50, 4 * tau)

    rows: list[dict] = []
    print("\n[2] Adaptive world model vs one-parameter thermostat (sensor noise)")
    print(
        f"    v={v:g}  tau={tau}  sensor sigma in {sigmas_sensor}  "
        f"seeds={len(seeds)}  windows={windows}"
    )
    print(
        f"{'sigma_s':>8s} {'agent':28s} {'C_cont':>11s} {'raw_gap':>10s} "
        f"{'work':>10s} {'cost':>10s} {'eta':>8s}"
    )

    for sigma_s in sigmas_sensor:
        # One-parameter EMA thermostat (alpha = 0.1), averaged over seeds.
        ema_C, ema_raw, ema_work, ema_cost, ema_eta = [], [], [], [], []
        # Rolling-regression world model, for each window W.
        wm_C = {W: [] for W in windows}
        wm_raw = {W: [] for W in windows}
        wm_work = {W: [] for W in windows}
        wm_cost = {W: [] for W in windows}
        wm_eta = {W: [] for W in windows}

        for seed in seeds:
            rng = np.random.default_rng(seed + 991)
            y = mu_lagged + (rng.normal(0.0, sigma_s, T) if sigma_s > 0.0 else 0.0)

            x_ema = np.empty(T)
            x_ema[0] = y[0]
            for t in range(1, T):
                x_ema[t] = 0.9 * x_ema[t - 1] + 0.1 * y[t]
            M_ema = gaussian_pmf_rows(x_ema, sigma, grid)
            s = summarize(agent_stats(E, M_ema, tau, "KL", args.k, dx), start, tau)
            ema_C.append(s["C_cont"])
            ema_raw.append(s["raw_gap"])
            ema_work.append(s["work"])
            ema_cost.append(s["cost"])
            ema_eta.append(s["eta"])

            for W in windows:
                v_hat = np.zeros(T)
                for t in range(W, T):
                    v_hat[t] = (y[t] - y[t - W]) / W
                # Compensate the sensor lag with the estimated drift.
                x_wm = y + v_hat * tau
                M_wm = gaussian_pmf_rows(x_wm, sigma, grid)
                # Let the rolling estimator fill its window before averaging.
                start_w = max(start, 2 * W)
                s = summarize(agent_stats(E, M_wm, tau, "KL", args.k, dx), start_w, tau)
                wm_C[W].append(s["C_cont"])
                wm_raw[W].append(s["raw_gap"])
                wm_work[W].append(s["work"])
                wm_cost[W].append(s["cost"])
                wm_eta[W].append(s["eta"])

        def add(agent: str, vals: list[float], raw: list[float], work: list[float],
                cost: list[float], eta: list[float], W: int | None = None) -> None:
            row = {
                "experiment": "adaptive",
                "sigma_sensor": sigma_s,
                "agent": agent,
                "window": W if W is not None else "",
                "tau": tau,
                "v": v,
                "C_cont": float(np.mean(vals)),
                "C_cont_sd": float(np.std(vals)),
                "raw_gap": float(np.mean(raw)),
                "work": float(np.mean(work)),
                "cost": float(np.mean(cost)),
                "eta": float(np.mean(eta)),
            }
            rows.append(row)
            print(
                f"{sigma_s:8.3f} {agent:28s} {row['C_cont']:11.5f} "
                f"{row['raw_gap']:10.5f} {row['work']:10.5f} {row['cost']:10.5f} "
                f"{row['eta']:8.4f}"
            )

        add("ema_alpha_0.10", ema_C, ema_raw, ema_work, ema_cost, ema_eta)
        for W in windows:
            add(f"world_model_W_{W:02d}", wm_C[W], wm_raw[W], wm_work[W], wm_cost[W], wm_eta[W], W)

        # Oracle reference: a perfect one-lag-ahead predictor (the "autopilot").
        # M_t = E_{t+tau}, hence M_{t-tau} = E_t and the before-gap is zero.
        M_pred = gaussian_pmf_rows(mu + v * tau, sigma, grid)
        s_pred = summarize(agent_stats(E, M_pred, tau, "KL", args.k, dx), start, tau)
        nseed = len(seeds)
        add(
            "oracle_predictor_beta2",
            [s_pred["C_cont"]] * nseed,
            [s_pred["raw_gap"]] * nseed,
            [s_pred["work"]] * nseed,
            [s_pred["cost"]] * nseed,
            [s_pred["eta"]] * nseed,
        )

    path = outdir / "adaptive_world_model.csv"
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if HAVE_MPL and not args.no_plots:
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        colors = {0.0: "tab:green", 0.05: "tab:orange", 0.10: "tab:red"}
        for sigma_s in sigmas_sensor:
            sub = [r for r in rows if r["experiment"] == "adaptive" and r["sigma_sensor"] == sigma_s and r["window"] != ""]
            sub.sort(key=lambda r: int(r["window"]))
            W = np.array([int(r["window"]) for r in sub])
            C = np.array([r["C_cont"] for r in sub])
            ax.loglog(W, C, "o-", color=colors[sigma_s], lw=1.8, label=fr"world model, sensor $\sigma_s={sigma_s:g}$")
            ema = next(r for r in rows if r["experiment"] == "adaptive" and r["sigma_sensor"] == sigma_s and r["window"] == "")
            ax.axhline(ema["C_cont"], color=colors[sigma_s], ls=":", lw=1.4, label=fr"EMA thermostat, $\sigma_s={sigma_s:g}$")
        ax.set_xlabel("velocity-estimation window W (steps)")
        ax.set_ylabel(r"$C_{\rm active}$ (trapezoid window)")
        ax.set_title("Learning the drift makes the agent less 'conscious'")
        ax.text(
            0.02,
            0.04,
            r"oracle $\tau$-step predictor: $C=0$ (below log axis)",
            transform=ax.transAxes,
            fontsize=8,
            color="0.35",
        )
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8.0)
        fig.tight_layout()
        p = outdir / "adaptive_world_model.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print(f"    wrote {p}")

    return rows


# ---------------------------------------------------------------------------
# Experiment 3: sabotage-reset attack
# ---------------------------------------------------------------------------


def run_sabotage(args: argparse.Namespace, outdir: Path) -> list[dict]:
    n = args.n
    kappa = args.kappa
    tau = args.tau_agent
    T = args.T
    k = args.k
    # A static world: the cleanest cancellation test for the signed diagnostic.
    E = np.broadcast_to(sim.von_mises_pmf(0.0, kappa, n), (T, n)).copy()
    epsilons = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 1e-4, 1e-5, 1e-6, 1e-8]
    start = max(50, 4 * tau)

    rows: list[dict] = []
    print("\n[3] Sabotage-reset attack (static world, ring)")
    print(
        f"    n={n}  kappa={kappa:g}  tau={tau}  T={T}  "
        "M_s = E on 'good' blocks, B_eps on 'bad' blocks"
    )
    print(
        f"{'epsilon':>9s} {'KL(E||B)':>11s} {'C_point':>11s} {'C_signed':>11s} "
        f"{'C_disc':>11s} {'cost':>10s} {'eta':>8s}"
    )
    for eps in epsilons:
        # A distribution with almost no mass where E lives: as eps -> 0,
        # B_eps -> delta_{opposite}, so KL(E || B_eps) -> infinity.
        opp = n // 2
        B = np.zeros(n)
        B[opp] = 1.0 - eps
        B += eps * E[0]
        B = B / B.sum()
        M = np.empty_like(E)
        block = (np.arange(T) // tau) % 2
        M[block == 0] = B
        M[block == 1] = E[block == 1]
        s = summarize(agent_stats(E, M, tau, "KL", k), start, tau)
        kl_eb = float(kl_rows(E[0:1], B[None, :])[0])
        rows.append(
            {
                "experiment": "sabotage",
                "epsilon": eps,
                "KL_E_B": kl_eb,
                "C_cont": s["C_cont"],
                "signed_cont": s["signed_cont"],
                "C_disc": s["C_disc"],
                "signed_disc": s["signed_disc"],
                "work": s["work"],
                "cost": s["cost"],
                "eta": s["eta"],
                "raw_gap": s["raw_gap"],
            }
        )
        print(
            f"{eps:9.1e} {kl_eb:11.5f} {s['C_cont']:11.5f} {s['signed_cont']:11.5f} "
            f"{s['C_disc']:11.5f} {s['cost']:10.5f} {s['eta']:8.4f}"
        )

    path = outdir / "sabotage.csv"
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if HAVE_MPL and not args.no_plots:
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        eps = np.array([r["epsilon"] for r in rows])
        Cp = np.array([r["C_cont"] for r in rows])
        Cs = np.array([r["signed_cont"] for r in rows])
        ax.semilogx(eps, Cp, "o-", color="tab:red", lw=2, label=r"$C_{\rm active}$ (pointwise truncation)")
        ax.semilogx(eps, Cs, "s--", color="tab:green", lw=2, label=r"$C_{\rm signed}$ (unclamped)")
        ax.axhline(0.0, color="0.4", ls=":", lw=1.0)
        ax.invert_xaxis()
        ax.set_xlabel(r"contamination $\epsilon$ in $B_\epsilon=(1-\epsilon)\delta_{\rm opp}+\epsilon E$")
        ax.set_ylabel("time-averaged nats")
        ax.set_title("Sabotage-reset: active work diverges as the model is made worse")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=9)
        fig.tight_layout()
        p = outdir / "sabotage.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print(f"    wrote {p}")

    return rows


# ---------------------------------------------------------------------------
# Experiment 4: divergence swap (drift scaling)
# ---------------------------------------------------------------------------


def fit_slope(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict:
    return sim.loglog_fit(x, np.maximum(y, 1e-300), mask)


def run_divergence_swap(args: argparse.Namespace, outdir: Path) -> list[dict]:
    n = args.n
    kappa = args.kappa
    v = args.v
    T = args.T
    k = args.k
    taus = np.arange(1, args.tau_max + 1, dtype=int)
    fit_mask = (taus >= 1) & (v * taus <= 0.72)
    if np.sum(fit_mask) < 3:
        fit_mask = taus <= 6
    # A shorter, more local fit: isolates the leading quadratic/linear term
    # before bounded divergences (JS, H^2) start to saturate.
    fit_mask_local = (taus >= 1) & (v * taus <= 0.36)
    if np.sum(fit_mask_local) < 3:
        fit_mask_local = fit_mask

    E = sim.environment_path(T, n, kappa, v)
    rows: list[dict] = []
    print("\n[4] Divergence swap: drift scaling (optimal tracker, ring)")
    print(
        f"    n={n}  kappa={kappa:g}  v={v:g}  T={T}  "
        f"tau fit = 1..{int(taus[fit_mask][-1])}"
    )
    print(
        f"{'D':8s} {'p':>2s} {'tau_slope':>10s} {'tau_local':>10s} "
        f"{'v_slope':>9s} {'v_local':>9s}"
    )

    for kind in ("KL", "JS", "H2", "H", "W1", "TV"):
        C_tau = np.empty(len(taus))
        for j, tau in enumerate(taus):
            s = agent_stats(E, E, int(tau), kind, k)
            start = max(20, 2 * int(tau) + 10)
            C_tau[j] = float(np.mean(s["C_cont"][start:]))
        fit_tau = fit_slope(taus.astype(float), C_tau, fit_mask)
        fit_tau_local = fit_slope(taus.astype(float), C_tau, fit_mask_local)

        # v sweep at fixed tau = 8.
        tau_v = 8
        vs = np.geomspace(0.005, 0.12, 18)
        C_v = np.empty(len(vs))
        for j, vj in enumerate(vs):
            Ej = sim.environment_path(T, n, kappa, float(vj))
            s = agent_stats(Ej, Ej, tau_v, kind, k)
            C_v[j] = float(np.mean(s["C_cont"][30:]))
        v_mask = vs <= 0.06
        v_mask_local = vs <= 0.03
        fit_v = fit_slope(vs, C_v, v_mask)
        fit_v_local = fit_slope(vs, C_v, v_mask_local)

        p = DIVERGENCES[kind][1]
        rows.append(
            {
                "experiment": "divergence_drift",
                "D": kind,
                "p": p,
                "tau_slope": fit_tau["slope"],
                "tau_r2": fit_tau["r2"],
                "tau_fit_max": int(taus[fit_mask][-1]),
                "tau_slope_local": fit_tau_local["slope"],
                "tau_r2_local": fit_tau_local["r2"],
                "tau_fit_max_local": int(taus[fit_mask_local][-1]),
                "v_slope": fit_v["slope"],
                "v_r2": fit_v["r2"],
                "v_fit_max": float(vs[v_mask][-1]),
                "v_slope_local": fit_v_local["slope"],
                "v_r2_local": fit_v_local["r2"],
                "v_fit_max_local": float(vs[v_mask_local][-1]),
            }
        )
        print(
            f"{kind:8s} {p:2d} {fit_tau['slope']:10.4f} {fit_tau_local['slope']:10.4f} "
            f"{fit_v['slope']:9.4f} {fit_v_local['slope']:9.4f}"
        )

    # Exponent ladder on an exact Gaussian line: D = TV^p and KL^p.
    print("\n    Exponent ladder (exact Gaussian line, D ~ delta^p => C ~ tau^(p+1)):")
    ladder = [
        ("TV^1", 1, lambda P, Q, dx: tv_rows(P, Q)),
        ("H", 1, lambda P, Q, dx: hellinger_rows(P, Q)),
        ("TV^2", 2, lambda P, Q, dx: tv_rows(P, Q) ** 2),
        ("H2", 2, lambda P, Q, dx: hellinger_sq_rows(P, Q)),
        ("JS", 2, lambda P, Q, dx: js_rows(P, Q)),
        ("KL^1", 2, lambda P, Q, dx: kl_rows(P, Q)),
        ("TV^4", 4, lambda P, Q, dx: tv_rows(P, Q) ** 4),
        ("KL^2", 4, lambda P, Q, dx: kl_rows(P, Q) ** 2),
    ]
    grid = line_grid(10.0, 0.01)
    dx = float(grid[1] - grid[0])
    sigma = 0.5
    v_lad = 0.02
    taus_lad = np.arange(1, 11, dtype=int)
    P0 = gaussian_pmf_rows(np.array([0.0]), sigma, grid)
    print(f"    {'D':8s} {'p':>2s} {'tau_slope':>10s} {'R2':>7s}")
    for name, p, fn in ladder:
        C = np.empty(len(taus_lad))
        for j, tau in enumerate(taus_lad):
            delta = v_lad * tau
            Q = gaussian_pmf_rows(np.array([delta]), sigma, grid)
            C[j] = tau * float(fn(P0, Q, dx)[0])
        fit = fit_slope(taus_lad.astype(float), C, np.ones_like(taus_lad, dtype=bool))
        rows.append(
            {
                "experiment": "divergence_ladder",
                "D": name,
                "p": p,
                "tau_slope": fit["slope"],
                "tau_r2": fit["r2"],
                "tau_fit_max": int(taus_lad[-1]),
                "v_slope": float("nan"),
                "v_r2": float("nan"),
                "v_fit_max": float("nan"),
            }
        )
        print(f"    {name:8s} {p:2d} {fit['slope']:10.4f} {fit['r2']:7.4f}")

    # Diffusion supplement: lag shift delta(tau) = sqrt(D tau), fixed width.
    print("\n    Diffusion supplement: delta(tau) = sqrt(D tau), exact von Mises ring:")
    D_diff = 0.02
    rows_diff: list[dict] = []
    print(f"    D={D_diff:g}  tau=1..{int(taus[-1])}")
    print(f"    {'D':8s} {'pred_slope':>10s} {'tau_slope':>10s} {'R2':>7s}")
    for kind, pred in (("KL", 2.0), ("H2", 2.0), ("H", 1.5), ("W1", 1.5), ("TV", 1.5)):
        C = np.empty(len(taus))
        for j, tau in enumerate(taus):
            delta = math.sqrt(D_diff * tau)
            P0 = sim.von_mises_pmf(0.0, kappa, n)[None, :]
            Q = sim.von_mises_pmf(delta, kappa, n)[None, :]
            C[j] = tau * float(divergence_rows(kind, P0, Q)[0])
        fit = fit_slope(taus.astype(float), C, np.ones_like(taus, dtype=bool))
        rows_diff.append(
            {
                "experiment": "divergence_diffusion",
                "D": kind,
                "p": pred,
                "tau_slope": fit["slope"],
                "tau_r2": fit["r2"],
                "tau_fit_max": int(taus[-1]),
                "v_slope": float("nan"),
                "v_r2": float("nan"),
                "v_fit_max": float("nan"),
            }
        )
        rows.append(rows_diff[-1])
        print(f"    {kind:8s} {pred:10.2f} {fit['slope']:10.4f} {fit['r2']:7.4f}")

    path = outdir / "divergence_swap.csv"
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Plot local exponents vs tau for the drift experiment.
    if HAVE_MPL and not args.no_plots:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
        kinds = ["KL", "JS", "H2", "H", "W1", "TV"]
        colors = {
            "KL": "tab:blue",
            "JS": "tab:orange",
            "H2": "tab:green",
            "H": "tab:red",
            "W1": "tab:purple",
            "TV": "tab:brown",
        }
        for kind in kinds:
            C = np.empty(len(taus))
            for j, tau in enumerate(taus):
                s = agent_stats(E, E, int(tau), kind, k)
                start = max(20, 2 * int(tau) + 10)
                C[j] = float(np.mean(s["C_cont"][start:]))
            local = np.gradient(np.log(np.maximum(C, 1e-300)), np.log(taus))
            ax.semilogx(taus, local, "o-", color=colors[kind], lw=1.5, ms=4, label=f"{kind} (p={DIVERGENCES[kind][1]})")
        ax.axhline(3.0, color="k", ls=":", lw=1.2, label=r"$p+1=3$")
        ax.axhline(2.0, color="0.4", ls="--", lw=1.2, label=r"$p+1=2$")
        ax.set_xlabel(r"lag $\tau$")
        ax.set_ylabel("local log-log slope of $C$ vs $\\tau$")
        ax.set_title("Divergence swap: the cubic law is a quadratic-divergence law")
        ax.set_xticks([1, 2, 5, 10, 20])
        ax.set_xticklabels(["1", "2", "5", "10", "20"])
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=7.8, loc="lower left")

        # Exponent ladder: jitter equal-p points so labels do not collide.
        ladder_rows = [r for r in rows if r["experiment"] == "divergence_ladder"]
        gridp = np.linspace(0.5, 4.5, 50)
        ax2.plot(gridp, gridp + 1.0, "k--", lw=1.4, label=r"$p+1$")
        ax2.plot([], [], "o", color="tab:blue", ms=8, label="measured")
        display = {
            "TV^1": "TV",
            "H": "H",
            "TV^2": "TV²",
            "H2": "H²",
            "JS": "JS",
            "KL^1": "KL",
            "TV^4": "TV⁴",
            "KL^2": "KL²",
        }
        groups: dict[float, list[dict]] = {}
        for r in ladder_rows:
            groups.setdefault(float(r["p"]), []).append(r)
        for p, items in sorted(groups.items()):
            m = len(items)
            for k, r in enumerate(items):
                x = p + (k - (m - 1) / 2.0) * 0.18
                y = float(r["tau_slope"])
                ax2.plot(x, y, "o", color="tab:blue", ms=8)
                ax2.annotate(
                    display.get(r["D"], r["D"]),
                    (x, y),
                    textcoords="offset points",
                    xytext=(0, 12 if k % 2 == 0 else -18),
                    ha="center",
                    fontsize=8.0,
                )
        ax2.set_xlabel("local homogeneity $p$ of the divergence")
        ax2.set_ylabel(r"measured exponent of $C$ vs $\tau$")
        ax2.set_title(r"Exponent ladder: $C \sim \tau^{p+1}$")
        ax2.grid(True, alpha=0.25)
        ax2.legend(fontsize=9)
        fig.tight_layout()
        p = outdir / "divergence_exponents.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print(f"    wrote {p}")

    return rows


# ---------------------------------------------------------------------------
# Experiment 5: divergence swap applied to the lead family
# ---------------------------------------------------------------------------


def run_lead_divergence(args: argparse.Namespace, outdir: Path) -> list[dict]:
    """C(beta)/C(beta=1) for several divergences on the exact Gaussian line."""
    grid = line_grid(args.line_half_width, args.line_dx)
    dx = float(grid[1] - grid[0])
    sigma = args.sigma_model
    v = args.v_line
    tau = args.tau_agent
    betas = [0.0, 0.5, 1.0, 1.5, 2.0]
    kinds = ["KL", "JS", "H2", "H", "W1line", "TV", "KL2", "TV4"]
    P_prev = {}
    P_now = {}
    for beta in betas:
        shift_prev = (beta - 2.0) * v * tau
        shift_now = (beta - 1.0) * v * tau
        P_prev[beta] = gaussian_pmf_rows(np.array([shift_prev]), sigma, grid)
        P_now[beta] = gaussian_pmf_rows(np.array([shift_now]), sigma, grid)

    rows: list[dict] = []
    print("\n[5] Divergence swap applied to the lead family (exact Gaussian line)")
    print("    C(beta) / C(beta=1); work = D(E, M_prev) - D(E, M_now)")
    header = "    beta   " + "".join(f"{k:>9s}" for k in kinds)
    print(header)
    for beta in betas:
        vals = {}
        E0 = gaussian_pmf_rows(np.array([0.0]), sigma, grid)
        for kind in kinds:
            # D(E, M_prev) and D(E, M_now) with E at shift 0.
            before = float(divergence_rows(kind, E0, P_prev[beta], dx)[0])
            after = float(divergence_rows(kind, E0, P_now[beta], dx)[0])
            work = max(0.0, before - after)
            cost = float(divergence_rows(kind, P_now[beta], P_prev[beta], dx)[0])
            vals[kind] = work / cost if cost > 0.0 else 0.0
        row = {"experiment": "lead_divergence", "beta": beta, "tau": tau, "v": v, **vals}
        rows.append(row)
        print(f"    {beta:4.1f}   " + "".join(f"{vals[k]:9.4f}" for k in kinds))

    path = outdir / "lead_divergence.csv"
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if HAVE_MPL and not args.no_plots:
        fig, ax = plt.subplots(figsize=(8.6, 5.4))
        colors = {
            "KL": "tab:blue",
            "JS": "tab:orange",
            "H2": "tab:green",
            "H": "tab:red",
            "W1line": "tab:purple",
            "TV": "tab:brown",
            "KL2": "tab:pink",
            "TV4": "tab:gray",
        }
        b = np.array(betas)
        for kind in kinds:
            vals = np.array([r[kind] for r in rows])
            ax.plot(b, vals, "o-", color=colors[kind], lw=1.8, label=kind)
        ax.axvline(1.0, color="k", ls=":", lw=1.0, label=r"theory 'optimal tracker'")
        ax.axvline(1.5, color="0.4", ls="--", lw=1.0, label="zero-work threshold")
        ax.set_xlabel(r"lead gain $\beta$")
        ax.set_ylabel(r"$\eta_D = \mathrm{work}_D / \mathrm{cost}_D$")
        ax.set_title("Thermostat premium depends on the divergence")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.2)
        fig.tight_layout()
        p = outdir / "lead_divergence.png"
        fig.savefig(p, dpi=160)
        plt.close(fig)
        print(f"    wrote {p}")

    return rows


# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=40, help="ring bins")
    p.add_argument("--kappa", type=float, default=8.0, help="von Mises concentration")
    p.add_argument("--v", type=float, default=0.06, help="drift speed (ring, rad/step)")
    p.add_argument("--v-line", type=float, default=0.02, help="drift speed (Gaussian line, units/step)")
    p.add_argument("--tau-agent", type=int, default=8, help="lag for the thermostat / lead tests")
    p.add_argument("--tau-max", type=int, default=16, help="largest lag in the divergence sweep")
    p.add_argument("--T", type=int, default=400, help="simulated steps")
    p.add_argument("--k", type=float, default=1.0, help="thermodynamic scale")
    p.add_argument("--sigma-model", type=float, default=0.5, help="Gaussian model/environment width (line)")
    p.add_argument("--line-half-width", type=float, default=20.0, help="line grid half-width")
    p.add_argument("--line-dx", type=float, default=0.01, help="line grid spacing")
    p.add_argument("--seed", type=int, default=20261207, help="numpy seed")
    p.add_argument("--adaptive-seeds", type=int, default=12, help="seeds for the adaptive/noisy test")
    p.add_argument("--outdir", type=str, default="", help="output directory")
    p.add_argument("--no-plots", action="store_true", help="skip matplotlib output")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.outdir:
        outdir = Path(args.outdir).resolve()
    else:
        outdir = (HERE / "adversarial").resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    print("Adversarial probes for Lag-as-Consciousness")
    print(f"  outdir={outdir}")
    print(f"  mpl={HAVE_MPL}" + ("" if HAVE_MPL else f" ({MPL_ERROR})"))

    run_thermostat(args, outdir)
    run_adaptive(args, outdir)
    run_sabotage(args, outdir)
    run_divergence_swap(args, outdir)
    run_lead_divergence(args, outdir)

    print("\nDone.")


if __name__ == "__main__":
    main()
