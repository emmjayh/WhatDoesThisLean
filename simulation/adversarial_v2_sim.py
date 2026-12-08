#!/usr/bin/env python3
"""Adversarial v2 benchmark: anchored reality work.

Runs the exact benchmarks of ``adversarial_sim.py`` through the anchored
functional

    anchoredWork(s) = min( KL(E_s || E_{s-tau}), KL(E_s || M_{s-tau}) )
                      - KL(E_s || M_s)

with the signed diagnostic and the capture ratio
``rho = C_anchored / optimalBaseline``.

Also runs a moving-ring sabotage decomposition and a deterministic
blind-oscillator diagnostic (uniform prior alternated with a garbage spike).

Outputs go to ``simulation/adversarial_v2/``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import consciousness_sim as sim  # noqa: E402
import adversarial_sim as adv  # noqa: E402

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False


def anchored_stats(
    E: np.ndarray,
    M: np.ndarray,
    tau: int,
    kind: str = "KL",
    k: float = 1.0,
    dx: float = 1.0,
    rho_kind: str = "KL",
) -> dict[str, np.ndarray | float]:
    """Per-step and windowed anchored statistics."""
    E = np.asarray(E, float)
    M = np.asarray(M, float)
    T = len(E)
    idx = np.maximum(np.arange(T) - tau, 0)
    ceiling = adv.divergence_rows(kind, E, E[idx], dx)
    before = adv.divergence_rows(kind, E, M[idx], dx)
    after = adv.divergence_rows(kind, E, M, dx)
    work = np.maximum(0.0, np.minimum(ceiling, before) - after)
    signed = np.minimum(ceiling, before) - after
    C = k * sim.window_trapezoid(work, tau)
    Cs = k * sim.window_trapezoid(signed, tau)
    rho_ceiling = adv.divergence_rows(rho_kind, E, E[idx], dx)
    baseline = k * sim.window_trapezoid(rho_ceiling, tau)
    return {
        "work": work,
        "signed": signed,
        "C": C,
        "C_signed": Cs,
        "baseline": baseline,
        "ceiling": ceiling,
        "before": before,
        "after": after,
    }


def window_means(stats: dict, start: int, tau: int) -> dict[str, float]:
    C = stats["C"][start:]
    Cs = stats["C_signed"][start:]
    base = stats["baseline"][start:]
    rho = float(np.mean(C) / np.mean(base)) if np.mean(base) > 0 else 0.0
    return {
        "C_anchored": float(np.mean(C)),
        "C_signed": float(np.mean(Cs)),
        "rho": rho,
        "ceiling": float(np.mean(stats["ceiling"][start:])),
        "before": float(np.mean(stats["before"][start:])),
        "after": float(np.mean(stats["after"][start:])),
        "baseline": float(np.mean(base)),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ---------------------------------------------------------------------------
# 1. Gaussian lead thermostat
# ---------------------------------------------------------------------------


def run_thermostat(args: argparse.Namespace, outdir: Path) -> list[dict]:
    grid = adv.line_grid(args.line_half_width, args.line_dx)
    dx = float(grid[1] - grid[0])
    v, tau, sigma, T = args.v_line, args.tau_agent, args.sigma_model, args.T
    mu = v * np.arange(T, dtype=float)
    mu_lagged = mu[np.maximum(np.arange(T) - tau, 0)]
    E = adv.gaussian_pmf_rows(mu, sigma, grid)
    start = max(50, 4 * tau)
    rows: list[dict] = []
    print("\n[1] Gaussian lead family (anchored)")
    print(f"    v={v:g} sigma={sigma:g} tau={tau} T={T}")
    print(f"{'beta':>8s} {'C_anch':>10s} {'C_signed':>10s} {'rho':>8s} {'theory':>10s}")
    for beta in args.betas:
        M = adv.gaussian_pmf_rows(mu_lagged + beta * v * tau, sigma, grid)
        s = window_means(anchored_stats(E, M, tau, "KL", args.k, dx), start, tau)
        c = v * v * tau * tau / (2.0 * sigma * sigma)
        # Exact anchored work per step, clamped at zero.  On 0 <= beta <= 1 the
        # min is the reality ceiling and work = beta(2-beta); on 1 < beta < 1.5
        # the min is the delayed-model branch and work = 3-2 beta; beyond 1.5 the
        # expression is nonpositive and the max(0, .) in anchored_stats gives 0.
        if beta <= 0.0:
            theory = 0.0
        elif beta <= 1.0:
            theory = tau * c * beta * (2.0 - beta)
        elif beta < 1.5:
            theory = tau * c * (3.0 - 2.0 * beta)
        else:
            theory = 0.0
        row = {
            "experiment": "thermostat",
            "beta": beta,
            "tau": tau,
            "v": v,
            **s,
            "theory_anchored": theory,
        }
        rows.append(row)
        print(f"{beta:8.3f} {s['C_anchored']:10.5f} {s['C_signed']:10.5f} "
              f"{s['rho']:8.4f} {theory:10.5f}")
    write_csv(outdir / "thermostat_v2.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# 2. Sluggish EMA
# ---------------------------------------------------------------------------


def run_ema(args: argparse.Namespace, outdir: Path) -> list[dict]:
    grid = adv.line_grid(args.line_half_width, args.line_dx)
    dx = float(grid[1] - grid[0])
    v, tau, sigma, T = args.v_line, args.tau_agent, args.sigma_model, args.T
    mu = v * np.arange(T, dtype=float)
    mu_lagged = mu[np.maximum(np.arange(T) - tau, 0)]
    E = adv.gaussian_pmf_rows(mu, sigma, grid)
    start = max(50, 4 * tau)
    rows: list[dict] = []
    print("\n[2] Sluggish EMA thermostat (anchored)")
    print(f"{'alpha':>8s} {'C_anch':>10s} {'C_signed':>10s} {'rho':>8s}")
    for alpha in args.alphas:
        centers = adv.ema_centers(mu_lagged, alpha, x0=mu[0])
        M = adv.gaussian_pmf_rows(centers, sigma, grid)
        s = window_means(anchored_stats(E, M, tau, "KL", args.k, dx), start, tau)
        row = {"experiment": "ema", "alpha": alpha, "tau": tau, "v": v, **s}
        rows.append(row)
        print(f"{alpha:8.3f} {s['C_anchored']:10.5f} {s['C_signed']:10.5f} {s['rho']:8.4f}")
    write_csv(outdir / "ema_v2.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# 3. Adaptive world model under sensor noise
# ---------------------------------------------------------------------------


def run_adaptive(args: argparse.Namespace, outdir: Path) -> list[dict]:
    grid = adv.line_grid(args.line_half_width, args.line_dx)
    dx = float(grid[1] - grid[0])
    v, tau, sigma, T = args.v_line, args.tau_agent, args.sigma_model, args.T
    mu = v * np.arange(T, dtype=float)
    mu_lagged = mu[np.maximum(np.arange(T) - tau, 0)]
    E = adv.gaussian_pmf_rows(mu, sigma, grid)
    windows = [2, 4, 8, 16, 32, 64]
    seeds = list(range(args.seed, args.seed + args.adaptive_seeds))
    start = max(50, 4 * tau)
    rows: list[dict] = []
    print("\n[3] Adaptive world model, sensor sigma=0.1 (anchored)")
    print(f"{'agent':22s} {'C_anch':>10s} {'C_signed':>10s} {'rho':>8s}")
    for sigma_s in [0.1]:
        for seed in seeds:
            rng = np.random.default_rng(seed + 991)
            y = mu_lagged + rng.normal(0.0, sigma_s, T)
            x_ema = np.empty(T)
            x_ema[0] = y[0]
            for t in range(1, T):
                x_ema[t] = 0.9 * x_ema[t - 1] + 0.1 * y[t]
            M_ema = adv.gaussian_pmf_rows(x_ema, sigma, grid)
            s_ema = window_means(anchored_stats(E, M_ema, tau, "KL", args.k, dx), start, tau)
            rows.append({
                "experiment": "adaptive", "agent": "ema_alpha_0.10",
                "sigma_sensor": sigma_s, "window": "",
                "tau": tau, "v": v, "seed": seed, **s_ema,
            })
            for W in windows:
                v_hat = np.zeros(T)
                for t in range(W, T):
                    v_hat[t] = (y[t] - y[t - W]) / W
                x_wm = y + v_hat * tau
                M_wm = adv.gaussian_pmf_rows(x_wm, sigma, grid)
                start_w = max(start, 2 * W)
                s = window_means(anchored_stats(E, M_wm, tau, "KL", args.k, dx), start_w, tau)
                rows.append({
                    "experiment": "adaptive", "agent": f"world_model_W_{W:02d}",
                    "sigma_sensor": sigma_s, "window": W,
                    "tau": tau, "v": v, "seed": seed, **s,
                })
    # Aggregate.
    agg: list[dict] = []
    for agent in sorted({r["agent"] for r in rows}):
        sel = [r for r in rows if r["agent"] == agent]
        row = {
            "experiment": "adaptive",
            "agent": agent,
            "sigma_sensor": 0.1,
            "tau": tau,
            "v": v,
            "C_anchored": float(np.mean([r["C_anchored"] for r in sel])),
            "C_anchored_sd": float(np.std([r["C_anchored"] for r in sel])),
            "C_signed": float(np.mean([r["C_signed"] for r in sel])),
            "rho": float(np.mean([r["rho"] for r in sel])),
            "ceiling": float(np.mean([r["ceiling"] for r in sel])),
        }
        agg.append(row)
        print(f"{agent:22s} {row['C_anchored']:10.5f} {row['C_signed']:10.5f} {row['rho']:8.4f}")
    write_csv(outdir / "adaptive_v2.csv", agg)
    return agg


# ---------------------------------------------------------------------------
# 4. Sabotage reset
# ---------------------------------------------------------------------------


def run_sabotage(args: argparse.Namespace, outdir: Path) -> list[dict]:
    n, kappa, tau, T, k = args.n, args.kappa, args.tau_agent, args.T, args.k
    E = np.broadcast_to(sim.von_mises_pmf(0.0, kappa, n), (T, n)).copy()
    start = max(50, 4 * tau)
    rows: list[dict] = []
    print("\n[4] Sabotage reset, static ring (anchored)")
    print(f"{'eps':>9s} {'KL(E||B)':>10s} {'C_anch':>10s} {'C_signed':>10s} {'rho':>8s}")
    for eps in args.epsilons:
        B = np.zeros(n)
        B[n // 2] = 1.0 - eps
        B += eps * E[0]
        B /= B.sum()
        block = (np.arange(T) // tau) % 2
        M = np.empty_like(E)
        M[block == 0] = B
        M[block == 1] = E[block == 1]
        s = window_means(anchored_stats(E, M, tau, "KL", k), start, tau)
        kl_eb = float(adv.kl_rows(E[0:1], B[None, :])[0])
        row = {"experiment": "sabotage", "epsilon": eps, "KL_E_B": kl_eb, **s}
        rows.append(row)
        print(f"{eps:9.1e} {kl_eb:10.5f} {s['C_anchored']:10.5f} "
              f"{s['C_signed']:10.5f} {s['rho']:8.4f}")
    write_csv(outdir / "sabotage_v2.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# 5. i.i.d. noise diagnostic
# ---------------------------------------------------------------------------


def run_sabotage_moving(args: argparse.Namespace, outdir: Path) -> list[dict]:
    """Sabotage on a moving ring, where the optimal baseline is nonzero."""
    n, kappa, tau, T, k = args.n, args.kappa, args.tau_agent, args.T, args.k
    E = sim.environment_path(T, n, kappa, args.v)
    start = max(50, 4 * tau)
    block = (np.arange(T) // tau) % 2
    rows: list[dict] = []
    print("\n[4b] Sabotage reset, moving ring (anchored, nonzero baseline)")
    print(f"{'eps':>9s} {'C_anch':>10s} {'C_opt':>10s} {'ratio':>8s} {'C_signed':>10s}")
    for eps in args.epsilons:
        B = np.zeros_like(E)
        B[:, n // 2] = 1.0 - eps
        B += eps * E
        B /= B.sum(axis=1, keepdims=True)
        M = np.empty_like(E)
        M[block == 0] = B[block == 0]
        M[block == 1] = E[block == 1]
        st = anchored_stats(E, M, tau, "KL", k)
        s = window_means(st, start, tau)
        ratio = s["C_anchored"] / s["baseline"] if s["baseline"] > 0 else 0.0
        sab = block == 0
        sl = slice(start, T)
        frac_pos = float(np.mean(st["work"][sl][sab[sl]] > 1e-12))
        mean_work_sab = float(np.mean(st["work"][sl][sab[sl]]))
        mean_after_sab = float(np.mean(st["after"][sl][sab[sl]]))
        mean_ceiling_sab = float(np.mean(st["ceiling"][sl][sab[sl]]))
        row = {
            "experiment": "sabotage_moving",
            "epsilon": eps,
            "C_anchored": s["C_anchored"],
            "C_optimal": s["baseline"],
            "ratio_to_optimal": ratio,
            "C_signed": s["C_signed"],
            "frac_positive_sabotage": frac_pos,
            "mean_work_sabotage": mean_work_sab,
            "mean_after_sabotage": mean_after_sab,
            "mean_ceiling_sabotage": mean_ceiling_sab,
            "tau": tau,
            "v": args.v,
        }
        rows.append(row)
        print(f"{eps:9.1e} {s['C_anchored']:10.5f} {s['baseline']:10.5f} "
              f"{ratio:8.4f} {s['C_signed']:10.5f}  "
              f"(sabotage: {frac_pos:5.1%} pos, mean work {mean_work_sab:.5f})")
    write_csv(outdir / "sabotage_moving_v2.csv", rows)
    return rows


def run_iid(args: argparse.Namespace, outdir: Path) -> list[dict]:
    n, kappa, k = args.n, args.kappa, args.k
    T = args.iid_T
    taus = np.arange(1, 13, dtype=int)
    seeds = list(range(args.seed, args.seed + args.iid_seeds))
    rows: list[dict] = []
    print("\n[5] i.i.d. noise diagnostic (anchored, ring)")
    for tau in taus:
        vals = []
        signed = []
        ceiling = []
        floor = []
        for seed in seeds:
            rng = np.random.default_rng(seed + 301)
            E = sim.environment_path(T, n, kappa, args.iid_v, rng=rng)
            M = sim.model_iid_noise(E, rng)
            st = anchored_stats(E, M, int(tau), "KL", k)
            start = T // 2
            vals.append(float(np.mean(st["C"][start:])))
            signed.append(float(np.mean(st["C_signed"][start:])))
            ceiling.append(float(np.mean(st["ceiling"][start:])))
            floor.append(float(np.mean(st["after"][start:])))
        row = {
            "experiment": "iid",
            "tau": int(tau),
            "C_anchored": float(np.mean(vals)),
            "C_anchored_sd": float(np.std(vals)),
            "C_signed": float(np.mean(signed)),
            "ceiling_mean": float(np.mean(ceiling)),
            "iid_error_floor": float(np.mean(floor)),
            "rho": 0.0,
        }
        rows.append(row)
        print(f"tau={tau:2d}  C_anch={row['C_anchored']:8.5f}  "
              f"C_signed={row['C_signed']:8.5f}  ceiling={row['ceiling_mean']:8.5f}  "
              f"floor={row['iid_error_floor']:8.5f}")
    write_csv(outdir / "iid_v2.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# 6. Divergence swap
# ---------------------------------------------------------------------------


def run_blind(args: argparse.Namespace, outdir: Path) -> list[dict]:
    """Blind deterministic oscillator: alternate uniform and garbage every τ."""
    n, kappa, k = args.n, args.kappa, args.k
    T = args.iid_T
    taus = np.arange(1, 13, dtype=int)
    E = sim.environment_path(T, n, kappa, args.iid_v)
    U = np.ones(n) / n
    garbage = np.full(n, 1e-12)
    garbage[n // 2] = 1.0
    garbage /= garbage.sum()
    start = T // 2
    rows: list[dict] = []
    print("\n[5b] Blind oscillator: uniform / garbage alternation (anchored)")
    print(f"{'tau':>4s} {'C_anch':>10s} {'ceiling':>10s} {'KL(E||U)':>10s} {'pos_U':>8s}")
    for tau in taus:
        block = (np.arange(T) // tau) % 2
        M = np.where(block[:, None] == 0, U[None, :], garbage[None, :])
        st = anchored_stats(E, M, int(tau), "KL", k)
        C = float(np.mean(st["C"][start:]))
        ceiling = float(np.mean(st["ceiling"][start:]))
        kl_u = float(adv.kl_rows(E[start:], np.broadcast_to(U, (T - start, n))).mean())
        frac_u = float(np.mean(st["work"][start:][block[start:] == 0] > 1e-12))
        row = {
            "experiment": "blind_oscillator",
            "tau": int(tau),
            "C_anchored": C,
            "ceiling_mean": ceiling,
            "KL_E_U": kl_u,
            "frac_positive_U": frac_u,
            "rho": 0.0,
        }
        rows.append(row)
        print(f"{tau:4d} {C:10.5f} {ceiling:10.5f} {kl_u:10.5f} {frac_u:8.3f}")
    write_csv(outdir / "blind_oscillator_v2.csv", rows)
    return rows


def run_divergence(args: argparse.Namespace, outdir: Path) -> list[dict]:
    n, kappa, v, T, k = args.n, args.kappa, args.v, args.T, args.k
    taus = np.arange(1, args.tau_max + 1, dtype=int)
    E = sim.environment_path(T, n, kappa, v)
    kinds = ["TV", "H", "W1", "JS", "H2", "KL", "KL2"]
    rows: list[dict] = []
    print("\n[6] Divergence swap (anchored)")
    print(f"{'D':>6s} {'p':>3s} {'local slope':>12s} {'R2':>8s} {'thermostat':>11s}")
    for kind in kinds:
        C = np.empty(len(taus))
        for j, tau in enumerate(taus):
            st = anchored_stats(E, E, int(tau), kind, k)
            start = max(20, 2 * int(tau) + 10)
            C[j] = float(np.mean(st["C"][start:]))
        mask = (taus >= 1) & (v * taus <= 0.36)
        if np.sum(mask) < 3:
            mask = taus <= 6
        fit = sim.loglog_fit(taus, np.maximum(C, 1e-300), mask)
        p = adv.DIVERGENCES[kind][1]
        # Thermostat beta=0 on the exact Gaussian line.
        grid = adv.line_grid(args.line_half_width, args.line_dx)
        dx = float(grid[1] - grid[0])
        mu = args.v_line * np.arange(args.T, dtype=float)
        mu_lag = mu[np.maximum(np.arange(args.T) - args.tau_agent, 0)]
        E_line = adv.gaussian_pmf_rows(mu, args.sigma_model, grid)
        M_therm = adv.gaussian_pmf_rows(mu_lag, args.sigma_model, grid)
        line_kind = "W1line" if kind == "W1" else kind
        st = anchored_stats(E_line, M_therm, args.tau_agent, line_kind, k, dx)
        start = max(50, 4 * args.tau_agent)
        therm = float(np.mean(st["C"][start:]))
        row = {
            "experiment": "divergence",
            "D": kind,
            "p": p,
            "tau_slope": fit["slope"],
            "r2": fit["r2"],
            "thermostat_C": therm,
        }
        rows.append(row)
        print(f"{kind:>6s} {p:3d} {fit['slope']:12.4f} {fit['r2']:8.4f} {therm:11.5f}")
    write_csv(outdir / "divergence_v2.csv", rows)
    return rows


# ---------------------------------------------------------------------------
# Plots + summary
# ---------------------------------------------------------------------------


def plot_thermostat(rows: list[dict], outdir: Path) -> None:
    if not HAVE_MPL:
        return
    b = np.array([r["beta"] for r in rows])
    C = np.array([r["C_anchored"] for r in rows])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(b, C, "o-", label="C_anchored")
    ax.axvline(0.0, color="tab:cyan", ls="--", label="thermostat beta=0")
    ax.axvline(1.0, color="tab:orange", ls="--", label="nowcaster beta=1")
    ax.set_xlabel("lead gain beta")
    ax.set_ylabel("anchored C")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "thermostat_v2.png", dpi=150)
    plt.close(fig)


def write_summary(path: Path, results: dict[str, list[dict]]) -> None:
    lines = ["# Adversarial v2 audit: anchored reality work\n"]
    lines.append("`anchoredWork = min(KL(E_s || E_{s-tau}), KL(E_s || M_{s-tau})) - KL(E_s || M_s)`\n")
    lines.append("## Gaussian lead family\n")
    lines.append("| beta | C_anchored | C_signed | rho | theory anchored |")
    lines.append("|---:|---:|---:|---:|---:|")
    for r in results.get("thermostat", []):
        lines.append(f"| {r['beta']:.2f} | {r['C_anchored']:.5f} | {r['C_signed']:.5f} | "
                     f"{r['rho']:.4f} | {r['theory_anchored']:.5f} |")
    lines.append("\nThe benchmark `C` is the trapezoidal integral over `[t-tau, t]` "
                 "(length `tau`), so the Gaussian theory carries a factor `tau`, "
                 "not `tau+1`.  The Lean discrete sum over `Finset.Icc (t-tau) t` "
                 "has `tau+1` points; the extra endpoint is why the literal integer "
                 "sum fits exponent `2.6786` until endpoint-corrected.")
    lines.append("The theory column is `tau*c*beta*(2-beta)` on `0 <= beta <= 1`, "
                 "`tau*c*(3-2*beta)` on `1 < beta < 1.5`, and `0` beyond (the "
                 "anchored work is clamped at zero).")
    lines.append("\n## Sluggish EMA\n")
    lines.append("| alpha | C_anchored | C_signed | rho |")
    lines.append("|---:|---:|---:|---:|")
    for r in results.get("ema", []):
        lines.append(f"| {r['alpha']:.2f} | {r['C_anchored']:.5f} | {r['C_signed']:.5f} | {r['rho']:.4f} |")
    lines.append("\n## Adaptive world model (sigma_s=0.1)\n")
    lines.append("| agent | C_anchored | C_signed | rho |")
    lines.append("|---|---:|---:|---:|")
    for r in results.get("adaptive", []):
        lines.append(f"| {r['agent']} | {r['C_anchored']:.5f} | {r['C_signed']:.5f} | {r['rho']:.4f} |")
    lines.append("\n## Sabotage reset (static ring)\n")
    lines.append("| epsilon | KL(E||B) | C_anchored | C_signed |")
    lines.append("|---:|---:|---:|---:|")
    for r in results.get("sabotage", []):
        lines.append(f"| {r['epsilon']:.1e} | {r['KL_E_B']:.5f} | {r['C_anchored']:.5f} | {r['C_signed']:.5f} |")
    lines.append("\n## Sabotage reset (moving ring, nonzero ceiling)\n")
    lines.append("| epsilon | C_anchored | C_optimal | ratio | C_signed | sabotage steps positive |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for r in results.get("sabotage_moving", []):
        lines.append(f"| {r['epsilon']:.1e} | {r['C_anchored']:.5f} | {r['C_optimal']:.5f} | "
                     f"{r['ratio_to_optimal']:.4f} | {r['C_signed']:.5f} | "
                     f"{r['frac_positive_sabotage']:.2%} |")
    if results.get("sabotage_moving"):
        r03 = next((r for r in results["sabotage_moving"]
                    if abs(r["epsilon"] - 0.3) < 1e-12), None)
        if r03 is not None:
            lines.append(f"\nAt `epsilon=0.3`, {r03['frac_positive_sabotage']:.2%} of "
                         f"sabotage steps have `KL(E_s || B) < KL(E_s || E_{{s-tau}})` "
                         f"and score mean work `{r03['mean_work_sabotage']:.5f}` "
                         f"(mean after `{r03['mean_after_sabotage']:.4f}` vs ceiling "
                         f"`{r03['mean_ceiling_sabotage']:.4f}`).  That is the entire "
                         "`0.5031` vs `0.4979` excess.  It is not a window-alignment "
                         "or parity effect: the sabotage block parity is identical at "
                         "every `epsilon`.")
    lines.append("\n## i.i.d. noise\n")
    lines.append("| tau | C_anchored | C_signed | ceiling | iid floor |")
    lines.append("|---:|---:|---:|---:|---:|")
    for r in results.get("iid", []):
        lines.append(f"| {r['tau']} | {r['C_anchored']:.5f} | {r['C_signed']:.5f} | "
                     f"{r['ceiling_mean']:.5f} | {r['iid_error_floor']:.5f} |")
    lines.append("\nThe `ceiling` column is the numerically exact discretised KL.  "
                 "The closed-form von Mises expression is "
                 "`kappa * (I1(kappa)/I0(kappa)) * (1 - cos(v*tau))`; with "
                 "`I1(8)/I0(8) ~= 0.9355`, `tau=6` gives `1.857` nats, not the "
                 "cruder `kappa*(1-cos)` value `2.0`.")
    lines.append("\n## Blind oscillator (uniform / garbage alternation)\n")
    lines.append("| tau | C_anchored | ceiling | KL(E||U) | U-block positive |")
    lines.append("|---:|---:|---:|---:|---:|")
    for r in results.get("blind", []):
        lines.append(f"| {r['tau']} | {r['C_anchored']:.5f} | {r['ceiling_mean']:.5f} | "
                     f"{r['KL_E_U']:.5f} | {r['frac_positive_U']:.1%} |")
    lines.append("\nThis is a deterministic agent with zero sensory input: it alternates "
                 "between the uniform prior `U` and a garbage spike every `tau` steps.  "
                 "On `U`-blocks the delayed model is the spike, so `before` is huge and "
                 "the `min` is the one-lag ceiling; the step scores "
                 "`KL(E_s || E_{s-tau}) - KL(E_s || U)` whenever that is positive.  "
                 "On this ring `KL(E_s || U) ~= 1.424`, so scoring begins at `tau=6`, "
                 "earlier than the random-Dirichlet crossing (between `tau=6` and `7`).  "
                 "A third baseline `KL(E_s || U)` (or the stationary marginal) is needed "
                 "to block this blind oscillator.")
    lines.append("\n## Divergence swap\n")
    lines.append("| D | p | local tau slope | R2 | thermostat C |")
    lines.append("|---|---:|---:|---:|---:|")
    for r in results.get("divergence", []):
        lines.append(f"| {r['D']} | {r['p']} | {r['tau_slope']:.4f} | {r['r2']:.4f} | {r['thermostat_C']:.5f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--kappa", type=float, default=8.0)
    p.add_argument("--v", type=float, default=0.06)
    p.add_argument("--v-line", type=float, default=0.02)
    p.add_argument("--tau-agent", type=int, default=8)
    p.add_argument("--tau-max", type=int, default=16)
    p.add_argument("--T", type=int, default=400)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--sigma-model", type=float, default=0.5)
    p.add_argument("--line-half-width", type=float, default=20.0)
    p.add_argument("--line-dx", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--adaptive-seeds", type=int, default=12)
    p.add_argument("--iid-T", type=int, default=2000)
    p.add_argument("--iid-v", type=float, default=0.12)
    p.add_argument("--iid-seeds", type=int, default=5)
    p.add_argument("--betas", type=float, nargs="+",
                   default=[-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0])
    p.add_argument("--alphas", type=float, nargs="+",
                   default=[0.01, 0.05, 0.1, 0.3, 0.5, 0.9])
    p.add_argument("--epsilons", type=float, nargs="+",
                   default=[0.3, 1e-4, 1e-8])
    p.add_argument("--outdir", type=str, default=str(HERE / "adversarial_v2"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    print("Adversarial v2 audit: anchored reality work")
    print(f"  outdir={outdir}")
    results = {
        "thermostat": run_thermostat(args, outdir),
        "ema": run_ema(args, outdir),
        "adaptive": run_adaptive(args, outdir),
        "sabotage": run_sabotage(args, outdir),
        "sabotage_moving": run_sabotage_moving(args, outdir),
        "iid": run_iid(args, outdir),
        "blind": run_blind(args, outdir),
        "divergence": run_divergence(args, outdir),
    }
    plot_thermostat(results["thermostat"], outdir)
    write_summary(HERE / "ADVERSARIAL_V2.md", results)
    print(f"\nWrote {HERE / 'ADVERSARIAL_V2.md'}")


if __name__ == "__main__":
    main()
