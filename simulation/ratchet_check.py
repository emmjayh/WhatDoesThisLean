#!/usr/bin/env python3
"""Ratchet check for the Lag-as-Consciousness active-work definition.

Compares two window estimators on five agents:

  C_point  = k * sum_{s=t-tau}^{t} max(0, G_before(s) - G_after(s))
  C_signed = k * max(0, sum_{s=t-tau}^{t} (G_before(s) - G_after(s)))

The first is the literal pointwise truncation used in ``Dynamics.lean``.  The
second clamps only at the window level, so an i.i.d. noise path cannot bank
lucky steps: its signed window sum is a mean-zero random walk and its
*per-step* contribution decays like 1/sqrt(tau).

Also reports the model-update cost ``KL(M_t || M_{t-tau})`` and the epistemic
efficiency diagnostics

  eta         = sum activeWork / sum modelUpdateCost      (0/0 = 0)
  eta_signed  = sum signed reductions / sum modelUpdateCost

Usage
-----
    python simulation/ratchet_check.py
    python simulation/ratchet_check.py --T 2000 --seeds 5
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


def agent_models(E: np.ndarray, tau: int, rng: np.random.Generator) -> dict[str, tuple[np.ndarray, int]]:
    """Return the five (model path, tau) pairs under study."""
    T, n = E.shape
    return {
        "optimal_tracker": (E, tau),
        "zero_lag_oracle": (E, 0),
        "frozen_rock": (sim.model_frozen(E), tau),
        "non_improving_noise": (sim.model_thrashing_noise(E, tau, rng), tau),
        "iid_noise": (sim.model_iid_noise(E, rng), tau),
    }


def window_signed(x: np.ndarray, tau: int) -> np.ndarray:
    """Window sum of signed values, clamped only at the window level."""
    return np.maximum(0.0, sim.window_sum(x, tau))


def window_signed_trapezoid(x: np.ndarray, tau: int) -> np.ndarray:
    return np.maximum(0.0, sim.window_trapezoid(x, tau))


def per_seed_metrics(E: np.ndarray, M: np.ndarray, tau: int, k: float) -> dict[str, float]:
    raw, post, work = sim.step_statistics(E, M, tau)
    delta = raw - post
    idx = np.maximum(np.arange(len(E)) - tau, 0)
    cost = sim.kl_rows(M, M[idx])

    C_point = k * sim.window_sum(work, tau)
    C_point_cont = k * sim.window_trapezoid(work, tau)
    C_signed = k * window_signed(delta, tau)
    C_signed_cont = k * window_signed_trapezoid(delta, tau)
    signed_window = k * sim.window_trapezoid(delta, tau)  # unclamped

    start = len(E) // 2
    denom = float(np.sum(cost[start:]))
    eta = float(np.sum(work[start:]) / denom) if denom > 0.0 else 0.0
    eta_signed = float(np.sum(delta[start:]) / denom) if denom > 0.0 else 0.0
    signed_window_mean = float(np.mean(signed_window[start:]))
    signed_window_std = float(np.std(signed_window[start:]))
    signed_per_step = signed_window_mean / tau if tau > 0 else 0.0

    return {
        "C_point_mean": float(np.mean(C_point[start:])),
        "C_point_std": float(np.std(C_point[start:])),
        "C_point_cont_mean": float(np.mean(C_point_cont[start:])),
        "C_signed_mean": float(np.mean(C_signed[start:])),
        "C_signed_std": float(np.std(C_signed[start:])),
        "C_signed_cont_mean": float(np.mean(C_signed_cont[start:])),
        "signed_window_mean": signed_window_mean,
        "signed_window_std": signed_window_std,
        "signed_per_step": signed_per_step,
        "cost_mean": float(np.mean(cost[start:])),
        "cost_std": float(np.std(cost[start:])),
        "eta": eta,
        "eta_signed": eta_signed,
        "raw_gap_mean": float(np.mean(raw[start:])),
        "work_mean": float(np.mean(work[start:])),
        "signed_mean": float(np.mean(delta[start:])),
    }


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = [
        "C_point_mean", "C_point_std", "C_point_cont_mean",
        "C_signed_mean", "C_signed_std", "C_signed_cont_mean",
        "signed_window_mean", "signed_window_std", "signed_per_step",
        "cost_mean", "cost_std", "eta", "eta_signed",
        "raw_gap_mean", "work_mean", "signed_mean",
    ]
    out: dict[str, float] = {}
    for key in keys:
        vals = np.array([r[key] for r in rows], dtype=float)
        out[f"{key}_avg"] = float(np.mean(vals))
        out[f"{key}_sd"] = float(np.std(vals))
    return out


def scaling_experiment(args: argparse.Namespace, outdir: Path) -> list[dict[str, float | str]]:
    """tau^3 and v^2 checks for tracker and iid noise, using C_signed."""
    n, kappa, k = args.n, args.kappa, args.k
    tau_agent = 8
    taus = np.arange(1, 13, dtype=int)
    seeds = list(range(args.seed, args.seed + min(5, args.seeds)))
    rows: list[dict[str, float | str]] = []

    for agent in ("optimal_tracker", "iid_noise"):
        C_point = np.zeros(len(taus))
        C_signed = np.zeros(len(taus))
        C_signed_per_step = np.zeros(len(taus))
        signed_window_mean = np.zeros(len(taus))
        signed_window_sem = np.zeros(len(taus))
        signed_window_std = np.zeros(len(taus))
        signed_per_step = np.zeros(len(taus))
        for j, tau in enumerate(taus):
            vals_point = []
            vals_signed = []
            vals_signed_window = []
            vals_signed_std = []
            vals_per_step = []
            for seed in seeds:
                rng = np.random.default_rng(seed + 101)
                E = sim.environment_path(args.T, n, kappa, args.v, rng=rng)
                if agent == "optimal_tracker":
                    M = E
                else:
                    M = sim.model_iid_noise(E, rng)
                m = per_seed_metrics(E, M, int(tau), k)
                vals_point.append(m["C_point_cont_mean"])
                vals_signed.append(m["C_signed_cont_mean"])
                vals_signed_window.append(m["signed_window_mean"])
                vals_signed_std.append(m["signed_window_std"])
                vals_per_step.append(m["signed_per_step"])
            C_point[j] = float(np.mean(vals_point))
            C_signed[j] = float(np.mean(vals_signed))
            C_signed_per_step[j] = float(np.mean(vals_signed) / tau)
            signed_window_mean[j] = float(np.mean(vals_signed_window))
            signed_window_sem[j] = float(np.std(vals_signed_window) / np.sqrt(len(vals_signed_window)))
            signed_window_std[j] = float(np.mean(vals_signed_std))
            signed_per_step[j] = float(np.mean(vals_per_step))

        fit_mask = (taus >= 1) & (args.v * taus <= 0.72)
        if np.sum(fit_mask) < 3:
            fit_mask = taus <= 6
        fit_point = sim.loglog_fit(taus, np.maximum(C_point, 1e-300), fit_mask)
        fit_signed = sim.loglog_fit(taus, np.maximum(C_signed, 1e-300), fit_mask)
        fit_per_step = sim.loglog_fit(taus, np.maximum(np.abs(signed_per_step), 1e-300), fit_mask)
        fit_std = sim.loglog_fit(taus, np.maximum(signed_window_std, 1e-300), fit_mask)
        for j, tau in enumerate(taus):
            rows.append({
                "experiment": "tau_sweep",
                "agent": agent,
                "tau": int(tau),
                "alpha": "",
                "v": args.v,
                "C_point_cont": C_point[j],
                "C_signed_cont": C_signed[j],
                "C_signed_per_step": C_signed_per_step[j],
                "signed_window_mean": signed_window_mean[j],
                "signed_window_sem": signed_window_sem[j],
                "signed_window_std": signed_window_std[j],
                "signed_per_step": signed_per_step[j],
                "fit_slope_point": fit_point["slope"] if j == 0 else "",
                "fit_slope_signed": fit_signed["slope"] if j == 0 else "",
                "fit_slope_per_step": fit_per_step["slope"] if j == 0 else "",
                "fit_slope_signed_std": fit_std["slope"] if j == 0 else "",
                "fit_r2_point": fit_point["r2"] if j == 0 else "",
                "fit_r2_signed": fit_signed["r2"] if j == 0 else "",
                "fit_r2_signed_std": fit_std["r2"] if j == 0 else "",
            })

    # v^2 sweep at fixed tau.
    vs = np.geomspace(0.005, 0.12, 12)
    for agent in ("optimal_tracker", "iid_noise"):
        C_point = np.zeros(len(vs))
        C_signed = np.zeros(len(vs))
        for j, vj in enumerate(vs):
            vals_point = []
            vals_signed = []
            for seed in seeds:
                rng = np.random.default_rng(seed + 202)
                E = sim.environment_path(args.T, n, kappa, float(vj), rng=rng)
                M = E if agent == "optimal_tracker" else sim.model_iid_noise(E, rng)
                m = per_seed_metrics(E, M, tau_agent, k)
                vals_point.append(m["C_point_cont_mean"])
                vals_signed.append(m["C_signed_cont_mean"])
            C_point[j] = float(np.mean(vals_point))
            C_signed[j] = float(np.mean(vals_signed))
        fit_mask = vs <= 0.06
        fit_point = sim.loglog_fit(vs, np.maximum(C_point, 1e-300), fit_mask)
        fit_signed = sim.loglog_fit(vs, np.maximum(C_signed, 1e-300), fit_mask)
        for j, vj in enumerate(vs):
            rows.append({
                "experiment": "v_sweep",
                "agent": agent,
                "tau": tau_agent,
                "alpha": "",
                "v": float(vj),
                "C_point_cont": C_point[j],
                "C_signed_cont": C_signed[j],
                "C_signed_per_step": "",
                "fit_slope_point": fit_point["slope"] if j == 0 else "",
                "fit_slope_signed": fit_signed["slope"] if j == 0 else "",
                "fit_slope_per_step": "",
                "fit_r2_point": fit_point["r2"] if j == 0 else "",
                "fit_r2_signed": fit_signed["r2"] if j == 0 else "",
            })
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    taus = [1, 2, 4, 8, 10, 12, 16, 24]
    seeds = list(range(args.seed, args.seed + args.seeds))

    print("Ratchet check: pointwise vs window-signed active work")
    print(f"  n={args.n} kappa={args.kappa:g} v={args.v:g} T={args.T} k={args.k:g} tau_agent={args.tau_agent}")
    print(f"  seeds={seeds}")

    all_rows: list[dict] = []
    summary: dict[str, dict[int, dict[str, float]]] = {}

    for tau in taus:
        summary[str(tau)] = {}
        for seed in seeds:
            rng = np.random.default_rng(seed)
            E = sim.environment_path(args.T, args.n, args.kappa, args.v, rng=rng)
            models = agent_models(E, tau, rng)
            for agent, (M, tau_agent) in models.items():
                m = per_seed_metrics(E, M, tau_agent, args.k)
                row = {
                    "tau": tau,
                    "seed": seed,
                    "agent": agent,
                    **m,
                }
                all_rows.append(row)
                summary[str(tau)].setdefault(agent, {})
                summary[str(tau)][agent] = m

    fieldnames = [
        "tau", "seed", "agent",
        "C_point_mean", "C_point_std", "C_point_cont_mean",
        "C_signed_mean", "C_signed_std", "C_signed_cont_mean",
        "signed_window_mean", "signed_window_std", "signed_per_step",
        "cost_mean", "cost_std", "eta", "eta_signed",
        "raw_gap_mean", "work_mean", "signed_mean",
    ]
    write_csv(outdir / "ratchet_results.csv", all_rows, fieldnames)

    # Aggregate table printed for the report.
    print("\n5-agent aggregate (mean +/- sd across seeds, second half of trajectory)")
    print(f"{'agent':22s} {'C_point':>16s} {'C_signed':>16s} {'cost':>16s} {'eta':>10s} {'eta_signed':>12s}")
    for agent in ("optimal_tracker", "zero_lag_oracle", "frozen_rock", "non_improving_noise", "iid_noise"):
        # Aggregate over the middle tau and all seeds.
        rows = [r for r in all_rows if r["agent"] == agent and r["tau"] == args.tau_agent]
        agg = aggregate(rows)
        print(
            f"{agent:22s} "
            f"{agg['C_point_mean_avg']:8.5f}+/-{agg['C_point_mean_sd']:6.5f} "
            f"{agg['C_signed_mean_avg']:8.5f}+/-{agg['C_signed_mean_sd']:6.5f} "
            f"{agg['cost_mean_avg']:8.5f}+/-{agg['cost_mean_sd']:6.5f} "
            f"{agg['eta_avg']:8.5f} {agg['eta_signed_avg']:10.5f}"
        )

    scaling_rows = scaling_experiment(args, outdir)
    scaling_fields = [
        "experiment", "agent", "tau", "alpha", "v",
        "C_point_cont", "C_signed_cont", "C_signed_per_step",
        "signed_window_mean", "signed_window_sem", "signed_window_std", "signed_per_step",
        "fit_slope_point", "fit_slope_signed", "fit_slope_per_step", "fit_slope_signed_std",
        "fit_r2_point", "fit_r2_signed", "fit_r2_signed_std",
    ]
    write_csv(outdir / "ratchet_scaling.csv", scaling_rows, scaling_fields)

    print("\nScaling check (endpoint-corrected windows):")
    for agent in ("optimal_tracker", "iid_noise"):
        tau_rows = [r for r in scaling_rows if r["experiment"] == "tau_sweep" and r["agent"] == agent]
        v_rows = [r for r in scaling_rows if r["experiment"] == "v_sweep" and r["agent"] == agent]
        if tau_rows:
            r0 = tau_rows[0]
            print(
                f"  {agent:18s} tau-slope point={r0['fit_slope_point']:.4f} "
                f"(R2={r0['fit_r2_point']:.4f}), signed={r0['fit_slope_signed']:.4f} "
                f"(R2={r0['fit_r2_signed']:.4f}), per-step signed={r0['fit_slope_per_step']:.4f}, "
                f"signed-window std slope={r0['fit_slope_signed_std']:.4f} "
                f"(R2={r0['fit_r2_signed_std']:.4f})"
            )
            if agent == "iid_noise":
                r10 = next((r for r in tau_rows if r["tau"] == 10), None)
                if r10 is not None:
                    print(
                        f"    iid signed-window at tau=10: mean={r10['signed_window_mean']:.5f}"
                        f" +/- {r10['signed_window_sem']:.5f}, std={r10['signed_window_std']:.5f}"
                    )
        if v_rows:
            r0 = v_rows[0]
            print(
                f"  {agent:18s} v-slope  point={r0['fit_slope_point']:.4f} "
                f"(R2={r0['fit_r2_point']:.4f}), signed={r0['fit_slope_signed']:.4f} "
                f"(R2={r0['fit_r2_signed']:.4f})"
            )

    print(f"\nWrote {outdir / 'ratchet_results.csv'}")
    print(f"Wrote {outdir / 'ratchet_scaling.csv'}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--T", type=int, default=2000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--kappa", type=float, default=8.0)
    p.add_argument("--v", type=float, default=0.12)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--tau-agent", type=int, default=10)
    p.add_argument("--outdir", type=str, default=str(HERE))
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
