#!/usr/bin/env python3
"""Two-agent experiments for Lag-as-Consciousness.

Regime 1 (shared environment):
    E_{t+1} = (1 - aA - aB) T(E_t) + aA E_{t-tauA} + aB E_{t-tauB}
with aA + aB <= 1.  Both agents are perfect current trackers; their delayed
models are the shared environment at t-tauA and t-tauB.

Regime 2 (mutual echo chamber, no external world):
    E^A_{t+1} = E^B_{t-tauB},   E^B_{t+1} = E^A_{t-tauA}
started after t >= max(tauA, tauB), with non-constant initial histories.

Run:
    python simulation/multi_agent_sim.py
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
import coupled_sim as cs  # noqa: E402

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False


def von_mises(mu: float, kappa: float, n: int) -> np.ndarray:
    return sim.von_mises_pmf(mu, kappa, n)


def shared_environment(
    tau_A: int,
    tau_B: int,
    alpha_A: float,
    alpha_B: float,
    *,
    T: int,
    n: int,
    kappa: float,
    v0: float,
) -> np.ndarray:
    """Shared-environment trajectory with two lagged Zeno terms."""
    if alpha_A + alpha_B > 1.0 + 1e-15:
        raise ValueError("alpha_A + alpha_B must be <= 1")
    E = np.empty((T, n), dtype=float)
    E[0] = von_mises(0.0, kappa, n)
    shift = v0 * n / (2.0 * np.pi)
    rest = 1.0 - alpha_A - alpha_B
    t0 = min(max(tau_A, tau_B), T - 1)
    # Non-constant initial history: the uncoupled drift up to time t0.
    for t in range(t0):
        E[t + 1] = cs.shift_pmf(E[t], shift)
    # Couple only after the initial lag window, so the t=0 Nat-subtraction
    # clamp cannot freeze the whole trajectory.
    for t in range(t0, T - 1):
        drifted = cs.shift_pmf(E[t], shift)
        delayed_A = E[t - tau_A]
        delayed_B = E[t - tau_B]
        E[t + 1] = cs.normalize(
            rest * drifted + alpha_A * delayed_A + alpha_B * delayed_B
        )
    return E


def tracker_consciousness(E: np.ndarray, tau: int, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Return (C_t, raw gap) for a perfect current tracker with lag tau."""
    T = len(E)
    idx = np.maximum(np.arange(T) - tau, 0)
    raw = sim.kl_rows(E, E[idx])
    C = k * sim.window_trapezoid(raw, tau)
    return C, raw


def mean_after(x: np.ndarray, frac: float = 0.5) -> float:
    return float(np.mean(x[int(len(x) * frac):]))


def drift_tv(E: np.ndarray) -> float:
    d = np.array([cs.tv_l1(E[i + 1], E[i]) for i in range(len(E) - 1)])
    return float(np.mean(d[len(d) // 2:]))


def run_shared(args: argparse.Namespace, outdir: Path) -> list[dict]:
    taus_B = [2, 6, 12, 20]
    tau_A = 2
    alphas = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    rows: list[dict] = []

    # Uncoupled baseline (alpha_A = alpha_B = 0).
    E_base = shared_environment(tau_A, 2, 0.0, 0.0, T=args.T, n=args.n,
                                kappa=args.kappa, v0=args.v0)
    C_A0, raw_A0 = tracker_consciousness(E_base, tau_A, args.k)
    base_A = mean_after(C_A0)
    base_drift = drift_tv(E_base)
    base_B: dict[int, float] = {}
    for tau_B in taus_B:
        C_B0, _ = tracker_consciousness(E_base, tau_B, args.k)
        base_B[tau_B] = mean_after(C_B0)

    for tau_B in taus_B:
        for aA in alphas:
            for aB in alphas:
                if aA + aB > 1.0 + 1e-15:
                    continue
                E = shared_environment(tau_A, tau_B, aA, aB, T=args.T, n=args.n,
                                       kappa=args.kappa, v0=args.v0)
                C_A, _ = tracker_consciousness(E, tau_A, args.k)
                C_B, _ = tracker_consciousness(E, tau_B, args.k)
                cA = mean_after(C_A)
                cB = mean_after(C_B)
                rows.append({
                    "regime": "shared",
                    "tau_A": tau_A,
                    "tau_B": tau_B,
                    "alpha_A": aA,
                    "alpha_B": aB,
                    "alpha_sum": aA + aB,
                    "C_A": cA,
                    "C_B": cB,
                    "C_A_base": base_A,
                    "C_B_base": base_B[tau_B],
                    "C_A_ratio": cA / base_A if base_A > 0 else float("nan"),
                    "C_B_ratio": cB / base_B[tau_B] if base_B[tau_B] > 0 else float("nan"),
                    "drift": drift_tv(E),
                    "drift_base": base_drift,
                })
    return rows


def simulate_echo(tau_A: int, tau_B: int, *, T: int, n: int, kappa: float,
                  irregular: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Mutual echo chamber.  Initial histories are filled for t < max(tauA,tauB)."""
    E_A = np.empty((T, n), dtype=float)
    E_B = np.empty((T, n), dtype=float)
    t0 = min(max(tau_A, tau_B), T - 1)
    # Fill through index t0: the state at t0 is the last initial state, and the
    # recurrence assigns t0+1 onward.
    for t in range(t0 + 1):
        if irregular:
            E_A[t] = von_mises(0.0 + 0.11 * t, kappa, n)
            E_B[t] = von_mises(np.pi / 2 + 0.07 * t, kappa, n)
        else:
            E_A[t] = von_mises(0.0, kappa, n)
            E_B[t] = von_mises(0.0, kappa, n)
    for t in range(t0, T - 1):
        E_A[t + 1] = E_B[t - tau_B]
        E_B[t + 1] = E_A[t - tau_A]
    return E_A, E_B


def detect_period(E_A: np.ndarray, E_B: np.ndarray, tau_A: int, tau_B: int,
                  tol: float = 1e-10) -> int | None:
    T = len(E_A)
    start = min(T // 2, max(tau_A, tau_B) + 4 * (tau_A + tau_B + 2))
    max_period = min(T - start - 1, 3 * (tau_A + tau_B + 3))
    for p in range(1, max_period + 1):
        if start + p >= T:
            break
        dA = np.max(np.abs(E_A[start + p:] - E_A[start:-p])) if p < T - start else np.inf
        dB = np.max(np.abs(E_B[start + p:] - E_B[start:-p])) if p < T - start else np.inf
        if max(dA, dB) < tol:
            return p
    return None


def run_echo(args: argparse.Namespace) -> list[dict]:
    pairs = [(2, 2), (2, 4), (2, 6), (2, 8), (2, 12), (4, 4), (4, 8),
             (6, 6), (6, 10), (8, 12), (12, 12)]
    rows: list[dict] = []
    for tau_A, tau_B in pairs:
        E_A, E_B = simulate_echo(tau_A, tau_B, T=args.T, n=args.n,
                                 kappa=args.kappa, irregular=True)
        period = detect_period(E_A, E_B, tau_A, tau_B)
        CA, _ = tracker_consciousness(E_A, tau_A, args.k)
        CB, _ = tracker_consciousness(E_B, tau_B, args.k)
        # Collapse test from t = 0 with a single common initial state.
        E_A0, E_B0 = simulate_echo(tau_A, tau_B, T=args.T, n=args.n,
                                   kappa=args.kappa, irregular=False)
        collapse = bool(np.max(np.abs(E_A0 - E_A0[0])) < 1e-10 and
                        np.max(np.abs(E_B0 - E_B0[0])) < 1e-10)
        rows.append({
            "regime": "echo",
            "tau_A": tau_A,
            "tau_B": tau_B,
            "period": period if period is not None else -1,
            "predicted_sum": tau_A + tau_B,
            "predicted_sum_plus1": tau_A + tau_B + 1,
            "predicted_sum_plus2": tau_A + tau_B + 2,
            "C_A": mean_after(CA),
            "C_B": mean_after(CB),
            "collapse_from_zero": collapse,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_shared(rows: list[dict], outdir: Path) -> None:
    if not HAVE_MPL:
        return
    taus_B = sorted({r["tau_B"] for r in rows})
    alphas = sorted({r["alpha_A"] for r in rows})
    fig, axes = plt.subplots(2, len(taus_B), figsize=(4.0 * len(taus_B), 8.0))
    if len(taus_B) == 1:
        axes = axes.reshape(2, 1)
    for j, tau_B in enumerate(taus_B):
        for i, key in enumerate(["C_A_ratio", "C_B_ratio"]):
            mat = np.full((len(alphas), len(alphas)), np.nan)
            for r in rows:
                if r["tau_B"] == tau_B and r["regime"] == "shared":
                    ai = alphas.index(r["alpha_A"])
                    bi = alphas.index(r["alpha_B"])
                    mat[ai, bi] = r[key]
            ax = axes[i, j]
            im = ax.imshow(mat, origin="lower", aspect="auto", cmap="coolwarm",
                           vmin=0.0, vmax=2.0)
            ax.set_xticks(range(len(alphas)))
            ax.set_xticklabels([f"{a:g}" for a in alphas], rotation=45)
            ax.set_yticks(range(len(alphas)))
            ax.set_yticklabels([f"{a:g}" for a in alphas])
            ax.set_xlabel("alpha_B")
            ax.set_ylabel("alpha_A")
            label = "fast C_A / solo" if i == 0 else "slow C_B / solo"
            ax.set_title(f"tau_B={tau_B}: {label}")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "multi_agent_shared.png", dpi=150)
    plt.close(fig)


def plot_echo(rows: list[dict], outdir: Path) -> None:
    if not HAVE_MPL:
        return
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.5))
    xs = [r["tau_A"] + r["tau_B"] for r in rows]
    ys = [r["period"] for r in rows]
    ax0.plot(xs, ys, "o", label="detected period")
    ax0.plot(xs, xs, "--", label="tau_A + tau_B")
    ax0.plot(xs, [x + 1 for x in xs], ":", label="tau_A + tau_B + 1")
    ax0.plot(xs, [x + 2 for x in xs], "-.", label="tau_A + tau_B + 2")
    ax0.set_xlabel("tau_A + tau_B")
    ax0.set_ylabel("detected period")
    ax0.legend()
    ax0.grid(alpha=0.3)
    ax0.set_title("Echo-chamber period")
    ax1.plot(xs, [r["C_A"] for r in rows], "o-", label="C_A")
    ax1.plot(xs, [r["C_B"] for r in rows], "s-", label="C_B")
    ax1.set_xlabel("tau_A + tau_B")
    ax1.set_ylabel("mean C over cycle")
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax1.set_title("Cycle consciousness")
    fig.tight_layout()
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / "multi_agent_echo.png", dpi=150)
    plt.close(fig)


def report(shared: list[dict], echo: list[dict], args: argparse.Namespace) -> None:
    print("Two-agent simulation")
    print(f"  n={args.n} kappa={args.kappa:g} v0={args.v0:g} T={args.T} k={args.k:g}")
    print("\nShared environment (tau_A=2):")
    for tau_B in sorted({r["tau_B"] for r in shared}):
        sel = [r for r in shared if r["tau_B"] == tau_B]
        best_slow = min(sel, key=lambda r: r["C_B_ratio"])
        worst_fast = max(sel, key=lambda r: r["C_A_ratio"])
        print(
            f"  tau_B={tau_B:2d}: best C_B ratio={best_slow['C_B_ratio']:.3f}"
            f" at (aA={best_slow['alpha_A']:.1f},aB={best_slow['alpha_B']:.1f});"
            f" worst C_A ratio={worst_fast['C_A_ratio']:.3f}"
            f" at (aA={worst_fast['alpha_A']:.1f},aB={worst_fast['alpha_B']:.1f})"
        )
    print("\nMutual echo chamber:")
    print("  tauA tauB period  sum sum+1 sum+2   C_A      C_B    collapse")
    for r in echo:
        print(
            f"  {r['tau_A']:4d} {r['tau_B']:4d} {r['period']:6d}"
            f" {r['predicted_sum']:4d} {r['predicted_sum_plus1']:5d}"
            f" {r['predicted_sum_plus2']:5d} {r['C_A']:8.4f} {r['C_B']:8.4f}"
            f"   {r['collapse_from_zero']}"
        )
    print("\nWrote multi_agent_results.csv and multi_agent_echo.csv")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--T", type=int, default=800)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--kappa", type=float, default=8.0)
    p.add_argument("--v0", type=float, default=0.12)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--outdir", type=str, default=str(HERE))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    shared = run_shared(args, outdir)
    echo = run_echo(args)
    write_csv(outdir / "multi_agent_results.csv", shared)
    write_csv(outdir / "multi_agent_echo.csv", echo)
    if HAVE_MPL:
        plot_shared(shared, outdir / "plots")
        plot_echo(echo, outdir / "plots")
    report(shared, echo, args)


if __name__ == "__main__":
    main()
