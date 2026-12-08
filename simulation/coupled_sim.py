#!/usr/bin/env python3
"""Observer-effect back-action sweep for Lag-as-Consciousness.

Three coupling regimes are simulated on a ring of ``n`` bins:

1. ``zeno``     : E_{t+1} = (1-alpha) T(E_t) + alpha M(t-tau)
2. ``kickback`` : v_{t+1} = v0 + alpha * KL(M_t || M_{t-tau}),
                  E_{t+1} = rotate(E_t, v_{t+1})
3. ``collapse`` : sample x_t ~ E_t, mix with a sharp kernel K(x_t),
                  E_{t+1} = T((1-alpha) E_t + alpha K(x_t))

Causal indexing: the back-action uses ``M(t-tau)``, the model actually available
to the agent before reconciling ``E_t``.  For the optimal tracker M_t = E_t, so
the delayed model is E_{t-tau} (and E_0 for t < tau).

Outputs
-------
``coupled_results.csv`` : one row per (regime, tau, alpha), averaged over seeds
``coupled_raw.csv``     : per-seed raw rows
``coupled_scaling.csv`` : fitted C ~ tau^p exponents per (regime, alpha)
``plots/coupled_{regime}.png`` : tau-alpha heatmap + C vs tau scaling curves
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

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False


# ---------------------------------------------------------------------------
# Ring geometry and coupling primitives
# ---------------------------------------------------------------------------


def normalize(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.0, None)
    s = float(np.sum(p))
    if s <= 0.0:
        return np.full_like(p, 1.0 / len(p))
    return p / s


def shift_pmf(p: np.ndarray, shift_bins: float) -> np.ndarray:
    """Exact fractional circular translation on the discrete torus."""
    n = len(p)
    k = np.arange(n)
    k = np.where(k < n // 2, k, k - n)
    q = np.fft.ifft(np.fft.fft(p) * np.exp(-2j * np.pi * k * shift_bins / n)).real
    return normalize(q)


def tv_l1(p: np.ndarray, q: np.ndarray) -> float:
    """Unnormalized L1 total variation, matching Mathlib's ``tvDist``."""
    return float(np.sum(np.abs(np.asarray(p) - np.asarray(q))))


def kicker_kernel(x: int, n: int, kappa_kernel: float, theta: np.ndarray) -> np.ndarray:
    return sim.von_mises_pmf(float(theta[x]), kappa_kernel, n, theta)


# ---------------------------------------------------------------------------
# Trajectory generators
# ---------------------------------------------------------------------------


def simulate(
    regime: str,
    tau: int,
    alpha: float,
    *,
    T: int,
    n: int,
    kappa: float,
    v0: float,
    rng: np.random.Generator,
    kappa_kernel: float = 25.0,
    v_cap: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (E, M, v_hist) for one coupling cell.

    M_t = E_t (optimal current tracker).  The environment update at t uses
    M[max(t-tau, 0)], never M_t, so the lag genuinely enters the coupling.
    """
    theta = sim.ring_centers(n)
    E = np.empty((T, n), dtype=float)
    M = np.empty((T, n), dtype=float)
    v_hist = np.full(T, v0, dtype=float)
    E[0] = sim.von_mises_pmf(0.0, kappa, n, theta)
    M[0] = E[0].copy()
    shift_base = v0 * n / (2.0 * np.pi)

    for t in range(T - 1):
        delay = M[max(t - tau, 0)]
        if regime == "zeno":
            drifted = shift_pmf(E[t], shift_base)
            E[t + 1] = normalize((1.0 - alpha) * drifted + alpha * delay)
        elif regime == "kickback":
            cost_t = sim.kl(M[t], delay)
            v_next = min(v_cap, v0 + alpha * cost_t)
            v_hist[t + 1] = v_next
            E[t + 1] = shift_pmf(E[t], v_next * n / (2.0 * np.pi))
        elif regime == "collapse":
            x = int(rng.choice(n, p=normalize(E[t])))
            kernel = kicker_kernel(x, n, kappa_kernel, theta)
            mixed = normalize((1.0 - alpha) * E[t] + alpha * kernel)
            E[t + 1] = shift_pmf(mixed, shift_base)
        else:
            raise ValueError(regime)
        M[t + 1] = E[t + 1].copy()
    return E, M, v_hist


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def metrics(
    E: np.ndarray,
    M: np.ndarray,
    v_hist: np.ndarray,
    tau: int,
    k: float,
    v_cap: float,
) -> dict[str, float]:
    raw, post, work = sim.step_statistics(E, M, tau)
    delta = raw - post
    C = k * sim.window_trapezoid(work, tau)
    C_signed = k * np.maximum(0.0, sim.window_trapezoid(delta, tau))
    start = len(E) // 2

    drift = np.array([tv_l1(E[i + 1], E[i]) for i in range(len(E) - 1)])
    C_win = C[start:]
    C_mean = float(np.mean(C_win))
    C_std = float(np.std(C_win))
    C_ptp = float(np.max(C_win) - np.min(C_win))
    C_cv = float(C_std / C_mean) if C_mean > 1e-12 else 0.0
    drift_mean = float(np.mean(drift[start:]))
    v_win = v_hist[start:]
    return {
        "C_mean": C_mean,
        "C_signed_mean": float(np.mean(C_signed[start:])),
        "C_std": C_std,
        "C_ptp": C_ptp,
        "C_cv": C_cv,
        "drift_tv_l1": drift_mean,
        "drift_tv_half": 0.5 * drift_mean,
        "v_mean": float(np.mean(v_win)),
        "v_max": float(np.max(v_win)),
        "v_cap_hit": float(np.max(v_win) >= 0.95 * v_cap),
        "raw_gap_mean": float(np.mean(raw[start:])),
        "work_mean": float(np.mean(work[start:])),
        "signed_mean": float(np.mean(delta[start:])),
    }


def classify(
    regime: str,
    tau: int,
    alpha: float,
    m: dict[str, float],
    base_C: float,
    base_drift: float,
    v_cap: float,
) -> str:
    if tau == 0:
        return "locked/Zeno"
    # Runaway is a dynamical statement: the kickback speed saturates, or the
    # environment's per-step TV drift grows well beyond the uncoupled baseline.
    if regime == "kickback" and (m["v_cap_hit"] > 0.5 or m["v_mean"] > 0.5 * v_cap):
        return "runaway/saturated"
    if base_drift > 1e-12 and m["drift_tv_l1"] > 3.0 * base_drift:
        return "runaway/saturated"
    # Oscillation is diagnosed by the coefficient of variation / peak-to-peak
    # amplitude over the second half of the trajectory.  Check it before the
    # freeze label: a Zeno-suppressed drift can still oscillate strongly.
    if m["C_mean"] > 1e-12 and (m["C_cv"] > 0.5 or m["C_ptp"] > 2.0 * m["C_mean"]):
        return "oscillatory"
    # True Zeno freeze: both the drift and the reconciliation cost collapse.
    if (
        base_drift > 1e-12
        and m["drift_tv_l1"] < 0.1 * base_drift
        and (base_C <= 1e-12 or m["C_mean"] < 0.1 * base_C)
    ):
        return "locked/Zeno"
    return "stable tracking"


# ---------------------------------------------------------------------------
# Grid
# ---------------------------------------------------------------------------


def run_grid(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    taus = [0, 1, 2, 4, 8, 12, 16, 24]
    alphas = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95]
    regimes = ["zeno", "kickback", "collapse"]
    rows: list[dict] = []
    raw_rows: list[dict] = []

    for regime in regimes:
        for tau in taus:
            for alpha in alphas:
                n_seeds = args.collapse_seeds if regime == "collapse" else 1
                cell_metrics: list[dict] = []
                for s in range(n_seeds):
                    seed = args.seed + 1000 * s + 17 * tau + int(100 * alpha)
                    rng = np.random.default_rng(seed)
                    E, M, v_hist = simulate(
                        regime, tau, alpha,
                        T=args.T, n=args.n, kappa=args.kappa,
                        v0=args.v0, rng=rng,
                        kappa_kernel=args.kappa_kernel, v_cap=args.v_cap,
                    )
                    m = metrics(E, M, v_hist, tau, args.k, args.v_cap)
                    cell_metrics.append(m)
                    raw_rows.append({
                        "regime": regime, "tau": tau, "alpha": alpha,
                        "seed": seed, **m,
                    })
                agg = {}
                for key in cell_metrics[0]:
                    vals = np.array([mm[key] for mm in cell_metrics], dtype=float)
                    agg[key] = float(np.mean(vals))
                    agg[f"{key}_sd"] = float(np.std(vals))
                rows.append({
                    "regime": regime, "tau": tau, "alpha": alpha,
                    "seeds": n_seeds, **agg,
                })

    # Baselines from alpha = 0 for each (regime, tau).
    base: dict[tuple[str, int], tuple[float, float]] = {}
    for r in rows:
        if abs(r["alpha"]) < 1e-15:
            base[(r["regime"], r["tau"])] = (r["C_mean"], r["drift_tv_l1"])

    for r in rows:
        base_C, base_drift = base[(r["regime"], r["tau"])]
        r["base_C"] = base_C
        r["base_drift"] = base_drift
        r["classification"] = classify(
            r["regime"], r["tau"], r["alpha"], r, base_C, base_drift, args.v_cap
        )

    # Scaling exponents per (regime, alpha), using tau >= 1 and C > 0.
    for regime in regimes:
        for alpha in alphas:
            cell_rows = [
                r for r in rows
                if r["regime"] == regime and abs(r["alpha"] - alpha) < 1e-15 and r["tau"] >= 1
            ]
            cell_rows.sort(key=lambda z: z["tau"])
            xs = np.array([r["tau"] for r in cell_rows], dtype=float)
            ys = np.array([r["C_mean"] for r in cell_rows], dtype=float)
            all_mask = ys > 1e-12
            small_mask = all_mask & (xs <= 8)
            fit_all = fit_slope(xs, ys, all_mask)
            fit_small = fit_slope(xs, ys, small_mask)
            for r in cell_rows:
                r["slope_all"] = fit_all["slope"]
                r["r2_all"] = fit_all["r2"]
                r["slope_small"] = fit_small["slope"]
                r["r2_small"] = fit_small["r2"]

    # Also annotate the alpha=0 baseline row (tau=0 excluded from fits).
    for r in rows:
        r.setdefault("slope_all", "")
        r.setdefault("r2_all", "")
        r.setdefault("slope_small", "")
        r.setdefault("r2_small", "")

    return rows, raw_rows


def fit_slope(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    if int(np.sum(mask)) < 2:
        return {"slope": float("nan"), "r2": float("nan")}
    lx = np.log(x[mask])
    ly = np.log(np.maximum(y[mask], 1e-300))
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return {"slope": float(slope), "r2": float(r2)}


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def plot_regime(regime: str, rows: list[dict], outpath: Path) -> None:
    if not HAVE_MPL:
        return
    taus = sorted({r["tau"] for r in rows if r["regime"] == regime})
    alphas = sorted({r["alpha"] for r in rows if r["regime"] == regime})
    Cmat = np.full((len(taus), len(alphas)), np.nan)
    classmat = np.full((len(taus), len(alphas)), "", dtype=object)
    for r in rows:
        if r["regime"] != regime:
            continue
        i = taus.index(r["tau"])
        j = alphas.index(r["alpha"])
        Cmat[i, j] = r["C_mean"]
        classmat[i, j] = r["classification"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14, 5.2))
    im = ax0.imshow(
        np.log10(1.0 + np.nan_to_num(Cmat, nan=0.0)),
        origin="lower", aspect="auto", cmap="viridis",
    )
    ax0.set_xticks(range(len(alphas)))
    ax0.set_xticklabels([f"{a:g}" for a in alphas], rotation=45)
    ax0.set_yticks(range(len(taus)))
    ax0.set_yticklabels([str(t) for t in taus])
    ax0.set_xlabel("coupling strength alpha")
    ax0.set_ylabel("lag tau")
    ax0.set_title(f"{regime}: log10(1 + mean C)")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    code = {"locked/Zeno": "L", "stable tracking": "S", "oscillatory": "O", "runaway/saturated": "R"}
    for i in range(len(taus)):
        for j in range(len(alphas)):
            txt = code.get(classmat[i, j], "?")
            ax0.text(j, i, txt, ha="center", va="center", color="white", fontsize=8, fontweight="bold")

    for a in [0.0, 0.2, 0.6, 0.95]:
        if a not in alphas:
            continue
        sel = sorted(
            [r for r in rows if r["regime"] == regime and abs(r["alpha"] - a) < 1e-15 and r["tau"] >= 1],
            key=lambda z: z["tau"],
        )
        xs = np.array([r["tau"] for r in sel], dtype=float)
        ys = np.array([r["C_mean"] for r in sel], dtype=float)
        pos = ys > 1e-12
        if np.any(pos):
            ax1.loglog(xs[pos], ys[pos], "o-", label=f"alpha={a:g}")
    ax1.set_xlabel("lag tau")
    ax1.set_ylabel("mean C (endpoint-corrected)")
    ax1.set_title(f"{regime}: scaling curves")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend()
    fig.tight_layout()
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


def report(rows: list[dict], args: argparse.Namespace) -> None:
    print("\nCoupled back-action sweep")
    print(f"  T={args.T} n={args.n} kappa={args.kappa:g} v0={args.v0:g} v_cap={args.v_cap:g}")
    print(f"  zeno/kickback: 1 seed; collapse: {args.collapse_seeds} seeds")
    for regime in ("zeno", "kickback", "collapse"):
        print(f"\n[{regime}]")
        for alpha in sorted({r["alpha"] for r in rows if r["regime"] == regime}):
            sel = sorted(
                [r for r in rows if r["regime"] == regime and abs(r["alpha"] - alpha) < 1e-15],
                key=lambda z: z["tau"],
            )
            row0 = next((r for r in sel if r["tau"] >= 1), sel[0])
            slope_all = row0.get("slope_all", float("nan"))
            slope_small = row0.get("slope_small", float("nan"))
            print(
                f"  alpha={alpha:4.2f}  slope_all={slope_all:6.3f}"
                f"  slope_small={slope_small:6.3f}"
                f"  classes=" + " ".join(f"{r['tau']}:{r['classification'][0]}" for r in sel)
            )

    # Critical lag for kickback: first tau classified runaway for each alpha.
    print("\n[kickback critical lags tau_c(alpha): first runaway]")
    for alpha in sorted({r["alpha"] for r in rows if r["regime"] == "kickback"}):
        sel = sorted(
            [r for r in rows if r["regime"] == "kickback" and abs(r["alpha"] - alpha) < 1e-15],
            key=lambda z: z["tau"],
        )
        run = [r["tau"] for r in sel if r["classification"] == "runaway/saturated"]
        print(f"  alpha={alpha:4.2f}: {min(run) if run else 'none'}")

    print("\n[collapse exponent vs alpha (all tau>=1)]")
    for alpha in sorted({r["alpha"] for r in rows if r["regime"] == "collapse"}):
        sel = [r for r in rows if r["regime"] == "collapse" and abs(r["alpha"] - alpha) < 1e-15]
        row0 = next((r for r in sel if r["tau"] >= 1), sel[0] if sel else None)
        if row0 is not None:
            print(
                f"  alpha={alpha:4.2f}: slope_all={row0.get('slope_all', float('nan')):6.3f}"
                f" R2={row0.get('r2_all', float('nan')):6.3f}"
                f" slope_small={row0.get('slope_small', float('nan')):6.3f}"
            )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--T", type=int, default=600)
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--kappa", type=float, default=8.0)
    p.add_argument("--v0", type=float, default=0.12)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20261207)
    p.add_argument("--collapse-seeds", type=int, default=3)
    p.add_argument("--kappa-kernel", type=float, default=25.0)
    p.add_argument("--v-cap", type=float, default=1.5)
    p.add_argument("--outdir", type=str, default=str(HERE))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    rows, raw_rows = run_grid(args)

    fields = [
        "regime", "tau", "alpha", "seeds",
        "C_mean", "C_signed_mean", "C_std", "C_ptp", "C_cv",
        "drift_tv_l1", "drift_tv_half", "v_mean", "v_max", "v_cap_hit",
        "raw_gap_mean", "work_mean", "signed_mean",
        "base_C", "base_drift",
        "slope_all", "r2_all", "slope_small", "r2_small",
        "classification",
    ]
    write_csv(outdir / "coupled_results.csv", rows, fields)
    raw_fields = ["regime", "tau", "alpha", "seed"] + [
        k for k in raw_rows[0].keys() if k not in ("regime", "tau", "alpha", "seed")
    ]
    write_csv(outdir / "coupled_raw.csv", raw_rows, raw_fields)

    scaling_rows = []
    for regime in ("zeno", "kickback", "collapse"):
        seen = set()
        for r in rows:
            if r["regime"] != regime:
                continue
            key = r["alpha"]
            if key in seen:
                continue
            seen.add(key)
            scaling_rows.append({
                "regime": regime, "alpha": key,
                "slope_all": r.get("slope_all", ""),
                "r2_all": r.get("r2_all", ""),
                "slope_small": r.get("slope_small", ""),
                "r2_small": r.get("r2_small", ""),
            })
    write_csv(
        outdir / "coupled_scaling.csv",
        scaling_rows,
        ["regime", "alpha", "slope_all", "r2_all", "slope_small", "r2_small"],
    )

    if HAVE_MPL:
        for regime in ("zeno", "kickback", "collapse"):
            plot_regime(regime, rows, outdir / "plots" / f"coupled_{regime}.png")

    report(rows, args)
    print(f"\nWrote {outdir / 'coupled_results.csv'}")
    print(f"Wrote {outdir / 'coupled_raw.csv'}")
    print(f"Wrote {outdir / 'coupled_scaling.csv'}")
    if HAVE_MPL:
        print(f"Wrote plots under {outdir / 'plots'}")


if __name__ == "__main__":
    main()
