"""Diagnostic: Co-Cu chemical Hessian eigenvalue map near magnetic anomaly.

Computes λ₁(x_Cu, T) on a fine 2D grid and extracts the λ₁=0 spinodal
contour to investigate the kink near x_Cu ≈ 0.15 in the Co-Cu FCC_A1
spinodal curve.

Hypothesis: the Inden-Hillert-Jarl magnetic Gibbs energy term for Co
(TC_FCC_Co = 1396 K) creates a non-analytic inflection in G'' when the
alloy Curie temperature (≈ x_Co × 1396 K) coincides with the spinodal
temperature.  This is a physically real model feature, not a root-finding
artifact.

Outputs
-------
validation_results/presentation_data/A3_diagnostic_hessian.csv
    Full 2D grid: x_Cu, T_K, lambda1_J_mol, converged

figures/presentation/A3_diagnostic_hessian_contour.png
    Contour map of λ₁ with λ₁=0 locus highlighted.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (_ROOT, _ROOT / "pycalphad-second-jansson"):
    s = str(_p)
    if s not in sys.path:
        sys.path.insert(0, s)

from pycalphad import Database
from pycalphad import variables as pv

from spinodal._exceptions import EquilibriumConvergenceError, SpinodallHessianError
from spinodal.hessian import chemical_hessian

_TDB = _HERE / "_orchid_tdb_cache" / "CoCu-00Kub-LB.tdb"
_DATA_DIR = _HERE.parent / "validation_results" / "presentation_data"
_FIG_DIR = _HERE.parent / "figures" / "presentation"
_COMPS = ["CO", "CU", "VA"]
_PHASE = "FCC_A1"
_P = 101_325.0

warnings.filterwarnings("ignore")


def compute_lambda1_grid(
    dbf: Database,
    x_cu_arr: np.ndarray,
    T_arr: np.ndarray,
) -> np.ndarray:
    """Return λ₁(x_Cu, T) grid with NaN for convergence failures.

    Args:
        dbf: Loaded pycalphad Database.
        x_cu_arr: Cu mole fractions (1-D).
        T_arr: Temperatures in K (1-D).

    Returns:
        ndarray of shape (len(x_cu_arr), len(T_arr)) with λ₁ in J/mol.
    """
    n_x, n_T = len(x_cu_arr), len(T_arr)
    grid = np.full((n_x, n_T), np.nan)

    for i, x in enumerate(x_cu_arr):
        for j, T in enumerate(T_arr):
            conds = {pv.T: T, pv.P: _P, pv.X("CU"): float(x)}
            try:
                H, _, _ = chemical_hessian(dbf, _COMPS, _PHASE, conds,
                                           dep_component="CO")
                grid[i, j] = float(H[0, 0])
            except (EquilibriumConvergenceError, SpinodallHessianError):
                pass
            except Exception:
                pass
    return grid


def save_csv(x_cu_arr: np.ndarray, T_arr: np.ndarray,
             grid: np.ndarray, path: Path) -> None:
    """Write full 2D Hessian grid to CSV.

    Args:
        x_cu_arr: Cu mole fractions.
        T_arr: Temperatures in K.
        grid: λ₁ values, shape (n_x, n_T).
        path: Output file path.
    """
    rows = []
    for i, x in enumerate(x_cu_arr):
        for j, T in enumerate(T_arr):
            val = grid[i, j]
            rows.append(f"{x:.6f},{T:.1f},{val:.6g},{int(np.isfinite(val))}")

    with path.open("w") as fh:
        fh.write("x_Cu,T_K,lambda1_J_mol,converged\n")
        fh.write("\n".join(rows))
        fh.write("\n")
    print(f"  Saved {path.name}")


def plot_contour(x_cu_arr: np.ndarray, T_arr: np.ndarray,
                 grid: np.ndarray, path: Path) -> None:
    """Plot λ₁(x_Cu, T) contour map and save.

    Args:
        x_cu_arr: Cu mole fractions.
        T_arr: Temperatures in K.
        grid: λ₁ values, shape (n_x, n_T).
        path: Output PNG path.
    """
    fig, ax = plt.subplots(figsize=(9, 6), dpi=200)

    # Clip for display
    display = np.clip(grid, -20_000, 20_000)
    XX, YY = np.meshgrid(T_arr, x_cu_arr)

    cf = ax.contourf(XX, YY, display, levels=50, cmap="RdBu_r", alpha=0.85)
    fig.colorbar(cf, ax=ax, label=r"$\lambda_1$ (J mol$^{-1}$)", fraction=0.03, pad=0.02)

    # λ₁ = 0 contour (spinodal locus)
    try:
        cs = ax.contour(XX, YY, grid, levels=[0.0], colors=["k"], linewidths=1.8)
        ax.clabel(cs, fmt=r"$\lambda_1=0$", fontsize=8)
    except Exception:
        pass

    # Magnetic Curie temperature as a function of composition
    TC_Co = 1396.0
    x_co_arr = 1.0 - x_cu_arr
    TC_alloy = x_co_arr * TC_Co  # linear approximation
    ax.plot(TC_alloy, x_cu_arr, "g--", lw=1.4,
            label=r"TC$_{\mathrm{alloy}}$ ≈ $x_{\mathrm{Co}} \times 1396$ K")

    ax.set_xlabel("Temperature (K)", fontsize=11)
    ax.set_ylabel(r"$x_{\mathrm{Cu}}$", fontsize=11)
    ax.set_title(
        "Co-Cu FCC Hessian eigenvalue λ₁(x, T)\n"
        "Background colour: λ₁ clipped to [−20, +20] kJ/mol; "
        "black contour: λ₁ = 0 (spinodal locus).",
        fontsize=10,
    )
    ax.legend(fontsize=9, loc="upper right")
    ax.text(0.02, 0.02,
            "Kubista & Vrestal 2000 (CoCu-00Kub-LB.tdb)",
            transform=ax.transAxes, fontsize=8, color="grey", style="italic")
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path.name}")


def main() -> None:
    """Run the Co-Cu Hessian diagnostic."""
    if not _TDB.exists():
        print("TDB not found — skipping diagnostic.")
        return

    dbf = Database(str(_TDB))

    # Fine 2D grid: x_Cu 0.05–0.40 step 0.01, T 300–2300 K step 50 K
    x_cu_arr = np.arange(0.05, 0.401, 0.01)
    T_arr = np.arange(300.0, 2301.0, 50.0)
    total = len(x_cu_arr) * len(T_arr)
    print(f"Computing λ₁ grid: {len(x_cu_arr)} × {len(T_arr)} = {total} points...")

    grid = compute_lambda1_grid(dbf, x_cu_arr, T_arr)
    n_ok = np.isfinite(grid).sum()
    print(f"  {n_ok}/{total} converged ({100*n_ok/total:.1f}%)")

    _DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_csv(x_cu_arr, T_arr, grid, _DATA_DIR / "A3_diagnostic_hessian.csv")

    _FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_contour(x_cu_arr, T_arr, grid, _FIG_DIR / "A3_diagnostic_hessian_contour.png")

    # Report kink region
    print("\n=== Kink analysis ===")
    TC_Co = 1396.0
    for i, x in enumerate(x_cu_arr):
        TC_a = (1 - x) * TC_Co
        # find spinodal T: first T where sign(λ₁) changes from negative to positive
        row = grid[i, :]
        if not np.any(np.isfinite(row)):
            continue
        sign_changes = []
        for j in range(len(T_arr) - 1):
            if np.isfinite(row[j]) and np.isfinite(row[j + 1]) and row[j] < 0 < row[j + 1]:
                    T_sp = float(T_arr[j]) + (T_arr[j + 1] - T_arr[j]) * (-row[j]) / (row[j + 1] - row[j])
                    sign_changes.append(T_sp)
        ratio = max(len(sign_changes), 0)
        if ratio > 1:
            print(f"  x_Cu={x:.3f}: TC_alloy≈{TC_a:.0f} K, "
                  f"multiple λ₁=0 crossings at T≈{[f'{t:.0f}' for t in sign_changes]}")
        elif ratio == 1:
            print(f"  x_Cu={x:.3f}: TC_alloy≈{TC_a:.0f} K, spinodal T≈{sign_changes[0]:.0f} K")


if __name__ == "__main__":
    main()
