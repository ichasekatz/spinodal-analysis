"""Generate presentation-quality binary spinodal figures for research meeting.

Produces 5 PNG+PDF figures to spinodal/figures/presentation/ and CSV data to
spinodal/validation_results/presentation_data/.

Figures:
    A1 — Al-Zn Gibbs mixing energy G_mix(x, T)
    A2 — Al-Zn spinodal + binodal + analytical/FD critical points
    A3 — Co-Cu metastable FCC spinodal
    A4 — Binary G''' analytical third-order contribution
    A5 — Analytical vs FD critical point accuracy comparison

Usage::

    cd pycalphad-second-jansson
    source .venv/bin/activate
    PYTHONPATH="$(dirname $PWD)" python ../spinodal/examples/gen_presentation_binary.py
"""

from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
_here = Path(__file__).resolve().parent
_root = _here.parent.parent  # …/CALPHAD/pycalphad
_fig_dir = _here.parent / "figures" / "presentation"
_data_dir = _here.parent / "validation_results" / "presentation_data"
_val_dir = _here.parent / "validation_results"
_tdb_cache = _here / "_orchid_tdb_cache"

for _p in (_root, _root / "pycalphad-second-jansson"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

_fig_dir.mkdir(parents=True, exist_ok=True)
_data_dir.mkdir(parents=True, exist_ok=True)

# ── Style constants ───────────────────────────────────────────────────────────
_color_spinodal = "#c0392b"
_color_binodal = "#2980b9"
_color_analytical = "#2ecc71"
_color_fd = "#e74c3c"
_label_size = 11
_tick_size = 9
_legend_size = 9
_dpi = 300

warnings.filterwarnings("ignore")


def _save(fig: plt.Figure, stem: str) -> None:
    """Save figure as PNG and PDF.

    Args:
        fig: Matplotlib figure.
        stem: Filename stem without extension.
    """
    for ext in ("png", "pdf"):
        fig.savefig(_fig_dir / f"{stem}.{ext}", dpi=_dpi, bbox_inches="tight")
    print(f"  saved {stem}.png/.pdf")


def _style_ax(ax: plt.Axes, xlabel: str, ylabel: str, title: str = "") -> None:
    """Apply consistent axis styling.

    Args:
        ax: Axes to style.
        xlabel: x-axis label.
        ylabel: y-axis label.
        title: Optional subplot title.
    """
    ax.set_xlabel(xlabel, fontsize=_label_size)
    ax.set_ylabel(ylabel, fontsize=_label_size)
    ax.tick_params(labelsize=_tick_size)
    if title:
        ax.set_title(title, fontsize=_label_size, pad=4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ── Figure A1: Al-Zn Gibbs mixing energy ─────────────────────────────────────


def fig_a1_gibbs_energy() -> dict:
    """Plot G_mix vs x_Zn at multiple temperatures for Al-Zn FCC_A1.

    Uses pycalphad.calculate with explicit site-fraction points to avoid
    the composition ambiguity from passing X(ZN) as a conditions kwarg
    (which calculate does not support as a global composition constraint).

    Returns:
        dict with key 'T_c' (float, critical temperature in K).
    """
    from pycalphad import Database, calculate

    from spinodal._exceptions import EquilibriumConvergenceError, SpinodallHessianError
    from spinodal.hessian import chemical_hessian

    tdb_path = _tdb_cache / "AlZn-93Mey-LB.tdb"
    if not tdb_path.exists():
        print("  [SKIP A1] AlZn TDB not found")
        return {}

    dbf = Database(str(tdb_path))
    comps = ["AL", "ZN", "VA"]
    phase = "FCC_A1"
    t_c = 625.7
    p = 101_325.0

    t_list = [500.0, 540.0, 580.0, 620.0, t_c, 650.0, 700.0]
    x_arr = np.linspace(0.005, 0.995, 200)

    # FCC_A1 (AL ZN)(VA): internal DOFs are [Y_AL, Y_ZN, Y_VA],
    # alphabetically sorted per sublattice.
    # For x_ZN = x: Y_AL = 1-x, Y_ZN = x, Y_VA = 1.
    pts_pure_al = np.array([[1.0, 0.0, 1.0]])
    pts_pure_zn = np.array([[0.0, 1.0, 1.0]])
    pts_all = np.column_stack([1.0 - x_arr, x_arr, np.ones_like(x_arr)])

    cmap = plt.get_cmap("plasma")
    norm = plt.Normalize(vmin=min(t_list), vmax=max(t_list))
    fig, ax = plt.subplots(figsize=(8, 5))

    csv_rows: list[dict] = []

    for t in t_list:
        try:
            g_al = float(calculate(dbf, comps, phase, T=t, P=p, output="GM", points={phase: pts_pure_al}).GM.values.flatten()[0])
            g_zn = float(calculate(dbf, comps, phase, T=t, P=p, output="GM", points={phase: pts_pure_zn}).GM.values.flatten()[0])
            result = calculate(dbf, comps, phase, T=t, P=p, output="GM", points={phase: pts_all})
            gm_flat = result.GM.values.flatten()
            if len(gm_flat) != len(x_arr):
                print(f"  [WARN A1] T={t:.0f} K: unexpected GM shape {gm_flat.shape}")
                continue
            g_mix = gm_flat - x_arr * g_zn - (1.0 - x_arr) * g_al
        except Exception as exc:
            print(f"  [WARN A1] T={t:.0f} K: {exc}")
            continue

        for xi, gi in zip(x_arr, g_mix, strict=True):
            csv_rows.append({"T_K": t, "x_Zn": xi, "G_mix_J_mol": gi})

        color = cmap(norm(t))
        lw = 2.5 if abs(t - t_c) < 1.0 else 1.8
        label = f"T = {t:.0f} K" if abs(t - t_c) > 0.5 else f"T = {t:.1f} K ≈ T$_c$"
        ax.plot(x_arr, g_mix / 1000.0, color=color, lw=lw, label=label)

        # Spinodal inflection markers (G''=0) for 500 K and 540 K
        if t in (500.0, 540.0):
            import pycalphad.variables as pv

            x_fine = np.linspace(0.03, 0.97, 300)
            h_vals = []
            for xf in x_fine:
                try:
                    conds = {pv.T: t, pv.P: p, pv.X("ZN"): float(xf)}
                    h, _, _ = chemical_hessian(dbf, comps, phase, conds, dep_component="AL")
                    h_vals.append(float(h[0, 0]))
                except (EquilibriumConvergenceError, SpinodallHessianError):
                    h_vals.append(np.nan)
            h_arr = np.array(h_vals)
            valid = np.isfinite(h_arr)
            if valid.sum() > 10:
                sign = np.sign(h_arr[valid])
                changes = np.where(np.diff(sign) != 0)[0]
                x_valid = x_fine[valid]
                for idx in changes:
                    x_sp = 0.5 * (x_valid[idx] + x_valid[idx + 1])
                    ax.axvline(x_sp, color=color, lw=0.8, ls=":", alpha=0.7)

    ax.axhline(0, color="k", lw=0.6, ls="--", alpha=0.4)
    ax.set_xlim(0, 1)
    _style_ax(ax, r"$x_{\mathrm{Zn}}$", r"$G_{\mathrm{mix}}$ (kJ mol$^{-1}$)", "Al-Zn FCC Gibbs Mixing Energy")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Temperature (K)", fontsize=_label_size)
    ax.legend(fontsize=_legend_size - 1, loc="upper right", ncol=2)
    ax.text(0.03, 0.03, "Mey 1993 (AlZn-93Mey-LB.tdb)", transform=ax.transAxes, fontsize=8, color="grey", style="italic")
    ax.text(
        0.55,
        0.92,
        "Dotted verticals: G''=0 inflection\n(spinodal limits, 500 K and 540 K)",
        transform=ax.transAxes,
        fontsize=7.5,
        color="grey",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.7},
    )
    fig.tight_layout()
    _save(fig, "A1_AlZn_Gibbs_energy")
    plt.close(fig)

    # Export CSV
    _write_csv(
        _data_dir / "A1_gibbs_energy_data.csv",
        ["T_K", "x_Zn", "G_mix_J_mol"],
        csv_rows,
    )
    print(f"  saved A1_gibbs_energy_data.csv ({len(csv_rows)} rows)")
    return {"T_c": t_c}


# ── Figure A2: Al-Zn spinodal + binodal + critical points ────────────────────


def _load_binodal_csv() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load pre-computed Al-Zn binodal from validation CSV.

    Returns:
        Tuple (T_K, x_Zn_alpha, x_Zn_beta) arrays. x_Zn_alpha is the
        Zn-poor branch, x_Zn_beta is the Zn-rich branch.
    """
    bino_path = _val_dir / "AlZn_binodal.csv"
    if not bino_path.exists():
        return np.array([]), np.array([]), np.array([])
    # CSV has 2 header lines (one comment + one column header)
    t_list, xa_list, xb_list = [], [], []
    with bino_path.open() as fh:
        for _line in fh:
            _line = _line.strip()
            if not _line or _line.startswith("#"):
                continue
            if _line.startswith("T_K"):
                continue
            parts = _line.split(",")
            if len(parts) < 3:
                continue
            t_list.append(float(parts[0]))
            xa_list.append(float(parts[1]))
            xb_list.append(float(parts[2]))
    return np.array(t_list), np.array(xa_list), np.array(xb_list)


def _compute_spinodal_arm(
    dbf,
    comps: list[str],
    phase: str,
    x_arr: np.ndarray,
    t_lo: float = 300.0,
    t_hi: float = 680.0,
    p: float = 101_325.0,
) -> np.ndarray:
    """Compute spinodal temperature at each x_ZN value.

    Args:
        dbf: Loaded pycalphad Database.
        comps: Component list.
        phase: Phase name.
        x_arr: Array of x_ZN values to scan.
        t_lo: Lower temperature bound in K.
        t_hi: Upper temperature bound in K.
        p: Pressure in Pa.

    Returns:
        Array of spinodal temperatures (NaN where computation fails).
    """
    from spinodal.boundary_detection import spinodal_temperature_binary

    t_sp = []
    for x in x_arr:
        try:
            t = spinodal_temperature_binary(
                dbf,
                comps,
                phase,
                x,
                "ZN",
                p,
                t_lo,
                t_hi,
                dep_component="AL",
            )
            t_sp.append(t if t is not None else np.nan)
        except Exception:
            t_sp.append(np.nan)
    return np.array(t_sp)


def fig_a2_alzn_phase_diagram() -> dict:
    """Plot Al-Zn spinodal + binodal with analytical and FD critical points.

    Both spinodal arms are computed independently (no mirroring). The
    asymmetric miscibility gap peaks near x_Zn≈0.35, not at x=0.5.
    Binodal loaded from pre-computed AlZn_binodal.csv.

    Returns:
        dict with critical point data for both methods.
    """
    from pycalphad import Database

    from spinodal.third_order import critical_point_binary

    tdb_path = _tdb_cache / "AlZn-93Mey-LB.tdb"
    if not tdb_path.exists():
        print("  [SKIP A2] AlZn TDB not found")
        return {}

    dbf = Database(str(tdb_path))
    comps = ["AL", "ZN", "VA"]
    phase = "FCC_A1"

    # Spinodal: left arm (Zn-poor) and right arm (Zn-rich) computed separately
    x_left = np.arange(0.05, 0.345, 0.02)
    x_right = np.arange(0.36, 0.73, 0.02)
    print("    computing spinodal left arm...", flush=True)
    t_left = _compute_spinodal_arm(dbf, comps, phase, x_left)
    print("    computing spinodal right arm...", flush=True)
    t_right = _compute_spinodal_arm(dbf, comps, phase, x_right)

    # Binodal: load from pre-computed CSV (true coexistence endpoints)
    t_bino, x_alpha, x_beta = _load_binodal_csv()

    # Critical points
    cp_analytical = None
    cp_fd = None
    cp_data: dict = {}

    try:
        result_a = critical_point_binary(
            dbf,
            comps,
            phase,
            (400.0, 650.0),
            dep_component="AL",
            mode="analytical",
            full_output=True,
        )
        if result_a is not None:
            cp_analytical = result_a[:2]
            cp_data.update(
                {
                    "x_c_analytical": result_a[0],
                    "T_c_analytical": result_a[1],
                    "G2_analytical": result_a[2] if len(result_a) > 2 else np.nan,
                    "G3_analytical": result_a[3] if len(result_a) > 3 else np.nan,
                }
            )
    except Exception as exc:
        print(f"  [WARN A2] analytical CP: {exc}")

    try:
        result_fd = critical_point_binary(
            dbf,
            comps,
            phase,
            (400.0, 650.0),
            dep_component="AL",
            mode="fd",
            full_output=True,
        )
        if result_fd is not None:
            cp_fd = result_fd[:2]
            cp_data.update(
                {
                    "x_c_fd": result_fd[0],
                    "T_c_fd": result_fd[1],
                    "G2_fd": result_fd[2] if len(result_fd) > 2 else np.nan,
                    "G3_fd": result_fd[3] if len(result_fd) > 3 else np.nan,
                }
            )
    except Exception as exc:
        print(f"  [WARN A2] FD CP: {exc}")

    # Build figure
    fig, ax = plt.subplots(figsize=(7, 6))

    valid_l = np.isfinite(t_left)
    valid_r = np.isfinite(t_right)

    if valid_l.sum() >= 2 and valid_r.sum() >= 2:
        # Interpolate both spinodal arms onto a common T grid so the fill is
        # temperature-aligned (not paired by array position).
        T_sp_min = max(np.nanmin(t_left[valid_l]), np.nanmin(t_right[valid_r]))
        T_sp_max = min(np.nanmax(t_left[valid_l]), np.nanmax(t_right[valid_r]))
        if T_sp_max > T_sp_min:
            T_common = np.linspace(T_sp_min, T_sp_max, 400)
            sort_l = np.argsort(t_left[valid_l])
            x_at_T_left = np.interp(T_common, t_left[valid_l][sort_l], x_left[valid_l][sort_l], left=np.nan, right=np.nan)
            sort_r = np.argsort(t_right[valid_r])
            x_at_T_right = np.interp(T_common, t_right[valid_r][sort_r], x_right[valid_r][sort_r], left=np.nan, right=np.nan)
            both_valid = np.isfinite(x_at_T_left) & np.isfinite(x_at_T_right)
            if both_valid.sum() >= 2:
                ax.fill_betweenx(
                    T_common[both_valid],
                    x_at_T_left[both_valid],
                    x_at_T_right[both_valid],
                    alpha=0.12,
                    color=_color_spinodal,
                    label="_nolegend_",
                )

    if valid_l.sum() >= 2:
        ax.plot(x_left[valid_l], t_left[valid_l], "-", color=_color_spinodal, lw=2.0, label="Spinodal (G''=0)")
    if valid_r.sum() >= 2:
        ax.plot(x_right[valid_r], t_right[valid_r], "-", color=_color_spinodal, lw=2.0, label="_nolegend_")

    if len(t_bino) > 0:
        ax.plot(x_alpha, t_bino, "-o", color=_color_binodal, lw=2.0, ms=4, label="Binodal (Zn-poor)")
        ax.plot(x_beta, t_bino, "-s", color=_color_binodal, lw=2.0, ms=4, label="Binodal (Zn-rich)", markerfacecolor="none")

        # Sort binodal once for np.interp (requires monotone x)
        bino_sort = np.argsort(t_bino)
        t_bino_s = t_bino[bino_sort]
        x_alpha_s = x_alpha[bino_sort]
        x_beta_s = x_beta[bino_sort]

        # Fill metastable regions: interpolate everything onto a common T grid
        # to avoid searchsorted-on-x indexing bugs.
        if valid_l.sum() >= 2:
            T_meta_min = max(t_bino_s.min(), np.nanmin(t_left[valid_l]))
            T_meta_max = min(t_bino_s.max(), np.nanmax(t_left[valid_l]))
            if T_meta_max > T_meta_min:
                T_meta = np.linspace(T_meta_min, T_meta_max, 400)
                x_bino_alpha_at_T = np.interp(T_meta, t_bino_s, x_alpha_s, left=np.nan, right=np.nan)
                sort_sp_l = np.argsort(t_left[valid_l])
                x_sp_left_at_T = np.interp(
                    T_meta, t_left[valid_l][sort_sp_l], x_left[valid_l][sort_sp_l], left=np.nan, right=np.nan
                )
                meta_mask_l = np.isfinite(x_bino_alpha_at_T) & np.isfinite(x_sp_left_at_T)
                if meta_mask_l.sum() >= 2:
                    ax.fill_betweenx(
                        T_meta[meta_mask_l],
                        x_bino_alpha_at_T[meta_mask_l],
                        x_sp_left_at_T[meta_mask_l],
                        alpha=0.08,
                        color="#f0a500",
                    )

        if valid_r.sum() >= 2:
            T_meta_min_r = max(t_bino_s.min(), np.nanmin(t_right[valid_r]))
            T_meta_max_r = min(t_bino_s.max(), np.nanmax(t_right[valid_r]))
            if T_meta_max_r > T_meta_min_r:
                T_meta_r = np.linspace(T_meta_min_r, T_meta_max_r, 400)
                x_bino_beta_at_T = np.interp(T_meta_r, t_bino_s, x_beta_s, left=np.nan, right=np.nan)
                sort_sp_r = np.argsort(t_right[valid_r])
                x_sp_right_at_T = np.interp(
                    T_meta_r, t_right[valid_r][sort_sp_r], x_right[valid_r][sort_sp_r], left=np.nan, right=np.nan
                )
                meta_mask_r = np.isfinite(x_bino_beta_at_T) & np.isfinite(x_sp_right_at_T)
                if meta_mask_r.sum() >= 2:
                    ax.fill_betweenx(
                        T_meta_r[meta_mask_r],
                        x_sp_right_at_T[meta_mask_r],
                        x_bino_beta_at_T[meta_mask_r],
                        alpha=0.08,
                        color="#f0a500",
                    )

    if cp_analytical is not None:
        ax.plot(
            cp_analytical[0],
            cp_analytical[1],
            "*",
            ms=14,
            color=_color_analytical,
            zorder=5,
            label=f"CP analytical: x={cp_analytical[0]:.4f}, T={cp_analytical[1]:.1f} K",
        )
    if cp_fd is not None:
        ax.plot(
            cp_fd[0],
            cp_fd[1],
            "D",
            ms=8,
            markerfacecolor="none",
            color=_color_fd,
            linewidth=1.5,
            zorder=5,
            label=f"CP FD: x={cp_fd[0]:.4f}, T={cp_fd[1]:.1f} K",
        )

    ax.set_xlim(0.0, 0.8)
    ax.set_ylim(290, 720)
    _style_ax(ax, r"$x_{\mathrm{Zn}}$", "Temperature (K)", "Al-Zn FCC₁ Miscibility Gap (Mey 1993)")
    ax.legend(fontsize=_legend_size, loc="upper right")
    ax.text(0.03, 0.03, "Mey 1993 (AlZn-93Mey-LB.tdb)", transform=ax.transAxes, fontsize=8, color="grey", style="italic")
    fig.tight_layout()
    _save(fig, "A2_AlZn_spinodal_binodal")
    plt.close(fig)

    # Export CSV
    csv_rows: list[dict] = []
    for x, t in zip(x_left[valid_l], t_left[valid_l], strict=True):
        csv_rows.append({"curve_type": "spinodal_left", "x_Zn": x, "T_K": t})
    for x, t in zip(x_right[valid_r], t_right[valid_r], strict=True):
        csv_rows.append({"curve_type": "spinodal_right", "x_Zn": x, "T_K": t})
    for t, xa, xb in zip(t_bino, x_alpha, x_beta, strict=True):
        csv_rows.append({"curve_type": "binodal_alpha", "x_Zn": xa, "T_K": t})
        csv_rows.append({"curve_type": "binodal_beta", "x_Zn": xb, "T_K": t})
    if cp_analytical is not None:
        csv_rows.append({"curve_type": "cp_analytical", "x_Zn": cp_analytical[0], "T_K": cp_analytical[1]})
    if cp_fd is not None:
        csv_rows.append({"curve_type": "cp_fd", "x_Zn": cp_fd[0], "T_K": cp_fd[1]})
    _write_csv(
        _data_dir / "A2_spinodal_binodal_data.csv",
        ["curve_type", "x_Zn", "T_K"],
        csv_rows,
    )
    print(f"  saved A2_spinodal_binodal_data.csv ({len(csv_rows)} rows)")
    return cp_data


# ── Figure A3: Co-Cu metastable FCC spinodal ─────────────────────────────────


def fig_a3_cocu_spinodal() -> dict:
    """Plot Co-Cu metastable FCC_A1 spinodal curve.

    Uses contour extraction from a pre-computed 2D Hessian eigenvalue grid
    (A3_diagnostic_hessian.csv) to capture both branches of the spinodal
    near the magnetic anomaly at x_Cu≈0.16 (TC_alloy≈1173 K ≈ T_spinodal).

    Physical note: at x_Cu=0.16, the alloy Curie temperature (TC_alloy ≈
    0.84 × 1396 K ≈ 1173 K) coincides with the spinodal temperature. The
    Inden-Hillert-Jarl (IHJ) magnetic Gibbs energy term is non-analytic at
    TC_alloy, producing three λ₁=0 crossings at this composition:
      1. T≈976 K — genuine spinodal boundary (λ₁ transitions −→+)
      2. T≈1125 K — IHJ discontinuity (λ₁ dips −, within 50 K of TC_alloy)
      3. T≈1175 K — IHJ recovery (λ₁ returns +; jump >20 000 J/mol)
    Crossings 2 and 3 coincide with TC_alloy≈1173 K and arise from the
    non-analytic IHJ term, not from a genuine spinodal instability.

    Returns:
        dict with critical point data.
    """
    from pycalphad import Database

    from spinodal.boundary_detection import spinodal_temperature_binary
    from spinodal.third_order import critical_point_binary

    tdb_path = _tdb_cache / "CoCu-00Kub-LB.tdb"
    if not tdb_path.exists():
        print("  [SKIP A3] CoCu TDB not found")
        return {}

    # ── Load pre-computed 2D Hessian grid (from diag_cocu_a3.py) ──────────────
    diag_csv = _data_dir / "A3_diagnostic_hessian.csv"
    spinodal_loci: list[tuple[np.ndarray, np.ndarray]] = []  # (x_arr, T_arr) per branch

    if diag_csv.exists():
        print("  Using contour-based spinodal from A3_diagnostic_hessian.csv …")
        raw = np.genfromtxt(diag_csv, delimiter=",", skip_header=1)
        x_uniq = np.unique(raw[:, 0])
        T_uniq = np.unique(raw[:, 1])
        grid_l1 = np.full((len(x_uniq), len(T_uniq)), np.nan)
        for row in raw:
            ix = np.searchsorted(x_uniq, row[0])
            iT = np.searchsorted(T_uniq, row[1])
            if row[3] > 0:  # converged flag
                grid_l1[ix, iT] = row[2]

        # Extract λ₁=0 contour for x_Cu ≤ 0.40 (diagnostic range)
        try:
            import matplotlib

            matplotlib.use("Agg")
            XX, YY = np.meshgrid(T_uniq, x_uniq)
            fig_tmp, ax_tmp = plt.subplots()
            cs = ax_tmp.contour(XX, YY, grid_l1, levels=[0.0])
            for path in cs.allsegs[0]:
                if len(path) > 3:
                    T_locus = path[:, 0]
                    x_locus = path[:, 1]
                    spinodal_loci.append((x_locus, T_locus))
            plt.close(fig_tmp)
            print(f"  Contour extraction: {len(spinodal_loci)} branch(es) found in diagnostic range x_Cu ≤ 0.40")
        except Exception as exc:
            print(f"  [WARN A3] contour extraction failed: {exc}")
            spinodal_loci = []

    # ── Full-range spinodal via root-finding (x_Cu 0.03–0.97) ─────────────────
    dbf = Database(str(tdb_path))
    comps = ["CO", "CU", "VA"]
    phase = "FCC_A1"
    p = 101_325.0

    x_arr = np.linspace(0.03, 0.97, 50)
    t_sp_raw = []
    for x in x_arr:
        try:
            t = spinodal_temperature_binary(
                dbf,
                comps,
                phase,
                x,
                "CU",
                p,
                300.0,
                2300.0,
                dep_component="CO",
            )
            t_sp_raw.append(t if t is not None else np.nan)
        except Exception:
            t_sp_raw.append(np.nan)
    t_sp = np.array(t_sp_raw)

    # Critical point (analytical)
    cp_data: dict = {}
    cp_analytical = None
    try:
        result = critical_point_binary(
            dbf,
            comps,
            phase,
            (1800.0, 2300.0),
            dep_component="CO",
            mode="analytical",
            full_output=True,
        )
        if result is not None:
            cp_analytical = result[:2]
            cp_data = {
                "x_c_analytical": result[0],
                "T_c_analytical": result[1],
                "G2_analytical": result[2] if len(result) > 2 else np.nan,
                "G3_analytical": result[3] if len(result) > 3 else np.nan,
            }
    except Exception as exc:
        print(f"  [WARN A3] analytical CP: {exc}")

    try:
        result_fd = critical_point_binary(
            dbf,
            comps,
            phase,
            (1800.0, 2300.0),
            dep_component="CO",
            mode="fd",
            full_output=True,
        )
        if result_fd is not None:
            cp_data["x_c_fd"] = result_fd[0]
            cp_data["T_c_fd"] = result_fd[1]
            cp_data["G2_fd"] = result_fd[2] if len(result_fd) > 2 else np.nan
            cp_data["G3_fd"] = result_fd[3] if len(result_fd) > 3 else np.nan
    except Exception as exc:
        print(f"  [WARN A3] FD CP: {exc}")

    fig, ax = plt.subplots(figsize=(7, 5))

    # Plot full-range root-finding curve (x_Cu > 0.40 portion — well-behaved)
    valid = np.isfinite(t_sp)
    high_cu = valid & (x_arr > 0.40)
    if high_cu.sum() > 2:
        ax.plot(x_arr[high_cu], t_sp[high_cu], "-", color=_color_spinodal, lw=2.0, label="Spinodal (G''=0, root-finding)")

    # Plot contour-based locus for x_Cu ≤ 0.40 (captures magnetic fold)
    if spinodal_loci:
        for b_idx, (x_locus, T_locus) in enumerate(spinodal_loci):
            label = "Spinodal (G''=0, contour)" if b_idx == 0 else "_nolegend_"
            ax.plot(x_locus, T_locus, "--", color=_color_spinodal, lw=2.0, label=label)
        # Annotate the magnetic fold
        ax.annotate(
            "Magnetic fold\n"
            r"TC$_\mathrm{alloy}$≈1173 K at $x_\mathrm{Cu}$=0.16",
            xy=(0.16, 1050),
            xytext=(0.08, 700),
            fontsize=7.5,
            color="#6a0dad",
            arrowprops={"arrowstyle": "->", "color": "#6a0dad", "lw": 0.8},
        )
    else:
        # Fallback: use root-finding for all x, with low-x portion labelled as uncertain
        low_cu = valid & (x_arr <= 0.40)
        if low_cu.sum() > 2:
            ax.plot(
                x_arr[low_cu],
                t_sp[low_cu],
                ":",
                color=_color_spinodal,
                lw=1.5,
                label="Spinodal (G''=0, single branch — fold region)",
            )

    # Magnetic Curie line (linear approximation)
    x_co_arr = np.linspace(0.0, 0.5, 100)
    TC_arr = (1.0 - x_co_arr) * 1396.0
    ax.plot(x_co_arr, TC_arr, "g--", lw=1.0, alpha=0.6, label=r"TC$_\mathrm{alloy}$ ≈ $x_\mathrm{Co}$×1396 K")

    if cp_analytical is not None:
        ax.plot(
            cp_analytical[0],
            cp_analytical[1],
            "*",
            ms=14,
            color=_color_analytical,
            zorder=5,
            label=f"CP analytical: x={cp_analytical[0]:.4f}, T={cp_analytical[1]:.0f} K",
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(200, 2400)
    _style_ax(ax, r"$x_{\mathrm{Cu}}$", "Temperature (K)", "Co-Cu Metastable FCC Spinodal")
    ax.text(0.5, 0.15, "Spinodal\n(unstable)", ha="center", transform=ax.transAxes, fontsize=9, color=_color_spinodal, alpha=0.7)
    ax.legend(fontsize=_legend_size - 1, loc="upper right")
    ax.text(
        0.03,
        0.96,
        "Metastable FCC spinodal (below liquidus)",
        transform=ax.transAxes,
        fontsize=8.5,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "lightyellow", "alpha": 0.8},
    )
    ax.text(
        0.03, 0.03, "Kubista & Vrestal 2000 (CoCu-00Kub-LB.tdb)", transform=ax.transAxes, fontsize=8, color="grey", style="italic"
    )
    fig.tight_layout()
    _save(fig, "A3_CoCu_FCC_spinodal")
    plt.close(fig)

    # Export CSV: include all contour-extracted points + root-finding (high x)
    csv_rows = []
    for x_locus, T_locus in spinodal_loci:
        for x, T in zip(x_locus, T_locus):
            csv_rows.append({"x_Cu": float(x), "T_spinodal_K": float(T)})
    # Add high-x root-finding data not covered by diagnostic range
    for x, T in zip(x_arr[valid], t_sp[valid]):
        if x > 0.401:
            csv_rows.append({"x_Cu": float(x), "T_spinodal_K": float(T)})
    # Fallback if no contour data
    if not spinodal_loci:
        csv_rows = [{"x_Cu": float(x), "T_spinodal_K": float(t)} for x, t in zip(x_arr[valid], t_sp[valid], strict=True)]
    _write_csv(_data_dir / "A3_cocu_spinodal_data.csv", ["x_Cu", "T_spinodal_K"], csv_rows)
    print(f"  saved A3_cocu_spinodal_data.csv ({len(csv_rows)} rows)")
    return cp_data


# ── Figure A4: G''' third-order contribution ──────────────────────────────────


def _compute_g3_scan(
    dbf,
    comps: list[str],
    phase: str,
    t: float,
    x_arr: np.ndarray,
    comp_name: str,
    dep: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute directional G''' and min G'' eigenvalue along composition scan.

    Args:
        dbf: Loaded pycalphad Database.
        comps: Component list.
        phase: Phase name.
        t: Temperature in K.
        x_arr: Composition values for the independent component.
        comp_name: Independent component name (pycalphad format, e.g. "ZN").
        dep: Dependent component name.

    Returns:
        Tuple (G2_min_eig, G3_directional) arrays, NaN where computation fails.
    """
    import pycalphad.variables as pv

    from spinodal._exceptions import EquilibriumConvergenceError, SpinodallHessianError
    from spinodal.hessian import chemical_hessian
    from spinodal.third_order import (
        chemical_hessian_derivative_analytical,
        directional_third_derivative,
        gauge_invariant_eig,
    )

    p = 101_325.0
    g2_arr = np.full(len(x_arr), np.nan)
    g3_arr = np.full(len(x_arr), np.nan)

    for i, x in enumerate(x_arr):
        conds = {pv.T: t, pv.P: p, pv.X(comp_name): float(x)}
        try:
            h, _, _ = chemical_hessian(dbf, comps, phase, conds, dep_component=dep)
            evals, evecs = gauge_invariant_eig(h)
            g2_arr[i] = float(evals[0])
            c, _, _ = chemical_hessian_derivative_analytical(dbf, comps, phase, conds, dep_component=dep)
            v_min = evecs[:, 0]
            g3_arr[i] = directional_third_derivative(c, v_min)
        except (EquilibriumConvergenceError, SpinodallHessianError, Exception):
            pass

    return g2_arr, g3_arr


def fig_a4_g3_contribution() -> None:
    """Plot analytical G''' third-order contribution for Al-Zn and Co-Cu.

    Two-panel figure: left = Al-Zn at T=600 K, right = Co-Cu at T=2000 K.
    Shows directional G'''[v,v,v] and min Hessian eigenvalue vs composition.
    """
    from pycalphad import Database

    systems = [
        {
            "tdb": _tdb_cache / "AlZn-93Mey-LB.tdb",
            "comps": ["AL", "ZN", "VA"],
            "dep": "AL",
            "comp_name": "ZN",
            "xlabel": r"$x_{\mathrm{Zn}}$",
            "t": 600.0,
            "t_c": 625.7,
            "title": "Al-Zn (T = 600 K, below T$_c$=625.7 K)",
            "x_range": (0.05, 0.75),
            "n_pts": 40,
            "cite": "Mey 1993",
        },
        {
            "tdb": _tdb_cache / "CoCu-00Kub-LB.tdb",
            "comps": ["CO", "CU", "VA"],
            "dep": "CO",
            "comp_name": "CU",
            "xlabel": r"$x_{\mathrm{Cu}}$",
            "t": 2000.0,
            "t_c": 2163.5,
            "title": "Co-Cu (T = 2000 K, below T$_c$≈2163 K)",
            "x_range": (0.05, 0.95),
            "n_pts": 40,
            "cite": "Kubista & Vrestal 2000",
        },
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    csv_rows: list[dict] = []

    for ax, sysdef in zip(axes, systems, strict=True):
        if not sysdef["tdb"].exists():
            ax.text(0.5, 0.5, f"TDB not found:\n{sysdef['tdb'].name}", ha="center", va="center", transform=ax.transAxes)
            continue

        dbf = Database(str(sysdef["tdb"]))
        x_arr = np.linspace(sysdef["x_range"][0], sysdef["x_range"][1], sysdef["n_pts"])
        g2, g3 = _compute_g3_scan(
            dbf,
            sysdef["comps"],
            "FCC_A1",
            sysdef["t"],
            x_arr,
            sysdef["comp_name"],
            sysdef["dep"],
        )

        for xi, g2i, g3i in zip(x_arr, g2, g3, strict=True):
            csv_rows.append(
                {
                    "system": sysdef["cite"],
                    "T_K": sysdef["t"],
                    "x": xi,
                    "G2_min_eig_J_mol": g2i,
                    "G3_directional_J_mol": g3i,
                }
            )

        valid = np.isfinite(g2) & np.isfinite(g3)
        if valid.sum() < 3:
            ax.text(0.5, 0.5, "Insufficient data", ha="center", va="center", transform=ax.transAxes)
            continue

        ax2 = ax.twinx()
        ax.plot(x_arr[valid], g2[valid] / 1000.0, "-", color=_color_binodal, lw=2.0, label="G'' min eigenvalue")
        ax.axhline(0, color=_color_binodal, lw=0.8, ls="--", alpha=0.5)
        ax.set_ylabel(r"Min eigenvalue of $\mathbf{G}''$ (kJ mol$^{-1}$)", fontsize=_label_size, color=_color_binodal)
        ax.tick_params(axis="y", colors=_color_binodal, labelsize=_tick_size)

        ax2.plot(
            x_arr[valid], g3[valid] / 1e6, "-", color=_color_spinodal, lw=2.0, label=r"$G'''[\mathbf{v},\mathbf{v},\mathbf{v}]$"
        )
        ax2.axhline(0, color=_color_spinodal, lw=0.8, ls=":", alpha=0.5)
        ax2.set_ylabel(r"Directional $G'''$ (MJ mol$^{-1}$)", fontsize=_label_size, color=_color_spinodal)
        ax2.tick_params(axis="y", colors=_color_spinodal, labelsize=_tick_size)

        g3_v = g3[valid]
        x_v = x_arr[valid]
        sign3 = np.sign(g3_v)
        crossings = np.where(np.diff(sign3) != 0)[0]
        for cidx in crossings:
            x_cross = 0.5 * (x_v[cidx] + x_v[cidx + 1])
            ax2.axvline(x_cross, color=_color_spinodal, lw=0.8, ls=":", alpha=0.6)
            ax2.text(x_cross + 0.01, ax2.get_ylim()[1] * 0.85, "G'''=0\n(≠ CP)", fontsize=7, color=_color_spinodal, va="top")

        ax.text(
            0.03,
            0.08,
            "G'''=0 at T < T$_c$ is NOT a critical point\n(critical point requires G''=0 AND G'''=0 simultaneously)",
            transform=ax.transAxes,
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fff3cd", "alpha": 0.9},
        )

        ax.set_xlabel(sysdef["xlabel"], fontsize=_label_size)
        ax.set_title(sysdef["title"], fontsize=_label_size, pad=4)
        ax.spines["top"].set_visible(False)
        ax.tick_params(axis="x", labelsize=_tick_size)

        lines1, lbs1 = ax.get_legend_handles_labels()
        lines2, lbs2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, lbs1 + lbs2, fontsize=_legend_size, loc="upper right")
        ax.text(0.03, 0.96, sysdef["cite"], transform=ax.transAxes, fontsize=8, color="grey", style="italic", va="top")

    fig.suptitle("Analytical Third-Order Contribution to Spinodal Instability", fontsize=12, y=1.01)
    fig.tight_layout()
    _save(fig, "A4_binary_G3_comparison")
    plt.close(fig)

    _write_csv(
        _data_dir / "A4_G3_data.csv",
        ["system", "T_K", "x", "G2_min_eig_J_mol", "G3_directional_J_mol"],
        csv_rows,
    )
    print(f"  saved A4_G3_data.csv ({len(csv_rows)} rows)")


# ── Figure A5: Analytical vs FD critical point accuracy ──────────────────────


def _load_cp_modes_csv() -> dict[str, dict]:
    """Load critical point mode comparison data from pre-computed CSV.

    The CSV at validation_results/AlZn_critical_point_modes.csv has
    2 comment lines (starting with #) followed by a header row.

    Returns:
        dict keyed by mode name ("fd", "analytical"), each containing
        float values for x_c, T_c_K, G2_residual_J_mol, G3_residual_J_mol.
    """
    csv_path = _val_dir / "AlZn_critical_point_modes.csv"
    if not csv_path.exists():
        print(f"  [WARN A5] CSV not found: {csv_path}")
        return {}

    modes_data: dict[str, dict] = {}
    with csv_path.open() as fh:
        reader = csv.reader(fh)
        headers: list[str] | None = None
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if headers is None:
                headers = [h.strip() for h in row]
                continue
            if len(row) < len(headers):
                continue
            d = dict(zip(headers, row, strict=False))
            mode = d.get("mode", "").strip()
            if not mode:
                continue
            vals: dict[str, float] = {}
            for k, vraw in d.items():
                if k == "mode":
                    continue
                vstr = vraw.strip()
                if vstr.lower() in ("", "nan", "none"):
                    vals[k] = float("nan")
                else:
                    try:
                        vals[k] = float(vstr)
                    except ValueError:
                        vals[k] = float("nan")
            modes_data[mode] = vals

    return modes_data


def fig_a5_cp_methods() -> dict:
    """Compare analytical vs FD critical point detection accuracy for Al-Zn.

    Loads pre-computed data from AlZn_critical_point_modes.csv. If the
    file is absent, falls back to live computation.

    Returns:
        dict with comparison data keyed by method.
    """
    modes_data = _load_cp_modes_csv()

    if not modes_data:
        print("  [INFO A5] CSV missing; running live compare_critical_point_modes")
        from pycalphad import Database

        from spinodal.third_order import compare_critical_point_modes

        tdb_path = _tdb_cache / "AlZn-93Mey-LB.tdb"
        if not tdb_path.exists():
            print("  [SKIP A5] AlZn TDB not found")
            return {}
        dbf = Database(str(tdb_path))
        try:
            modes_data = compare_critical_point_modes(
                dbf,
                ["AL", "ZN", "VA"],
                "FCC_A1",
                (400.0, 650.0),
                dep_component="AL",
            )
        except Exception as exc:
            print(f"  [WARN A5] compare_critical_point_modes: {exc}")
            return {}

    fig, (ax_map, ax_res) = plt.subplots(1, 2, figsize=(11, 5))

    method_styles: dict[str, dict] = {
        "analytical": {"color": _color_analytical, "marker": "*", "ms": 14, "label": "Analytical (Jansson)"},
        "fd": {"color": _color_fd, "marker": "D", "ms": 8, "label": "Finite Difference"},
    }

    for method, style in method_styles.items():
        d = modes_data.get(method, {})
        x_c = d.get("x_c", float("nan"))
        t_c = d.get("T_c_K", float("nan"))
        if not (np.isfinite(x_c) and np.isfinite(t_c)):
            continue
        ax_map.plot(
            x_c,
            t_c,
            marker=style["marker"],
            ms=style["ms"],
            color=style["color"],
            label=style["label"],
            markerfacecolor=style["color"] if method == "analytical" else "none",
            linewidth=1.5,
            zorder=5,
        )
        ax_map.annotate(
            f"({x_c:.5f}, {t_c:.3f} K)",
            (x_c, t_c),
            textcoords="offset points",
            xytext=(10, 5 if method == "analytical" else -15),
            fontsize=8,
            color=style["color"],
        )

    _style_ax(ax_map, r"$x_c$ (Zn)", "T$_c$ (K)", "Critical Point Location")
    ax_map.legend(fontsize=_legend_size)
    ax_map.set_xlim(0.34, 0.36)
    ax_map.set_ylim(625.5, 626.0)

    # Residual bars: use correct CSV field names G2_residual_J_mol, G3_residual_J_mol
    methods = ["analytical", "fd"]
    labels = ["Analytical", "FD"]
    g2_res: list[float] = []
    g3_res: list[float] = []

    for method in methods:
        d = modes_data.get(method, {})
        g2 = abs(d.get("G2_residual_J_mol", float("nan")))
        g3 = abs(d.get("G3_residual_J_mol", float("nan")))
        g2_res.append(g2)
        g3_res.append(g3)

    x_pos = np.arange(len(methods))
    w = 0.35
    ax_res.bar(x_pos - w / 2, list(g2_res), w, label="|G''| at CP", color=_color_binodal, alpha=0.8)
    ax_res.bar(x_pos + w / 2, list(g3_res), w, label="|G'''| at CP", color=_color_spinodal, alpha=0.8)
    ax_res.set_yscale("log")
    ax_res.set_xticks(x_pos)
    ax_res.set_xticklabels(labels, fontsize=_label_size)
    _style_ax(ax_res, "Method", "|Residual| (J mol$^{-1}$)", "Critical Point Residuals")
    ax_res.legend(fontsize=_legend_size)

    for i, (g2, g3) in enumerate(zip(g2_res, g3_res, strict=True)):
        if np.isnan(g2):
            ax_res.text(i - w / 2, 1.0, "NaN", ha="center", va="bottom", fontsize=9, color=_color_fd, fontweight="bold")
        if np.isnan(g3):
            ax_res.text(
                i + w / 2,
                1.0,
                "NaN\n(FD diverges\nnear CP)",
                ha="center",
                va="bottom",
                fontsize=8,
                color=_color_fd,
                fontweight="bold",
            )

    ax_res.text(
        0.05,
        0.95,
        "FD G''' → NaN near CP\n(flat Hessian → FD diverges)\nAnalytical mode required",
        transform=ax_res.transAxes,
        fontsize=8,
        va="top",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#fff3cd", "alpha": 0.9},
    )

    fig.suptitle("Al-Zn Critical Point: Analytical vs Finite-Difference Method", fontsize=11, y=1.01)
    fig.tight_layout()
    _save(fig, "A5_critical_point_methods")
    plt.close(fig)

    # Copy CSV to presentation_data
    import shutil

    src = _val_dir / "AlZn_critical_point_modes.csv"
    dst = _data_dir / "A5_critical_point_comparison.csv"
    if src.exists():
        shutil.copy2(src, dst)
        print("  copied AlZn_critical_point_modes.csv → A5_critical_point_comparison.csv")

    return modes_data


# ── Helpers ───────────────────────────────────────────────────────────────────


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write a list of dicts to CSV.

    Args:
        path: Output file path.
        fieldnames: Column names in order.
        rows: List of row dicts.
    """
    with Path(path).open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ── Comparison table ──────────────────────────────────────────────────────────


def write_comparison_table(alzn_a2: dict, alzn_a5: dict, cocu_a3: dict) -> None:
    """Write binary system critical point comparison CSV.

    Args:
        alzn_a2: Al-Zn data from fig_a2.
        alzn_a5: Al-Zn method comparison data from fig_a5.
        cocu_a3: Co-Cu data from fig_a3.
    """

    def _fmt(v: object) -> str:
        if v is None:
            return "NaN"
        try:
            f = float(v)  # type: ignore[arg-type]
            return "NaN" if np.isnan(f) else f"{f:.6g}"
        except (TypeError, ValueError):
            return str(v)

    # Merge A2 and A5 Al-Zn data (A5 CSV takes precedence for residuals)
    alzn = dict(alzn_a2)
    for method in ("analytical", "fd"):
        d = alzn_a5.get(method, {})
        x_c = d.get("x_c", float("nan"))
        t_c = d.get("T_c_K", float("nan"))
        if np.isfinite(x_c):
            alzn[f"x_c_{method}"] = x_c
        if np.isfinite(t_c):
            alzn[f"T_c_{method}"] = t_c
        alzn[f"G2_{method}"] = d.get("G2_residual_J_mol", float("nan"))
        alzn[f"G3_{method}"] = d.get("G3_residual_J_mol", float("nan"))

    fieldnames = [
        "system",
        "TDB_file",
        "TDB_reference",
        "x_c_analytical",
        "T_c_analytical_K",
        "x_c_FD",
        "T_c_FD_K",
        "G2_residual_analytical",
        "G3_residual_analytical",
        "G2_residual_FD",
        "G3_residual_FD",
    ]
    rows = [
        {
            "system": "Al-Zn",
            "TDB_file": "AlZn-93Mey-LB.tdb",
            "TDB_reference": "S. an Mey, Z. Metallkd. 84 451 (1993)",
            "x_c_analytical": _fmt(alzn.get("x_c_analytical")),
            "T_c_analytical_K": _fmt(alzn.get("T_c_analytical")),
            "x_c_FD": _fmt(alzn.get("x_c_fd")),
            "T_c_FD_K": _fmt(alzn.get("T_c_fd")),
            "G2_residual_analytical": _fmt(alzn.get("G2_analytical")),
            "G3_residual_analytical": _fmt(alzn.get("G3_analytical")),
            "G2_residual_FD": _fmt(alzn.get("G2_fd")),
            "G3_residual_FD": _fmt(alzn.get("G3_fd")),
        },
        {
            "system": "Co-Cu",
            "TDB_file": "CoCu-00Kub-LB.tdb",
            "TDB_reference": "Kubista & Vrestal, J. Phase Equilib. 21 125 (2000)",
            "x_c_analytical": _fmt(cocu_a3.get("x_c_analytical")),
            "T_c_analytical_K": _fmt(cocu_a3.get("T_c_analytical")),
            "x_c_FD": _fmt(cocu_a3.get("x_c_fd")),
            "T_c_FD_K": _fmt(cocu_a3.get("T_c_fd")),
            "G2_residual_analytical": _fmt(cocu_a3.get("G2_analytical")),
            "G3_residual_analytical": _fmt(cocu_a3.get("G3_analytical")),
            "G2_residual_FD": _fmt(cocu_a3.get("G2_fd")),
            "G3_residual_FD": _fmt(cocu_a3.get("G3_fd")),
        },
    ]
    _write_csv(_data_dir / "binary_comparison_table.csv", fieldnames, rows)
    print("  saved binary_comparison_table.csv")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """Run all figure generation steps in sequence."""
    print("=== Generating presentation figures (binary) ===\n")

    print("Figure A1: Al-Zn Gibbs mixing energy …")
    _ = fig_a1_gibbs_energy()

    print("Figure A2: Al-Zn spinodal + binodal + critical points …")
    alzn_a2 = fig_a2_alzn_phase_diagram()

    print("Figure A3: Co-Cu metastable FCC spinodal …")
    cocu_a3 = fig_a3_cocu_spinodal()

    print("Figure A4: G''' analytical third-order contribution …")
    fig_a4_g3_contribution()

    print("Figure A5: Analytical vs FD critical point accuracy …")
    alzn_a5 = fig_a5_cp_methods()

    print("Writing comparison table …")
    write_comparison_table(alzn_a2, alzn_a5, cocu_a3)

    print(f"\nAll outputs in:\n  {_fig_dir}\n  {_data_dir}")
    print("\n=== Critical point summary ===")
    for key, val in sorted(alzn_a2.items()):
        print(f"  Al-Zn {key}: {val}")
    for key, val in sorted(cocu_a3.items()):
        print(f"  Co-Cu {key}: {val}")


if __name__ == "__main__":
    main()
