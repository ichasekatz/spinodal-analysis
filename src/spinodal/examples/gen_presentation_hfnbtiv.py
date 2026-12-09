"""Hf-Nb-Ti-V presentation figures for research meeting.

Generates three publication-quality figures using the ORCHID merged BCC_A2
assessment (HfNbTiV_merged.tdb), which combines six independently published
binary assessments.

**Important:** This database is NOT the ORB v2 PhaseForge database used in
Kunselman (2026) / arXiv:2607.20077. The numerical results will differ from
that paper. These figures demonstrate the spinodal analysis methodology on an
independently assessed thermodynamic database for the same quaternary system.

Figures produced:
    B1 — Affine-projection chemical and coherent stability maps at 600, 800,
         1000 K (6-panel analog to Kunselman 2026 Fig. 3).
    B2 — Gauge-invariant eigenvalues vs. temperature for three compositions
         (4-panel analog to Kunselman 2026 Fig. 4).
    B3 — Analytical G''' directional derivative for equimolar composition
         (novel third-order contribution; not in original paper).

References:
    Ghosh (2002) CALPHAD 26 Hf-Nb; Bittermann (1997) CALPHAD 21 Hf-Ti;
    Servant (2005) CALPHAD 29 Hf-V; Zhang (2001) CALPHAD 25 Nb-Ti;
    Gao (2018) CALPHAD 61 Nb-V; Ghosh (2002) CALPHAD 26 Ti-V.
    Kunselman, C.J. et al. arXiv:2607.20077 (2026).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

# ── Path setup ────────────────────────────────────────────────────────────────
_here = Path(__file__).resolve().parent
_calphad_root = _here.parent.parent  # …/CALPHAD/pycalphad/
for _p in (_calphad_root,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from pycalphad import Database  # noqa: E402
from pycalphad import variables as v

from spinodal._exceptions import (  # noqa: E402
    EquilibriumConvergenceError,
    SpinodallHessianError,
)
from spinodal.coherent_spinodal import coherent_hessian  # noqa: E402
from spinodal.eigenanalysis import gauge_invariant_eig  # noqa: E402
from spinodal.hessian import chemical_hessian  # noqa: E402
from spinodal.third_order import (  # noqa: E402
    chemical_hessian_derivative_analytical,
    directional_third_derivative,
)

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
_tdb_path = _here / "_orchid_tdb_cache" / "HfNbTiV_merged.tdb"
_fig_dir = _here.parent / "figures" / "presentation"
_data_dir = _here.parent / "validation_results" / "presentation_data"

# ── System constants ───────────────────────────────────────────────────────────
_components = ["HF", "NB", "TI", "V", "VA"]
_phase = "BCC_A2"
_pressure = 101_325.0  # Pa
_elem_order = ["HF", "NB", "TI", "V"]

# ── Elastic model constants (Cahn 1962 isotropic approximation) ───────────────
_e_modulus = 100e9  # Pa — rough BCC MPEA estimate (Kunselman 2026, Ch. 6)
_poisson_ratio = 0.33  # dimensionless

# ── Avogadro constant ─────────────────────────────────────────────────────────
_avogadro = 6.02214076e23  # mol^-1

# ── Tandoc BCC nearest-neighbour bond lengths d_111^ij (Å) ───────────────────
# Rows/cols ordered HF, NB, TI, V. Source: Tandoc et al. (2023), Table 3.
_d111 = np.array(
    [
        [3.129, 3.038, 3.048, 2.906],
        [3.038, 2.942, 2.955, 2.820],
        [3.048, 2.955, 2.924, 2.796],
        [2.906, 2.820, 2.796, 2.636],
    ],
    dtype=float,
)

# ── Figure / color constants ──────────────────────────────────────────────────
_color_stable = "#1f4e79"  # dark blue — 0 negative eigenvalues
_color_1neg = "#9dc3e6"  # light blue — 1 negative eigenvalue
_color_2neg = "#c00000"  # dark red — 2 negative eigenvalues
_color_3neg = "#5b2c6f"  # dark purple — 3 negative eigenvalues (fully spinodal)
_db_note = (
    "Database: ORCHID merged assessment (Ghosh 2002, Bittermann 1997, "
    "Servant 2005, Zhang 2001, Gao 2018, Ghosh 2002 Ti-V)\n"
    "NOT equivalent to Kunselman (2026) ORB v2 PhaseForge database"
)

# ── Compositions for Fig B2 ───────────────────────────────────────────────────
_compositions_b2 = [
    {"label": "Hf25Nb25Ti25V25", "HF": 0.25, "NB": 0.25, "TI": 0.25, "V": 0.25},
    {"label": "Hf10Nb40Ti40V10", "HF": 0.10, "NB": 0.40, "TI": 0.40, "V": 0.10},
    {"label": "Hf60Nb10Ti10V20", "HF": 0.60, "NB": 0.10, "TI": 0.10, "V": 0.20},
]


# ── Lattice parameter helpers (Tandoc bond model) ─────────────────────────────


def _bcc_lattice_parameter(x: dict[str, float]) -> float:
    """Average BCC lattice parameter from Tandoc bond model.

    Args:
        x (dict[str, float]): Mole fractions for HF, NB, TI, V.

    Returns:
        float: Lattice parameter in metres.

    References:
        Tandoc et al. (2023), Eq. 6.13–6.14 in Kunselman (2026).
    """
    xi = np.array([x.get(e, 0.0) for e in _elem_order])
    d_bar = np.einsum("i,j,ij->", xi, xi, _d111)  # Å
    a_angstrom = 2.0 * d_bar / np.sqrt(3.0)
    return a_angstrom * 1e-10  # Å → m


def _molar_volume(a_m: float) -> float:
    """BCC molar volume from lattice parameter (2 atoms per unit cell).

    Args:
        a_m (float): Lattice parameter in metres.

    Returns:
        float: Molar volume in m³/mol.
    """
    return a_m**3 * _avogadro / 2.0


def _strain_coefficients(x: dict[str, float], dep: str = "V") -> dict[str, float]:
    """Linear strain coefficients eta_i = (1/a)(da/dx_i) via finite difference.

    Args:
        x (dict[str, float]): Mole fractions for all four components.
        dep (str): Dependent component (uppercase). Default "V".

    Returns:
        dict[str, float]: eta_i for each independent component.
    """
    dep_key = dep.upper()
    a_m = _bcc_lattice_parameter(x)
    fd_step = 1e-5  # composition finite-difference step
    eta: dict[str, float] = {}
    for elem in _elem_order:
        if elem == dep_key:
            continue
        x_p = dict(x)
        x_p[elem] = x_p.get(elem, 0.0) + fd_step
        x_p[dep_key] = x_p.get(dep_key, 0.0) - fd_step
        a_p = _bcc_lattice_parameter(x_p)
        eta[elem] = float((a_p - a_m) / (fd_step * a_m))
    return eta


# ── Core single-point computation ─────────────────────────────────────────────


class StabilityResult(NamedTuple):
    """Stability query result at one (composition, T) point."""

    n_chem_neg: int
    n_coh_neg: int
    lambda1_chem: float
    lambda2_chem: float
    lambda3_chem: float
    lambda1_coh: float


def compute_stability(
    dbf: Database,
    x_hf: float,
    x_nb: float,
    x_ti: float,
    temp: float,
) -> StabilityResult | None:
    """Chemical and coherent stability at one composition and temperature.

    Returns None on convergence failure (composition will be skipped).

    Args:
        dbf (Database): Loaded pycalphad Database.
        x_hf (float): Hf mole fraction.
        x_nb (float): Nb mole fraction.
        x_ti (float): Ti mole fraction.
        temp (float): Temperature in K.

    Returns:
        StabilityResult or None if convergence fails.
    """
    x_v = max(0.0, 1.0 - x_hf - x_nb - x_ti)
    full_x = {"HF": x_hf, "NB": x_nb, "TI": x_ti, "V": x_v}
    conds = {
        v.T: temp,
        v.P: _pressure,
        v.X("HF"): x_hf,
        v.X("NB"): x_nb,
        v.X("TI"): x_ti,
    }
    try:
        a_m = _bcc_lattice_parameter(full_x)
        v_m = _molar_volume(a_m)
        eta = _strain_coefficients(full_x, dep="V")
        H_chem, H_coh, _, _ = coherent_hessian(
            dbf,
            _components,
            _phase,
            conds,
            eta,
            _e_modulus,
            v_m,
            _poisson_ratio,
            dep_component="V",
        )
        evals_chem, evecs_chem = gauge_invariant_eig(H_chem)
        evals_coh, _ = gauge_invariant_eig(H_coh)
        n_chem = int(np.sum(evals_chem < 0.0))
        n_coh = int(np.sum(evals_coh < 0.0))
        l1_coh = float(evals_coh[0])
        l1_chem = float(evals_chem[0])
        l2_chem = float(evals_chem[1]) if len(evals_chem) > 1 else float("nan")
        l3_chem = float(evals_chem[2]) if len(evals_chem) > 2 else float("nan")
        return StabilityResult(n_chem, n_coh, l1_chem, l2_chem, l3_chem, l1_coh)
    except (EquilibriumConvergenceError, SpinodallHessianError, Exception):
        return None


# ── Figure B1: affine-projection stability maps ────────────────────────────────


def _build_full_simplex_grid(
    step: float = 0.05,
) -> list[tuple[float, float, float, float]]:
    """Enumerate all quaternary simplex compositions at given step size.

    Returns every (x_hf, x_nb, x_ti, x_v) with x_i ≥ step and Σ = 1.
    At step=0.05 this is C(23,3) = 1771 total, 969 with all x_i ≥ 0.05.

    Args:
        step (float): Composition step (5 at% default).

    Returns:
        list[tuple]: (x_hf, x_nb, x_ti, x_v) in units of mol fraction.
    """
    n = round(1.0 / step)
    grid = []
    for n_hf in range(n + 1):
        for n_nb in range(n + 1 - n_hf):
            for n_ti in range(n + 1 - n_hf - n_nb):
                n_v = n - n_hf - n_nb - n_ti
                xs = (n_hf * step, n_nb * step, n_ti * step, n_v * step)
                if min(xs) < step - 1e-10:
                    continue
                grid.append(xs)
    return grid


def _affine_project(x_hf: float, x_nb: float, x_ti: float, x_v: float) -> tuple[float, float]:
    """Linear affine projection of quaternary composition to 2D for display.

    Corner mapping: Hf→(0,0), Nb→(1,0), Ti→(0,1), V→(1,1).
    u = x_Nb + x_V;  v = x_Ti + x_V.

    This projection is non-injective: multiple simplex compositions can
    map to the same (u, v) point. It is used for display only; the
    full composition is stored separately for all thermodynamic calls.

    Args:
        x_hf: Hf mole fraction.
        x_nb: Nb mole fraction.
        x_ti: Ti mole fraction.
        x_v: V mole fraction.

    Returns:
        tuple[float, float]: (u, v) display coordinates in [0, 1].
    """
    return x_nb + x_v, x_ti + x_v


def compute_affine_grid(
    dbf: Database,
    temp: float,
    grid_step: float = 0.05,
    dilute_cutoff: float = 0.05,
) -> list[dict]:
    """Compute chemical and coherent stability over the full quaternary simplex.

    Samples the complete 5 at% composition simplex (not a bilinear 2D
    surface). The linear affine projection (u = x_Nb+x_V, v = x_Ti+x_V)
    is computed separately for scatter-plot display.

    Args:
        dbf (Database): Loaded pycalphad Database.
        temp (float): Temperature in K.
        grid_step (float): Step size in mol fraction. Default 0.05.
        dilute_cutoff (float): Skip if any component < this. Default 0.05.

    Returns:
        list[dict]: Each dict has keys u, v (affine projection display
            coordinates), x_hf, x_nb, x_ti, x_v, n_chem_neg, n_coh_neg.
    """
    results = []
    for x_hf, x_nb, x_ti, x_v in _build_full_simplex_grid(grid_step):
        if min(x_hf, x_nb, x_ti, x_v) < dilute_cutoff - 1e-10:
            continue
        sr = compute_stability(dbf, x_hf, x_nb, x_ti, temp)
        if sr is None:
            continue
        u_proj, v_proj = _affine_project(x_hf, x_nb, x_ti, x_v)
        results.append(
            {
                "u": u_proj,
                "v": v_proj,
                "x_hf": x_hf,
                "x_nb": x_nb,
                "x_ti": x_ti,
                "x_v": x_v,
                "n_chem_neg": sr.n_chem_neg,
                "n_coh_neg": sr.n_coh_neg,
                "lambda1_chem": sr.lambda1_chem,
                "lambda2_chem": sr.lambda2_chem,
                "lambda3_chem": sr.lambda3_chem,
                "lambda1_coh": sr.lambda1_coh,
            }
        )
    return results


def _n_neg_color(n: int) -> str:
    """Return scatter color for a given negative-eigenvalue count.

    Args:
        n (int): Number of negative eigenvalues (0, 1, 2, or 3).

    Returns:
        str: Hex color string.
    """
    if n == 0:
        return _color_stable
    if n == 1:
        return _color_1neg
    if n == 2:
        return _color_2neg
    return _color_3neg


def _aggregate_by_projection(
    data: list[dict],
    chem_key: str,
    bucket_size: float = 0.05,
) -> list[dict]:
    """Aggregate overlapping projected points by taking the worst-case n_neg.

    The affine projection (u, v) is non-injective: multiple simplex
    compositions can map to the same 2D display coordinate. This function
    groups by rounded (u, v) bucket and returns the composition with the
    maximum n_neg per bucket (most unstable). This avoids the last-plotted-
    wins problem where stable compositions silently hide unstable ones.

    Args:
        data (list[dict]): Output of compute_affine_grid. Each entry has keys
            u, v, n_chem_neg, n_coh_neg, plus composition floats.
        chem_key (str): "n_chem_neg" or "n_coh_neg" — which key to maximize.
        bucket_size (float): Rounding resolution for (u, v) bucketing.

    Returns:
        list[dict]: One representative dict per (u, v) bucket with the
            highest n_neg. All other fields come from that worst-case entry.
    """
    buckets: dict[tuple, dict] = {}
    for d in data:
        bu = round(d["u"] / bucket_size) * bucket_size
        bv = round(d["v"] / bucket_size) * bucket_size
        key = (bu, bv)
        if key not in buckets or d[chem_key] > buckets[key][chem_key]:
            buckets[key] = d
    return list(buckets.values())


def _plot_stability_panel(
    ax: plt.Axes,
    data: list[dict],
    chem_key: str,
    title: str,
) -> None:
    """Scatter-plot one stability map panel from grid data.

    Args:
        ax (plt.Axes): Axes to draw on.
        data (list[dict]): Output of compute_affine_grid.
        chem_key (str): "n_chem_neg" or "n_coh_neg".
        title (str): Panel title string.
    """
    if not data:
        ax.set_title(title)
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return

    # Aggregate overlapping projections: show worst-case (most unstable) per bucket
    agg = _aggregate_by_projection(data, chem_key, bucket_size=0.05)
    u_arr = np.array([d["u"] for d in agg])
    v_arr = np.array([d["v"] for d in agg])
    colors = [_n_neg_color(d[chem_key]) for d in agg]
    ax.scatter(u_arr, v_arr, c=colors, s=18, linewidths=0)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)
    # Corner labels
    offset = 0.07
    ax.text(-offset, -offset, "Hf", ha="center", va="center", fontsize=8, fontweight="bold", transform=ax.transData)
    ax.text(1.0 + offset, -offset, "Nb", ha="center", va="center", fontsize=8, fontweight="bold", transform=ax.transData)
    ax.text(-offset, 1.0 + offset, "Ti", ha="center", va="center", fontsize=8, fontweight="bold", transform=ax.transData)
    ax.text(1.0 + offset, 1.0 + offset, "V", ha="center", va="center", fontsize=8, fontweight="bold", transform=ax.transData)


def generate_b1_stability_maps(dbf: Database, out_stem: Path) -> None:
    """Generate and save Figure B1: affine-projection stability maps.

    Args:
        dbf (Database): Loaded pycalphad Database.
        out_stem (Path): Output path without extension.
    """
    temperatures = [600.0, 800.0, 1000.0]
    panel_labels = ["a", "c", "e", "b", "d", "f"]

    print("Computing affine grid data for B1 (this takes ~3–5 min)...")
    grid_data: dict[float, list] = {}
    for temp in temperatures:
        print(f"  T = {temp:.0f} K ...", flush=True)
        grid_data[temp] = compute_affine_grid(dbf, temp)
        n = len(grid_data[temp])
        total = len(_build_full_simplex_grid(0.05))
        print(f"    {n}/{total} points converged ({100 * n / max(1, total):.1f}%)")

    fig, axes = plt.subplots(3, 2, figsize=(7.5, 10.5), dpi=300)
    fig.suptitle(
        "Hf–Nb–Ti–V BCC Spinodal Stability Maps\n(ORCHID merged assessment — not ORB v2 PhaseForge)",
        fontsize=10,
        y=0.995,
    )

    panel_titles = [
        f"(a) Chemical {temperatures[0]:.0f} K",
        f"(c) Chemical {temperatures[1]:.0f} K",
        f"(e) Chemical {temperatures[2]:.0f} K",
        f"(b) Coherent {temperatures[0]:.0f} K",
        f"(d) Coherent {temperatures[1]:.0f} K",
        f"(f) Coherent {temperatures[2]:.0f} K",
    ]

    for row, temp in enumerate(temperatures):
        data = grid_data[temp]
        _plot_stability_panel(axes[row, 0], data, "n_chem_neg", panel_titles[row])
        _plot_stability_panel(axes[row, 1], data, "n_coh_neg", panel_titles[row + 3])

    # Legend
    legend_handles = [
        mpatches.Patch(color=_color_stable, label="Stable (0 neg. eigenvalues)"),
        mpatches.Patch(color=_color_1neg, label="1 neg. eigenvalue"),
        mpatches.Patch(color=_color_2neg, label="2 neg. eigenvalues"),
        mpatches.Patch(color=_color_3neg, label="3 neg. eigenvalues (fully unstable)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, 0.01))

    fig.text(
        0.5,
        0.005,
        _db_note,
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#555555",
        style="italic",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#f8f8f8", "ec": "none"},
    )

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png/pdf")

    # Save comprehensive B1 CSV with all eigenvalues per composition per temperature
    csv_path = _data_dir / "B1_stability_map_data.csv"
    _data_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "T_K,x_hf,x_nb,x_ti,x_v,n_chem_neg,n_coh_neg,"
        "lambda1_chem_J_mol,lambda2_chem_J_mol,lambda3_chem_J_mol,"
        "lambda1_coh_J_mol,u_proj,v_proj,converged"
    )
    rows = [header]
    for temp in temperatures:
        for d in grid_data[temp]:
            rows.append(
                f"{temp:.1f},{d['x_hf']:.4f},{d['x_nb']:.4f},"
                f"{d['x_ti']:.4f},{d['x_v']:.4f},"
                f"{d['n_chem_neg']},{d['n_coh_neg']},"
                f"{d['lambda1_chem']:.6g},{d['lambda2_chem']:.6g},"
                f"{d['lambda3_chem']:.6g},{d['lambda1_coh']:.6g},"
                f"{d['u']:.4f},{d['v']:.4f},1"
            )
    with csv_path.open("w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"  Saved B1_stability_map_data.csv ({len(rows) - 1} data rows)")


# ── Figure B2: eigenvalues vs temperature ─────────────────────────────────────


def compute_eigenvalues_vs_T(
    dbf: Database,
    x_comp: dict[str, float],
    t_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute gauge-invariant eigenvalues vs. temperature at fixed composition.

    Args:
        dbf (Database): Loaded pycalphad Database.
        x_comp (dict[str, float]): Mole fractions {"HF":…, "NB":…, "TI":…, "V":…}.
        t_arr (np.ndarray): Temperature values in K.

    Returns:
        dict with arrays:
            lambda1_chem, lambda2_chem — chemical eigenvalues (J/mol),
            lambda1_coh — coherent λ₁ (J/mol),
            evec0_hf, evec0_nb, evec0_ti — eigenvector components of v_min,
            T — temperature array (filtered to converged points only).
    """
    l1_chem_list, l2_chem_list, l1_coh_list = [], [], []
    evec0_hf_list, evec0_nb_list, evec0_ti_list = [], [], []
    t_ok = []
    v_prev_b2 = None  # eigenvector orientation tracking

    x_hf = x_comp["HF"]
    x_nb = x_comp["NB"]
    x_ti = x_comp["TI"]
    for temp in t_arr:
        sr = compute_stability(dbf, x_hf, x_nb, x_ti, float(temp))
        if sr is None:
            v_prev_b2 = None  # reset on gap
            continue
        # Recompute to get eigenvectors (compute_stability discards them)
        x_v = max(0.0, 1.0 - x_hf - x_nb - x_ti)
        full_x = {"HF": x_hf, "NB": x_nb, "TI": x_ti, "V": x_v}
        conds = {
            v.T: float(temp),
            v.P: _pressure,
            v.X("HF"): x_hf,
            v.X("NB"): x_nb,
            v.X("TI"): x_ti,
        }
        try:
            a_m = _bcc_lattice_parameter(full_x)
            v_m = _molar_volume(a_m)
            eta = _strain_coefficients(full_x, dep="V")
            H_chem, H_coh, indep_comps, _ = coherent_hessian(
                dbf,
                _components,
                _phase,
                conds,
                eta,
                _e_modulus,
                v_m,
                _poisson_ratio,
                dep_component="V",
            )
            evals_chem, evecs_chem = gauge_invariant_eig(H_chem)
            evals_coh, _ = gauge_invariant_eig(H_coh)
            v_min = evecs_chem[:, 0].copy()  # least-stable eigenvector
            # Orientation tracking: eigenvector sign is arbitrary; keep it continuous
            if v_prev_b2 is not None and np.dot(v_min, v_prev_b2) < 0.0:
                v_min = -v_min
            v_prev_b2 = v_min.copy()
            # Map eigenvector columns to Hf, Nb, Ti
            comp_upper = [c.upper() for c in indep_comps]
            idx_hf = comp_upper.index("HF") if "HF" in comp_upper else None
            idx_nb = comp_upper.index("NB") if "NB" in comp_upper else None
            idx_ti = comp_upper.index("TI") if "TI" in comp_upper else None
            l1_chem_list.append(float(evals_chem[0]))
            l2_chem_list.append(float(evals_chem[1]) if len(evals_chem) > 1 else float("nan"))
            l1_coh_list.append(float(evals_coh[0]))
            evec0_hf_list.append(float(v_min[idx_hf]) if idx_hf is not None else float("nan"))
            evec0_nb_list.append(float(v_min[idx_nb]) if idx_nb is not None else float("nan"))
            evec0_ti_list.append(float(v_min[idx_ti]) if idx_ti is not None else float("nan"))
            t_ok.append(float(temp))
        except Exception:
            v_prev_b2 = None  # reset orientation on exception
            continue

    return {
        "T": np.array(t_ok),
        "lambda1_chem": np.array(l1_chem_list),
        "lambda2_chem": np.array(l2_chem_list),
        "lambda1_coh": np.array(l1_coh_list),
        "evec0_hf": np.array(evec0_hf_list),
        "evec0_nb": np.array(evec0_nb_list),
        "evec0_ti": np.array(evec0_ti_list),
    }


def _spinodal_T_from_scan(t_arr: np.ndarray, l1_arr: np.ndarray) -> float | None:
    """Estimate spinodal temperature by linear interpolation of zero crossing.

    Args:
        t_arr (np.ndarray): Temperature values in K.
        l1_arr (np.ndarray): Corresponding λ₁ values in J/mol.

    Returns:
        float: Interpolated T where λ₁ = 0, or None if no crossing found.
    """
    for i in range(len(l1_arr) - 1):
        if np.isnan(l1_arr[i]) or np.isnan(l1_arr[i + 1]):
            continue
        if l1_arr[i] * l1_arr[i + 1] < 0.0:
            # linear interpolation
            frac = -l1_arr[i] / (l1_arr[i + 1] - l1_arr[i])
            return float(t_arr[i] + frac * (t_arr[i + 1] - t_arr[i]))
    return None


def generate_b2_eigenvalues(dbf: Database, out_stem: Path) -> dict:
    """Generate and save Figure B2: eigenvalues vs. temperature.

    Args:
        dbf (Database): Loaded pycalphad Database.
        out_stem (Path): Output path without extension.

    Returns:
        dict: Comparison data keyed by composition label.
    """
    t_arr = np.arange(500.0, 1525.0, 25.0)
    scan_results = {}

    for comp_info in _compositions_b2:
        label = comp_info["label"]
        print(f"  Eigenvalue T-scan: {label} ...", flush=True)
        result = compute_eigenvalues_vs_T(dbf, comp_info, t_arr)
        scan_results[label] = result
        t_sp = _spinodal_T_from_scan(result["T"], result["lambda1_chem"])
        print(
            f"    {len(result['T'])} pts converged, T_spinodal_chem ~ {t_sp:.0f} K"
            if t_sp
            else f"    {len(result['T'])} pts, no chemical spinodal crossing"
        )

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)
    axes_flat = axes.flatten()  # (a) top-left, (b) top-right, (c) bottom-left, (d) bottom-right
    panel_axes = [axes_flat[0], axes_flat[1], axes_flat[2]]
    vec_ax = axes_flat[3]

    panel_letters = ["(a)", "(b)", "(c)"]
    for idx, comp_info in enumerate(_compositions_b2):
        label = comp_info["label"]
        ax = panel_axes[idx]
        res = scan_results[label]
        t_ok = res["T"]
        if len(t_ok) == 0:
            ax.set_title(f"{panel_letters[idx]} {label}\n(no converged points)")
            continue
        ax.plot(t_ok, res["lambda1_chem"] / 1e3, "b-", lw=1.5, label=r"$\lambda_1$ chem.")
        ax.plot(t_ok, res["lambda2_chem"] / 1e3, "b--", lw=1.0, alpha=0.7, label=r"$\lambda_2$ chem.")
        ax.plot(t_ok, res["lambda1_coh"] / 1e3, "r-", lw=1.5, label=r"$\lambda_1$ coh.")
        ax.axhline(0.0, color="k", lw=0.8, ls="--", alpha=0.5)
        t_sp = _spinodal_T_from_scan(t_ok, res["lambda1_chem"])
        if t_sp is not None:
            ax.axvline(t_sp, color="b", lw=0.8, ls=":", alpha=0.6)
            ax.annotate(
                f"$T_{{sp}}$={t_sp:.0f} K",
                xy=(t_sp, 0.0),
                xytext=(t_sp + 30, ax.get_ylim()[0] * 0.4 if ax.get_ylim()[0] < 0 else 5),
                fontsize=7,
                color="b",
            )
        ax.set_xlabel("Temperature (K)", fontsize=9)
        ax.set_ylabel("Eigenvalue (kJ/mol)", fontsize=9)
        ax.set_title(f"{panel_letters[idx]} {label}", fontsize=9)
        ax.legend(fontsize=7, loc="best")
        ax.tick_params(labelsize=8)

    # Panel (d): eigenvector components for Hf60Nb10Ti10V20
    hf60_label = _compositions_b2[2]["label"]
    res_d = scan_results[hf60_label]
    t_d = res_d["T"]
    if len(t_d) > 0:
        vec_ax.plot(t_d, res_d["evec0_hf"], color="#1f4e79", lw=1.5, label="Hf")
        vec_ax.plot(t_d, res_d["evec0_nb"], color="#2e75b6", lw=1.5, ls="--", label="Nb")
        vec_ax.plot(t_d, res_d["evec0_ti"], color="#9dc3e6", lw=1.5, ls=":", label="Ti")
        v_vect = -(res_d["evec0_hf"] + res_d["evec0_nb"] + res_d["evec0_ti"])
        vec_ax.plot(t_d, v_vect, color="#c00000", lw=1.5, ls="-.", label="V (inferred)")
        vec_ax.axhline(0.0, color="k", lw=0.5, ls="--", alpha=0.4)
    vec_ax.set_xlabel("Temperature (K)", fontsize=9)
    vec_ax.set_ylabel("Eigenvector component (arb.)", fontsize=9)
    vec_ax.set_title(f"(d) Min-eigenvector components: {hf60_label}", fontsize=9)
    vec_ax.legend(fontsize=7)
    vec_ax.tick_params(labelsize=8)

    fig.suptitle(
        "Gauge-Invariant Eigenvalues vs. Temperature — Hf–Nb–Ti–V BCC\n(ORCHID merged assessment — not ORB v2 PhaseForge)",
        fontsize=10,
    )
    fig.text(
        0.5,
        0.005,
        _db_note,
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#555555",
        style="italic",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#f8f8f8", "ec": "none"},
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png/pdf")

    # Save B2 CSV: all T-scan eigenvalue data per composition
    csv_path = _data_dir / "B2_eigenvalues_data.csv"
    _data_dir.mkdir(parents=True, exist_ok=True)
    header = "composition_label,T_K,lambda1_chem_J_mol,lambda2_chem_J_mol,lambda1_coh_J_mol,evec0_hf,evec0_nb,evec0_ti"
    rows = [header]
    for comp_info in _compositions_b2:
        label = comp_info["label"]
        res = scan_results[label]
        t_ok = res["T"]
        for i, T in enumerate(t_ok):
            rows.append(
                f"{label},{T:.1f},"
                f"{res['lambda1_chem'][i]:.6g},"
                f"{res['lambda2_chem'][i]:.6g},"
                f"{res['lambda1_coh'][i]:.6g},"
                f"{res['evec0_hf'][i]:.6g},"
                f"{res['evec0_nb'][i]:.6g},"
                f"{res['evec0_ti'][i]:.6g}"
            )
    with csv_path.open("w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"  Saved B2_eigenvalues_data.csv ({len(rows) - 1} data rows)")

    return scan_results


# ── Figure B3: G''' directional derivative ───────────────────────────────────


def compute_G3_scan(
    dbf: Database,
    x_comp: dict[str, float],
    t_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute analytical G''' directional derivative vs. temperature.

    Args:
        dbf (Database): Loaded pycalphad Database.
        x_comp (dict[str, float]): Fixed composition (HF, NB, TI, V).
        t_arr (np.ndarray): Temperature values in K.

    Returns:
        dict with arrays T, lambda1, G3_directional (all filtered to converged pts).
    """
    t_ok, l1_list, g3_list = [], [], []
    x_hf, x_nb, x_ti = x_comp["HF"], x_comp["NB"], x_comp["TI"]
    # G'''[v,v,v] is odd in v: an arbitrary sign flip from the eigensolver
    # causes equal-and-opposite G''' values, producing apparent discontinuities.
    # Track orientation: flip v_min if it reverses relative to the previous step.
    v_prev = None
    for temp in t_arr:
        conds = {
            v.T: float(temp),
            v.P: _pressure,
            v.X("HF"): x_hf,
            v.X("NB"): x_nb,
            v.X("TI"): x_ti,
        }
        try:
            H, _, _ = chemical_hessian(dbf, _components, _phase, conds)
            evals, evecs = gauge_invariant_eig(H)
            v_min = evecs[:, 0].copy()
            if v_prev is not None and np.dot(v_min, v_prev) < 0.0:
                v_min = -v_min
            v_prev = v_min.copy()
            C, _, _ = chemical_hessian_derivative_analytical(dbf, _components, _phase, conds)
            g3 = directional_third_derivative(C, v_min)
            t_ok.append(float(temp))
            l1_list.append(float(evals[0]))
            g3_list.append(g3)
        except Exception:
            v_prev = None  # reset orientation on gap
            continue
    return {
        "T": np.array(t_ok),
        "lambda1": np.array(l1_list),
        "G3_directional": np.array(g3_list),
    }


def compute_G3_xhf_scan(
    dbf: Database,
    x_hf_arr: np.ndarray,
    temp: float,
    x_v: float = 0.20,
) -> dict[str, np.ndarray]:
    """Compute G''' vs. x_Hf at fixed temperature.

    Varies x_Hf; sets x_Nb = x_Ti = (1 - x_Hf - x_V) / 2; x_V fixed.

    Args:
        dbf (Database): Loaded pycalphad Database.
        x_hf_arr (np.ndarray): x_Hf values to scan.
        temp (float): Temperature in K.
        x_v (float): Fixed V mole fraction. Default 0.20.

    Returns:
        dict with arrays x_hf, lambda1, G3_directional (filtered to converged).
    """
    xhf_ok, l1_list, g3_list = [], [], []
    v_prev = None  # eigenvector orientation tracking (see compute_G3_scan)
    for x_hf in x_hf_arr:
        x_rem = 1.0 - x_hf - x_v
        if x_rem < 0.04:
            continue
        x_nb = x_rem / 2.0
        x_ti = x_rem / 2.0
        conds = {
            v.T: float(temp),
            v.P: _pressure,
            v.X("HF"): float(x_hf),
            v.X("NB"): float(x_nb),
            v.X("TI"): float(x_ti),
        }
        try:
            H, _, _ = chemical_hessian(dbf, _components, _phase, conds)
            evals, evecs = gauge_invariant_eig(H)
            v_min = evecs[:, 0].copy()
            if v_prev is not None and np.dot(v_min, v_prev) < 0.0:
                v_min = -v_min
            v_prev = v_min.copy()
            C, _, _ = chemical_hessian_derivative_analytical(dbf, _components, _phase, conds)
            g3 = directional_third_derivative(C, v_min)
            xhf_ok.append(float(x_hf))
            l1_list.append(float(evals[0]))
            g3_list.append(g3)
        except Exception:
            v_prev = None  # reset orientation on gap
            continue
    return {
        "x_hf": np.array(xhf_ok),
        "lambda1": np.array(l1_list),
        "G3_directional": np.array(g3_list),
    }


def _add_twin_axes(
    ax: plt.Axes,
    t_arr: np.ndarray,
    l1_arr: np.ndarray,
    g3_arr: np.ndarray,
    x_label: str,
    title: str,
    x_unit: str = "K",
) -> None:
    """Draw λ₁ (left) and G''' directional (right) on twin y-axes.

    Args:
        ax (plt.Axes): Primary axis for λ₁.
        t_arr (np.ndarray): x-axis values.
        l1_arr (np.ndarray): λ₁ values in J/mol.
        g3_arr (np.ndarray): G''' directional values in J/mol.
        x_label (str): x-axis label.
        title (str): Panel title.
        x_unit (str): Unit label for x-axis. Default "K".
    """
    ax2 = ax.twinx()
    ax.plot(t_arr, l1_arr / 1e3, "b-", lw=1.8, label=r"$\lambda_1$ (J/mol)")
    ax2.plot(t_arr, g3_arr / 1e3, "darkorange", lw=1.8, ls="--", label=r"$G'''[v,v,v]$ (J/mol)")
    ax.axhline(0.0, color="k", lw=0.8, ls=":", alpha=0.5)
    ax2.axhline(0.0, color="darkorange", lw=0.5, ls=":", alpha=0.4)
    ax.set_xlabel(x_label, fontsize=9)
    ax.set_ylabel(r"$\lambda_1$ (kJ/mol)", fontsize=9, color="b")
    ax2.set_ylabel(r"$G'''[v,v,v]$ (kJ/mol)", fontsize=9, color="darkorange")
    ax.tick_params(axis="y", colors="b", labelsize=8)
    ax2.tick_params(axis="y", colors="darkorange", labelsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title(title, fontsize=9)
    lines1, lbs1 = ax.get_legend_handles_labels()
    lines2, lbs2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lbs1 + lbs2, fontsize=7, loc="best")


def generate_b3_G3(dbf: Database, out_stem: Path) -> None:
    """Generate and save Figure B3: G''' directional derivative.

    Args:
        dbf (Database): Loaded pycalphad Database.
        out_stem (Path): Output path without extension.
    """
    equimolar = {"HF": 0.25, "NB": 0.25, "TI": 0.25, "V": 0.25}
    t_arr_scan = np.arange(600.0, 1250.0, 50.0)
    x_hf_arr = np.arange(0.05, 0.65, 0.05)
    t_xhf_scan = 800.0

    print("  G''' T-scan for equimolar ...", flush=True)
    res_t = compute_G3_scan(dbf, equimolar, t_arr_scan)
    print(f"    {len(res_t['T'])} pts converged")

    print(f"  G''' x_Hf scan at {t_xhf_scan:.0f} K ...", flush=True)
    res_x = compute_G3_xhf_scan(dbf, x_hf_arr, t_xhf_scan)
    print(f"    {len(res_x['x_hf'])} pts converged")

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=300)
    fig.suptitle(
        r"Hf–Nb–Ti–V: Analytical $G'''$ Directional Derivative (Novel Contribution)"
        "\n(ORCHID merged assessment — not ORB v2 PhaseForge)",
        fontsize=10,
    )

    if len(res_t["T"]) > 0:
        _add_twin_axes(
            ax_l,
            res_t["T"],
            res_t["lambda1"],
            res_t["G3_directional"],
            "Temperature (K)",
            r"(a) Equimolar Hf$_{25}$Nb$_{25}$Ti$_{25}$V$_{25}$: $\lambda_1$ and $G'''$ vs. T",
            x_unit="K",
        )
    else:
        ax_l.set_title("(a) no converged data")

    if len(res_x["x_hf"]) > 0:
        _add_twin_axes(
            ax_r,
            res_x["x_hf"],
            res_x["lambda1"],
            res_x["G3_directional"],
            r"$x_\mathrm{Hf}$",
            r"(b) $T = 800\,\mathrm{K}$, $x_V = 0.20$: $\lambda_1$ and $G'''$ vs. $x_\mathrm{Hf}$",
            x_unit="mol fr.",
        )
    else:
        ax_r.set_title("(b) no converged data")

    fig.text(
        0.5,
        0.005,
        _db_note,
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#555555",
        style="italic",
        bbox={"boxstyle": "round,pad=0.2", "fc": "#f8f8f8", "ec": "none"},
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out_stem}.png/pdf")

    # Save B3 CSV: G''' T-scan and x_Hf scan
    csv_path = _data_dir / "B3_G3_directional_data.csv"
    _data_dir.mkdir(parents=True, exist_ok=True)
    header = "scan_type,x_or_T_value,lambda1_J_mol,G3_directional_J_mol,composition_label"
    rows = [header]
    for i, T in enumerate(res_t["T"]):
        rows.append(f"T_scan,{T:.1f},{res_t['lambda1'][i]:.6g},{res_t['G3_directional'][i]:.6g},Hf25Nb25Ti25V25")
    for i, xhf in enumerate(res_x["x_hf"]):
        rows.append(
            f"xhf_scan,{xhf:.4f},"
            f"{res_x['lambda1'][i]:.6g},"
            f"{res_x['G3_directional'][i]:.6g},"
            f"xHf={xhf:.2f}_Nb=Ti=(1-xHf-0.20)/2_V=0.20"
        )
    with csv_path.open("w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"  Saved B3_G3_directional_data.csv ({len(rows) - 1} data rows)")


# ── Comparison table ──────────────────────────────────────────────────────────


def write_comparison_table(
    scan_results: dict[str, dict],
    out_csv: Path,
) -> None:
    """Write comparison table CSV for 3 HfNbTiV compositions at 3 temperatures.

    Args:
        scan_results (dict): Output of generate_b2_eigenvalues.
        out_csv (Path): Output CSV path.
    """
    import csv

    query_temps = [600.0, 800.0, 1000.0]
    rows = []
    for comp_info in _compositions_b2:
        label = comp_info["label"]
        res = scan_results.get(label, {})
        t_ok = res.get("T", np.array([]))
        l1 = res.get("lambda1_chem", np.array([]))
        l2 = res.get("lambda2_chem", np.array([]))
        l1c = res.get("lambda1_coh", np.array([]))
        t_sp = _spinodal_T_from_scan(t_ok, l1) if len(t_ok) > 0 else None

        for qt in query_temps:
            # find nearest converged T
            if len(t_ok) == 0:
                rows.append(
                    {
                        "composition_label": label,
                        "T_K": qt,
                        "lambda1_chem_J_mol": "NaN",
                        "lambda2_chem_J_mol": "NaN",
                        "lambda1_coh_J_mol": "NaN",
                        "spinodal_T_chem_K": "NaN",
                    }
                )
                continue
            idx = int(np.argmin(np.abs(t_ok - qt)))
            rows.append(
                {
                    "composition_label": label,
                    "T_K": qt,
                    "lambda1_chem_J_mol": f"{l1[idx]:.4f}",
                    "lambda2_chem_J_mol": f"{l2[idx]:.4f}" if not np.isnan(l2[idx]) else "NaN",
                    "lambda1_coh_J_mol": f"{l1c[idx]:.4f}" if not np.isnan(l1c[idx]) else "NaN",
                    "spinodal_T_chem_K": f"{t_sp:.1f}" if t_sp is not None else "NaN",
                }
            )

    fieldnames = [
        "composition_label",
        "T_K",
        "lambda1_chem_J_mol",
        "lambda2_chem_J_mol",
        "lambda1_coh_J_mol",
        "spinodal_T_chem_K",
    ]
    with out_csv.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Saved {out_csv}")


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    """Generate all HfNbTiV presentation figures and comparison table."""
    _fig_dir.mkdir(parents=True, exist_ok=True)
    _data_dir.mkdir(parents=True, exist_ok=True)

    if not _tdb_path.exists():
        raise FileNotFoundError(f"TDB not found: {_tdb_path}")

    print(f"Loading TDB: {_tdb_path.name}")
    dbf = Database(str(_tdb_path))

    # Figure B1
    print("\n=== Figure B1: Affine stability maps ===")
    generate_b1_stability_maps(dbf, _fig_dir / "B1_HfNbTiV_stability_maps")

    # Figure B2 + comparison table
    print("\n=== Figure B2: Eigenvalues vs. temperature ===")
    scan_results = generate_b2_eigenvalues(dbf, _fig_dir / "B2_HfNbTiV_eigenvalues")
    write_comparison_table(scan_results, _data_dir / "hfnbtiv_comparison_table.csv")

    # Figure B3
    print("\n=== Figure B3: G''' directional derivative ===")
    generate_b3_G3(dbf, _fig_dir / "B3_HfNbTiV_G3_directional")

    print("\nDone. All files saved:")
    for path in sorted(_fig_dir.glob("B[123]_HfNbTiV*")):
        print(f"  {path}")
    print(f"  {_data_dir / 'hfnbtiv_comparison_table.csv'}")


if __name__ == "__main__":
    main()
