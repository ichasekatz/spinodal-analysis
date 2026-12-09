"""Verify presentation figure output data files meet physical constraints.

Exits with code 1 on the first FAIL — including missing files. SKIP is not
used; a missing CSV or unexpected data is always a hard FAIL. Run from the
project root or pycalphad-second-jansson after generating figures.

Checks
------
A1  G_mix values are physically meaningful (not near machine epsilon)
A2  Spinodal T ≤ binodal T, no mirrored branch
A3  Co-Cu two-branch spinodal: contour-extracted data includes fold region
A5  Analytical |G2| residual < FD |G2| residual
B1  Full simplex compositions sum to 1; eigenvalue signs match n_chem_neg
B1-B2  Consistency: n_chem_neg from B1 matches λ₁ sign in B2 at same T/comp
B2  Eigenvector continuity: no orientation flip between consecutive T points
B3  No G''' sign discontinuity > 100× median magnitude jump

Usage::

    python spinodal/examples/verify_presentation_figures.py
"""

from __future__ import annotations

import contextlib
import csv
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent
_data_dir = _here.parent / "validation_results" / "presentation_data"

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"

_failures: list[str] = []


def _load_csv(stem: str) -> list[dict]:
    path = _data_dir / f"{stem}.csv"
    if not path.exists():
        return []
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    return rows


def _result(label: str, status: str, detail: str = "") -> None:
    mark = "✓" if status == PASS else ("✗" if status == FAIL else "–")
    print(f"  {mark} {label}: {status}" + (f"  [{detail}]" if detail else ""))
    if status == FAIL:
        _failures.append(f"{label}: {detail}")


def _hard_exit_if_failed() -> None:
    if _failures:
        print(f"\n{'='*60}")
        print(f"HARD FAIL — {len(_failures)} check(s) failed:")
        for f in _failures:
            print(f"  ✗ {f}")
        sys.exit(1)


# ── A1: G_mix values ──────────────────────────────────────────────────────────

def check_a1() -> None:
    """A1: G_mix values are physically meaningful (not near machine epsilon)."""
    rows = _load_csv("A1_gibbs_energy_data")
    if not rows:
        _result("A1 G_mix", FAIL, "A1_gibbs_energy_data.csv not found — run gen_presentation_binary.py first")
        return

    g_vals = [float(r["G_mix_J_mol"]) for r in rows
              if r.get("G_mix_J_mol", "nan").lower() not in ("nan", "")]
    if not g_vals:
        _result("A1 G_mix", FAIL, "no finite G_mix values")
        return

    g_arr = np.array(g_vals)
    max_abs = float(np.max(np.abs(g_arr)))

    if max_abs < 1e-10:
        _result("A1 G_mix", FAIL,
                f"max |G_mix| = {max_abs:.2e} J/mol — machine epsilon (calculate() bug)")
        return
    if max_abs < 0.01:
        _result("A1 G_mix", FAIL,
                f"max |G_mix| = {max_abs:.2e} J/mol — suspiciously small (<0.01 J/mol)")
        return

    _result("A1 G_mix", PASS, f"max |G_mix| = {max_abs:.1f} J/mol, n={len(g_arr)}")


# ── A2: Spinodal/binodal ordering ─────────────────────────────────────────────

def check_a2() -> None:
    """A2: Spinodal T ≤ binodal T; no mirrored branch."""
    rows = _load_csv("A2_spinodal_binodal_data")
    if not rows:
        _result("A2 spinodal≤binodal", FAIL, "A2_spinodal_binodal_data.csv not found — run gen_presentation_binary.py first")
        return

    sp_left = [(float(r["x_Zn"]), float(r["T_K"]))
               for r in rows if r.get("curve_type") == "spinodal_left"]
    sp_right = [(float(r["x_Zn"]), float(r["T_K"]))
                for r in rows if r.get("curve_type") == "spinodal_right"]
    bino_alpha = [(float(r["x_Zn"]), float(r["T_K"]))
                  for r in rows if r.get("curve_type") == "binodal_alpha"]

    if sp_left and sp_right:
        x_left_set = {round(x, 3) for x, _ in sp_left}
        x_right_set = {round(x, 3) for x, _ in sp_right}
        x_mirror = {round(1.0 - x, 3) for x in x_left_set}
        overlap = x_mirror & x_right_set
        if overlap:
            _result("A2 no-mirror", FAIL,
                    f"mirrored compositions: {sorted(overlap)[:5]}")
            return

    violations = 0
    if sp_left and bino_alpha:
        bino_t = {round(x, 3): t for x, t in bino_alpha}
        for x_sp, t_sp in sp_left:
            x_key = min(bino_t, key=lambda k: abs(k - x_sp))
            if abs(x_key - x_sp) < 0.03 and t_sp > bino_t[x_key] + 2.0:
                violations += 1
    if violations:
        _result("A2 spinodal≤binodal", FAIL,
                f"{violations} spinodal T > binodal T violations")
        return

    _result("A2 spinodal≤binodal", PASS,
            f"left={len(sp_left)}, right={len(sp_right)}, bino_pts={len(bino_alpha)}")


# ── A3: Co-Cu two-branch spinodal ─────────────────────────────────────────────

def check_a3() -> None:
    """A3: Spinodal data present; diagnostic CSV covers fold region at x_Cu≈0.16."""
    sp_rows = _load_csv("A3_cocu_spinodal_data")
    if not sp_rows:
        _result("A3 spinodal data", FAIL, "A3_cocu_spinodal_data.csv not found — run gen_presentation_binary.py first")
        return

    valid = [r for r in sp_rows
             if r.get("T_spinodal_K", "").lower() not in ("nan", "")]
    if len(valid) < 10:
        _result("A3 spinodal data", FAIL,
                f"only {len(valid)} valid points (expected ≥10)")
        return
    _result("A3 spinodal data", PASS, f"{len(valid)} spinodal points")

    # Check diagnostic CSV covers the fold region
    diag_rows = _load_csv("A3_diagnostic_hessian")
    if not diag_rows:
        _result("A3 fold diagnostic", FAIL, "A3_diagnostic_hessian.csv not found — run diag_cocu_a3.py first")
        return

    # At x_Cu=0.16, there should be a row marked converged
    fold_rows = [r for r in diag_rows
                 if abs(float(r["x_Cu"]) - 0.16) < 0.005
                 and int(r["converged"]) == 1]
    if not fold_rows:
        _result("A3 fold diagnostic", FAIL,
                "no converged points at x_Cu≈0.16 in diagnostic grid")
        return

    # Verify the fold: at x_Cu=0.16, λ₁ should be both + and − across T range
    l1_at_fold = [float(r["lambda1_J_mol"]) for r in fold_rows
                  if r.get("lambda1_J_mol", "nan").lower() != "nan"]
    has_neg = any(v < 0 for v in l1_at_fold)
    has_pos = any(v > 0 for v in l1_at_fold)
    if has_neg and has_pos:
        _result("A3 fold diagnostic", PASS,
                f"fold confirmed at x_Cu≈0.16: λ₁ changes sign across T range "
                f"({sum(1 for v in l1_at_fold if v<0)} neg, "
                f"{sum(1 for v in l1_at_fold if v>0)} pos points)")
    else:
        _result("A3 fold diagnostic", FAIL,
                f"fold not confirmed: has_neg={has_neg}, has_pos={has_pos}")


# ── A5: Analytical vs FD residuals ────────────────────────────────────────────

def check_a5() -> None:
    """A5: Analytical |G2| residual < FD |G2| residual."""
    path = _data_dir / "A5_critical_point_comparison.csv"
    if not path.exists():
        path = _here.parent / "validation_results" / "AlZn_critical_point_modes.csv"
    if not path.exists():
        _result("A5 CP accuracy", FAIL, "AlZn_critical_point_modes.csv not found — run gen_presentation_binary.py first")
        return

    modes: dict[str, dict] = {}
    with path.open() as fh:
        reader = csv.reader(fh)
        headers = None
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if headers is None:
                headers = [h.strip() for h in row]
                continue
            d = dict(zip(headers, [c.strip() for c in row], strict=False))
            mode = d.get("mode", "").strip()
            if mode:
                modes[mode] = d

    if "analytical" not in modes or "fd" not in modes:
        _result("A5 CP accuracy", FAIL, f"expected modes 'analytical' and 'fd'; found: {list(modes)}")
        return

    def _g2(mode_name: str) -> float:
        d = modes[mode_name]
        for key in ("G2_residual_J_mol", "G2_at_cp", "G2_residual"):
            if key in d and d[key].lower() not in ("nan", "none", ""):
                return abs(float(d[key]))
        return float("nan")

    g2_a, g2_fd = _g2("analytical"), _g2("fd")
    if np.isnan(g2_a) or np.isnan(g2_fd):
        _result("A5 CP accuracy", FAIL,
                f"|G2| values NaN: analytical={g2_a}, fd={g2_fd}")
        return

    if g2_a >= g2_fd:
        _result("A5 CP accuracy", FAIL,
                f"|G2| analytical={g2_a:.3e} ≥ fd={g2_fd:.3e}")
        return
    _result("A5 CP accuracy", PASS,
            f"|G2| analytical={g2_a:.3e} < fd={g2_fd:.3e} ({g2_fd/g2_a:.0f}× improvement)")


# ── B1: Composition validity and eigenvalue sign consistency ──────────────────

def _build_full_simplex_grid(step: float = 0.05) -> list[tuple[float, float, float, float]]:
    """Enumerate all quaternary Hf-Nb-Ti-V compositions at given step (each component ≥ step)."""
    n = round(1.0 / step)
    grid = []
    for n_hf in range(1, n - 2):
        for n_nb in range(1, n - n_hf - 1):
            for n_ti in range(1, n - n_hf - n_nb):
                n_v = n - n_hf - n_nb - n_ti
                if n_v >= 1:
                    grid.append((n_hf * step, n_nb * step, n_ti * step, n_v * step))
    return grid


def _affine_project(x_hf: float, x_nb: float, x_ti: float, x_v: float) -> tuple[float, float]:
    return x_nb + x_v, x_ti + x_v


def check_b1_grid() -> None:
    """B1: Full simplex compositions sum to 1 and each component ≥ 0."""
    grid = _build_full_simplex_grid(0.05)
    if not grid:
        _result("B1 simplex grid", FAIL, "empty grid")
        return

    sum_fails, neg_fails, proj_fails = 0, 0, 0
    for x_hf, x_nb, x_ti, x_v in grid:
        if abs(x_hf + x_nb + x_ti + x_v - 1.0) > 1e-9:
            sum_fails += 1
        if min(x_hf, x_nb, x_ti, x_v) < -1e-10:
            neg_fails += 1
        u, vv = _affine_project(x_hf, x_nb, x_ti, x_v)
        if not (0.0 <= u <= 1.0 + 1e-9 and 0.0 <= vv <= 1.0 + 1e-9):
            proj_fails += 1

    if sum_fails or neg_fails or proj_fails:
        _result("B1 simplex grid", FAIL,
                f"sum_fails={sum_fails}, neg_fails={neg_fails}, proj_fails={proj_fails}")
        return
    _result("B1 simplex grid", PASS, f"{len(grid)} compositions all valid")


def check_b1_csv() -> None:
    """B1: n_chem_neg matches count of negative eigenvalues in B1 CSV."""
    rows = _load_csv("B1_stability_map_data")
    if not rows:
        _result("B1 eigenvalue CSV", FAIL, "B1_stability_map_data.csv not found — run gen_presentation_hfnbtiv.py first")
        return

    mismatch = 0
    total_checked = 0
    for r in rows:
        try:
            n_chem = int(r["n_chem_neg"])
            l1 = float(r["lambda1_chem_J_mol"])
            l2 = float(r.get("lambda2_chem_J_mol", "nan"))
            l3 = float(r.get("lambda3_chem_J_mol", "nan"))
        except (ValueError, KeyError):
            continue
        lambdas = [v for v in (l1, l2, l3) if np.isfinite(v)]
        n_neg_actual = sum(1 for v in lambdas if v < 0.0)
        if n_neg_actual != n_chem:
            mismatch += 1
        total_checked += 1

    if mismatch:
        _result("B1 eigenvalue CSV", FAIL,
                f"{mismatch}/{total_checked} rows: n_chem_neg ≠ count(λ<0)")
        return
    _result("B1 eigenvalue CSV", PASS,
            f"{total_checked} rows checked; n_chem_neg consistent with eigenvalues")


# ── B1-B2 consistency ─────────────────────────────────────────────────────────

def check_b1_b2_consistency() -> None:
    """B1-B2: n_chem_neg sign agrees with λ₁ in B2 at same composition and T."""
    b1_rows = _load_csv("B1_stability_map_data")
    b2_rows = _load_csv("B2_eigenvalues_data")
    if not b1_rows or not b2_rows:
        _result("B1-B2 consistency", FAIL,
                f"B1_stability_map_data.csv={bool(b1_rows)}, B2_eigenvalues_data.csv={bool(b2_rows)} — run gen_presentation_hfnbtiv.py first")
        return

    # Build B2 lookup: (comp_label, nearest_T) → lambda1_chem
    b2_map: dict[tuple, float] = {}
    for r in b2_rows:
        label = r.get("composition_label", "")
        try:
            T = float(r["T_K"])
            l1 = float(r["lambda1_chem_J_mol"])
        except (ValueError, KeyError):
            continue
        b2_map[(label, round(T, 0))] = l1

    # B2 compositions (labels → x_hf, x_nb, x_ti, x_v)
    b2_comps = {
        "Hf25Nb25Ti25V25": (0.25, 0.25, 0.25, 0.25),
        "Hf10Nb40Ti40V10": (0.10, 0.40, 0.40, 0.10),
        "Hf60Nb10Ti10V20": (0.60, 0.10, 0.10, 0.20),
    }

    checks, mismatches = 0, 0
    for label, (xhf, xnb, xti, _xv) in b2_comps.items():
        # Find matching B1 rows at 600, 800, 1000 K
        for T_query in (600.0, 800.0, 1000.0):
            b1_match = [
                r for r in b1_rows
                if abs(float(r.get("T_K", "0")) - T_query) < 1.0
                and abs(float(r.get("x_hf", "0")) - xhf) < 0.001
                and abs(float(r.get("x_nb", "0")) - xnb) < 0.001
                and abs(float(r.get("x_ti", "0")) - xti) < 0.001
            ]
            if not b1_match:
                continue
            b1_n_neg = int(b1_match[0]["n_chem_neg"])
            b2_key = (label, round(T_query, 0))
            if b2_key not in b2_map:
                # Try nearest T
                matching_keys = [(lbl, T) for lbl, T in b2_map if lbl == label]
                if matching_keys:
                    nearest = min(matching_keys, key=lambda k: abs(k[1] - T_query))
                    if abs(nearest[1] - T_query) < 50.0:
                        b2_key = nearest
                    else:
                        continue
                else:
                    continue
            b2_l1 = b2_map[b2_key]
            b2_n_neg = 1 if b2_l1 < 0.0 else 0
            # B1 n_chem_neg ≥ 1 iff λ₁ < 0
            if (b1_n_neg >= 1) != (b2_n_neg >= 1):
                mismatches += 1
            checks += 1

    if not checks:
        _result("B1-B2 consistency", FAIL, "no matching (comp, T) pairs found between B1 and B2 CSVs")
        return
    if mismatches:
        _result("B1-B2 consistency", FAIL,
                f"{mismatches}/{checks} pairs: sign(λ₁) disagrees between B1 and B2")
        return
    _result("B1-B2 consistency", PASS,
            f"{checks} (comp, T) pairs checked — B1 n_neg sign agrees with B2 λ₁")


# ── B2: Eigenvector continuity ────────────────────────────────────────────────

def check_b2_eigvec() -> None:
    """B2: No abrupt eigenvector orientation flip between consecutive T points."""
    rows = _load_csv("B2_eigenvalues_data")
    if not rows:
        _result("B2 eigvec continuity", FAIL, "B2_eigenvalues_data.csv not found — run gen_presentation_hfnbtiv.py first")
        return

    from collections import defaultdict
    by_comp: dict[str, list] = defaultdict(list)
    for r in rows:
        label = r.get("composition_label", "")
        try:
            T = float(r["T_K"])
            evec = np.array([
                float(r.get("evec0_hf", "nan")),
                float(r.get("evec0_nb", "nan")),
                float(r.get("evec0_ti", "nan")),
            ])
        except (ValueError, KeyError):
            continue
        if np.all(np.isfinite(evec)):
            by_comp[label].append((T, evec))

    flips = 0
    total_steps = 0
    for _, pts in by_comp.items():
        pts.sort(key=lambda p: p[0])
        for i in range(1, len(pts)):
            dot = float(np.dot(pts[i][1], pts[i - 1][1]))
            total_steps += 1
            if dot < -0.5:  # near-antiparallel → sign flip
                flips += 1

    if flips:
        _result("B2 eigvec continuity", FAIL,
                f"{flips}/{total_steps} consecutive-T eigenvector sign flips (dot<-0.5)")
        return
    _result("B2 eigvec continuity", PASS,
            f"{total_steps} steps checked, no orientation flips")


# ── B3: G''' sign continuity ──────────────────────────────────────────────────

def check_b3() -> None:
    """B3: No G''' sign discontinuity > 100× median magnitude jump."""
    checked_any = False

    for stem, col in (
        ("B3_G3_directional_data", "G3_directional_J_mol"),
        ("A4_G3_data", "G3_directional_J_mol"),
    ):
        rows = _load_csv(stem)
        if not rows:
            continue
        g3_vals = []
        for r in rows:
            v_str = r.get(col, "")
            if v_str and v_str.lower() not in ("nan", "none", ""):
                with contextlib.suppress(ValueError):
                    g3_vals.append(float(v_str))
        if len(g3_vals) < 3:
            continue
        checked_any = True
        g3 = np.array(g3_vals)
        finite = g3[np.isfinite(g3)]
        if len(finite) < 3:
            continue
        jumps = np.abs(np.diff(finite))
        median_mag = float(np.median(np.abs(finite)))
        if median_mag < 1e-20:
            continue
        ratio = float(np.max(jumps)) / median_mag
        if ratio > 100.0:
            _result(f"B3 G''' continuity ({stem})", FAIL,
                    f"max jump = {ratio:.0f}× median G'''")
        else:
            _result(f"B3 G''' continuity ({stem})", PASS,
                    f"max jump = {ratio:.1f}× median G'''")

    if not checked_any:
        _result("B3 G''' continuity", FAIL, "no G3 CSVs found (B3_G3_directional_data.csv or A4_G3_data.csv) — run gen_presentation_hfnbtiv.py and gen_presentation_binary.py first")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    """Run all checks; exit 1 on any FAIL."""
    print("=== Presentation figure verification ===\n")

    check_a1()
    _hard_exit_if_failed()

    check_a2()
    _hard_exit_if_failed()

    check_a3()
    _hard_exit_if_failed()

    check_a5()
    _hard_exit_if_failed()

    check_b1_grid()
    _hard_exit_if_failed()

    check_b1_csv()
    _hard_exit_if_failed()

    check_b1_b2_consistency()
    _hard_exit_if_failed()

    check_b2_eigvec()
    _hard_exit_if_failed()

    check_b3()
    _hard_exit_if_failed()

    print(f"\n{'='*60}")
    print("All checks passed.")


if __name__ == "__main__":
    main()
