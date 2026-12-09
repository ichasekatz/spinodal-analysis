"""Third-order Gibbs energy derivative tensor and critical-point detection.

C[i,j,k] = d³G_min / dx_i dx_j dx_k is the relaxed composition-space third
derivative. 'Relaxed' means internal site fractions re-equilibrate at each
perturbed composition, so this differs from PhaseRecord.formulathird (which
gives the unrelaxed model derivative d³G/d(dof_i)d(dof_j)d(dof_k) without
accounting for how site fractions respond to composition changes).

The tensor is computed by central finite differences of the chemical Hessian:

    C[:, :, k] ≈ (H(x + h·e_k) - H(x - h·e_k)) / (2h)

using h = eps^(1/3) ≈ 6.06e-6 (optimal step for second-order centred finite
differences applied once to a first-derivative quantity).

For a binary (1×1 Hessian), C reduces to the scalar G''' = d³G/dx³, which
equals RT[-1/x² + 1/(1-x)²] for a symmetric regular solution.

Critical-point conditions:
    Binary: H(x_c, T_c) = 0 AND C(x_c, T_c) = 0.
    Multicomponent: at the spinodal eigenvector v satisfying H v = 0 in the
    G-metric, the critical point requires C[v, v, v] = 0.

References:
    Langer, J.S. (1973). Theory of spinodal decomposition in alloys.
        Annals of Physics, 65, 53-86.
    Kunselman, C.J. (2026). Applications of Analytic Derivatives at
        Equilibrium for CALPHAD Models. PhD Dissertation, Texas A&M University,
        Ch. 6.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Literal

import numpy as np
import pycalphad.variables as pv
from scipy.optimize import brentq, root

from .eigenanalysis import gauge_invariant_eig
from .hessian import (
    _build_single_phase_state,
    _component_global_index_map,
    _fixed_component_indices,
    chemical_hessian,
)

if TYPE_CHECKING:
    from pycalphad import Database

# eps^(1/3) — optimal step for centred finite differences of a first-derivative
# quantity: gives 3rd-order truncation error ∝ h² × f'''.
_fd_h_default: float = float(np.finfo(float).eps) ** (1.0 / 3.0)

# Clip compositions away from pure-component endpoints to prevent log-
# singularities in the Gibbs model when perturbing by h.
_x_endpoint_clip: float = 1e-4

# Tolerance for T_c bisection: converge to within 50 mK.
_t_bisect_tol: float = 0.05


def chemical_hessian_derivative(
    dbf: Database,
    components: list[str],
    phase_name: str,
    conds: dict,
    dep_component: str | None = None,
    h: float | None = None,
) -> tuple[np.ndarray, list[str], str]:
    r"""Compute the relaxed third-order Gibbs energy derivative tensor C.

    C[i,j,k] = d³G_min/dx_i dx_j dx_k estimated by central finite differences
    of the chemical Hessian H w.r.t. each independent composition variable x_k:

        C[:, :, k] ≈ (H(x + h·e_k) - H(x - h·e_k)) / (2h)

    'Relaxed' means site fractions re-equilibrate at each perturbed composition,
    capturing implicit composition dependence of internal degrees of freedom.
    This is distinct from PhaseRecord.formulathird, which gives the unrelaxed
    d³G/d(dof)³ without constraint relaxation.

    For a binary (n=1), C collapses to a 1×1×1 array whose single entry is the
    scalar G''' = d³G/dx³.

    Args:
        dbf (Database): Thermodynamic database.
        components (list[str]): All system components, including 'VA'.
        phase_name (str): Name of the target phase.
        conds (dict): Conditions for the equilibrium calculation. Must include
            T (K), P (Pa), and v.X conditions for every independent component.
        dep_component (str | None): Dependent component. Determined
            automatically from conds if None.
        h (float | None): Finite-difference step in mole fraction. Defaults
            to eps^(1/3) ≈ 6.06e-6.

    Returns:
        C (np.ndarray): (n, n, n) third-order derivative tensor in J/mol.
        indep_components (list[str]): Names for all three axes, same order
            as returned by chemical_hessian.
        dep_component (str): Name of the dependent component used.

    Raises:
        SpinodallHessianError: Propagated from chemical_hessian if any
            perturbed-composition Hessian computation returns NaN.

    References:
        Kunselman (2026), Ch. 6, §6.3.
    """
    step = _fd_h_default if h is None else h

    H_ref, indep_components, dep_component = chemical_hessian(
        dbf, components, phase_name, conds, dep_component=dep_component
    )
    n = len(indep_components)
    C = np.zeros((n, n, n))

    for k, comp_k in enumerate(indep_components):
        x_key = pv.X(comp_k)
        x0 = float(conds.get(x_key, 0.0))

        # Clamp both perturbed points inside the composition simplex.
        x_plus = np.clip(x0 + step, _x_endpoint_clip, 1.0 - _x_endpoint_clip)
        x_minus = np.clip(x0 - step, _x_endpoint_clip, 1.0 - _x_endpoint_clip)
        actual_step = x_plus - x_minus  # may differ from 2*step near boundaries

        conds_plus = {**conds, x_key: float(x_plus)}
        conds_minus = {**conds, x_key: float(x_minus)}

        H_plus, _, _ = chemical_hessian(
            dbf, components, phase_name, conds_plus, dep_component=dep_component
        )
        H_minus, _, _ = chemical_hessian(
            dbf, components, phase_name, conds_minus, dep_component=dep_component
        )

        C[:, :, k] = (H_plus - H_minus) / actual_step

    return C, indep_components, dep_component


def chemical_hessian_derivative_analytical(
    dbf: Database,
    components: list[str],
    phase_name: str,
    conds: dict,
    dep_component: str | None = None,
) -> tuple[np.ndarray, list[str], str]:
    r"""Compute the relaxed third-order Gibbs energy derivative tensor analytically.

    C[i,j,k] = d³G_min/dx_i dx_j dx_k is assembled from the second-order
    Jansson sensitivity ``fixed_component_second_differential``, which solves the
    second-order KKT system using ``formulathird`` for the site-fraction curvature
    and the first-order site-fraction differentials. No finite differences of the
    Hessian are taken; the only approximation is the ``formulamole_hess`` term,
    which is identically zero for single-sublattice CEF models.

    Args:
        dbf (Database): Thermodynamic database.
        components (list[str]): All system components, including 'VA'.
        phase_name (str): Name of the target phase.
        conds (dict): Conditions (T, P, all independent v.X). Same format as
            ``chemical_hessian``.
        dep_component (str | None): Dependent component. Determined
            automatically from conds if None.

    Returns:
        C (np.ndarray): (n, n, n) third-order derivative tensor in J/mol.
        indep_components (list[str]): Names for all three axes.
        dep_component (str): Name of the dependent component used.

    References:
        Kunselman (2026), Ch. 6, §6.4 (analytical second-order Jansson).
    """
    from pycalphad.core.minimizer import fixed_component_second_differential

    spec, state, compsets, effective_components = _build_single_phase_state(
        dbf, components, phase_name, conds
    )

    nonvacant = [str(x) for x in compsets[0].phase_record.nonvacant_elements]
    comp_to_global = _component_global_index_map(effective_components)
    fixed_global_indices = _fixed_component_indices(conds, comp_to_global)

    if dep_component is None:
        candidates = [
            c for c in sorted(nonvacant)
            if comp_to_global.get(c.upper()) not in fixed_global_indices
        ]
        dep_component = candidates[0]

    dep_component = dep_component.upper()
    dep_idx = comp_to_global[dep_component]

    indep_components = [c for c in sorted(nonvacant) if c.upper() != dep_component]
    n = len(indep_components)
    C = np.zeros((n, n, n))

    for j, comp_j in enumerate(indep_components):
        j_global = comp_to_global[comp_j.upper()]
        for k, comp_k in enumerate(indep_components):
            if k < j:
                C[:, j, k] = C[:, k, j]  # symmetry in j, k
                continue
            k_global = comp_to_global[comp_k.upper()]
            delta2_mu, _, _ = fixed_component_second_differential(
                spec, state, j_global, k_global
            )
            delta2_mu = np.asarray(delta2_mu, dtype=float)
            for i, comp_i in enumerate(indep_components):
                i_global = comp_to_global[comp_i.upper()]
                val = delta2_mu[i_global] - delta2_mu[dep_idx]
                C[i, j, k] = val
                if j != k:
                    C[i, k, j] = val  # symmetry

    return C, indep_components, dep_component


def directional_third_derivative(C: np.ndarray, direction: np.ndarray) -> float:
    """Evaluate the fully contracted third derivative C[v, v, v].

    For a direction vector in composition space, returns:

        Σ_{i,j,k} C[i,j,k] · v[i] · v[j] · v[k]

    At the spinodal eigenvector (H v = 0 in G-metric), C[v,v,v] = 0 is the
    multicomponent critical-point condition.

    Args:
        C (np.ndarray): (n, n, n) third-order derivative tensor in J/mol.
        direction (np.ndarray): (n,) direction vector in independent-composition
            coordinates. Need not be normalised; for the critical-point test use
            the G-normalised eigenvector from gauge_invariant_eig.

    Returns:
        float: Contracted third derivative in J/mol (unnormalised if direction
            is not G-normalised).
    """
    return float(np.einsum("ijk,i,j,k->", C, direction, direction, direction))


def hessian_eigenvalue_derivative(
    H: np.ndarray,
    C: np.ndarray,
    eval_idx: int = 0,
) -> np.ndarray:
    r"""Compute the composition gradient of a gauge-invariant Hessian eigenvalue.

    By the generalised Hellmann-Feynman theorem applied to H v = λ G v with
    G-normalised eigenvector v (v^T G v = 1) and constant composition metric G:

        dλ/dx_k = v^T (dH/dx_k) v = v^T C[:, :, k] v

    The metric G does not depend on composition, so the Pulay correction term
    vanishes (compare with the state-variable case where G does depend on T).

    Note on degenerate eigenvalues: when two or more eigenvalues are equal (or
    nearly so), scipy.linalg.eigh returns an arbitrary orthonormal basis for
    the degenerate subspace. The returned gradient is then the derivative for
    that particular eigenvector, which may not align with any physically
    meaningful direction in the degenerate subspace. No special handling is
    performed; callers should check for near-degeneracy before interpreting
    individual gradients in multicomponent systems.

    Args:
        H (np.ndarray): (n, n) chemical Hessian in J/mol.
        C (np.ndarray): (n, n, n) third-order derivative tensor in J/mol,
            from chemical_hessian_derivative.
        eval_idx (int): Index of the eigenvalue to differentiate, sorted
            ascending (0 = smallest/spinodal eigenvalue). Defaults to 0.

    Returns:
        np.ndarray: (n,) composition gradient of λ_{eval_idx} in J/mol per
            unit mole fraction.

    References:
        Kunselman (2026), Ch. 6, §6.3 (eigenvalue sensitivity).
    """
    _, evecs = gauge_invariant_eig(H)
    v_ev = evecs[:, eval_idx]  # G-normalised eigenvector
    return np.array([float(v_ev @ C[:, :, k] @ v_ev) for k in range(C.shape[2])])


def _hessian_scalar_at(
    dbf: Database,
    components: list[str],
    phase_name: str,
    indep_name: str,
    x_b: float,
    T: float,
    dep_component: str,
) -> float:
    """Return the scalar (1×1) chemical Hessian for a binary at (x, T).

    Wraps chemical_hessian for binary systems. Returns np.nan on failure so
    callers can skip infeasible compositions without raising.

    Args:
        dbf (Database): Thermodynamic database.
        components (list[str]): System components.
        phase_name (str): Target phase.
        indep_name (str): Name of the independent (non-dependent) component.
        x_b (float): Mole fraction of the independent component.
        T (float): Temperature in K.
        dep_component (str): Dependent component name.

    Returns:
        float: H[0,0] in J/mol, or np.nan if the solver fails.
    """
    conds = {pv.T: float(T), pv.P: 101325.0, pv.X(indep_name): float(x_b)}
    try:
        H, _, _ = chemical_hessian(
            dbf, components, phase_name, conds, dep_component=dep_component
        )
        return float(H[0, 0])
    except Exception:
        return np.nan


def _third_deriv_scalar_at(
    dbf: Database,
    components: list[str],
    phase_name: str,
    indep_name: str,
    x_b: float,
    T: float,
    dep_component: str,
    dx: float = 1e-4,
) -> float:
    """Return dG''/dx ≈ (H(x+dx) - H(x-dx)) / (2*dx) for a binary phase.

    Returns np.nan on failure.

    Args:
        dbf (Database): Thermodynamic database.
        components (list[str]): System components.
        phase_name (str): Target phase.
        indep_name (str): Independent component name.
        x_b (float): Mole fraction of independent component.
        T (float): Temperature in K.
        dep_component (str): Dependent component name.
        dx (float): Finite-difference step in mole fraction.

    Returns:
        float: G''' in J/mol, or np.nan on failure.
    """
    x_p = float(np.clip(x_b + dx, _x_endpoint_clip, 1.0 - _x_endpoint_clip))
    x_m = float(np.clip(x_b - dx, _x_endpoint_clip, 1.0 - _x_endpoint_clip))
    h_p = _hessian_scalar_at(dbf, components, phase_name, indep_name, x_p, T, dep_component)
    h_m = _hessian_scalar_at(dbf, components, phase_name, indep_name, x_m, T, dep_component)
    if not np.isfinite(h_p) or not np.isfinite(h_m):
        return np.nan
    return (h_p - h_m) / (x_p - x_m)


def _third_deriv_scalar_analytical(
    dbf: Database,
    components: list[str],
    phase_name: str,
    indep_name: str,
    x_b: float,
    T: float,
    dep_component: str,
) -> float:
    """Return G''' analytically via chemical_hessian_derivative_analytical C[0,0,0].

    Returns np.nan on failure.
    """
    try:
        conds = {pv.T: T, pv.P: 101325.0, pv.X(indep_name): x_b, pv.N: 1.0}
        C, _, _ = chemical_hessian_derivative_analytical(
            dbf, components, phase_name, conds, dep_component=dep_component
        )
        val = float(C[0, 0, 0])
        return val if np.isfinite(val) else float("nan")
    except Exception:
        return float("nan")


def _count_sign_changes(vals: np.ndarray) -> int:
    """Count sign changes in a 1-D array, ignoring NaN entries."""
    finite = vals[np.isfinite(vals)]
    if len(finite) < 2:
        return 0
    signs = np.sign(finite)
    return int(np.sum(np.diff(signs) != 0))


def critical_point_binary(
    dbf: Database,
    components: list[str],
    phase_name: str,
    T_range: tuple[float, float],
    x_range: tuple[float, float] = (0.02, 0.98),
    dep_component: str | None = None,
    n_T: int = 60,
    n_x: int = 80,
    full_output: bool = False,
    mode: Literal["fd", "analytical"] = "fd",
) -> tuple[float, float] | tuple[float, float, float, float] | None:
    r"""Locate the consolute (critical) point for a binary phase.

    The critical point (x_c, T_c) satisfies simultaneously:

        G''(x_c, T_c) = 0   (spinodal — Hessian zero)
        G'''(x_c, T_c) = 0  (inflection of G'', roots merged)

    Strategy:
      1. Grid scan on T (T_range[1] → T_range[0]) to bracket T_c by the first
         appearance of a spinodal sign-change.
      2. Bisect T until |t_above - t_below| < 50 mK to get a coarse (x_c, T_c).
      3. Polish the coarse estimate with a 2D Newton–Raphson solve on
         F(x, T) = [H(x,T), G'''(x,T)] using scipy.optimize.root.

    Args:
        dbf (Database): Thermodynamic database.
        components (list[str]): System components (including 'VA').
        phase_name (str): Target phase name.
        T_range (tuple[float, float]): (T_min, T_max) search range in K.
            T_max should be safely above T_c; T_min safely below.
        x_range (tuple[float, float]): (x_min, x_max) composition search range.
            Defaults to (0.02, 0.98).
        dep_component (str | None): Dependent component. Resolved automatically
            if None.
        n_T (int): Temperature grid points for initial scan.
        n_x (int): Composition grid points used at each T.
        full_output (bool): If True, return (x_c, T_c, h_residual, c_residual)
            where h_residual = G''(x_c, T_c) and c_residual = G'''(x_c, T_c).
            Defaults to False.
        mode (str): ``"fd"`` uses finite differences of the chemical Hessian
            (default, via ``_third_deriv_scalar_at``). ``"analytical"`` uses the
            second-order Jansson sensitivity equations (via
            ``chemical_hessian_derivative_analytical``), which is faster and avoids
            FD truncation error at the cost of requiring the analytical
            ``formulathird`` model derivative.

    Returns:
        ``full_output=False``: (x_c, T_c) tuple (mole fraction, K), or None.
        ``full_output=True``: (x_c, T_c, h_residual, c_residual), or None.

    References:
        Kunselman (2026), Ch. 6, §6.3.
    """
    non_va = sorted(c for c in components if str(c).upper() != "VA")
    if dep_component is None:
        dep_component = non_va[-1]
    indep_name = next(c for c in non_va if c.upper() != dep_component.upper())

    x_arr = np.linspace(x_range[0], x_range[1], n_x)
    T_scan = np.linspace(T_range[1], T_range[0], n_T)  # high → low

    def _n_crossings(T: float) -> int:
        vals = np.array([
            _hessian_scalar_at(
                dbf, components, phase_name, indep_name, float(x), T, dep_component
            )
            for x in x_arr
        ])
        return _count_sign_changes(vals)

    # --- Step 1: grid scan to bracket T_c ---
    t_above: float | None = None
    t_below: float | None = None

    for T in T_scan:
        if _n_crossings(T) == 0:
            t_above = T
        else:
            t_below = T
            break

    if t_below is None:
        return None
    if t_above is None:
        return None

    # --- Step 2: bisect T to coarse T_c ---
    for _ in range(40):
        T_mid = 0.5 * (t_above + t_below)
        if _n_crossings(T_mid) == 0:
            t_above = T_mid
        else:
            t_below = T_mid
        if abs(t_above - t_below) < _t_bisect_tol:
            break

    T_c = 0.5 * (t_above + t_below)

    # --- Step 3: coarse x_c at T_c as minimum of |H| ---
    h_vals = np.array([
        _hessian_scalar_at(
            dbf, components, phase_name, indep_name, float(x), T_c, dep_component
        )
        for x in x_arr
    ])
    finite_mask = np.isfinite(h_vals)
    if not np.any(finite_mask):
        return None

    x_arr_fin = x_arr[finite_mask]
    h_arr_fin = h_vals[finite_mask]
    x_c_idx = int(np.argmin(np.abs(h_arr_fin)))
    x_c = float(x_arr_fin[x_c_idx])

    ix = np.where(finite_mask)[0][x_c_idx]
    lo, hi = max(0, ix - 2), min(len(x_arr) - 1, ix + 2)
    for a, b in zip(range(lo, hi), range(lo + 1, hi + 1)):
        if np.isfinite(h_vals[a]) and np.isfinite(h_vals[b]) and h_vals[a] * h_vals[b] < 0:
            with contextlib.suppress(ValueError):
                x_c = float(brentq(
                    lambda x: _hessian_scalar_at(
                        dbf, components, phase_name, indep_name, x, T_c, dep_component
                    ),
                    float(x_arr[a]),
                    float(x_arr[b]),
                    xtol=1e-7,
                ))
            break

    # --- Step 4: 2D Newton polish on F(x,T) = [H(x,T), G'''(x,T)] ---
    # Scale x by T_range span so both variables have comparable magnitudes.
    T_scale = float(T_range[1] - T_range[0])
    x_lo, x_hi = float(x_range[0]), float(x_range[1])

    def _residuals(params: np.ndarray) -> np.ndarray:
        xv = float(np.clip(params[0], x_lo + 1e-4, x_hi - 1e-4))
        Tv = float(np.clip(params[1] * T_scale + T_range[0], T_range[0] + 1.0, T_range[1] - 1.0))
        h_val = _hessian_scalar_at(dbf, components, phase_name, indep_name, xv, Tv, dep_component)
        if mode == "analytical":
            c_val = _third_deriv_scalar_analytical(
                dbf, components, phase_name, indep_name, xv, Tv, dep_component
            )
        else:
            c_val = _third_deriv_scalar_at(
                dbf, components, phase_name, indep_name, xv, Tv, dep_component
            )
        if not np.isfinite(h_val) or not np.isfinite(c_val):
            return np.array([1e10, 1e10])
        return np.array([h_val, c_val])

    x0_scaled = np.array([x_c, (T_c - T_range[0]) / T_scale])
    sol = root(_residuals, x0_scaled, method="hybr", options={"xtol": 1e-10, "maxfev": 500})

    if sol.success or np.max(np.abs(sol.fun)) < 1.0:
        x_c_pol = float(np.clip(sol.x[0], x_lo, x_hi))
        T_c_pol = float(np.clip(sol.x[1] * T_scale + T_range[0], T_range[0], T_range[1]))
    else:
        x_c_pol, T_c_pol = x_c, T_c

    h_res = _hessian_scalar_at(dbf, components, phase_name, indep_name, x_c_pol, T_c_pol, dep_component)
    if mode == "analytical":
        c_res = _third_deriv_scalar_analytical(
            dbf, components, phase_name, indep_name, x_c_pol, T_c_pol, dep_component
        )
    else:
        c_res = _third_deriv_scalar_at(
            dbf, components, phase_name, indep_name, x_c_pol, T_c_pol, dep_component
        )
    if not np.isfinite(h_res):
        h_res = float("nan")
    if not np.isfinite(c_res):
        c_res = float("nan")

    if full_output:
        return float(x_c_pol), float(T_c_pol), float(h_res), float(c_res)
    return float(x_c_pol), float(T_c_pol)


def compare_critical_point_modes(
    dbf: Database,
    components: list[str],
    phase_name: str,
    T_range: tuple[float, float],
    x_range: tuple[float, float] = (0.02, 0.98),
    dep_component: str | None = None,
    n_T: int = 60,
    n_x: int = 80,
) -> dict:
    """Run ``critical_point_binary`` in both FD and analytical modes and compare.

    Returns:
        dict with keys ``"fd"`` and ``"analytical"``, each holding
        ``(x_c, T_c, h_residual, c_residual)`` from the respective mode,
        or ``None`` if the solver did not converge.
    """
    result = {}
    for m in ("fd", "analytical"):
        result[m] = critical_point_binary(
            dbf, components, phase_name, T_range,
            x_range=x_range, dep_component=dep_component,
            n_T=n_T, n_x=n_x, full_output=True, mode=m,
        )
    return result


def critical_point_multicomponent(
    dbf: Database,
    components: list[str],
    phase_name: str,
    conds: dict,
    dep_component: str | None = None,
    h: float | None = None,
    spinodal_tol_fraction: float = 0.01,
    dvvv_tol_fraction: float = 0.01,
    mode: Literal["fd", "analytical"] = "fd",
) -> bool:
    r"""Test whether a composition is at or near a multicomponent critical point.

    At a spinodal point (smallest gauge-invariant eigenvalue λ_min ≈ 0) the
    critical-point condition is C[v, v, v] = 0 where v is the corresponding
    G-normalised eigenvector. This function returns True if both conditions hold
    within tolerance.

    Args:
        dbf (Database): Thermodynamic database.
        components (list[str]): System components.
        phase_name (str): Target phase.
        conds (dict): Conditions (T, P, all independent v.X). The composition
            should already be near the spinodal boundary.
        dep_component (str | None): Dependent component.
        h (float | None): FD step for C; see chemical_hessian_derivative.
            Ignored when ``mode="analytical"``.
        mode (str): ``"fd"`` uses FD third derivatives (default);
            ``"analytical"`` uses the second-order Jansson path.
        spinodal_tol_fraction (float): λ_min is considered zero if
            |λ_min| < spinodal_tol_fraction × RT. Defaults to 0.01.
        dvvv_tol_fraction (float): C[v,v,v] is considered zero if
            |C[v,v,v]| < dvvv_tol_fraction × RT. Defaults to 0.01.

    Returns:
        bool: True if the point is on (or very near) the spinodal AND satisfies
            the critical-point condition C[v,v,v] ≈ 0.

    References:
        Kunselman (2026), Ch. 6, §6.3.
    """
    H, _, _ = chemical_hessian(
        dbf, components, phase_name, conds, dep_component=dep_component
    )
    evals, evecs = gauge_invariant_eig(H)

    T = float(conds.get(pv.T, 298.15))
    rt = 8.314 * T

    if abs(evals[0]) > spinodal_tol_fraction * rt:
        return False

    if mode == "analytical":
        C, _, _ = chemical_hessian_derivative_analytical(
            dbf, components, phase_name, conds,
            dep_component=dep_component,
        )
    else:
        C, _, _ = chemical_hessian_derivative(
            dbf, components, phase_name, conds,
            dep_component=dep_component, h=h,
        )
    v_min = evecs[:, 0]
    dvvv = directional_third_derivative(C, v_min)

    return bool(abs(dvvv) < dvvv_tol_fraction * rt)
