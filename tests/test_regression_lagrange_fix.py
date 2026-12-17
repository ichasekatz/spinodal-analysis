"""Regression tests for the DOF-specific Lagrange correction bug in fixed_component_second_differential.

Bug summary
-----------
A previous "DOF-specific Lagrange correction" in the second-order Jansson KKT
subtracted ``δμ_k[comp] × mass_jac[comp, _k]`` from each row of ``known_vec``.
For a constant-stoichiometry CEF phase this broke the identity
  G'''_contraction[ZN] − G'''_contraction[AL] = G'''_comp
producing the systematic error
  G'''_analytical = −x_j × G'''_FD   (factor −1/x_j at every composition)

The correction was removed in commit 5ed6755a (pycalphad branch second-order-jansson-tt).

These tests confirm the corrected behaviour and would FAIL on the pre-fix code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

_TDB_CACHE = Path(__file__).resolve().parent.parent / "examples" / "_orchid_tdb_cache"
_ALZN_TDB = _TDB_CACHE / "AlZn-93Mey-LB.tdb"

_COMPONENTS = ["AL", "ZN", "VA"]
_PHASE = "FCC_A1"


@pytest.fixture(scope="module")
def alzn_dbf():
    if not _ALZN_TDB.exists():
        pytest.skip(f"AlZn TDB not found: {_ALZN_TDB}")
    import warnings
    warnings.filterwarnings("ignore")
    from pycalphad import Database
    return Database(str(_ALZN_TDB))


def _conds(x_zn: float, T: float):
    import pycalphad.variables as pv
    return {pv.T: T, pv.P: 101325.0, pv.X("ZN"): x_zn, pv.N: 1.0}


# Representative compositions and temperatures — same as validation script
_POINTS = [
    (0.10, 500.0),
    (0.20, 540.0),
    (0.30, 580.0),
    (0.50, 500.0),
    (0.65, 580.0),
    (0.80, 580.0),
]


class TestLagrangeCorrectionRemoved:
    """The analytical G''' must equal the FD G''' to within 1%, not equal -x_j × G'''_FD."""

    def test_ratio_near_unity(self, alzn_dbf):
        """Ana/FD ratio must be ≈ 1.0, not −1/x_j (pre-fix behaviour)."""
        from spinodal import chemical_hessian_derivative, chemical_hessian_derivative_analytical

        for x_zn, T in _POINTS:
            conds = _conds(x_zn, T)
            C_fd, _, _ = chemical_hessian_derivative(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            C_an, _, _ = chemical_hessian_derivative_analytical(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            c_fd = float(C_fd[0, 0, 0])
            c_an = float(C_an[0, 0, 0])
            if abs(c_fd) < 1.0:
                continue  # skip near-zero (critical point neighbourhood)
            ratio = c_an / c_fd
            assert abs(ratio - 1.0) < 0.02, (
                f"x(ZN)={x_zn}, T={T}: ratio Ana/FD = {ratio:.4f}, expected ≈ 1.0. "
                f"Pre-fix code would give ratio ≈ {-x_zn:.4f} = −x_j."
            )

    def test_bug_signature_absent(self, alzn_dbf):
        """Confirm the old factor −1/x_j is NOT present."""
        from spinodal import chemical_hessian_derivative, chemical_hessian_derivative_analytical

        for x_zn, T in _POINTS:
            conds = _conds(x_zn, T)
            C_fd, _, _ = chemical_hessian_derivative(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            C_an, _, _ = chemical_hessian_derivative_analytical(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            c_fd = float(C_fd[0, 0, 0])
            c_an = float(C_an[0, 0, 0])
            if abs(c_fd) < 1.0:
                continue
            ratio = c_an / c_fd
            bug_factor = -x_zn
            assert abs(ratio - bug_factor) > 0.5, (
                f"x(ZN)={x_zn}, T={T}: ratio={ratio:.4f} is suspiciously close to "
                f"−x_j={bug_factor:.4f} — Lagrange correction bug may still be present."
            )

    def test_sign_agreement(self, alzn_dbf):
        """Ana and FD must have the same sign away from x=0.5 (zero-crossing)."""
        from spinodal import chemical_hessian_derivative, chemical_hessian_derivative_analytical

        for x_zn, T in [(0.1, 500.0), (0.3, 560.0), (0.7, 560.0), (0.9, 580.0)]:
            conds = _conds(x_zn, T)
            C_fd, _, _ = chemical_hessian_derivative(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            C_an, _, _ = chemical_hessian_derivative_analytical(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            c_fd = float(C_fd[0, 0, 0])
            c_an = float(C_an[0, 0, 0])
            if abs(c_fd) < 10.0:
                continue
            assert np.sign(c_an) == np.sign(c_fd), (
                f"x(ZN)={x_zn}, T={T}: sign mismatch — Ana={c_an:.1f}, FD={c_fd:.1f}. "
                f"Pre-fix code had sign flips due to −x_j factor."
            )

    def test_relative_error_below_threshold(self, alzn_dbf):
        """Relative error |Ana − FD| / |FD| < 1% at all test points."""
        from spinodal import chemical_hessian_derivative, chemical_hessian_derivative_analytical

        errors = []
        for x_zn, T in _POINTS:
            conds = _conds(x_zn, T)
            C_fd, _, _ = chemical_hessian_derivative(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            C_an, _, _ = chemical_hessian_derivative_analytical(
                alzn_dbf, _COMPONENTS, _PHASE, conds
            )
            c_fd = float(C_fd[0, 0, 0])
            c_an = float(C_an[0, 0, 0])
            if abs(c_fd) < 1.0:
                continue
            rel = abs(c_an - c_fd) / abs(c_fd)
            errors.append((x_zn, T, rel))
            assert rel < 0.01, (
                f"x(ZN)={x_zn}, T={T}: rel error {rel:.3e} > 1%. "
                f"Pre-fix code had errors of order |1 + 1/x_j| ≈ {1 + 1/x_zn:.1f}."
            )
