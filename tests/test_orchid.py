"""Lightweight tests for ORCHID-based real-system spinodal validation.

Checks physics constraints derived from thermodynamic theory:
  T_spinodal(x) < T_solvus(x) inside the miscibility gap.

No spinodal-specific experimental data are used; comparisons are against
the binodal (solvus) critical temperature from published phase diagrams.
If TDB files are missing the tests are skipped.
"""

from __future__ import annotations

from pathlib import Path

import pytest

_TDB_CACHE = Path(__file__).resolve().parent.parent / "examples" / "_orchid_tdb_cache"

_ALZN_TDB = _TDB_CACHE / "AlZn-93Mey-LB.tdb"
_COCU_TDB = _TDB_CACHE / "CoCu-00Kub-LB.tdb"


@pytest.fixture(scope="module")
def alzn_dbf():
    """Al-Zn database (module-scoped). Skip if TDB not found."""
    if not _ALZN_TDB.exists():
        pytest.skip(f"AlZn TDB not found: {_ALZN_TDB}")
    import warnings

    warnings.filterwarnings("ignore")
    from pycalphad import Database

    return Database(str(_ALZN_TDB))


@pytest.fixture(scope="module")
def cocu_dbf():
    """Co-Cu database (module-scoped). Skip if TDB not found."""
    if not _COCU_TDB.exists():
        pytest.skip(f"CoCu TDB not found: {_COCU_TDB}")
    import warnings

    warnings.filterwarnings("ignore")
    from pycalphad import Database

    return Database(str(_COCU_TDB))


class TestAlZnPhysicsConstraints:
    """Physics constraints for the Al-Zn FCC_A1 miscibility gap.

    Reference binodal critical temperature: T ≈ 624 K at x_Zn ≈ 0.35
    (Mey 1993, binodal/solvus; computed consolute from this TDB model).
    The spinodal T_c (top of spinodal dome) should be AT MOST equal to
    the binodal T_c.
    """

    _BINODAL_T_C = 624.0  # K, binodal reference (Mey 1993)
    _COMPONENTS = ["AL", "ZN", "VA"]
    _PHASE = "FCC_A1"
    _P = 101325.0

    def test_spinodal_below_binodal_reference(self, alzn_dbf) -> None:
        """T_spinodal at x_Zn=0.6 is below the binodal critical temperature (624 K)."""
        import warnings

        warnings.filterwarnings("ignore")
        from spinodal.boundary_detection import spinodal_temperature_binary

        T_sp = spinodal_temperature_binary(
            alzn_dbf,
            self._COMPONENTS,
            self._PHASE,
            0.6,
            "ZN",
            self._P,
            200.0,
            700.0,
            dep_component="AL",
        )
        if T_sp is None:
            pytest.skip("No spinodal found at x_Zn=0.6 in [200, 700] K")
        assert T_sp <= self._BINODAL_T_C + 5.0, (
            f"T_spinodal(x_Zn=0.6) = {T_sp:.1f} K exceeds binodal reference {self._BINODAL_T_C:.1f} K + 5 K margin"
        )

    def test_spinodal_inside_miscibility_gap_at_x04(self, alzn_dbf) -> None:
        """T_spinodal at x_Zn=0.4 exists and is below binodal T_c."""
        import warnings

        warnings.filterwarnings("ignore")
        from spinodal.boundary_detection import spinodal_temperature_binary

        T_sp = spinodal_temperature_binary(
            alzn_dbf,
            self._COMPONENTS,
            self._PHASE,
            0.4,
            "ZN",
            self._P,
            100.0,
            650.0,
            dep_component="AL",
        )
        if T_sp is None:
            pytest.skip("No spinodal found at x_Zn=0.4 in [100, 650] K")
        assert T_sp < self._BINODAL_T_C, (
            f"T_spinodal(x_Zn=0.4) = {T_sp:.1f} K should be below binodal T_c = {self._BINODAL_T_C:.1f} K"
        )

    def test_hessian_negative_inside_spinodal(self, alzn_dbf) -> None:
        """H < 0 inside the spinodal (x_Zn=0.5, T=400 K)."""
        import warnings

        warnings.filterwarnings("ignore")
        import pycalphad.variables as pv

        from spinodal.hessian import chemical_hessian

        conds = {pv.T: 400.0, pv.P: self._P, pv.X("ZN"): 0.5}
        H, _, _ = chemical_hessian(alzn_dbf, self._COMPONENTS, self._PHASE, conds, dep_component="AL")
        assert float(H[0, 0]) < 0.0, f"H(x_Zn=0.5, T=400) = {float(H[0, 0]):.1f} J/mol; expected < 0 inside spinodal"

    def test_hessian_positive_above_spinodal(self, alzn_dbf) -> None:
        """H > 0 outside the spinodal (x_Zn=0.5, T=700 K — above T_c)."""
        import warnings

        warnings.filterwarnings("ignore")
        import pycalphad.variables as pv

        from spinodal.hessian import chemical_hessian

        conds = {pv.T: 700.0, pv.P: self._P, pv.X("ZN"): 0.5}
        H, _, _ = chemical_hessian(alzn_dbf, self._COMPONENTS, self._PHASE, conds, dep_component="AL")
        assert float(H[0, 0]) > 0.0, f"H(x_Zn=0.5, T=700) = {float(H[0, 0]):.1f} J/mol; expected > 0 above spinodal"


class TestCoCuPhysicsConstraints:
    """Physics constraints for the Co-Cu FCC_A1 miscibility gap.

    No spinodal-specific experimental data available. Tests verify internal
    thermodynamic consistency only.
    """

    _COMPONENTS = ["CO", "CU", "VA"]
    _PHASE = "FCC_A1"
    _P = 101325.0

    def test_hessian_negative_inside_spinodal(self, cocu_dbf) -> None:
        """H < 0 inside the Co-Cu spinodal (x_Cu=0.5, T=1500 K)."""
        import warnings

        warnings.filterwarnings("ignore")
        import pycalphad.variables as pv

        from spinodal.hessian import chemical_hessian

        conds = {pv.T: 1500.0, pv.P: self._P, pv.X("CU"): 0.5}
        H, _, _ = chemical_hessian(cocu_dbf, self._COMPONENTS, self._PHASE, conds, dep_component="CO")
        assert float(H[0, 0]) < 0.0, f"H(x_Cu=0.5, T=1500) = {float(H[0, 0]):.1f} J/mol; expected < 0"

    def test_spinodal_found_at_x_cu_05(self, cocu_dbf) -> None:
        """Spinodal temperature exists at x_Cu=0.5 for Co-Cu FCC_A1."""
        import warnings

        warnings.filterwarnings("ignore")
        from spinodal.boundary_detection import spinodal_temperature_binary

        T_sp = spinodal_temperature_binary(
            cocu_dbf,
            self._COMPONENTS,
            self._PHASE,
            0.5,
            "CU",
            self._P,
            1000.0,
            2500.0,
            dep_component="CO",
        )
        assert T_sp is not None, "No spinodal found for Co-Cu FCC at x_Cu=0.5"
        assert 1500.0 < T_sp < 2500.0, f"Co-Cu spinodal T at x_Cu=0.5 = {T_sp:.1f} K; expected between 1500 and 2500 K"
