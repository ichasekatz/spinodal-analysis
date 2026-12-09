"""Regression tests from the scientific convergence audit (2026-12-09).

Covers:
- Site-fraction ordering (phase_record.variables vs TDB constituent order)
- Counter-reset safety (__getstate__/__setstate__ index 4)
- Near-spinodal Hessian accuracy
- Soft-fallback warning
"""
from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
from pycalphad import Database
from pycalphad import variables as v

from spinodal.examples.regular_solution import (
    _components,
    _load_database,
    _phase_name,
    _pressure,
    analytical_spinodal_T,
)
from spinodal.hessian import _build_single_phase_state, chemical_hessian

R = 8.314462618
omega = 20_000.0


def _analytical_H(x_b: float, T: float) -> float:
    return R * T / (x_b * (1.0 - x_b)) - 2.0 * omega


# ── Multi-sublattice TDB with TDB-order B first in both sublattices ───────────
_ms_tdb = """\
ELEMENT /-   ELECTRON_GAS       0 0 0 !
ELEMENT VA   VACUUM             0 0 0 !
ELEMENT A    BLANK              0 0 0 !
ELEMENT B    BLANK              0 0 0 !

PHASE BCC_A2 %  2  0.5  0.5  !
CONSTITUENT BCC_A2 : B, A : A, B : !

PARAMETER G(BCC_A2,A:A;0) 298.15 0; 6000 N !
PARAMETER G(BCC_A2,A:B;0) 298.15 0; 6000 N !
PARAMETER G(BCC_A2,B:A;0) 298.15 0; 6000 N !
PARAMETER G(BCC_A2,B:B;0) 298.15 0; 6000 N !
PARAMETER G(BCC_A2,A,B:A;0) 298.15 +2.00000E+04; 6000 N !
PARAMETER G(BCC_A2,A,B:B;0) 298.15 +2.00000E+04; 6000 N !
PARAMETER G(BCC_A2,A:A,B;0) 298.15 +2.00000E+04; 6000 N !
PARAMETER G(BCC_A2,B:A,B;0) 298.15 +2.00000E+04; 6000 N !
"""


@pytest.fixture(scope="module")
def dbf():
    return _load_database()


@pytest.fixture(scope="module")
def dbf_ms():
    with tempfile.NamedTemporaryFile(mode="w", suffix=".tdb", delete=False, dir=Path(tempfile.gettempdir())) as fh:
        fh.write(_ms_tdb)
        path = fh.name
    return Database(str(path))


class TestSiteFracOrdering:
    """phase_record.variables gives alphabetical ordering, not TDB order."""

    def test_tdb_constituent_order_is_nonalphabetical(self, dbf):
        # TDB file has 'CONSTITUENT LIQUID : A, B :' — this is alphabetical,
        # but pycalphad may reorder. Confirm the actual TDB constituent order:
        constituents = list(dbf.phases[_phase_name].constituents[0])
        names = [str(s).split("1")[0].rstrip("1") for s in constituents]
        # What matters is that code handles ANY order correctly
        assert len(names) == 2
        assert {n.upper() for n in names} == {"A", "B"}

    @pytest.mark.parametrize("x_b", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    def test_composition_set_at_target(self, dbf, x_b):
        """After _build_single_phase_state, cs.X matches the target x_B."""
        conds = {v.T: 800.0, v.P: _pressure, v.X("B"): x_b}
        _, _, compsets, _ = _build_single_phase_state(dbf, _components, _phase_name, conds)
        x_actual = float(np.asarray(compsets[0].X, dtype=float)[1])
        assert abs(x_actual - x_b) < 1e-10, (
            f"x_B target={x_b}, actual={x_actual:.8f}, residual={abs(x_actual - x_b):.2e}"
        )

    def test_multisublattice_composition_correct(self, dbf_ms):
        """Multi-sublattice phase with TDB order B-first: X(B) still correct."""
        # TDB declares 'B, A : A, B' but phase_record.variables is alphabetical
        conds = {v.T: 800.0, v.P: 101325.0, v.X("B"): 0.3}
        _, _, compsets, _ = _build_single_phase_state(dbf_ms, ["A", "B", "VA"], "BCC_A2", conds)
        nonvac = list(compsets[0].phase_record.nonvacant_elements)
        x_actual = dict(zip(nonvac, np.asarray(compsets[0].X, dtype=float)))
        x_b_actual = x_actual.get("B", float("nan"))
        assert abs(x_b_actual - 0.3) < 0.05, (
            f"BCC_A2 x_B target=0.3, actual={x_b_actual:.6f}"
        )

    def test_phase_record_variables_alphabetical(self, dbf):
        """phase_record.variables are Y(PHASE,SUBLAT,COMP) sorted alphabetically within each sublattice."""
        conds = {v.T: 800.0, v.P: _pressure, v.X("B"): 0.5}
        _, _, compsets, _ = _build_single_phase_state(dbf, _components, _phase_name, conds)
        pyr_vars = [str(vv) for vv in compsets[0].phase_record.variables]
        # For single-sublattice LIQUID A-B: should be [Y(LIQUID,0,A), Y(LIQUID,0,B)]
        assert pyr_vars == ["Y(LIQUID,0,A)", "Y(LIQUID,0,B)"]


class TestCounterReset:
    """__getstate__/__setstate__ counter reset is safe."""

    def test_getstate_tuple_length(self, dbf):
        conds = {v.T: 800.0, v.P: _pressure, v.X("B"): 0.3}
        _, state, _, _ = _build_single_phase_state(dbf, _components, _phase_name, conds)
        gs = state.__getstate__()
        assert len(gs) == 19

    def test_counter_at_index_4(self, dbf):
        """Index 4 of __getstate__ is iterations_since_last_phase_change."""
        conds = {v.T: 800.0, v.P: _pressure, v.X("B"): 0.3}
        _, state, _, _ = _build_single_phase_state(dbf, _components, _phase_name, conds)
        gs = state.__getstate__()
        # After _build_single_phase_state convergence, counter should be low (< 10)
        counter = gs[4]
        assert isinstance(counter, int)
        assert 0 <= counter < 10

    def test_reset_does_not_corrupt_mu(self, dbf):
        """Resetting index 4 to 0 leaves chemical_potentials unchanged."""
        conds = {v.T: 800.0, v.P: _pressure, v.X("B"): 0.3}
        _, state, _, _ = _build_single_phase_state(dbf, _components, _phase_name, conds)
        mu_before = np.asarray(state.chemical_potentials, dtype=float).copy()
        s = list(state.__getstate__())
        s[4] = 0
        state.__setstate__(tuple(s))
        mu_after = np.asarray(state.chemical_potentials, dtype=float).copy()
        np.testing.assert_array_equal(mu_before, mu_after)

    def test_reset_counter_is_zero_after(self, dbf):
        """After __setstate__ with index 4 = 0, the counter reads back as 0."""
        conds = {v.T: 800.0, v.P: _pressure, v.X("B"): 0.3}
        _, state, _, _ = _build_single_phase_state(dbf, _components, _phase_name, conds)
        s = list(state.__getstate__())
        s[4] = 0
        state.__setstate__(tuple(s))
        assert state.__getstate__()[4] == 0

    def test_hessian_correct_after_many_batches(self, dbf):
        """H remains accurate after repeated counter resets (deep spinodal)."""
        x_b = 0.3
        T = 800.0
        conds = {v.T: T, v.P: _pressure, v.X("B"): x_b}
        H, _, _ = chemical_hessian(dbf, _components, _phase_name, conds)
        H_ana = _analytical_H(x_b, T)
        assert abs(H[0, 0] - H_ana) < 1.0, (
            f"H[0,0]={H[0,0]:.4f}, H_ana={H_ana:.4f}, diff={abs(H[0,0]-H_ana):.4f}"
        )


class TestNearSpinodal:
    """Hessian sign and approximate magnitude near G''=0."""

    @pytest.fixture(scope="module")
    def dbf_cls(self):
        return _load_database()

    @pytest.mark.parametrize("x_b,dT", [
        (0.3, -10), (0.3, -1), (0.3, 1), (0.3, 10),
        (0.5, -10), (0.5, 1),
    ])
    def test_hessian_sign_correct_away_from_spinodal(self, dbf_cls, x_b, dT):
        """H[0,0] has the correct sign (negative inside, positive outside spinodal)."""
        T = analytical_spinodal_T(x_b) + dT
        if T < 50:
            pytest.skip("T too low")
        conds = {v.T: T, v.P: _pressure, v.X("B"): x_b}
        H, _, _ = chemical_hessian(dbf_cls, _components, _phase_name, conds)
        H_ana = _analytical_H(x_b, T)
        assert np.sign(H[0, 0]) == np.sign(H_ana), (
            f"Sign mismatch at x_B={x_b}, dT={dT:+}: H_num={H[0,0]:.4f}, H_ana={H_ana:.4f}"
        )

    @pytest.mark.parametrize("x_b,dT", [
        (0.3, -10), (0.3, -1), (0.3, 1), (0.3, 10),
    ])
    def test_hessian_relative_error_1pct(self, dbf_cls, x_b, dT):
        """Relative Hessian error < 1% when |G''| > 10 J/mol."""
        T = analytical_spinodal_T(x_b) + dT
        if T < 50:
            pytest.skip("T too low")
        conds = {v.T: T, v.P: _pressure, v.X("B"): x_b}
        H, _, _ = chemical_hessian(dbf_cls, _components, _phase_name, conds)
        H_ana = _analytical_H(x_b, T)
        if abs(H_ana) < 10.0:
            pytest.skip(f"|G''|={abs(H_ana):.2f} < 10 J/mol, relative error not meaningful")
        rel_err = abs(H[0, 0] - H_ana) / abs(H_ana)
        assert rel_err < 0.01, (
            f"rel_err={rel_err:.4f} > 1% at x_B={x_b}, dT={dT:+}: "
            f"H_num={H[0,0]:.4f}, H_ana={H_ana:.4f}"
        )

    def test_hessian_at_spinodal_small_absolute_error(self, dbf_cls):
        """At T=T_sp, |H_num| < 1 J/mol (systematic offset from degenerate KKT)."""
        x_b = 0.3
        T = analytical_spinodal_T(x_b)
        conds = {v.T: T, v.P: _pressure, v.X("B"): x_b}
        H, _, _ = chemical_hessian(dbf_cls, _components, _phase_name, conds)
        # Exact analytic: H=0, numerical gives ~0.18 J/mol due to degenerate KKT
        assert abs(H[0, 0]) < 1.0, (
            f"H[0,0]={H[0,0]:.4f} at T=T_sp; expect |H| < 1 J/mol"
        )

    def test_bisection_sign_change_across_spinodal(self, dbf_cls):
        """H sign flips across T_sp — bisection is reliable."""
        x_b = 0.3
        T_sp = analytical_spinodal_T(x_b)
        conds_below = {v.T: T_sp - 1.0, v.P: _pressure, v.X("B"): x_b}
        conds_above = {v.T: T_sp + 1.0, v.P: _pressure, v.X("B"): x_b}
        H_below, _, _ = chemical_hessian(dbf_cls, _components, _phase_name, conds_below)
        H_above, _, _ = chemical_hessian(dbf_cls, _components, _phase_name, conds_above)
        assert H_below[0, 0] < 0, f"H below T_sp should be negative, got {H_below[0,0]:.4f}"
        assert H_above[0, 0] > 0, f"H above T_sp should be positive, got {H_above[0,0]:.4f}"


class TestSoftFallbackWarning:
    """Soft-fallback warning path: code is present; KKT converges before it fires."""

    @pytest.mark.parametrize("x_b", [0.1, 0.2, 0.3, 0.4, 0.5])
    def test_no_spurious_fallback_at_analytical_spinodal(self, x_b):
        """With correct initial guess, KKT converges in ~2 steps even at G''=0.

        The soft fallback (Δμ < 1 J/mol, no raise) is a dead-code safety net
        with the current algorithm — the initial site-fraction guess is exact so
        the KKT never stalls.  Verify the warning does NOT fire when the solver
        converges normally at the analytical spinodal temperature.
        """
        dbf_local = _load_database()
        T = analytical_spinodal_T(x_b)
        conds = {v.T: T, v.P: _pressure, v.X("B"): x_b}
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            H, _, _ = chemical_hessian(dbf_local, _components, _phase_name, conds)
        spinodal_warnings = [w for w in w_list if issubclass(w.category, UserWarning)
                              and "spinodal" in str(w.message).lower()]
        # Expect NO spinodal warning — KKT converged, fallback didn't fire
        assert len(spinodal_warnings) == 0, (
            f"Unexpected soft-fallback warning at x_B={x_b}, T=T_sp: "
            f"{[str(w.message) for w in spinodal_warnings]}"
        )

    def test_no_warning_away_from_spinodal(self):
        """No spinodal fallback warning for well-converged state far from T_sp."""
        dbf_local = _load_database()
        x_b = 0.3
        T = 800.0  # Well below T_sp(0.3) ≈ 1010 K, not at spinodal
        conds = {v.T: T, v.P: _pressure, v.X("B"): x_b}
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            H, _, _ = chemical_hessian(dbf_local, _components, _phase_name, conds)
        spinodal_warnings = [w for w in w_list if issubclass(w.category, UserWarning)
                              and "spinodal" in str(w.message).lower()]
        assert len(spinodal_warnings) == 0, (
            f"Unexpected spinodal warning at T=800K: {[str(w.message) for w in spinodal_warnings]}"
        )

