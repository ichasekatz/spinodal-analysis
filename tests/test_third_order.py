"""Tests for third_order.py: C tensor, critical-point detection, eigenvalue derivatives.

Analytical benchmarks use the symmetric binary regular solution:

    G(x,T) = Omega * x*(1-x) + RT * [x*ln x + (1-x)*ln(1-x)]
    G''(x,T) = -2*Omega + RT / (x*(1-x))          → chemical Hessian scalar
    G'''(x,T) = RT * [-1/x^2 + 1/(1-x)^2]         → C[0,0,0] scalar
    x_c = 0.5  (G''' = 0 by symmetry)
    T_c = Omega / (2R) ≈ 1202.6 K

References:
    Cahn, J.W. (1961). On spinodal decomposition. Acta Metall. 9, 795-801.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pycalphad.variables as pv
import pytest
from pycalphad import Database

from spinodal.eigenanalysis import composition_metric, gauge_invariant_eig
from spinodal.examples.regular_solution import (
    _components,
    _load_database,
    _phase_name,
    _pressure,
    _t_critical,
    gas_constant,
)
from spinodal.hessian import chemical_hessian
from spinodal.third_order import (
    chemical_hessian_derivative,
    chemical_hessian_derivative_analytical,
    critical_point_binary,
    directional_third_derivative,
    hessian_eigenvalue_derivative,
)

# ── Nonsymmetric model fixtures ───────────────────────────────────────────────

_L0_nonsym = 20_000.0
_L1_nonsym = -5_000.0

_tdb_nonsym = f"""\
ELEMENT /-   ELECTRON_GAS       0 0 0 !
ELEMENT VA   VACUUM             0 0 0 !
ELEMENT A    BLANK              0 0 0 !
ELEMENT B    BLANK              0 0 0 !
PHASE LIQUID %  1  1.0  !
CONSTITUENT LIQUID : A, B : !
PARAMETER G(LIQUID,A;0) 298.15 0; 6000 N !
PARAMETER G(LIQUID,B;0) 298.15 0; 6000 N !
PARAMETER G(LIQUID,A,B;0) 298.15 +{_L0_nonsym:.5E}; 6000 N !
PARAMETER G(LIQUID,A,B;1) 298.15 {_L1_nonsym:.5E}; 6000 N !
"""


def _load_nonsym_database() -> Database:
    """Load a nonsymmetric Redlich-Kister binary (L0=20000, L1=-5000)."""
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".tdb", delete=False, dir=Path(tempfile.gettempdir())
    ) as fh:
        fh.write(_tdb_nonsym)
    return Database(fh.name)


def _analytical_g3_nonsym(x_b: float, T: float) -> float:
    r"""Analytical G''' for the nonsymmetric binary.

    Standard CALPHAD convention: G(LIQUID,A,B;1) multiplies (x_A - x_B).
    d³[L1*x*(1-x)*(x-(1-x))]/dx_B³ = +12*L1 (confirmed by FD outside spinodal).

    G''' = RT[-1/x^2 + 1/(1-x)^2] + 12*L1
    """
    return gas_constant * T * (-1.0 / x_b**2 + 1.0 / (1.0 - x_b)**2) + 12.0 * _L1_nonsym


def _analytical_g3(x_b: float, T: float) -> float:
    r"""Analytical G''' = d³G/dx³ for the symmetric binary regular solution.

    G''' = RT * [-1/x^2 + 1/(1-x)^2]

    Args:
        x_b (float): Mole fraction of component B.
        T (float): Temperature in K.

    Returns:
        float: Third composition derivative of G in J/mol.
    """
    return gas_constant * T * (-1.0 / x_b**2 + 1.0 / (1.0 - x_b) ** 2)


def _conds(x_b: float, T: float) -> dict:
    """Build conditions dict for the regular-solution phase at (x_B, T)."""
    return {pv.T: T, pv.P: _pressure, pv.X("B"): x_b}


@pytest.fixture(scope="module")
def dbf():
    """Regular-solution TDB (module-scoped to avoid repeated file writes)."""
    return _load_database()


class TestChemicalHessianDerivative:
    """Tests for chemical_hessian_derivative against the analytical G'''."""

    @pytest.mark.parametrize(
        "x_b, T",
        [
            (0.2, 600.0),
            (0.3, 800.0),
            (0.4, 900.0),
            # Avoid x=0.5 (G'''=0 by symmetry; relative tolerance meaningless)
            (0.6, 900.0),
            (0.7, 800.0),
            (0.8, 600.0),
        ],
    )
    def test_scalar_matches_analytical(self, dbf, x_b: float, T: float) -> None:
        """C[0,0,0] matches the analytical G''' = RT[-1/x^2 + 1/(1-x)^2]."""
        conds = _conds(x_b, T)
        C, indep, dep = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds
        )

        assert C.shape == (1, 1, 1), f"Expected (1,1,1) C tensor; got {C.shape}"
        C_num = float(C[0, 0, 0])
        C_ana = _analytical_g3(x_b, T)

        # Both values should have the same sign — zero-crossing at x=0.5.
        assert np.sign(C_num) == np.sign(C_ana), (
            f"Sign mismatch at x_B={x_b}, T={T}: C_num={C_num:.1f}, C_ana={C_ana:.1f}"
        )
        assert abs(C_num - C_ana) / abs(C_ana) < 0.01, (
            f"x_B={x_b}, T={T}: relative error "
            f"{abs(C_num - C_ana)/abs(C_ana):.2e} > 1%"
        )

    def test_antisymmetry_around_xc(self, dbf) -> None:
        """G''' is antisymmetric: C(x, T) = -C(1-x, T) for a symmetric model."""
        T = 800.0
        for x_b in [0.2, 0.3, 0.4]:
            conds_lo = _conds(x_b, T)
            conds_hi = _conds(1.0 - x_b, T)
            C_lo, _, _ = chemical_hessian_derivative(
                dbf, _components, _phase_name, conds_lo
            )
            C_hi, _, _ = chemical_hessian_derivative(
                dbf, _components, _phase_name, conds_hi
            )
            assert float(C_lo[0, 0, 0]) == pytest.approx(
                -float(C_hi[0, 0, 0]), rel=0.01
            ), f"Antisymmetry violated at x_B={x_b}"

    def test_zero_at_xc(self, dbf) -> None:
        """G'''(x=0.5) ≈ 0 by symmetry of the regular solution."""
        T = 800.0
        C, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, _conds(0.5, T)
        )
        # Tolerance: allow up to 0.01 × |RT| (numerical FD noise near exact zero).
        tol = 0.01 * gas_constant * T
        assert abs(float(C[0, 0, 0])) < tol, (
            f"C[0,0,0] = {float(C[0,0,0]):.3f} J/mol at x=0.5 (expected ≈ 0)"
        )

    def test_indep_component_list(self, dbf) -> None:
        """chemical_hessian_derivative returns the same indep_components as chemical_hessian."""
        conds = _conds(0.3, 800.0)
        _, indep_H, dep_H = chemical_hessian(
            dbf, _components, _phase_name, conds
        )
        _, indep_C, dep_C = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds
        )
        assert indep_C == indep_H
        assert dep_C == dep_H

    def test_custom_step(self, dbf) -> None:
        """Results with a custom h are consistent with the default for smooth G'''."""
        conds = _conds(0.35, 750.0)
        C_def, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds
        )
        C_cst, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds, h=5e-5
        )
        assert abs(float(C_def[0, 0, 0]) - float(C_cst[0, 0, 0])) / abs(float(C_def[0, 0, 0])) < 0.02


class TestDirectionalThirdDerivative:
    """Tests for the directional contraction C[v, v, v]."""

    def test_binary_scalar_matches_entry(self, dbf) -> None:
        """For a binary, C[v, v, v] with v=[1] equals C[0,0,0]."""
        C, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, _conds(0.3, 800.0)
        )
        v_dir = np.array([1.0])
        assert directional_third_derivative(C, v_dir) == pytest.approx(float(C[0, 0, 0]))

    def test_scaling(self, dbf) -> None:
        """C[alpha*v, alpha*v, alpha*v] = alpha^3 * C[v, v, v]."""
        C, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, _conds(0.3, 800.0)
        )
        v_dir = np.array([1.0])
        alpha = 3.0
        assert directional_third_derivative(C, alpha * v_dir) == pytest.approx(
            alpha**3 * directional_third_derivative(C, v_dir), rel=1e-10
        )


class TestHessianEigenvalueDerivative:
    """Tests for the eigenvalue composition gradient."""

    def test_binary_sign_below_xc(self, dbf) -> None:
        """Below x_c=0.5 in the spinodal: dλ/dx < 0 (spinodal boundary on right)."""
        # At x_B=0.2 well inside spinodal (T=400 K, T_sp(0.2)≈576 K):
        # eigenvalue is negative and increasing toward zero as x → x_sp.
        x_b, T = 0.2, 400.0
        conds = _conds(x_b, T)
        H, _, _ = chemical_hessian(dbf, _components, _phase_name, conds)
        C, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, conds)
        dl = hessian_eigenvalue_derivative(H, C, eval_idx=0)
        # dλ/dx should match sign of G''' (negative for x_B < 0.5)
        C_ana = _analytical_g3(x_b, T)
        # G is 1×1 so the eigenvalue is H/2; d(eigenvalue)/dx = G'''/2
        assert np.sign(dl[0]) == np.sign(C_ana), (
            f"Sign of dλ/dx does not match sign of G''' at x={x_b}"
        )

    def test_binary_matches_finite_difference(self, dbf) -> None:
        """hessian_eigenvalue_derivative agrees with finite-difference of min_eigenvalue."""
        from spinodal.eigenanalysis import min_eigenvalue

        x_b, T = 0.3, 700.0
        dx = 1e-4
        conds = _conds(x_b, T)
        conds_p = _conds(x_b + dx, T)
        conds_m = _conds(x_b - dx, T)

        H, _, _ = chemical_hessian(dbf, _components, _phase_name, conds)
        C, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, conds)
        dl_analytic = float(hessian_eigenvalue_derivative(H, C, eval_idx=0)[0])

        H_p, _, _ = chemical_hessian(dbf, _components, _phase_name, conds_p)
        H_m, _, _ = chemical_hessian(dbf, _components, _phase_name, conds_m)
        dl_fd = (min_eigenvalue(H_p) - min_eigenvalue(H_m)) / (2 * dx)

        assert dl_analytic == pytest.approx(dl_fd, rel=0.02), (
            f"Eigenvalue derivative mismatch: analytic={dl_analytic:.1f}, "
            f"FD={dl_fd:.1f} J/mol"
        )


class TestCriticalPointBinary:
    """Tests for critical_point_binary on the regular-solution TDB."""

    def test_finds_critical_point(self, dbf) -> None:
        """critical_point_binary returns a result within the search range."""
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
        )
        assert result is not None, "critical_point_binary returned None"

    def test_critical_temperature_near_analytical(self, dbf) -> None:
        """T_c matches the analytical T_c = Omega/(2R) within 5 K."""
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
        )
        assert result is not None
        x_c, T_c = result
        assert abs(T_c - _t_critical) < 5.0, (
            f"T_c = {T_c:.2f} K, expected {_t_critical:.2f} K "
            f"(error = {abs(T_c - _t_critical):.2f} K)"
        )

    def test_critical_composition_near_xc(self, dbf) -> None:
        """x_c ≈ 0.5 for the symmetric regular solution."""
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
        )
        assert result is not None
        x_c, T_c = result
        assert abs(x_c - 0.5) < 0.03, (
            f"x_c = {x_c:.4f}, expected 0.5 (error = {abs(x_c - 0.5):.4f})"
        )

    def test_no_critical_point_above_range(self, dbf) -> None:
        """Returns None when both T_min and T_max are above T_c."""
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(_t_critical * 1.1, _t_critical * 1.5),
        )
        assert result is None, (
            "Expected None when search range is entirely above T_c"
        )

    def test_hessian_zero_at_critical(self, dbf) -> None:
        """H is small near the returned critical point.

        The Workspace equilibrium is singular at exactly (x_c, T_c) where G''=0
        and may return no composition sets.  Verify H≈0 by evaluating just below
        T_c (1 K), where Workspace converges reliably and |H| is still small.
        """
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
        )
        assert result is not None
        x_c, T_c = result
        # Evaluate 1 K below T_c to avoid Workspace singularity at G''=0
        H, _, _ = chemical_hessian(
            dbf, _components, _phase_name, _conds(x_c, T_c - 1.0)
        )
        # Tolerance: 1% of RT_c (numerical tolerance from T bisection ≈ 50 mK)
        tol = 0.01 * gas_constant * T_c
        assert abs(float(H[0, 0])) < tol * 10, (
            f"H(x_c, T_c-1K) = {float(H[0,0]):.1f} J/mol; expected ≈ 0"
        )

    def test_third_derivative_zero_at_critical(self, dbf) -> None:
        """G'''(x_c, T_c) ≈ 0 at the critical point."""
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
        )
        assert result is not None
        x_c, T_c = result
        C_ana = _analytical_g3(x_c, T_c)
        tol = 0.01 * gas_constant * T_c  # 1% of RT_c
        # For a symmetric model G'''(x_c=0.5) = 0 exactly; numerical x_c ≈ 0.5.
        assert abs(C_ana) < tol * 50, (
            f"G'''(x_c={x_c:.3f}, T_c={T_c:.1f}) = {C_ana:.1f} J/mol; "
            f"expected ≈ 0 (tolerance {tol*50:.1f})"
        )


class TestAnalyticalThirdOrder:
    """Tests for chemical_hessian_derivative_analytical against FD and analytics.

    These verify that the analytical second-order Jansson implementation in
    ``fixed_component_second_differential`` (Cython) produces C[i,j,k] consistent
    with both the FD reference and the exact regular-solution G'''.
    """

    @pytest.mark.parametrize(
        "x_b, T",
        [
            (0.2, 600.0),
            (0.3, 800.0),
            (0.4, 900.0),
            (0.6, 900.0),
            (0.7, 800.0),
            (0.8, 600.0),
        ],
    )
    def test_matches_analytical_g3(self, dbf, x_b: float, T: float) -> None:
        """Analytical C[0,0,0] matches exact G''' = RT[-1/x^2 + 1/(1-x)^2]."""
        conds = _conds(x_b, T)
        C, indep, dep = chemical_hessian_derivative_analytical(
            dbf, _components, _phase_name, conds
        )

        assert C.shape == (1, 1, 1), f"Expected (1,1,1); got {C.shape}"
        C_num = float(C[0, 0, 0])
        C_ana = _analytical_g3(x_b, T)

        assert np.sign(C_num) == np.sign(C_ana), (
            f"Sign mismatch at x={x_b}, T={T}: C_num={C_num:.1f}, C_ana={C_ana:.1f}"
        )
        assert abs(C_num - C_ana) / abs(C_ana) < 0.01, (
            f"x={x_b}, T={T}: rel error {abs(C_num - C_ana)/abs(C_ana):.2e} > 1%"
        )

    @pytest.mark.parametrize(
        "x_b, T",
        [
            (0.2, 700.0),
            (0.35, 850.0),
            (0.65, 750.0),
            (0.8, 650.0),
        ],
    )
    def test_matches_fd_reference(self, dbf, x_b: float, T: float) -> None:
        """Analytical C[0,0,0] agrees with FD reference to 2%."""
        conds = _conds(x_b, T)
        C_fd, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, conds)
        C_an, _, _ = chemical_hessian_derivative_analytical(
            dbf, _components, _phase_name, conds
        )

        c_fd = float(C_fd[0, 0, 0])
        c_an = float(C_an[0, 0, 0])
        assert abs(c_an - c_fd) / abs(c_fd) < 0.02, (
            f"x={x_b}, T={T}: analytical={c_an:.2f} FD={c_fd:.2f} "
            f"rel={abs(c_an - c_fd)/abs(c_fd):.3e}"
        )

    def test_zero_at_xc(self, dbf) -> None:
        """Analytical C[0,0,0] ≈ 0 at x=0.5 (G''' = 0 by symmetry)."""
        T = 800.0
        C, _, _ = chemical_hessian_derivative_analytical(
            dbf, _components, _phase_name, _conds(0.5, T)
        )
        tol = 0.01 * gas_constant * T
        assert abs(float(C[0, 0, 0])) < tol, (
            f"Analytical C[0,0,0] = {float(C[0,0,0]):.3f} J/mol at x=0.5 (expected ≈ 0)"
        )

    def test_antisymmetry(self, dbf) -> None:
        """G''' is antisymmetric around x=0.5 for the symmetric model."""
        T = 800.0
        for x_b in [0.2, 0.35]:
            C_lo, _, _ = chemical_hessian_derivative_analytical(
                dbf, _components, _phase_name, _conds(x_b, T)
            )
            C_hi, _, _ = chemical_hessian_derivative_analytical(
                dbf, _components, _phase_name, _conds(1.0 - x_b, T)
            )
            assert float(C_lo[0, 0, 0]) == pytest.approx(
                -float(C_hi[0, 0, 0]), rel=0.01
            ), f"Antisymmetry violated at x={x_b}"

    def test_no_fd_calls(self, monkeypatch, dbf) -> None:
        """chemical_hessian_derivative_analytical does NOT call chemical_hessian_derivative."""
        import spinodal.third_order as _mod

        called = []

        original_fd = _mod.chemical_hessian_derivative

        def _sentinel(*args, **kwargs):
            called.append(True)
            return original_fd(*args, **kwargs)

        monkeypatch.setattr(_mod, "chemical_hessian_derivative", _sentinel)

        chemical_hessian_derivative_analytical(
            dbf, _components, _phase_name, _conds(0.3, 700.0)
        )
        assert not called, (
            "chemical_hessian_derivative_analytical called the FD method — "
            "it must be fully analytical"
        )


class TestCriticalPointPolished:
    """Verify that the Newton-polished critical point satisfies both G''=0 and G'''=0."""

    @pytest.fixture(scope="class")
    def cp_full(self, dbf):
        return critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
            full_output=True,
        )

    def test_full_output_returns_four_tuple(self, cp_full) -> None:
        """full_output=True returns a 4-tuple (x_c, T_c, h_res, c_res)."""
        assert cp_full is not None
        assert len(cp_full) == 4

    def test_hessian_residual_near_zero(self, cp_full) -> None:
        """H(x_c, T_c) residual < 0.1 J/mol after Newton polish.

        dG''/dT ≈ 4R ≈ 33 J/mol/K for the symmetric binary regular solution,
        so a residual of 0.1 J/mol corresponds to a temperature offset of ~3 mK
        from the true critical temperature — far below any physical significance.
        """
        _, _, h_res, _ = cp_full
        assert abs(h_res) < 0.1, f"H residual = {h_res:.4f} J/mol (expected < 0.1)"

    def test_third_derivative_residual_near_zero(self, cp_full) -> None:
        """G'''(x_c, T_c) residual < 1 J/mol after Newton polish."""
        _, _, _, c_res = cp_full
        assert abs(c_res) < 1.0, f"G''' residual = {c_res:.4f} J/mol (expected < 1)"

    def test_both_residuals_simultaneously(self, cp_full) -> None:
        """Both G'' and G''' are simultaneously small at the polished critical point."""
        _, _, h_res, c_res = cp_full
        tol_h = 0.5
        tol_c = 10.0
        assert abs(h_res) < tol_h and abs(c_res) < tol_c, (
            f"Simultaneous residuals not satisfied: H={h_res:.4f}, G'''={c_res:.4f}"
        )

    def test_temperature_accuracy_improved(self, cp_full) -> None:
        """Newton-polished T_c is within 0.1 K of analytical."""
        _, T_c, _, _ = cp_full
        assert abs(T_c - _t_critical) < 0.1, (
            f"T_c = {T_c:.4f} K, analytical = {_t_critical:.4f} K, "
            f"error = {abs(T_c - _t_critical):.4f} K"
        )

    def test_composition_accuracy(self, cp_full) -> None:
        """Newton-polished x_c is within 0.001 of 0.5 (symmetric model)."""
        x_c, _, _, _ = cp_full
        assert abs(x_c - 0.5) < 0.001, (
            f"x_c = {x_c:.6f}, expected 0.5, error = {abs(x_c - 0.5):.6f}"
        )

    def test_no_full_output_still_returns_pair(self, dbf) -> None:
        """full_output=False (default) returns a 2-tuple as before."""
        result = critical_point_binary(
            dbf, _components, _phase_name,
            T_range=(800.0, _t_critical * 1.3),
        )
        assert result is not None and len(result) == 2


class TestRichardsonExtrapolation:
    """Verify that Richardson extrapolation reduces FD truncation error in G'''."""

    _h_coarse = 5e-3  # deliberately large: truncation error dominates

    def test_richardson_more_accurate_than_raw_fd(self, dbf) -> None:
        """Richardson (4C(h) - C(2h))/3 beats raw C(h) for coarse h."""
        x_b, T = 0.3, 800.0
        conds = _conds(x_b, T)
        ana = gas_constant * T * (-1.0 / x_b**2 + 1.0 / (1.0 - x_b)**2)

        C_h, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds, h=self._h_coarse
        )
        C_2h, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds, h=2.0 * self._h_coarse
        )
        c_h = float(C_h[0, 0, 0])
        c_2h = float(C_2h[0, 0, 0])
        c_rich = (4.0 * c_h - c_2h) / 3.0

        err_raw = abs(c_h - ana) / abs(ana)
        err_rich = abs(c_rich - ana) / abs(ana)

        assert err_rich < err_raw, (
            f"Richardson not more accurate: raw={err_raw:.2e}, Richardson={err_rich:.2e}"
        )
        assert err_rich / err_raw < 0.1, (
            f"Richardson improvement < 10×: raw={err_raw:.2e}, Richardson={err_rich:.2e}"
        )

    def test_richardson_absolute_accuracy(self, dbf) -> None:
        """Richardson result is within 0.1% of analytical G'''."""
        x_b, T = 0.3, 800.0
        conds = _conds(x_b, T)
        ana = gas_constant * T * (-1.0 / x_b**2 + 1.0 / (1.0 - x_b)**2)

        C_h, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds, h=self._h_coarse
        )
        C_2h, _, _ = chemical_hessian_derivative(
            dbf, _components, _phase_name, conds, h=2.0 * self._h_coarse
        )
        c_rich = (4.0 * float(C_h[0, 0, 0]) - float(C_2h[0, 0, 0])) / 3.0

        rel_err = abs(c_rich - ana) / abs(ana)
        assert rel_err < 1e-3, (
            f"Richardson relative error {rel_err:.2e} > 0.1% at x={x_b}, T={T}"
        )

    def test_richardson_consistent_multiple_points(self, dbf) -> None:
        """Richardson improves accuracy at multiple (x, T) points."""
        test_cases = [(0.25, 750.0), (0.4, 850.0), (0.35, 700.0)]
        for x_b, T in test_cases:
            conds = _conds(x_b, T)
            ana = gas_constant * T * (-1.0 / x_b**2 + 1.0 / (1.0 - x_b)**2)
            C_h, _, _ = chemical_hessian_derivative(
                dbf, _components, _phase_name, conds, h=self._h_coarse
            )
            C_2h, _, _ = chemical_hessian_derivative(
                dbf, _components, _phase_name, conds, h=2.0 * self._h_coarse
            )
            c_rich = (4.0 * float(C_h[0, 0, 0]) - float(C_2h[0, 0, 0])) / 3.0
            rel_err = abs(c_rich - ana) / abs(ana)
            assert rel_err < 1e-3, (
                f"Richardson error {rel_err:.2e} > 0.1% at x={x_b}, T={T}"
            )


class TestNonsymmetricModel:
    """Validate C tensor against a nonsymmetric Redlich-Kister binary (L1 ≠ 0)."""

    @pytest.fixture(scope="class")
    def ns_dbf(self):
        return _load_nonsym_database()

    _ns_components = ["A", "B", "VA"]
    _ns_phase = "LIQUID"

    @pytest.mark.parametrize(
        "x_b, T",
        # Points must be outside the spinodal (G''>0) so the constrained KKT
        # converges reliably.  Spinodal boundary for this model (L0=20000,
        # L1=-5000) lies well below T=1200 K at these compositions.
        [(0.3, 1200.0), (0.4, 1500.0), (0.35, 1400.0), (0.6, 1500.0)],
    )
    def test_fd_matches_analytical_nonsym(self, ns_dbf, x_b: float, T: float) -> None:
        """FD C[0,0,0] matches analytical G'''=RT[-1/x²+1/(1-x)²]+12L1 within 1%."""
        conds = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b}
        C, _, _ = chemical_hessian_derivative(ns_dbf, self._ns_components, self._ns_phase, conds)
        c_num = float(C[0, 0, 0])
        c_ana = _analytical_g3_nonsym(x_b, T)
        rel_err = abs(c_num - c_ana) / abs(c_ana)
        assert rel_err < 0.01, (
            f"x={x_b}, T={T}: C_num={c_num:.2f}, C_ana={c_ana:.2f}, rel={rel_err:.2e}"
        )

    def test_analytical_matches_nonsym(self, ns_dbf) -> None:
        """Analytical Jansson C[0,0,0] matches analytical G''' for nonsymmetric model."""
        x_b, T = 0.3, 700.0
        conds = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b}
        C_an, _, _ = chemical_hessian_derivative_analytical(
            ns_dbf, self._ns_components, self._ns_phase, conds
        )
        c_ana = _analytical_g3_nonsym(x_b, T)
        rel_err = abs(float(C_an[0, 0, 0]) - c_ana) / abs(c_ana)
        assert rel_err < 0.01, (
            f"Analytical Jansson vs exact: {float(C_an[0,0,0]):.2f} vs {c_ana:.2f}, "
            f"rel={rel_err:.2e}"
        )

    def test_dep_component_invariance(self, ns_dbf) -> None:
        """G''' magnitude is gauge-invariant: swapping dep component flips sign only.

        dep=A (fix X(B)): C[0,0,0] = d²(μ_B−μ_A)/dx_B² = G'''
        dep=B (fix X(A)): C[0,0,0] = d²(μ_A−μ_B)/dx_A² = −G'''
        (since dx_A = −dx_B)

        Test uses a non-spinodal composition (G''>0) to ensure reliable convergence.
        """
        # T=1400 is well above the spinodal boundary (~1000 K) at x_B=0.35
        x_b, T = 0.35, 1400.0
        x_a = 1.0 - x_b
        # Case 1: fix X(B), dep=A (auto)
        conds_fix_b = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b}
        C_depA, _, dep_A = chemical_hessian_derivative(
            ns_dbf, self._ns_components, self._ns_phase, conds_fix_b, dep_component="A"
        )
        # Case 2: fix X(A), dep=B — equivalent composition, opposite sign convention
        conds_fix_a = {pv.T: T, pv.P: 101325.0, pv.X("A"): x_a}
        C_depB, _, dep_B = chemical_hessian_derivative(
            ns_dbf, self._ns_components, self._ns_phase, conds_fix_a, dep_component="B"
        )
        assert dep_A == "A"
        assert dep_B == "B"
        # They should be exact negatives: C_depA + C_depB ≈ 0
        total = float(C_depA[0, 0, 0]) + float(C_depB[0, 0, 0])
        assert abs(total) < abs(float(C_depA[0, 0, 0])) * 1e-3, (
            f"dep=A: {float(C_depA[0,0,0]):.2f}, dep=B: {float(C_depB[0,0,0]):.2f}, sum={total:.4f}"
        )

    def test_antisymmetry_broken_for_nonsym_model(self, ns_dbf) -> None:
        """G''' is NOT antisymmetric for a nonsymmetric model (L1 ≠ 0)."""
        x_b, T = 0.3, 700.0
        conds_lo = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b}
        conds_hi = {pv.T: T, pv.P: 101325.0, pv.X("B"): 1.0 - x_b}
        C_lo, _, _ = chemical_hessian_derivative(ns_dbf, self._ns_components, self._ns_phase, conds_lo)
        C_hi, _, _ = chemical_hessian_derivative(ns_dbf, self._ns_components, self._ns_phase, conds_hi)
        c_lo = float(C_lo[0, 0, 0])
        c_hi = float(C_hi[0, 0, 0])
        assert not np.isclose(c_lo, -c_hi, rtol=0.01), (
            f"Unexpected antisymmetry for nonsym model: C(x)={c_lo:.1f}, -C(1-x)={-c_hi:.1f}"
        )


class TestTensorSymmetry:
    """Verify full symmetry of the third-order tensor C[i,j,k]."""

    def test_binary_scalar_all_permutations(self, dbf) -> None:
        """For a binary, C[0,0,0] is the only entry and trivially symmetric."""
        conds = _conds(0.3, 800.0)
        C, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, conds)
        assert C.shape == (1, 1, 1)
        c = float(C[0, 0, 0])
        assert c != 0.0

    def test_fd_tensor_symmetric_binary(self, dbf) -> None:
        """FD C tensor is symmetric: C[:,j,k] = C[:,k,j] for the binary."""
        conds = _conds(0.3, 800.0)
        C, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, conds)
        assert np.allclose(C, C.transpose(0, 2, 1), atol=1.0), "C[:,j,k] != C[:,k,j]"
        assert np.allclose(C, C.transpose(1, 0, 2), atol=1.0), "C[i,j,k] != C[j,i,k]"

    def test_analytical_tensor_symmetric_binary(self, dbf) -> None:
        """Analytical C tensor is symmetric for the binary regular solution."""
        conds = _conds(0.3, 800.0)
        C, _, _ = chemical_hessian_derivative_analytical(dbf, _components, _phase_name, conds)
        assert np.allclose(C, C.transpose(0, 2, 1), atol=1.0), "Analytical C[:,j,k] != C[:,k,j]"
        assert np.allclose(C, C.transpose(1, 0, 2), atol=1.0), "Analytical C[i,j,k] != C[j,i,k]"


class TestEigenvectorNormalization:
    """Verify v^T G v = 1 and that eigenvalue gradient agrees with FD."""

    def test_binary_eigenvector_g_normalized(self, dbf) -> None:
        """Binary eigenvector satisfies v^T G v = 1 (v[0] = 1/sqrt(2))."""
        conds = _conds(0.3, 700.0)
        H, _, _ = chemical_hessian(dbf, _components, _phase_name, conds)
        _, evecs = gauge_invariant_eig(H)
        n = H.shape[0]
        G = composition_metric(n)
        for i in range(n):
            v = evecs[:, i]
            norm = float(v @ G @ v)
            assert abs(norm - 1.0) < 1e-10, (
                f"Eigenvector {i}: v^T G v = {norm:.12f} (expected 1.0)"
            )
        assert abs(float(evecs[0, 0]) - 1.0 / np.sqrt(2.0)) < 1e-10, (
            f"Binary eigenvector: v[0] = {float(evecs[0,0]):.10f}, expected 1/sqrt(2)"
        )

    @pytest.mark.parametrize("x_b, T", [(0.2, 500.0), (0.4, 800.0), (0.6, 700.0)])
    def test_normalization_at_multiple_points(self, dbf, x_b: float, T: float) -> None:
        """v^T G v = 1 holds at multiple compositions and temperatures."""
        H, _, _ = chemical_hessian(dbf, _components, _phase_name, _conds(x_b, T))
        _, evecs = gauge_invariant_eig(H)
        G = composition_metric(H.shape[0])
        for i in range(H.shape[0]):
            v = evecs[:, i]
            norm = float(v @ G @ v)
            assert abs(norm - 1.0) < 1e-10, (
                f"x={x_b}, T={T}, v_{i}: v^T G v = {norm:.12f}"
            )

    def test_eigenvalue_gradient_matches_fd(self, dbf) -> None:
        """hessian_eigenvalue_derivative agrees with centred FD of min_eigenvalue."""
        from spinodal.eigenanalysis import min_eigenvalue

        x_b, T = 0.3, 700.0
        dx = 1e-5
        conds = _conds(x_b, T)
        H, _, _ = chemical_hessian(dbf, _components, _phase_name, conds)
        C, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, conds)
        dl_ana = float(hessian_eigenvalue_derivative(H, C, eval_idx=0)[0])

        H_p, _, _ = chemical_hessian(dbf, _components, _phase_name, _conds(x_b + dx, T))
        H_m, _, _ = chemical_hessian(dbf, _components, _phase_name, _conds(x_b - dx, T))
        dl_fd = (min_eigenvalue(H_p) - min_eigenvalue(H_m)) / (2.0 * dx)

        assert dl_ana == pytest.approx(dl_fd, rel=0.02), (
            f"dλ/dx: analytical={dl_ana:.4f}, FD={dl_fd:.4f}"
        )

    def test_nonsym_eigenvalue_gradient_matches_fd(self) -> None:
        """Eigenvalue gradient correct for nonsymmetric model (nontrivial v^T C v)."""
        from spinodal.eigenanalysis import min_eigenvalue

        ns_dbf = _load_nonsym_database()
        ns_comps = ["A", "B", "VA"]
        ns_phase = "LIQUID"

        x_b, T = 0.3, 700.0
        dx = 1e-5
        conds = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b}
        conds_p = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b + dx}
        conds_m = {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b - dx}

        H, _, _ = chemical_hessian(ns_dbf, ns_comps, ns_phase, conds)
        C, _, _ = chemical_hessian_derivative(ns_dbf, ns_comps, ns_phase, conds)
        dl_ana = float(hessian_eigenvalue_derivative(H, C, eval_idx=0)[0])

        H_p, _, _ = chemical_hessian(ns_dbf, ns_comps, ns_phase, conds_p)
        H_m, _, _ = chemical_hessian(ns_dbf, ns_comps, ns_phase, conds_m)
        dl_fd = (min_eigenvalue(H_p) - min_eigenvalue(H_m)) / (2.0 * dx)

        assert dl_ana == pytest.approx(dl_fd, rel=0.02), (
            f"Nonsym dλ/dx: analytical={dl_ana:.4f}, FD={dl_fd:.4f}"
        )
