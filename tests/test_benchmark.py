"""Benchmark: analytical vs finite-difference relaxed third-order derivatives.

Both methods perform full single-phase equilibrium setup (build spec/state,
run Jansson solve for the chemical Hessian). The FD method additionally makes
2 extra Hessian evaluations per perturbation direction by perturbing the
composition and re-solving the equilibrium. The analytical method avoids these
extra solves by applying the second-order Jansson sensitivity equations.

This is NOT a comparison of compiled model derivatives vs full equilibrium:
both methods include the full KKT solve. The analytical method trades two
extra equilibrium setups (at ±h) for one second-order Jansson solve (which
itself calls formulathird and inverts the same KKT matrix).
"""

from __future__ import annotations

import timeit

import numpy as np
import pycalphad.variables as pv
import pytest

from spinodal.examples.regular_solution import _components, _load_database, _phase_name
from spinodal.third_order import (
    chemical_hessian_derivative,
    chemical_hessian_derivative_analytical,
)

try:
    from pycalphad.core.minimizer import fixed_component_second_differential as _fcd2  # type: ignore[import-not-found]  # noqa: F401

    _HAS_SECOND_DIFF = True
except ImportError:
    _HAS_SECOND_DIFF = False

requires_second_diff = pytest.mark.skipif(
    not _HAS_SECOND_DIFF,
    reason="fixed_component_second_differential not available in this pycalphad build",
)

_TEST_POINTS: list[tuple[float, float]] = [
    (0.2, 700.0),
    (0.3, 700.0),
    (0.4, 700.0),
    (0.6, 700.0),
    (0.7, 700.0),
]
_N_REPS = 5


@pytest.fixture
def dbf():
    """Regular-solution TDB (function-scoped; Database has mutable compiled-model caches)."""
    return _load_database()


def _conds(x_b: float, T: float) -> dict:
    return {pv.T: T, pv.P: 101325.0, pv.X("B"): x_b}


def _time_fn(fn, n: int = _N_REPS) -> float:
    return timeit.timeit(fn, number=n) / n


@requires_second_diff
class TestBenchmark:
    """Benchmark: analytical vs FD third-order derivatives."""

    def test_benchmark_note(self) -> None:
        """Document the methodological distinction between the two methods.

        Both chemical_hessian_derivative (FD) and
        chemical_hessian_derivative_analytical (Jansson) build a full single-
        phase equilibrium state from spec/state. The FD method makes 2 extra
        chemical_hessian calls (at x±h) per independent composition direction.
        The analytical method instead inverts the second-order KKT system using
        formulathird and the first-order site-fraction differentials. The
        speedup therefore reflects saving 2 Hessian evaluations per direction.
        """
        print("\n[note] FD makes 2 extra equilibrium solves per direction; analytical makes 1 second-order KKT solve instead.")

    def test_timing_report(self, dbf) -> None:
        """Print a timing comparison table (no assertion — informational)."""
        rows = []
        for x_b, T in _TEST_POINTS:
            c = _conds(x_b, T)
            t_fd = _time_fn(lambda: chemical_hessian_derivative(dbf, _components, _phase_name, c))
            t_an = _time_fn(lambda: chemical_hessian_derivative_analytical(dbf, _components, _phase_name, c))
            C_fd, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, c)
            C_an, _, _ = chemical_hessian_derivative_analytical(dbf, _components, _phase_name, c)
            rel = abs(float(C_an[0, 0, 0]) - float(C_fd[0, 0, 0])) / abs(float(C_fd[0, 0, 0]))
            rows.append((x_b, T, t_fd * 1e3, t_an * 1e3, t_fd / t_an, rel))

        print(f"\nBenchmark: analytical vs FD third-order derivatives ({_N_REPS} reps each)")
        print(f"  {'x_B':>5}  {'T(K)':>5}  {'t_fd(ms)':>9}  {'t_ana(ms)':>9}  {'speedup':>7}  {'rel_err':>8}")
        for x_b, T, tfd, tan, sp, rel in rows:
            print(f"  {x_b:5.2f}  {T:5.0f}  {tfd:9.1f}  {tan:9.1f}  {sp:7.2f}  {rel:8.2e}")
        speedups = [r[4] for r in rows]
        print(f"Median speedup: {np.median(speedups):.2f}")

    def test_analytical_faster_or_comparable(self, dbf) -> None:
        """Analytical method is not more than 2× slower than FD."""
        speedups = []
        for x_b, T in _TEST_POINTS:
            c = _conds(x_b, T)
            t_fd = _time_fn(lambda: chemical_hessian_derivative(dbf, _components, _phase_name, c))
            t_an = _time_fn(lambda: chemical_hessian_derivative_analytical(dbf, _components, _phase_name, c))
            speedups.append(t_fd / t_an)
        median_speedup = float(np.median(speedups))
        assert median_speedup >= 0.5, f"Analytical method is more than 2× slower than FD (median speedup = {median_speedup:.2f})"

    def test_numerical_agreement(self, dbf) -> None:
        """Analytical and FD results agree to 2% across all benchmark points."""
        for x_b, T in _TEST_POINTS:
            c = _conds(x_b, T)
            C_fd, _, _ = chemical_hessian_derivative(dbf, _components, _phase_name, c)
            C_an, _, _ = chemical_hessian_derivative_analytical(dbf, _components, _phase_name, c)
            c_fd = float(C_fd[0, 0, 0])
            c_an = float(C_an[0, 0, 0])
            rel = abs(c_an - c_fd) / abs(c_fd)
            assert rel < 0.02, f"x={x_b}, T={T}: analytical={c_an:.2f}, FD={c_fd:.2f}, rel={rel:.3e} > 2%"
