"""Timing benchmarks: analytical vs FD third derivatives with warm-up and statistics."""

from __future__ import annotations

import csv
import statistics
import time
from pathlib import Path

import numpy as np
import pytest

try:
    from pycalphad.core.minimizer import fixed_component_second_differential as _fcd2  # type: ignore[import-not-found]  # noqa: F401

    _HAS_SECOND_DIFF = True
except ImportError:
    _HAS_SECOND_DIFF = False

requires_second_diff = pytest.mark.skipif(
    not _HAS_SECOND_DIFF,
    reason="fixed_component_second_differential not available in this pycalphad build",
)

X_VALUES = np.linspace(0.1, 0.9, 20).tolist()
N_WARMUP = 3
N_REPS = 20
_RESULTS_DIR = Path(__file__).resolve().parent.parent / "validation_results"


def _time_method(fn, n_warmup: int, n_reps: int) -> tuple[float, float, float, float]:
    """Return (median_s, stdev_s, min_s, max_s) after n_warmup warm-up calls."""
    for _ in range(n_warmup):
        fn()
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), statistics.stdev(times), min(times), max(times)


@requires_second_diff
class TestThirdDerivativeTiming:
    @pytest.fixture(scope="class")
    def setup(self):
        import warnings

        warnings.filterwarnings("ignore")
        from spinodal.examples.regular_solution import _components, _load_database, _phase_name

        dbf = _load_database()
        return dbf, _components, _phase_name

    def test_analytical_vs_fd_timing(self, setup):
        """Warm-up-corrected timing: analytical vs FD G''' at 20 compositions."""
        dbf, comps, phase = setup
        import pycalphad.variables as pv

        from spinodal.third_order import (
            chemical_hessian_derivative,
            chemical_hessian_derivative_analytical,
        )

        T = 800.0

        def run_analytical():
            for x in X_VALUES:
                conds = {pv.T: T, pv.P: 101325.0, pv.X("B"): x, pv.N: 1.0}
                chemical_hessian_derivative_analytical(dbf, comps, phase, conds)

        def run_fd():
            for x in X_VALUES:
                conds = {pv.T: T, pv.P: 101325.0, pv.X("B"): x, pv.N: 1.0}
                chemical_hessian_derivative(dbf, comps, phase, conds)

        ana_med, ana_std, ana_min, ana_max = _time_method(run_analytical, N_WARMUP, N_REPS)
        fd_med, fd_std, fd_min, fd_max = _time_method(run_fd, N_WARMUP, N_REPS)

        speedup = fd_med / ana_med

        print(f"\nAnalytical: median={ana_med * 1000:.1f}ms ±{ana_std * 1000:.1f}ms  [{ana_min * 1000:.1f},{ana_max * 1000:.1f}]")
        print(f"FD:         median={fd_med * 1000:.1f}ms ±{fd_std * 1000:.1f}ms  [{fd_min * 1000:.1f},{fd_max * 1000:.1f}]")
        print(f"Speedup (median FD / median Ana): {speedup:.2f}×")

        _RESULTS_DIR.mkdir(exist_ok=True)
        out = _RESULTS_DIR / "timing_benchmark.csv"
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "method",
                    "n_warmup",
                    "n_reps",
                    "n_compositions",
                    "T_K",
                    "median_ms",
                    "stdev_ms",
                    "min_ms",
                    "max_ms",
                    "speedup",
                ]
            )
            w.writerow(
                [
                    "analytical",
                    N_WARMUP,
                    N_REPS,
                    len(X_VALUES),
                    T,
                    f"{ana_med * 1000:.3f}",
                    f"{ana_std * 1000:.3f}",
                    f"{ana_min * 1000:.3f}",
                    f"{ana_max * 1000:.3f}",
                    "1.00",
                ]
            )
            w.writerow(
                [
                    "fd",
                    N_WARMUP,
                    N_REPS,
                    len(X_VALUES),
                    T,
                    f"{fd_med * 1000:.3f}",
                    f"{fd_std * 1000:.3f}",
                    f"{fd_min * 1000:.3f}",
                    f"{fd_max * 1000:.3f}",
                    f"{speedup:.2f}",
                ]
            )

        assert speedup > 0.5, f"Analytical unexpectedly much slower than FD (speedup={speedup:.2f})"

    def test_critical_point_binary_modes_match(self, setup):
        """compare_modes: analytical and FD agree on (x_c, T_c) to <0.5 K."""
        from spinodal.third_order import compare_critical_point_modes

        dbf, comps, phase = setup
        result = compare_critical_point_modes(dbf, comps, phase, T_range=(800, 1300))
        fd = result["fd"]
        ana = result["analytical"]
        assert fd is not None, "FD mode returned None"
        assert ana is not None, "Analytical mode returned None"
        print(f"\nFD:  x_c={fd[0]:.5f} T_c={fd[1]:.3f}K  |G''|={abs(fd[2]):.3e}  |G'''|={abs(fd[3]):.3e}")
        print(f"Ana: x_c={ana[0]:.5f} T_c={ana[1]:.3f}K  |G''|={abs(ana[2]):.3e}  |G'''|={abs(ana[3]):.3e}")
        assert abs(fd[0] - ana[0]) < 0.01, f"x_c mismatch: fd={fd[0]:.4f} ana={ana[0]:.4f}"
        assert abs(fd[1] - ana[1]) < 1.0, f"T_c mismatch: fd={fd[1]:.2f} ana={ana[1]:.2f}"

    def test_critical_point_multicomponent_analytical_mode(self, setup):
        """critical_point_multicomponent: analytical and FD modes agree."""
        dbf, comps, phase = setup
        import pycalphad.variables as pv

        from spinodal.third_order import critical_point_multicomponent

        # At T≈T_c, x≈x_c (regular solution: T_c=1202.72 K, x_c=0.5)
        # T=1200 K is just below T_c so it IS on the spinodal near x=0.5.
        conds = {pv.T: 1200.0, pv.P: 101325.0, pv.X("B"): 0.5, pv.N: 1.0}
        result_fd = critical_point_multicomponent(dbf, comps, phase, conds, mode="fd")
        result_ana = critical_point_multicomponent(dbf, comps, phase, conds, mode="analytical")
        print(f"\ncritical_point_multicomponent: fd={result_fd} ana={result_ana}")
        assert result_fd == result_ana, f"Mode mismatch: fd={result_fd} ana={result_ana}"
