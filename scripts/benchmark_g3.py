"""Benchmarking: FD vs analytical G''' for binary and quaternary systems.

Measures wall time for:
  - chemical_hessian_derivative (FD)
  - chemical_hessian_derivative_analytical (Ana)
  - directional_third_derivative

Separates cold (first call) vs warm (subsequent calls, cached workspace).
Reports speedup = t_FD / t_Ana.
"""

from __future__ import annotations

import csv
import sys
import time
import warnings
from pathlib import Path
from statistics import mean, stdev

warnings.filterwarnings("ignore")

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_TDB = _ROOT / "examples" / "_orchid_tdb_cache"
_OUT = _ROOT / "validation_results" / "benchmarks"
_OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(_ROOT / "src"))

import numpy as np
import pycalphad.variables as pv
from pycalphad import Database

from spinodal import (
    chemical_hessian_derivative,
    chemical_hessian_derivative_analytical,
    directional_third_derivative,
)


def _time_call(fn, *args, n_warm=5, **kwargs):
    """Return (t_cold_ms, t_warm_mean_ms, t_warm_std_ms)."""
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    t_cold = (time.perf_counter() - t0) * 1000.0

    times = []
    for _ in range(n_warm):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append((time.perf_counter() - t0) * 1000.0)

    return t_cold, mean(times), stdev(times) if len(times) > 1 else 0.0


rows = []

# ---------------------------------------------------------------------------
# System 1: Al-Zn FCC_A1 (binary, single-sublattice)
# ---------------------------------------------------------------------------
print("\nBenchmark: Al-Zn FCC_A1 (binary)")
dbf_alzn = Database(str(_TDB / "AlZn-93Mey-LB.tdb"))
_conds_alzn = {pv.T: 560.0, pv.P: 101325.0, pv.X("ZN"): 0.3, pv.N: 1.0}
_comp_alzn = ["AL", "ZN", "VA"]
_phase_alzn = "FCC_A1"

for label, fn, kw in [
    ("FD-full", chemical_hessian_derivative, {"dep_component": "AL"}),
    ("Ana-full", chemical_hessian_derivative_analytical, {"dep_component": "AL"}),
]:
    try:
        t_cold, t_warm, t_std = _time_call(fn, dbf_alzn, _comp_alzn, _phase_alzn, _conds_alzn, **kw)
        print(f"  {label:12s}: cold={t_cold:.1f}ms  warm={t_warm:.1f}±{t_std:.1f}ms")
        rows.append({"system": "AlZn-FCC_A1", "method": label,
                     "t_cold_ms": t_cold, "t_warm_ms": t_warm, "t_warm_std_ms": t_std})
    except Exception as e:
        print(f"  {label:12s}: FAILED — {e}")
# Benchmark directional contraction (pure numpy, no equilibrium)
try:
    C_ref, _, _ = chemical_hessian_derivative(dbf_alzn, _comp_alzn, _phase_alzn, _conds_alzn, dep_component="AL")
    v_ref = np.array([1.0])
    t_cold, t_warm, t_std = _time_call(directional_third_derivative, C_ref, v_ref)
    print(f"  {'Dir-contr':12s}: cold={t_cold:.4f}ms  warm={t_warm:.4f}±{t_std:.4f}ms  (pure tensor op)")
    rows.append({"system": "AlZn-FCC_A1", "method": "Dir-contr",
                 "t_cold_ms": t_cold, "t_warm_ms": t_warm, "t_warm_std_ms": t_std})
except Exception as e:
    print(f"  {'Dir-contr':12s}: FAILED — {e}")

# ---------------------------------------------------------------------------
# System 2: Hf-Nb BCC_A2 (binary, BCC with VA sublattice)
# ---------------------------------------------------------------------------
print("\nBenchmark: Hf-Nb BCC_A2 (binary)")
dbf_hfnb = Database(str(_TDB / "HfNb-02Gho.tdb"))
_conds_hfnb = {pv.T: 1500.0, pv.P: 101325.0, pv.X("NB"): 0.3, pv.N: 1.0}
_comp_hfnb = ["HF", "NB", "VA"]
_phase_hfnb = "BCC_A2"

for label, fn, kw in [
    ("FD-full", chemical_hessian_derivative, {"dep_component": "HF"}),
    ("Ana-full", chemical_hessian_derivative_analytical, {"dep_component": "HF"}),
]:
    try:
        t_cold, t_warm, t_std = _time_call(fn, dbf_hfnb, _comp_hfnb, _phase_hfnb, _conds_hfnb, **kw)
        print(f"  {label:12s}: cold={t_cold:.1f}ms  warm={t_warm:.1f}±{t_std:.1f}ms")
        rows.append({"system": "HfNb-BCC_A2", "method": label,
                     "t_cold_ms": t_cold, "t_warm_ms": t_warm, "t_warm_std_ms": t_std})
    except Exception as e:
        print(f"  {label:12s}: FAILED — {e}")

# ---------------------------------------------------------------------------
# System 3: Hf-Nb-Ti-V BCC_A2 (quaternary)
# ---------------------------------------------------------------------------
print("\nBenchmark: Hf-Nb-Ti-V BCC_A2 (quaternary)")
dbf_q = Database(str(_TDB / "HfNbTiV_merged.tdb"))
_conds_q = {pv.T: 1500.0, pv.P: 101325.0,
             pv.X("HF"): 0.25, pv.X("NB"): 0.25, pv.X("TI"): 0.25, pv.N: 1.0}
_comp_q = ["HF", "NB", "TI", "V", "VA"]
_phase_q = "BCC_A2"
_dir_q = np.array([1.0, 0.0, 0.0])

for label, fn, kw in [
    ("FD-full", chemical_hessian_derivative, {"dep_component": "V"}),
    ("Ana-full", chemical_hessian_derivative_analytical, {"dep_component": "V"}),
]:
    try:
        t_cold, t_warm, t_std = _time_call(fn, dbf_q, _comp_q, _phase_q, _conds_q, **kw)
        print(f"  {label:12s}: cold={t_cold:.1f}ms  warm={t_warm:.1f}±{t_std:.1f}ms")
        rows.append({"system": "HfNbTiV-BCC_A2", "method": label,
                     "t_cold_ms": t_cold, "t_warm_ms": t_warm, "t_warm_std_ms": t_std})
    except Exception as e:
        print(f"  {label:12s}: FAILED — {e}")
# Benchmark directional contraction (pure tensor, quaternary)
try:
    C_q_ref, _, _ = chemical_hessian_derivative(dbf_q, _comp_q, _phase_q, _conds_q, dep_component="V")
    t_cold, t_warm, t_std = _time_call(directional_third_derivative, C_q_ref, _dir_q)
    print(f"  {'Dir-contr':12s}: cold={t_cold:.4f}ms  warm={t_warm:.4f}±{t_std:.4f}ms  (pure tensor op)")
    rows.append({"system": "HfNbTiV-BCC_A2", "method": "Dir-contr",
                 "t_cold_ms": t_cold, "t_warm_ms": t_warm, "t_warm_std_ms": t_std})
except Exception as e:
    print(f"  {'Dir-contr':12s}: FAILED — {e}")

# ---------------------------------------------------------------------------
# Speedup table
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SPEEDUP: FD-full / Ana-full (warm, mean)")
print("=" * 60)
systems = ["AlZn-FCC_A1", "HfNb-BCC_A2", "HfNbTiV-BCC_A2"]
for sysname in systems:
    fd = next((r for r in rows if r["system"] == sysname and r["method"] == "FD-full"), None)
    an = next((r for r in rows if r["system"] == sysname and r["method"] == "Ana-full"), None)
    if fd and an and an["t_warm_ms"] > 0:
        speedup = fd["t_warm_ms"] / an["t_warm_ms"]
        print(f"  {sysname:<22}: FD={fd['t_warm_ms']:.1f}ms  Ana={an['t_warm_ms']:.1f}ms  speedup={speedup:.2f}x")

# ---------------------------------------------------------------------------
# Save CSV
# ---------------------------------------------------------------------------
with (_OUT / "benchmark_g3.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["system", "method", "t_cold_ms", "t_warm_ms", "t_warm_std_ms"])
    w.writeheader()
    w.writerows(rows)

# ---------------------------------------------------------------------------
# Save text report
# ---------------------------------------------------------------------------
with (_OUT / "benchmark_g3.txt").open("w") as f:
    f.write("G''' Benchmark Report\n")
    f.write("=" * 60 + "\n")
    f.write("Date: 2026-12-17\n")
    f.write("Systems: AlZn FCC_A1 (binary), HfNb BCC_A2 (binary), HfNbTiV BCC_A2 (quaternary)\n\n")
    f.write(f"{'System':<22} {'Method':<14} {'Cold(ms)':>10} {'Warm(ms)':>10} {'±':>8}\n")
    f.write("-" * 68 + "\n")
    for r in rows:
        f.write(f"{r['system']:<22} {r['method']:<14} {r['t_cold_ms']:>10.1f} {r['t_warm_ms']:>10.1f} {r['t_warm_std_ms']:>8.1f}\n")
    f.write("\nSpeedup (Ana vs FD, warm):\n")
    for sysname in systems:
        fd = next((r for r in rows if r["system"] == sysname and r["method"] == "FD-full"), None)
        an = next((r for r in rows if r["system"] == sysname and r["method"] == "Ana-full"), None)
        if fd and an and an["t_warm_ms"] > 0:
            f.write(f"  {sysname}: {fd['t_warm_ms'] / an['t_warm_ms']:.2f}x\n")

print(f"\nSaved: {_OUT}/benchmark_g3.csv, benchmark_g3.txt")
