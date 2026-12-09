# spinodal analysis

[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![lint](https://github.com/ichasekatz/spinodal-analysis/actions/workflows/lint.yml/badge.svg)](https://github.com/ichasekatz/spinodal-analysis/actions/workflows/lint.yml)
[![tests](https://github.com/ichasekatz/spinodal-analysis/actions/workflows/tests.yml/badge.svg)](https://github.com/ichasekatz/spinodal-analysis/actions/workflows/tests.yml)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Spinodal decomposition analysis for CALPHAD models via Jansson derivatives.

Computes the chemical Gibbs energy Hessian and gauge-invariant eigenvalues
analytically using `fixed_component_differential` from the pycalphad
`second-order-jansson-tt` branch. No finite differences are required.

---

## Theory

For an N-component phase α, the spinodal boundary is where the Gibbs energy
surface ceases to be convex with respect to composition fluctuations. The
(N−1)×(N−1) chemical Hessian is (Kunselman 2026, Eq. 6.9):

```
H[i,j] = d(µ_i − µ_dep) / dx_j
```

Eigenvalues of H in the composition simplex depend on the choice of dependent
component (gauge). Gauge-invariant eigenvalues are obtained by solving the
generalized eigenvalue problem

```
H v = λ G v,   G_ij = δ_ij + 1
```

where G is the metric tensor of the composition simplex. A negative eigenvalue
λ < 0 indicates spinodal instability in the direction v.

For solid solutions, coherency strains add an elastic correction
(Kunselman 2026, Eq. 6.12):

```
H_coh[a,b] = H_chem[a,b] + 2 η_a η_b E V_m / (1 − ν)
```

---

## Quick Start

### Binary regular-solution validation

```python
from spinodal.examples.regular_solution import run_validation
result = run_validation()          # prints table and asserts max error < 1 K
```

### Single-point stability

```python
from pycalphad import Database, variables as v
from spinodal import stability_at_point

dbf = Database("my_system.tdb")
result = stability_at_point(
    dbf, ["A", "B", "C", "VA"], "BCC_A2",
    T=1000.0, P=101325.0,
    composition_dict={"A": 0.3, "B": 0.4},
)
print(result["min_eigenvalue"])   # negative → spinodally unstable
```

### Binary spinodal curve

```python
import numpy as np
from spinodal import binary_spinodal_scan
from spinodal.boundary_detection import spinodal_temperature_binary

x_values = np.linspace(0.1, 0.9, 50)
T_sp = [
    spinodal_temperature_binary(dbf, comps, phase, x, "B", P, T_lo=400, T_hi=1800)
    for x in x_values
]
```

### Coherent Hessian

```python
from spinodal import coherent_stability_at_point

result = coherent_stability_at_point(
    dbf, components, "BCC_A2",
    T=800.0, P=101325.0,
    composition_dict={"HF": 0.25, "NB": 0.25, "TI": 0.25},
    eta={"HF": 0.012, "NB": 0.005, "TI": 0.003, "V": -0.008},
    E=100e9, V_m=1.4e-5, nu=0.33,
)
print(result["stable_chem"], result["stable_coh"])
```

---

## Running Tests

```bash
cd spinodal
pytest tests/ -v
```

---

## Requirements

- Python ≥ 3.11
- pycalphad (branch `second-order-jansson-tt`) — provides `fixed_component_differential`
- numpy, scipy, matplotlib

---

## References

- Kunselman, C.J. (2026). *Applications of Analytic Derivatives at Equilibrium
  for CALPHAD Models*. PhD Dissertation, Texas A&M University, Ch. 6.
- Cahn, J.W. (1961). On spinodal decomposition. *Acta Metall.* 9, 795–801.
- Sundman, B. et al. (2015). *Calphad* 51, 1–10 (Jansson derivative foundation).
- Kadirvel, K. et al. (2024). Gauge-invariant eigenanalysis framework.
- Tandoc, C. et al. (2023). Bond-based BCC lattice parameter model.
