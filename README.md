# spinodal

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

## Package Structure

```
spinodal/
├── __init__.py          — public API
├── _exceptions.py       — custom exception types
├── hessian.py           — chemical_hessian() via fixed_component_differential
├── eigenanalysis.py     — gauge_invariant_eig(), min_eigenvalue(), ...
├── stability_map.py     — stability_at_point(), stability_map(), binary_spinodal_scan()
├── boundary_detection.py — spinodal_boundary_binary(), spinodal_temperature_binary(), ...
├── coherent_spinodal.py — coherent_hessian(), coherent_stability_at_point(), ...
├── validation.py        — finite_difference_hessian(), compare_hessians()
├── plotting.py          — Matplotlib visualisation helpers
├── tests/
│   ├── conftest.py
│   ├── test_eigenanalysis.py
│   ├── test_chemical_hessian.py
│   ├── test_regular_solution.py
│   ├── test_spinodal_boundaries.py
│   └── test_batch_consistency.py
└── examples/
    ├── regular_solution.py   — binary A-B validation (Ω = 20 kJ/mol)
    └── hf_nb_ti_v.py         — Hf-Nb-Ti-V BCC stability map (Kunselman 2026, §6.3)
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
