"""Spinodal decomposition analysis via Jansson derivatives.

This package computes spinodal stability maps from CALPHAD Gibbs energy models
using the analytic Jansson derivative approach. The chemical Hessian is computed
via ``fixed_component_differential`` (one Jansson solve per independent composition
direction), and gauge-invariant eigenvalues are obtained by solving the generalized
eigenvalue problem H v = lambda G v in composition simplex space.

Modules:
    hessian: Chemical Hessian via fixed_component_differential.
    third_order: G''' tensor, critical-point detection, eigenvalue derivatives.
    eigenanalysis: Gauge-invariant eigenanalysis of the Hessian.
    stability_map: Grid scan for spinodal stability maps.

References:
    Kunselman, C.J. (2026). Applications of Analytic Derivatives at
    Equilibrium for CALPHAD Models. PhD Dissertation, Texas A&M University.
"""

from ._exceptions import (
    ComponentIndexError,
    DependentComponentError,
    EquilibriumConvergenceError,
    SpinodallHessianError,
)
from .boundary_detection import (
    spinodal_boundary_along_path,
    spinodal_boundary_binary,
    spinodal_temperature_binary,
)
from .coherent_spinodal import (
    coherent_hessian,
    coherent_stability_at_point,
    elastic_correction_matrix,
)
from .eigenanalysis import (
    composition_metric,
    gauge_invariant_eig,
    min_eigenvalue,
    n_negative_eigenvalues,
)
from .hessian import chemical_hessian
from .third_order import (
    chemical_hessian_derivative,
    chemical_hessian_derivative_analytical,
    critical_point_binary,
    directional_third_derivative,
    hessian_eigenvalue_derivative,
)
from .spinodal_newton import (
    spinodal_at_temperature,
    spinodal_curve_newton,
)
from .stability_map import binary_spinodal_scan, stability_at_point, stability_map
from .third_order import (
    chemical_hessian_derivative,
    chemical_hessian_derivative_analytical,
    critical_point_binary,
    critical_point_multicomponent,
    directional_third_derivative,
    hessian_eigenvalue_derivative,
)

__all__ = [
    # hessian
    "chemical_hessian",
    # third-order / critical point
    "chemical_hessian_derivative",
    "chemical_hessian_derivative_analytical",
    "critical_point_binary",
    "directional_third_derivative",
    "hessian_eigenvalue_derivative",
    # eigenanalysis
    "composition_metric",
    "gauge_invariant_eig",
    "min_eigenvalue",
    "n_negative_eigenvalues",
    # stability map
    "stability_at_point",
    "stability_map",
    "binary_spinodal_scan",
    # boundary detection
    "spinodal_boundary_binary",
    "spinodal_temperature_binary",
    "spinodal_boundary_along_path",
    # Newton-Raphson spinodal solver
    "spinodal_at_temperature",
    "spinodal_curve_newton",
    # coherent spinodal
    "elastic_correction_matrix",
    "coherent_hessian",
    "coherent_stability_at_point",
    # third-order derivatives and critical points
    "chemical_hessian_derivative",
    "chemical_hessian_derivative_analytical",
    "directional_third_derivative",
    "hessian_eigenvalue_derivative",
    "critical_point_binary",
    "critical_point_multicomponent",
    # exceptions
    "EquilibriumConvergenceError",
    "DependentComponentError",
    "ComponentIndexError",
    "SpinodallHessianError",
]
