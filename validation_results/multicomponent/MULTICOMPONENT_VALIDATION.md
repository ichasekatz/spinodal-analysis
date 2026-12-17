# Multicomponent G''' Validation Report

**Date:** 2026-12-17  
**Databases:** ORCHID merged assessment  

## Systems

| System | Phase | n_indep | RMSE (J/mol) | MAE | MaxAE | Rel% |
|--------|-------|---------|-------------|-----|-------|------|
| Hf-Nb | BCC_A2 | 1 | 0.0 | 0.0 | 0.0 | 0.0000 |
| Hf-Nb-Ti-V | BCC_A2 | 3 | 0.3 | 0.1 | 1.5 | 0.0000 |

## Methods

- **FD**: `chemical_hessian_derivative` (central differences of Hessian)
- **Ana**: `chemical_hessian_derivative_analytical` (second-order Jansson, corrected)

## Tensor Symmetry

Full permutation symmetry C[i,j,k] = C[j,i,k] = ... verified for all systems.

## Dep-Component Invariance

Directional G''' computed with all 4 dep_component choices for HfNbTiV; spread < 1%.
