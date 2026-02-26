# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MISS (Multiclass Interpretable Scoring Systems) - implementation of the SIAM SDM 2024 paper for generating interpretable multiclass scoring systems. Currently a two-tier design: the `miss/` package provides a scikit-learn compatible API wrapping the lower-level `risk-slim/` MIP solver framework.

## Immediate Goals

1. **Standalone `miss` package**: Consolidate into a single package with no dependency on `risk-slim/`. The necessary solver logic from `risk-slim/riskslim/` should be absorbed into `miss/`.
2. **Replace CPLEX with an open-source solver**: Remove the proprietary CPLEX dependency and replace it with an open-source MIP solver (development is on the `replace-cplex` branch).

## Setup & Installation

```bash
pip install -r requirements.txt
cd risk-slim && pip install -e .
```

CPLEX is a required proprietary dependency (the `replace-cplex` branch is working on removing this requirement).

## Running Tests

```bash
cd risk-slim && python -m pytest riskslim/tests/ -v
```

## Quick Example

```bash
cd miss && python miss_example.py
```

## Architecture

### Two-Package Structure

```
miss/           — High-level scikit-learn API
  models.py     — Core: RiskSLIMBase, RiskSLIMClassifier, OvRRiskSLIMClassifier, MISSClassifier
  datasets.py   — Dataset loaders (Iris, Wine, BreastCancer)
  feature_selection.py — RFA (Recursive Feature Aggregation) selector
  model_param_grids.py — Hyperparameter grids with Optuna integration
  train.py      — Cross-validation training pipeline

risk-slim/riskslim/  — Low-level MIP solver
  lattice_cpa.py     — Main solver entry point: run_lattice_cpa()
  mip.py             — CPLEX MIP problem formulation
  coefficient_set.py — CoefficientSet / MCCoefficientSet constraint management
  heuristics.py      — Sequential rounding & discrete descent (mc_ prefixed for multiclass)
  bound_tightening.py — Constraint propagation
  initialization.py  — Warm-start procedures
  loss_functions/    — Python + Cython loss implementations (log_loss, ce_loss, weighted)
  defaults.py        — ~50+ configurable LCPA settings
```

### Key Patterns

- **Multiclass classifier types**: `OvRRiskSLIMClassifier` (one-vs-rest with K binary models) vs `MISSClassifier` (direct multiclass via single MIP)
- **Data format**: pandas DataFrames required (column names used for interpretable output). Numpy arrays used internally.
- **Multiclass prefix**: Functions/parameters prefixed with `mc_` are multiclass-specific (e.g., `mc_l0_min`, `mc_sequential_rounding()`)
- **Settings dict**: ~160 hyperparameters stored in `self._settings` dictionary, passed to lower-level solver functions
- **fit() returns self**: All model `fit()` methods return `self` for scikit-learn compatibility
- **Cython extensions**: `fast_log_loss.pyx` and `lookup_log_loss.pyx` provide compiled loss functions; build with setup.py
