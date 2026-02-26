# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

MISS (Multiclass Interpretable Scoring Systems) - implementation of the SIAM SDM 2024 paper for generating interpretable multiclass scoring systems. Standalone Python package using PySCIPOpt (open-source SCIP solver) for mixed-integer programming.

## Setup & Installation

```bash
uv sync
```

Dependencies are managed via `pyproject.toml` with `uv`. Key dependency: `pyscipopt` (open-source MIP solver replacing the former CPLEX dependency).

## Running Tests

```bash
uv run pytest miss/tests/ -v
```

## Quick Example

```bash
uv run python -m miss.miss_example
```

## Architecture

```
miss/
  models.py          — MISSClassifier, RiskSLIMClassifier, OvRRiskSLIMClassifier (scikit-learn API)
  datasets.py        — Dataset loaders (Iris, Wine, BreastCancer)
  feature_selection.py — RFA (Recursive Feature Aggregation) selector
  model_param_grids.py — Hyperparameter grids with Optuna integration
  train.py           — Cross-validation training pipeline

  lattice_cpa.py     — Main solver: run_lattice_cpa(), LossConshdlr, PolishAndRoundHeur
  mip.py             — SCIP MIP formulation: create_risk_slim()
  coefficient_set.py — CoefficientSet / MCCoefficientSet constraint management
  heuristics.py      — Sequential rounding & discrete descent (mc_ prefixed for multiclass)
  bound_tightening.py — Constraint propagation
  initialization.py  — Warm-start CPA procedures
  setup_functions.py — Loss function setup and penalty parameters
  solution_pool.py   — SolutionPool / FastSolutionPool
  defaults.py        — LCPA, SCIP, and initialization settings

  loss_functions/    — Pure Python loss implementations (log_loss, ce_loss, weighted)
```

### Key Patterns

- **Multiclass classifier types**: `OvRRiskSLIMClassifier` (one-vs-rest with K binary models) vs `MISSClassifier` (direct multiclass via single MIP)
- **Data format**: pandas DataFrames required (column names used for interpretable output). Numpy arrays used internally.
- **Multiclass prefix**: Functions/parameters prefixed with `mc_` are multiclass-specific (e.g., `mc_l0_min`, `mc_sequential_rounding()`)
- **Settings dict**: Hyperparameters stored in `self._settings` dictionary, passed to lower-level solver functions. SCIP parameters use `scip_` prefix.
- **fit() returns self**: All model `fit()` methods return `self` for scikit-learn compatibility
- **Callback architecture**: `LossConshdlr` (SCIP Conshdlr subclass) adds cutting planes; `PolishAndRoundHeur` (SCIP Heur subclass) proposes heuristic solutions during branch-and-bound
- **Variable objects**: SCIP uses Variable objects (not integer indices). The `indices` dict from `create_risk_slim()` maps names to lists of Variable objects.
