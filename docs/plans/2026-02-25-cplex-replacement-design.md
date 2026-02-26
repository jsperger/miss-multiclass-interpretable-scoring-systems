# CPLEX Replacement Design: CPLEX → PySCIPOpt

**Date:** 2026-02-25
**Status:** Approved
**Branch:** `replace-cplex`

## Goals

1. Replace the proprietary CPLEX dependency with PySCIPOpt (open-source SCIP solver)
2. Flatten `risk-slim/riskslim/` into the `miss/` package (standalone, no external risk-slim dependency)
3. Drop Cython extensions; use pure Python loss functions only
4. Move build system to `uv` with `pyproject.toml`

## Approach

Direct port: replace CPLEX API calls 1:1 with PySCIPOpt equivalents. Preserve the Lattice CPA algorithm, including callback-driven cutting planes and heuristic injection.

## API Mapping

| CPLEX | PySCIPOpt | Notes |
|-------|-----------|-------|
| `Cplex()` | `Model()` | |
| `SparsePair(ind, val)` | `quicksum(coef*var ...)` | Object-based, not index-based |
| `vars.add(types, lb, ub, obj)` | `model.addVar(vtype, lb, ub, obj)` | Returns variable objects |
| `cons.add(lin_expr, senses, rhs)` | `model.addCons(expr <= rhs)` | Python operators for sense |
| `LazyConstraintCallback` | `Conshdlr` subclass | `conscheck`, `consenfolp`, `conslock` |
| `HeuristicCallback` | `Heur` subclass | `heurexec` method |
| `callback.get_values(idx)` | `model.getSolVal(sol, var)` | Per-variable, by object ref |
| `callback.add(constraint)` | `model.addCons(..., removable=True)` | Must set `removable=True` |
| `callback.set_solution()` | `createSol()` + `setSolVal()` + `trySol()` | 3-step workflow |
| `MIP_starts.add()` | `createSol()` + `setSolVal()` + `addSol()` | Before `optimize()` |
| `cpx.solve()` | `model.optimize()` | |
| `solution.get_values()` | `model.getVal(var)` | |
| `solution.get_objective_value()` | `model.getObjVal()` | |
| `solution.MIP.get_best_objective()` | `model.getDualbound()` | |
| `solution.MIP.get_mip_relative_gap()` | `model.getGap()` | |

### Parameter Mapping

| CPLEX parameter | SCIP parameter |
|----------------|----------------|
| `parameters.timelimit` | `"limits/time"` |
| `parameters.mip.tolerances.mipgap` | `"limits/gap"` |
| `parameters.mip.tolerances.absmipgap` | `"limits/absgap"` |
| `parameters.mip.tolerances.integrality` | `"numerics/feastol"` |
| `parameters.randomseed` | `"randomization/randomseedshift"` |
| `parameters.mip.display` | `"display/verblevel"` |
| `parameters.threads` | N/A (SCIP is single-threaded for B&B) |
| `parameters.mip.limits.repairtries` | N/A (drop) |
| `parameters.mip.pool.capacity` | `"limits/maxsol"` |

### Model Parameter Renames

```
cplex_randomseed      → scip_randomseed
cplex_mipemphasis     → scip_emphasis
cplex_mipgap          → scip_mipgap
cplex_absmipgap       → scip_absmipgap
cplex_integrality_tolerance → scip_integrality_tolerance
cplex_poolsize        → scip_sollimit
cplex_n_cores         → (removed, SCIP is single-threaded)
cplex_repairtries     → (removed)
cplex_poolrelgap      → (removed)
cplex_poolreplace     → (removed)
cplex_nodefilesize    → (removed)
```

## New Package Layout

```
miss/
  __init__.py
  models.py              — MISSClassifier, RiskSLIMClassifier, OvRRiskSLIMClassifier
  datasets.py            — Dataset loaders
  feature_selection.py   — RFA selector
  model_param_grids.py   — Param grids
  train.py               — CV training pipeline
  miss_example.py        — Example script

  # Absorbed from risk-slim (CPLEX → SCIP):
  lattice_cpa.py         — run_lattice_cpa() entry point
  mip.py                 — create_risk_slim() builds SCIP Model
  coefficient_set.py     — CoefficientSet / MCCoefficientSet (unchanged)
  heuristics.py          — Rounding & polishing (unchanged, pure numpy)
  bound_tightening.py    — Chained updates (unchanged, pure numpy)
  initialization.py      — Warm-start CPA (LP solve via SCIP)
  setup_functions.py     — Setup & config (updated param names)
  solution_pool.py       — SolutionPool / FastSolutionPool (unchanged)
  defaults.py            — DEFAULT_LCPA_SETTINGS (SCIP param names)
  utils.py               — Utilities (remove CPLEX refs)

  loss_functions/
    __init__.py
    ce_loss.py
    log_loss.py
    log_loss_weighted.py
    # Cython extensions dropped

  tests/
    test_risk_slim.py    — Updated imports, SCIP-specific setup
    test_loss_functions.py — Updated imports
```

## Callback Architecture

### LossCallback → LossConshdlr(Conshdlr)

```python
class LossConshdlr(Conshdlr):
    # Stored on self: variable object lists, data arrays, solution pool, settings

    def conscheck(self, constraints, solution, ...):
        # Compute loss for candidate solution
        # Return FEASIBLE or INFEASIBLE

    def consenfolp(self, constraints, nusefulconss, solinfeasible):
        # Get current LP solution values via getSolVal(None, var)
        # Compute loss, add cutting plane via addCons(..., removable=True)
        # Update solution pool, check bounds
        # Return CONSADDED or FEASIBLE

    def conslock(self, constraint, locktype, nlockspos, nlocksneg):
        pass  # No-op for lazy constraints
```

### PolishAndRoundCallback → PolishAndRoundHeur(Heur)

```python
class PolishAndRoundHeur(Heur):
    # Stored on self: variable object lists, data arrays, settings

    def heurexec(self, heurtiming, nodeinfeasible):
        # Get LP values via getSolVal(None, var)
        # Run sequential_rounding / discrete_descent (existing numpy code)
        # Propose solution via createSol() / setSolVal() / trySol()
        # Return FOUNDSOL or DIDNOTFIND
```

## Edge Cases & Design Decisions

### consenfolp fires on non-integer solutions

CPLEX's LazyConstraintCallback only fires on integer-feasible candidates. SCIP's `consenfolp` fires on any LP violation. Decision: **allow cuts on fractional solutions** — the loss-based cuts are valid inequalities regardless of integrality, and this may tighten the relaxation faster. Gate on integrality later if performance suffers.

### Presolve

SCIP doesn't auto-disable presolve when custom constraint handlers are registered (CPLEX does). Decision: **disable presolve initially** for correctness. Re-enable selectively after the port is validated.

### Variable access: indices → objects

Current code uses integer indices (`rho_idx`, `alpha_idx`) for CPLEX variable access. SCIP uses object references. Store variable objects in lists and pass them through the call chain. This is a pervasive change in `mip.py`, `lattice_cpa.py`, and `initialization.py`.

### Status strings

SCIP returns status strings, not numeric codes. Mapping:
- `"optimal"` → solved to optimality
- `"timelimit"` → time limit, use best incumbent
- `"gaplimit"` → gap tolerance met
- `"sollimit"` → solution limit reached
- `"infeasible"` → raise error

### Single-threaded solving

SCIP branch-and-bound is single-threaded. The `cplex_n_cores` parameter is removed. Solve times may be longer for large problems.

### Dropped Cython extensions

`fast_log_loss.pyx` and `lookup_log_loss.pyx` are dropped to simplify the build. Pure Python loss functions remain. Revisit if profiling shows loss computation is a bottleneck.

## Build System

Move to `uv` with `pyproject.toml`:

```toml
[project]
name = "miss"
requires-python = ">=3.9"
dependencies = [
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "pyscipopt",
    "prettytable",
]

[project.optional-dependencies]
dev = ["pytest"]
train = ["xgboost", "imbalanced-learn", "optuna"]
```

## Testing Strategy

1. **MIP construction** — Verify SCIP model has correct variable counts, types, constraint structure
2. **Loss function equivalence** — Existing `test_loss_functions.py` should pass with updated imports
3. **End-to-end on Iris** — MISSClassifier produces feasible integer scoring system, predictions have correct format, optimality gap is reasonable
4. **Callback behavior** — Verify LossConshdlr adds cuts and PolishAndRoundHeur proposes solutions via solver statistics

Exact numerical equivalence with CPLEX is not expected — different solvers explore different B&B trees. Test for **feasibility and structural correctness**.

## Files by Change Scope

**Significant rewrite (CPLEX → SCIP):**
- `mip.py` — Rebuild MIP construction with SCIP API
- `lattice_cpa.py` — Replace both callback classes, parameter setting, solution extraction
- `initialization.py` — Replace CPLEX LP relaxation solve

**Minor edits (imports, parameter names):**
- `models.py` — Rename `cplex_*` → `scip_*` params, update settings dict
- `defaults.py` — Rename parameter keys to SCIP paths
- `setup_functions.py` — Update parameter mapping
- `utils.py` — Remove CPLEX-specific helpers

**Unchanged (no CPLEX dependency):**
- `coefficient_set.py`, `heuristics.py`, `bound_tightening.py`, `solution_pool.py`
- `datasets.py`, `feature_selection.py`, `model_param_grids.py`, `train.py`
- `loss_functions/ce_loss.py`, `log_loss.py`, `log_loss_weighted.py`
