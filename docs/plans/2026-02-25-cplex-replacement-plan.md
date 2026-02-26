# CPLEX → PySCIPOpt Replacement Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Replace CPLEX with PySCIPOpt and flatten risk-slim into a standalone `miss` package.

**Architecture:** Direct 1:1 port of CPLEX API calls to PySCIPOpt equivalents. CPLEX callbacks become SCIP constraint handler (`Conshdlr`) and heuristic plugin (`Heur`). All `risk-slim/riskslim/` modules are absorbed into `miss/`. Build moves to `uv` + `pyproject.toml`.

**Tech Stack:** PySCIPOpt, numpy, scipy, pandas, scikit-learn, pytest, uv

**Design doc:** `docs/plans/2026-02-25-cplex-replacement-design.md`

---

### Task 1: Set up uv project and copy unchanged files

**Files:**
- Create: `pyproject.toml` (project root)
- Create: `miss/__init__.py`
- Copy unchanged: `risk-slim/riskslim/coefficient_set.py` → `miss/coefficient_set.py`
- Copy unchanged: `risk-slim/riskslim/heuristics.py` → `miss/heuristics.py`
- Copy unchanged: `risk-slim/riskslim/bound_tightening.py` → `miss/bound_tightening.py`
- Copy unchanged: `risk-slim/riskslim/solution_pool.py` → `miss/solution_pool.py`
- Copy unchanged: `risk-slim/riskslim/loss_functions/ce_loss.py` → `miss/loss_functions/ce_loss.py`
- Copy unchanged: `risk-slim/riskslim/loss_functions/log_loss.py` → `miss/loss_functions/log_loss.py`
- Copy unchanged: `risk-slim/riskslim/loss_functions/log_loss_weighted.py` → `miss/loss_functions/log_loss_weighted.py`
- Create: `miss/loss_functions/__init__.py`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "miss"
version = "0.1.0"
description = "Multiclass Interpretable Scoring Systems"
requires-python = ">=3.9"
license = "MIT"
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

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

**Step 2: Initialize uv project**

Run: `uv init --no-readme && uv sync`
Expected: lockfile created, dependencies installed

**Step 3: Copy unchanged files into miss/**

```bash
cp risk-slim/riskslim/coefficient_set.py miss/coefficient_set.py
cp risk-slim/riskslim/heuristics.py miss/heuristics.py
cp risk-slim/riskslim/bound_tightening.py miss/bound_tightening.py
cp risk-slim/riskslim/solution_pool.py miss/solution_pool.py
mkdir -p miss/loss_functions
cp risk-slim/riskslim/loss_functions/ce_loss.py miss/loss_functions/ce_loss.py
cp risk-slim/riskslim/loss_functions/log_loss.py miss/loss_functions/log_loss.py
cp risk-slim/riskslim/loss_functions/log_loss_weighted.py miss/loss_functions/log_loss_weighted.py
```

**Step 4: Create miss/loss_functions/__init__.py**

```python
from .log_loss import *
from .log_loss_weighted import *
```

No Cython imports — only pure Python loss functions.

**Step 5: Create miss/__init__.py**

```python
from .coefficient_set import CoefficientSet
from .models import MISSClassifier, RiskSLIMClassifier, OvRRiskSLIMClassifier
```

(This will fail until models.py is ported — that's expected.)

**Step 6: Commit**

```bash
git add pyproject.toml miss/
git commit -m "feat: scaffold standalone miss package with uv and copy unchanged files"
```

---

### Task 2: Port defaults.py and utils.py

**Files:**
- Create: `miss/defaults.py` (from `risk-slim/riskslim/defaults.py`)
- Create: `miss/utils.py` (from `risk-slim/riskslim/utils.py`)

**Step 1: Port defaults.py — rename cplex settings to scip**

Copy `risk-slim/riskslim/defaults.py` to `miss/defaults.py` and make these changes:

- Rename `DEFAULT_CPLEX_SETTINGS` → `DEFAULT_SCIP_SETTINGS`
- Replace keys:
  ```python
  DEFAULT_SCIP_SETTINGS = {
      'randomseed': 0,
      'emphasis': 'default',  # was 'mipemphasis': 0
      'mipgap': np.finfo('float').eps,
      'absmipgap': np.finfo('float').eps,
      'integrality_tolerance': np.finfo('float').eps,
      'sollimit': 100,  # was 'poolsize': 100
      # Removed: repairtries, poolrelgap, poolreplace, n_cores, nodefilesize
  }
  ```
- Update `DEFAULT_LCPA_SETTINGS` composition at bottom:
  ```python
  DEFAULT_LCPA_SETTINGS.update({'scip_%s' % k: v for k, v in DEFAULT_SCIP_SETTINGS.items()})
  ```
  (was `cplex_`)
- Rename `display_cplex_progress` → `display_solver_progress` in `DEFAULT_LCPA_SETTINGS` and `DEFAULT_CPA_SETTINGS`

**Step 2: Port utils.py**

Copy `risk-slim/riskslim/utils.py` to `miss/utils.py`. No CPLEX imports exist in this file — only fix internal imports if any reference `riskslim.*`.

**Step 3: Verify imports**

Run: `cd /Users/jsperger/code/miss-multiclass-interpretable-scoring-systems && python -c "from miss.defaults import DEFAULT_LCPA_SETTINGS; print('OK')"`
Expected: `OK`

Run: `python -c "from miss.utils import print_log; print('OK')"`
Expected: `OK`

**Step 4: Commit**

```bash
git add miss/defaults.py miss/utils.py
git commit -m "feat: port defaults.py and utils.py into miss package"
```

---

### Task 3: Port setup_functions.py

**Files:**
- Create: `miss/setup_functions.py` (from `risk-slim/riskslim/setup_functions.py`)

**Step 1: Copy and fix imports**

Copy `risk-slim/riskslim/setup_functions.py` to `miss/setup_functions.py`. Change:

```python
# Old (line 4):
from riskslim.loss_functions.ce_loss import softmax, cross_entropy

# New:
from .loss_functions.ce_loss import softmax, cross_entropy
```

**Step 2: Verify import**

Run: `python -c "from miss.setup_functions import setup_loss_functions; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add miss/setup_functions.py
git commit -m "feat: port setup_functions.py into miss package"
```

---

### Task 4: Rewrite mip.py with PySCIPOpt

This is the first major rewrite. The file `risk-slim/riskslim/mip.py` (724 lines) creates the CPLEX MIP object. We rewrite it to use PySCIPOpt.

**Files:**
- Create: `miss/mip.py`
- Test: `miss/tests/test_mip.py`

**Step 1: Write test for MIP construction**

Create `miss/tests/__init__.py` (empty) and `miss/tests/test_mip.py`:

```python
import numpy as np
import pytest
from miss.coefficient_set import CoefficientSet
from miss.mip import create_risk_slim


def _make_coef_set(P=5, max_coef=5):
    names = ["(Intercept)"] + [f"x{j}" for j in range(1, P)]
    coef_set = CoefficientSet(variable_names=names)
    for name in names:
        coef_set[name].ub = max_coef
        coef_set[name].lb = -max_coef
        coef_set[name].vtype = "I"
    coef_set["(Intercept)"].ub = 10
    coef_set["(Intercept)"].lb = -10
    return coef_set


def test_create_risk_slim_returns_model_and_indices():
    """create_risk_slim returns a SCIP Model and an indices dict."""
    coef_set = _make_coef_set(P=5)
    settings = {
        "C_0": 1e-6,
        "L0_min": 0,
        "L0_max": 5,
    }
    model, indices = create_risk_slim(coef_set, settings)

    # indices should contain expected keys
    assert "rho" in indices
    assert "alpha" in indices
    assert "loss" in indices
    assert len(indices["rho"]) == 5
    assert len(indices["alpha"]) == 5


def test_create_risk_slim_variable_types():
    """Variables should have correct types: loss=C, rho=I, alpha=B."""
    coef_set = _make_coef_set(P=3)
    settings = {"C_0": 1e-6, "L0_min": 0, "L0_max": 3}
    model, indices = create_risk_slim(coef_set, settings)

    # Loss variable should be continuous
    loss_var = indices["loss"][0]
    assert loss_var.vtype() == "CONTINUOUS"

    # Rho variables should be integer
    for var in indices["rho"]:
        assert var.vtype() == "INTEGER"

    # Alpha variables should be binary
    for var in indices["alpha"]:
        assert var.vtype() == "BINARY"


def test_create_risk_slim_multiclass():
    """Multiclass MIP should have beta variables."""
    K = 3
    F = 4
    P = F * K
    names = []
    for f in range(F):
        for k in range(K):
            names.append(f"x{f}_class{k}" if f > 0 else f"(Intercept)_class{k}")

    coef_set = CoefficientSet(variable_names=names)
    for name in names:
        coef_set[name].ub = 5
        coef_set[name].lb = -5
        coef_set[name].vtype = "I"

    settings = {
        "C_0": 1e-6,
        "mc_C_0": 1e-6,
        "F": F,
        "L0_min": 0,
        "L0_max": P,
        "mc_L0_min": 0,
        "mc_L0_max": F,
    }
    model, indices = create_risk_slim(coef_set, settings, is_multiclass=True)

    assert "beta" in indices
    assert len(indices["beta"]) == F
    for var in indices["beta"]:
        assert var.vtype() == "BINARY"
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest miss/tests/test_mip.py -v`
Expected: FAIL — `miss.mip` does not exist yet

**Step 3: Write miss/mip.py**

Rewrite `risk-slim/riskslim/mip.py` replacing all CPLEX calls with PySCIPOpt. Key changes:

- `from cplex import Cplex, SparsePair, infinity as CPX_INFINITY` → `from pyscipopt import Model, quicksum`
- `CPX_INFINITY` → `None` (PySCIPOpt uses None for unbounded)
- `mip = Cplex()` → `mip = Model("risk_slim")`
- `vars.add(obj=obj, lb=lb, ub=ub, types=ctype, names=varnames)` → individual `mip.addVar()` calls, storing variable objects in lists
- `cons.add(...)` with `SparsePair` → `mip.addCons(quicksum(...) >= rhs)`
- Return variable objects in `indices` dict instead of integer index lists
- `set_cplex_mip_parameters()` → `set_scip_parameters()` using `model.setParam()`
- `add_mip_starts()` → use `model.createSol()` / `model.setSolVal()` / `model.addSol()`
- `convert_to_risk_slim_cplex_solution()` → `convert_to_risk_slim_solution()` using variable objects
- Remove `cast_mip_start()` — not needed with SCIP's solution API
- `mip.objective.set_sense(mip.objective.sense.minimize)` → `mip.setMinimize()`

The `indices` dict values change from `list[int]` to `list[Variable]`:
```python
indices = {
    'loss': [loss_var],
    'rho': rho_vars,       # list of Variable objects
    'alpha': alpha_vars,   # list of Variable objects
    'beta': beta_vars,     # list of Variable objects (multiclass)
    'objval': [objval_var],
    'L0_norm': [l0_norm_var],
    'mc_L0_norm': [mc_l0_norm_var],
}
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest miss/tests/test_mip.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add miss/mip.py miss/tests/
git commit -m "feat: rewrite mip.py with PySCIPOpt replacing CPLEX"
```

---

### Task 5: Rewrite initialization.py with PySCIPOpt

**Files:**
- Create: `miss/initialization.py` (from `risk-slim/riskslim/initialization.py`, 554 lines)

**Step 1: Copy and rewrite CPLEX sections**

The file has one core CPLEX-dependent function: `run_standard_cpa()` (line 157) which creates an LP relaxation and solves iteratively. Changes:

- `from cplex import Cplex, SparsePair, infinity as CPX_INFINITY` → `from pyscipopt import Model, quicksum`
- In `run_standard_cpa()`:
  - `cpx.solve()` → `cpx.optimize()`
  - `cpx.solution.get_values(rho_idx)` → `[cpx.getVal(v) for v in rho_vars]`
  - `cpx.solution.get_objective_value()` → `cpx.getObjVal()`
  - `cpx.solution.status[cpx.solution.get_status()]` → `cpx.getStatus()`
  - Cut addition: `SparsePair` → `quicksum` with `addCons(..., removable=True)`
  - LP mode: instead of `mip.set_problem_type(mip.problem_type.LP)`, create the model with relaxed variable types from the start (use `vtype='C'` for all)
- In `initialize_lattice_cpa()`: update `cplex_settings` references to `scip_settings`
- Fix internal imports: `from .mip import ...`

The other functions (`round_solution_pool`, `sequential_round_solution_pool`, `discrete_descent_solution_pool`) have no CPLEX dependency — copy as-is.

**Step 2: Verify import**

Run: `python -c "from miss.initialization import initialize_lattice_cpa; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add miss/initialization.py
git commit -m "feat: port initialization.py with PySCIPOpt LP solving"
```

---

### Task 6: Rewrite lattice_cpa.py — LossConshdlr

This is the largest and most critical rewrite. Split into two sub-tasks: constraint handler first, then heuristic.

**Files:**
- Create: `miss/lattice_cpa.py`
- Test: `miss/tests/test_lattice_cpa.py`

**Step 1: Write test for LossConshdlr**

```python
import numpy as np
import pytest
from pyscipopt import Model, SCIP_RESULT
from miss.lattice_cpa import LossConshdlr


def test_loss_conshdlr_conslock_is_noop():
    """conslock should be a no-op (not raise)."""
    handler = LossConshdlr()
    handler.conslock(None, None, 0, 0)  # should not raise


def test_loss_conshdlr_adds_cut():
    """LossConshdlr should add at least one cutting plane during solve."""
    # Create a trivial model and register the handler
    # This is an integration-level test — verifying the callback fires
    model = Model("test")
    x = model.addVar("x", vtype="I", lb=-5, ub=5, obj=0.0)
    loss = model.addVar("loss", vtype="C", lb=0.0, obj=1.0)
    model.setMinimize()

    conshdlr = LossConshdlr()
    # Minimal initialization for testing
    conshdlr.data = {}
    conshdlr.data["n_cuts"] = 0

    model.includeConshdlr(
        conshdlr, "LossCuts", "Test loss cuts",
        sepapriority=0, enfopriority=-1, chckpriority=-1,
        sepafreq=-1, propfreq=-1, eagerfreq=-1,
        maxprerounds=0, needscons=False,
    )

    model.optimize()
    # Exact assertions depend on full initialization;
    # this test verifies the handler registers without error
    assert model.getStatus() in ("optimal", "gaplimit", "timelimit")
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest miss/tests/test_lattice_cpa.py::test_loss_conshdlr_conslock_is_noop -v`
Expected: FAIL — `miss.lattice_cpa` does not exist

**Step 3: Write LossConshdlr class**

Port `LossCallback(LazyConstraintCallback)` → `LossConshdlr(Conshdlr)`:

```python
from pyscipopt import Conshdlr, SCIP_RESULT

class LossConshdlr(Conshdlr):

    def initialize(self, indices, control, settings, compute_loss_cut,
                   get_alpha, get_L0_penalty_from_alpha,
                   get_beta=None, get_L0_penalty_from_beta=None,
                   initial_cuts=None, cut_queue=None, polish_queue=None,
                   is_multiclass=False):
        # Same signature as old LossCallback.initialize()
        # Store variable objects (not indices) on self
        self.rho_vars = indices['rho']
        self.loss_var = indices['loss'][0]
        self.alpha_vars = indices['alpha']
        self.beta_vars = indices.get('beta', [])
        # ... rest of initialization same as before

    def conscheck(self, constraints, solution, checkintegrality,
                  checklprows, printreason, completely):
        # Get rho values from solution
        rho = np.array([self.model.getSolVal(solution, v) for v in self.rho_vars])
        if not is_integer(rho):
            rho = cast_to_integer(rho)
        loss_value, _ = self.compute_loss_cut(rho)
        loss_in_sol = self.model.getSolVal(solution, self.loss_var)
        # If loss variable underestimates actual loss, solution is infeasible
        if loss_in_sol < loss_value - 1e-6:
            return {"result": SCIP_RESULT.INFEASIBLE}
        return {"result": SCIP_RESULT.FEASIBLE}

    def consenfolp(self, constraints, nusefulconss, solinfeasible):
        # This replaces LossCallback.__call__()
        # Get current LP solution (sol=None)
        rho = np.array([self.model.getSolVal(None, v) for v in self.rho_vars])
        # Add loss cut
        loss_value = self.add_loss_cut(rho)
        # Update bounds, process cut queue, etc.
        # ... (port logic from LossCallback.__call__)
        return {"result": SCIP_RESULT.CONSADDED}

    def consenfops(self, constraints, nusefulconss, solinfeasible, objinfeasible):
        return {"result": SCIP_RESULT.FEASIBLE}

    def conslock(self, constraint, locktype, nlockspos, nlocksneg):
        pass

    def add_loss_cut(self, rho):
        loss_value, loss_slope = self.compute_loss_cut(rho)
        # loss >= loss_value + loss_slope @ (rho - rho_current)
        # loss - sum(loss_slope_j * rho_j) >= loss_value - loss_slope @ rho_current
        rhs = float(loss_value - loss_slope.dot(rho))
        self.model.addCons(
            self.loss_var - quicksum(
                float(loss_slope[j]) * self.rho_vars[j]
                for j in range(len(self.rho_vars))
            ) >= rhs,
            removable=True
        )
        return loss_value
```

Key differences from CPLEX version:
- `self.get_values(self.rho_idx)` → `[self.model.getSolVal(None, v) for v in self.rho_vars]`
- `self.add(constraint=..., sense="G", rhs=..., use=...)` → `self.model.addCons(expr >= rhs, removable=True)`
- `self.get_best_objective_value()` → `self.model.getDualbound()`
- `self.get_MIP_relative_gap()` → `self.model.getGap()`
- `self.get_num_nodes()` → `self.model.getNNodes()`
- Bound update cuts: same `addCons` pattern with `removable=True`
- `self.use_constraint.purge` / `self.use_constraint.force` → removed (SCIP uses `removable=True/False`)

**Step 4: Run test**

Run: `uv run pytest miss/tests/test_lattice_cpa.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add miss/lattice_cpa.py miss/tests/test_lattice_cpa.py
git commit -m "feat: port LossConshdlr constraint handler replacing CPLEX LazyConstraintCallback"
```

---

### Task 7: Rewrite lattice_cpa.py — PolishAndRoundHeur

**Files:**
- Modify: `miss/lattice_cpa.py`
- Test: `miss/tests/test_lattice_cpa.py`

**Step 1: Write test for PolishAndRoundHeur**

Add to `miss/tests/test_lattice_cpa.py`:

```python
from miss.lattice_cpa import PolishAndRoundHeur

def test_polish_and_round_heur_is_heur_subclass():
    from pyscipopt import Heur
    assert issubclass(PolishAndRoundHeur, Heur)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest miss/tests/test_lattice_cpa.py::test_polish_and_round_heur_is_heur_subclass -v`
Expected: FAIL

**Step 3: Write PolishAndRoundHeur class**

Port `PolishAndRoundCallback(HeuristicCallback)` → `PolishAndRoundHeur(Heur)`:

```python
from pyscipopt import Heur, SCIP_RESULT, SCIP_HEURTIMING

class PolishAndRoundHeur(Heur):

    def initialize(self, indices, control, settings, cut_queue, polish_queue,
                   get_objval, get_L0_norm, is_feasible,
                   polishing_handle, rounding_handle,
                   mc_get_L0_norm=None, is_multiclass=False):
        # Same as old PolishAndRoundCallback.initialize()
        self.rho_vars = indices['rho']
        # ... store all fields on self

    def heurexec(self, heurtiming, nodeinfeasible):
        # This replaces PolishAndRoundCallback.__call__()
        if not (self.round_flag or self.polish_flag):
            return {"result": SCIP_RESULT.DIDNOTRUN}

        # Get LP solution
        rho_cts = np.array([self.model.getSolVal(None, v) for v in self.rho_vars])

        # Get incumbent
        best_sol = self.model.getBestSol()
        if best_sol is not None:
            incumbent = np.array([self.model.getSolVal(best_sol, v) for v in self.rho_vars])
            self.control['upperbound'] = self.model.getObjVal() if self.model.getNSols() > 0 else float('inf')

        self.control['lowerbound'] = self.model.getDualbound()
        self.control['relative_gap'] = self.model.getGap()

        # ... port rounding/polishing logic from __call__()

        # Propose solution to SCIP
        if best_objval < self.control['upperbound']:
            sol = self.model.createSol(self)
            proposed_vals = convert_to_risk_slim_solution(
                indices=self.indices, rho=best_solution, objval=best_objval
            )
            for var, val in proposed_vals:
                self.model.setSolVal(sol, var, val)
            accepted = self.model.trySol(sol)
            if accepted:
                return {"result": SCIP_RESULT.FOUNDSOL}

        return {"result": SCIP_RESULT.DIDNOTFIND}
```

Key differences from CPLEX version:
- `self.has_incumbent()` → `self.model.getNSols() > 0`
- `self.get_incumbent_values(self.rho_idx)` → `[self.model.getSolVal(best_sol, v) for v in self.rho_vars]`
- `self.get_incumbent_objective_value()` → `self.model.getObjVal()`
- `self.get_best_objective_value()` → `self.model.getDualbound()`
- `self.get_values(self.rho_idx)` → `[self.model.getSolVal(None, v) for v in self.rho_vars]`
- `self.set_solution(solution, objective_value)` → `createSol()` / `setSolVal()` / `trySol()` 3-step

**Step 4: Run test**

Run: `uv run pytest miss/tests/test_lattice_cpa.py -v`
Expected: PASS

**Step 5: Commit**

```bash
git add miss/lattice_cpa.py miss/tests/test_lattice_cpa.py
git commit -m "feat: port PolishAndRoundHeur replacing CPLEX HeuristicCallback"
```

---

### Task 8: Port lattice_cpa.py orchestration functions

**Files:**
- Modify: `miss/lattice_cpa.py`

**Step 1: Port run_lattice_cpa, setup_lattice_cpa, finish_lattice_cpa**

These are the top-level orchestration functions. Key changes:

In `setup_lattice_cpa()`:
- `cplex_settings = {k.lstrip('cplex_'): ...}` → `scip_settings = {k.lstrip('scip_'): ...}`

In `finish_lattice_cpa()`:
- `cplex_settings` → `scip_settings` throughout
- `risk_slim_mip = set_cplex_mip_parameters(risk_slim_mip, cplex_settings, ...)` → `set_scip_parameters(risk_slim_mip, scip_settings, ...)`
- `risk_slim_mip.parameters.timelimit.set(...)` → `risk_slim_mip.setParam("limits/time", ...)`
- Callback registration:
  ```python
  # Old:
  loss_cb = risk_slim_mip.register_callback(LossCallback)
  heuristic_cb = risk_slim_mip.register_callback(PolishAndRoundCallback)

  # New:
  loss_cb = LossConshdlr()
  risk_slim_mip.includeConshdlr(loss_cb, "LossCuts", "Loss cutting planes",
      sepapriority=0, enfopriority=-1, chckpriority=-1,
      sepafreq=-1, propfreq=-1, eagerfreq=-1,
      maxprerounds=0, needscons=False)

  heur_cb = PolishAndRoundHeur()
  risk_slim_mip.includeHeur(heur_cb, "PolishRound", "Polish and round heuristic",
      "P", timingmask=SCIP_HEURTIMING.AFTERLPNODE)
  ```
- Disable presolve: `risk_slim_mip.setPresolve(SCIP_PARAMSETTING.OFF)`
- `risk_slim_mip.solve()` → `risk_slim_mip.optimize()`
- Solution extraction:
  ```python
  # Old:
  control['incumbent'] = np.array(risk_slim_mip.solution.get_values(indices['rho']))
  control['upperbound'] = risk_slim_mip.solution.get_objective_value()
  control['lowerbound'] = risk_slim_mip.solution.MIP.get_best_objective()
  control['relative_gap'] = risk_slim_mip.solution.MIP.get_mip_relative_gap()

  # New:
  status = risk_slim_mip.getStatus()
  if status not in ("infeasible", "unbounded"):
      control['incumbent'] = np.array([risk_slim_mip.getVal(v) for v in indices['rho']])
      control['upperbound'] = risk_slim_mip.getObjVal()
      control['lowerbound'] = risk_slim_mip.getDualbound()
      control['relative_gap'] = risk_slim_mip.getGap()
      control['found_solution'] = True
  else:
      control['found_solution'] = False
  ```
- `control['cplex_status']` → `control['solver_status'] = risk_slim_mip.getStatus()`
- MIP starts: replace `add_mip_starts()` with SCIP equivalent using `createSol()`/`setSolVal()`/`addSol()`

**Step 2: Verify it compiles**

Run: `python -c "from miss.lattice_cpa import run_lattice_cpa; print('OK')"`
Expected: `OK`

**Step 3: Commit**

```bash
git add miss/lattice_cpa.py
git commit -m "feat: port lattice_cpa orchestration functions to PySCIPOpt"
```

---

### Task 9: Port models.py — update imports and parameter names

**Files:**
- Modify: `miss/models.py`

**Step 1: Update imports**

```python
# Old:
import riskslim
from riskslim.defaults import INTERCEPT_NAME
from riskslim.utils import check_data
from riskslim.coefficient_set import MCCoefficientSet
from riskslim.loss_functions.ce_loss import softmax

# New:
from .lattice_cpa import run_lattice_cpa, setup_lattice_cpa, finish_lattice_cpa
from .defaults import INTERCEPT_NAME
from .utils import check_data
from .coefficient_set import MCCoefficientSet
from .loss_functions.ce_loss import softmax
```

**Step 2: Rename cplex parameters in RiskSLIMBase.__init__**

In `__init__` (line ~20-200), rename all `cplex_*` parameters:

```python
# Old:
cplex_randomseed=0,
cplex_mipemphasis=0,
cplex_mipgap=np.finfo("float").eps,
cplex_absmipgap=np.finfo("float").eps,
cplex_integrality_tolerance=np.finfo("float").eps,
cplex_repairtries=20,
cplex_poolsize=100,
cplex_poolrelgap=float("nan"),
cplex_poolreplace=2,
cplex_n_cores=1,
cplex_nodefilesize=120 * 1024,

# New:
scip_randomseed=0,
scip_emphasis="default",
scip_mipgap=np.finfo("float").eps,
scip_absmipgap=np.finfo("float").eps,
scip_integrality_tolerance=np.finfo("float").eps,
scip_sollimit=100,
```

**Step 3: Update settings dict construction**

In the `_settings` dict built during `__init__`, change `cplex_` prefix to `scip_`:

```python
# Old:
self._settings['cplex_randomseed'] = cplex_randomseed
# etc.

# New:
self._settings['scip_randomseed'] = scip_randomseed
# etc.
```

**Step 4: Update riskslim.run_lattice_cpa calls**

In `RiskSLIMClassifier.fit()`, `OvRRiskSLIMClassifier.fit()`, and `MISSClassifier.fit()`, change:

```python
# Old:
model_info, mip_info, lcpa_info = riskslim.run_lattice_cpa(...)

# New:
model_info, mip_info, lcpa_info = run_lattice_cpa(...)
```

**Step 5: Verify import**

Run: `python -c "from miss.models import MISSClassifier; print('OK')"`
Expected: `OK`

**Step 6: Commit**

```bash
git add miss/models.py
git commit -m "feat: update models.py imports and rename cplex params to scip"
```

---

### Task 10: Update miss/__init__.py and port tests

**Files:**
- Modify: `miss/__init__.py`
- Create: `miss/tests/test_loss_functions.py`
- Modify: `miss/tests/test_mip.py` (if needed)

**Step 1: Finalize miss/__init__.py**

```python
from .coefficient_set import CoefficientSet, MCCoefficientSet
from .lattice_cpa import run_lattice_cpa, setup_lattice_cpa, finish_lattice_cpa
from .utils import load_data_from_csv, print_model
from .models import MISSClassifier, RiskSLIMClassifier, OvRRiskSLIMClassifier
```

**Step 2: Port test_loss_functions.py**

Copy `risk-slim/riskslim/tests/test_loss_functions.py` → `miss/tests/test_loss_functions.py`. Update imports:

```python
# Old:
import riskslim.loss_functions.fast_log_loss as fast
import riskslim.loss_functions.log_loss as normal
import riskslim.loss_functions.log_loss_weighted as weighted
import riskslim.loss_functions.lookup_log_loss as lookup
from riskslim.setup_functions import _setup_training_weights

# New:
import miss.loss_functions.log_loss as normal
import miss.loss_functions.log_loss_weighted as weighted
from miss.setup_functions import _setup_training_weights
```

Remove tests that reference `fast` or `lookup` (Cython modules).

**Step 3: Run loss function tests**

Run: `uv run pytest miss/tests/test_loss_functions.py -v`
Expected: PASS

**Step 4: Commit**

```bash
git add miss/__init__.py miss/tests/
git commit -m "feat: finalize __init__.py and port loss function tests"
```

---

### Task 11: End-to-end integration test

**Files:**
- Create: `miss/tests/test_integration.py`

**Step 1: Write end-to-end test**

```python
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from miss.models import MISSClassifier
from miss.datasets import IrisDataset


def test_miss_classifier_iris_end_to_end():
    """MISSClassifier should train and predict on Iris dataset."""
    dataset = IrisDataset()
    x, y = dataset.x, dataset.y
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.33, random_state=42
    )

    model = MISSClassifier(
        mc_l0_min=0,
        mc_l0_max=3,
        max_coefficient=5,
        max_intercept=10,
        max_runtime=60,
    )
    model.fit(x_train, y_train)

    # Model should have learned coefficients
    assert model._model_info is not None

    # Predictions should have correct shape
    y_pred = model.predict(x_test)
    assert y_pred.shape[0] == x_test.shape[0]

    # Predict proba should have correct shape (n_samples, n_classes)
    y_proba = model.predict_proba(x_test)
    assert y_proba.shape == (x_test.shape[0], len(np.unique(y)))

    # Probabilities should sum to 1
    np.testing.assert_allclose(y_proba.sum(axis=1), 1.0, atol=1e-6)

    # Optimality gap should be a finite number
    gap = model.optimality_gap()
    assert np.isfinite(gap)


def test_risk_slim_classifier_binary():
    """RiskSLIMClassifier should work on binary classification."""
    from miss.models import RiskSLIMClassifier

    # Use first two classes of Iris for binary
    dataset = IrisDataset()
    x, y = dataset.x, dataset.y
    mask = y.iloc[:, 0] < 2
    x_binary = x[mask]
    y_binary = y[mask]
    y_binary.iloc[:, 0] = (y_binary.iloc[:, 0] == 1).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x_binary, y_binary, test_size=0.33, random_state=42
    )

    model = RiskSLIMClassifier(
        max_coefficient=5,
        max_intercept=10,
        max_runtime=60,
    )
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)
    assert y_pred.shape[0] == x_test.shape[0]
    assert set(y_pred).issubset({0, 1})
```

**Step 2: Run integration test**

Run: `uv run pytest miss/tests/test_integration.py -v --timeout=120`
Expected: PASS (may take up to 60s per test due to solver runtime)

**Step 3: Commit**

```bash
git add miss/tests/test_integration.py
git commit -m "test: add end-to-end integration tests for MISSClassifier and RiskSLIMClassifier"
```

---

### Task 12: Update miss_example.py and clean up

**Files:**
- Modify: `miss/miss_example.py` — update imports
- Modify: `miss/train.py` — update imports
- Modify: `miss/feature_selection.py` — update imports if needed
- Modify: `miss/model_param_grids.py` — update imports if needed

**Step 1: Update miss_example.py imports**

Check and update any `riskslim.*` or `cplex.*` imports in these files to use `miss.*` relative imports.

**Step 2: Run example**

Run: `cd miss && uv run python miss_example.py`
Expected: Trains on Iris, prints scoring table

**Step 3: Run full test suite**

Run: `uv run pytest miss/tests/ -v`
Expected: All tests PASS

**Step 4: Commit**

```bash
git add miss/
git commit -m "feat: update example and utility scripts to use miss package imports"
```

---

### Task 13: Final cleanup

**Step 1: Update CLAUDE.md**

Update the architecture section to reflect the new single-package structure and PySCIPOpt dependency.

**Step 2: Update README.md**

- Replace CPLEX installation instructions with `uv sync`
- Update the usage example if imports changed
- Note that SCIP is open-source

**Step 3: Run full test suite one final time**

Run: `uv run pytest miss/tests/ -v`
Expected: All PASS

**Step 4: Commit**

```bash
git add CLAUDE.md README.md
git commit -m "docs: update CLAUDE.md and README.md for standalone miss package with PySCIPOpt"
```
