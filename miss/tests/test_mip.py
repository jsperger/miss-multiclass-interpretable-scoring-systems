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
    coef_set = _make_coef_set(P=5)
    settings = {"C_0": 1e-6, "L0_min": 0, "L0_max": 5}
    model, indices = create_risk_slim(coef_set, settings)
    assert "rho" in indices
    assert "alpha" in indices
    assert "loss" in indices
    assert len(indices["rho"]) == 5
    # alpha should not include Intercept (dropped)
    assert len(indices["alpha"]) == 4


def test_create_risk_slim_variable_count():
    coef_set = _make_coef_set(P=3)
    settings = {"C_0": 1e-6, "L0_min": 0, "L0_max": 3}
    model, indices = create_risk_slim(coef_set, settings)
    # At minimum: 1 loss + 3 rho + 2 alpha (intercept dropped) = 6 vars
    # Plus auxiliary variables (objval, L0_norm)
    assert model.getNVars() >= 6


def test_create_risk_slim_multiclass():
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
    # beta should not include Intercept feature (dropped)
    assert len(indices["beta"]) == F - 1


def test_set_scip_parameters():
    from miss.mip import set_scip_parameters
    from pyscipopt import Model

    model = Model("test")
    params = {
        "randomseed": 42,
        "mipgap": 0.01,
        "absmipgap": 0.001,
        "integrality_tolerance": 1e-6,
        "sollimit": 50,
        "emphasis": "default",
    }
    set_scip_parameters(model, params)
    # Should not raise


def test_add_mip_starts():
    from miss.mip import create_risk_slim, add_mip_starts
    from miss.solution_pool import SolutionPool

    coef_set = _make_coef_set(P=3)
    settings = {"C_0": 1e-6, "L0_min": 0, "L0_max": 3}
    model, indices = create_risk_slim(coef_set, settings)
    pool = SolutionPool(3)
    pool = pool.add(objvals=np.array([0.5]), solutions=np.array([[1, 0, -1]]))
    add_mip_starts(model, indices, pool)
    # Should not raise


def test_create_risk_slim_indices_contain_variable_objects():
    """Verify that indices contain PySCIPOpt Variable objects, not integers."""
    from pyscipopt.scip import Variable

    coef_set = _make_coef_set(P=3)
    settings = {"C_0": 1e-6, "L0_min": 0, "L0_max": 3}
    model, indices = create_risk_slim(coef_set, settings)

    # All variable lists should contain Variable objects
    for var in indices["rho"]:
        assert isinstance(var, Variable)
    for var in indices["alpha"]:
        assert isinstance(var, Variable)
    for var in indices["loss"]:
        assert isinstance(var, Variable)


def test_convert_to_risk_slim_solution():
    from miss.mip import create_risk_slim, convert_to_risk_slim_solution

    coef_set = _make_coef_set(P=3)
    settings = {"C_0": 1e-6, "L0_min": 0, "L0_max": 3}
    model, indices = create_risk_slim(coef_set, settings)

    rho = np.array([1, 0, -2])
    vals, objval = convert_to_risk_slim_solution(rho, indices, objval=0.5)

    # vals should be list of (Variable, float) tuples
    assert isinstance(vals, list)
    assert all(isinstance(v, tuple) and len(v) == 2 for v in vals)
    assert objval == 0.5
