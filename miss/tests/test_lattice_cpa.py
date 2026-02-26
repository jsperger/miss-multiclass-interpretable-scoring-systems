import numpy as np
import pytest
from pyscipopt import Heur, SCIP_RESULT


def test_loss_conshdlr_is_conshdlr_subclass():
    from pyscipopt import Conshdlr
    from miss.lattice_cpa import LossConshdlr
    assert issubclass(LossConshdlr, Conshdlr)


def test_loss_conshdlr_conslock_is_noop():
    from miss.lattice_cpa import LossConshdlr
    handler = LossConshdlr()
    handler.conslock(None, None, 0, 0)


def test_polish_and_round_heur_is_heur_subclass():
    from miss.lattice_cpa import PolishAndRoundHeur
    assert issubclass(PolishAndRoundHeur, Heur)


def test_is_integer():
    from miss.lattice_cpa import is_integer
    assert is_integer(np.array([1.0, 2.0, -3.0]))
    assert not is_integer(np.array([1.5, 2.0, -3.0]))


def test_cast_to_integer():
    from miss.lattice_cpa import cast_to_integer
    # np.int_ truncates toward zero, so -2.9999 becomes -2, and 1.0001 becomes 1
    result = cast_to_integer(np.array([1.0001, -2.9999, 0.0]))
    np.testing.assert_array_equal(result, np.array([1.0, -2.0, 0.0]))
    # Exact floats should pass through unchanged
    result2 = cast_to_integer(np.array([3.0, -5.0, 0.0]))
    np.testing.assert_array_equal(result2, np.array([3.0, -5.0, 0.0]))


def test_run_lattice_cpa_import():
    from miss.lattice_cpa import run_lattice_cpa, setup_lattice_cpa, finish_lattice_cpa


def test_is_integer_with_exact_integers():
    from miss.lattice_cpa import is_integer
    assert is_integer(np.array([0.0, 1.0, -5.0, 10.0]))


def test_is_integer_with_near_integers():
    from miss.lattice_cpa import is_integer
    # These are not exact integers
    assert not is_integer(np.array([1.0000001, 2.0, -3.0]))


def test_cast_to_integer_preserves_dtype():
    from miss.lattice_cpa import cast_to_integer
    x = np.array([1.5, 2.7, -3.2], dtype=np.float64)
    result = cast_to_integer(x)
    assert result.dtype == np.float64


def test_default_bounds():
    from miss.lattice_cpa import DEFAULT_BOUNDS
    assert DEFAULT_BOUNDS['objval_min'] == 0.0
    assert DEFAULT_BOUNDS['objval_max'] == float('inf')
    assert DEFAULT_BOUNDS['loss_min'] == 0.0
    assert DEFAULT_BOUNDS['loss_max'] == float('inf')
    assert DEFAULT_BOUNDS['L0_min'] == 0
    assert DEFAULT_BOUNDS['L0_max'] == float('inf')
