import numpy as np
import pytest

import miss.loss_functions.log_loss as normal
import miss.loss_functions.log_loss_weighted as weighted
from miss.setup_functions import _setup_training_weights

np.random.seed(seed=0)

# initialize data matrix X and label vector Y
n_rows = 10000  # reduced from 1000000 for test speed
n_cols = 20
rho_ub = 100
rho_lb = -100


# helper functions
def generate_binary_data(n_rows=10000, n_cols=20):
    X = np.random.randint(low=0, high=2, size=(n_rows, n_cols))
    Y = np.random.randint(low=0, high=2, size=(n_rows, 1))
    pos_ind = Y == 1
    Y[~pos_ind] = -1
    return X, Y


def generate_integer_model(n_cols=20, rho_ub=100, rho_lb=-100, sparse_pct=0.5):
    rho = np.random.randint(low=rho_lb, high=rho_ub, size=n_cols)
    rho = np.require(rho, dtype=np.float64, requirements=['C'])
    nnz_count = int(sparse_pct * np.floor(n_cols / 2))
    set_to_zero = np.random.choice(range(0, n_cols), size=nnz_count, replace=False)
    rho[set_to_zero] = 0.0
    return rho


# generate data
X, Y = generate_binary_data(n_rows, n_cols)
Z = X * Y
Z = np.require(Z, requirements=['C'], dtype=np.float64)
rho = generate_integer_model(n_cols, rho_ub, rho_lb)
L0_reg_ind = np.ones(n_cols, dtype='bool')
L0_reg_ind[0] = False
Z_min = np.min(Z, axis=0)
Z_max = np.max(Z, axis=0)

# setup weights
weights = _setup_training_weights(Y, w_pos=1.0, w_neg=1.0, w_total_target=2.0)

# python implementations need to be 'C' aligned
Z_py = np.require(Z, requirements=['C'])
rho_py = np.require(rho, requirements=['C'])
scores_py = Z_py.dot(rho_py)


class TestNormalLogLoss:
    """Tests for the pure-Python log_loss module."""

    def test_log_loss_value(self):
        value = normal.log_loss_value(Z_py, rho_py)
        assert np.isfinite(value)
        assert value >= 0.0

    def test_log_loss_value_and_slope(self):
        loss_value, slope = normal.log_loss_value_and_slope(Z_py, rho_py)
        assert np.isfinite(loss_value)
        assert loss_value >= 0.0
        assert len(slope) == n_cols

    def test_log_loss_value_matches_cut_value(self):
        value = normal.log_loss_value(Z_py, rho_py)
        cut_value, _ = normal.log_loss_value_and_slope(Z_py, rho_py)
        assert np.isclose(value, cut_value)


class TestWeightedLogLoss:
    """Tests for the weighted log_loss module."""

    def test_weighted_value(self):
        value = weighted.log_loss_value(Z_py, weights, np.sum(weights), rho_py)
        assert np.isfinite(value)
        assert value >= 0.0

    def test_weighted_cut(self):
        value, slope = weighted.log_loss_value_and_slope(Z_py, weights, np.sum(weights), rho_py)
        assert np.isfinite(value)
        assert value >= 0.0
        assert len(slope) == n_cols

    def test_weighted_value_matches_cut_value(self):
        value = weighted.log_loss_value(Z_py, weights, np.sum(weights), rho_py)
        cut_value, _ = weighted.log_loss_value_and_slope(Z_py, weights, np.sum(weights), rho_py)
        assert np.isclose(value, cut_value)

    def test_weighted_scores(self):
        value = weighted.log_loss_value(Z_py, weights, np.sum(weights), rho_py)
        value_from_scores = weighted.log_loss_value_from_scores(weights, np.sum(weights), scores_py)
        assert np.isclose(value, value_from_scores)


class TestWeightedMatchesNormalWhenUniform:
    """When w_pos = w_neg = 1.0, weighted loss should match normal loss."""

    def test_value_matches(self):
        uniform_weights = _setup_training_weights(Y, w_pos=1.0, w_neg=1.0, w_total_target=2.0)
        if not all(uniform_weights == 1.0):
            pytest.skip("Weights are not uniform; cannot compare to normal loss")
        normal_value = normal.log_loss_value(Z_py, rho_py)
        weighted_value = weighted.log_loss_value(Z_py, uniform_weights, np.sum(uniform_weights), rho_py)
        assert np.isclose(normal_value, weighted_value)

    def test_value_from_scores_matches(self):
        uniform_weights = _setup_training_weights(Y, w_pos=1.0, w_neg=1.0, w_total_target=2.0)
        if not all(uniform_weights == 1.0):
            pytest.skip("Weights are not uniform; cannot compare to normal loss")
        normal_value = normal.log_loss_value(Z_py, rho_py)
        weighted_value_from_scores = weighted.log_loss_value_from_scores(
            uniform_weights, np.sum(uniform_weights), scores_py
        )
        assert np.isclose(normal_value, weighted_value_from_scores)

    def test_cut_matches(self):
        uniform_weights = _setup_training_weights(Y, w_pos=1.0, w_neg=1.0, w_total_target=2.0)
        if not all(uniform_weights == 1.0):
            pytest.skip("Weights are not uniform; cannot compare to normal loss")
        normal_cut = normal.log_loss_value_and_slope(Z_py, rho_py)
        weighted_cut = weighted.log_loss_value_and_slope(
            Z_py, uniform_weights, np.sum(uniform_weights), rho_py
        )
        assert np.isclose(normal_cut[0], weighted_cut[0])
        assert all(np.isclose(normal_cut[1], weighted_cut[1]))


class TestWeightedWithNonUniformWeights:
    """Tests with w_pos != w_neg."""

    def test_nonuniform_value_consistency(self):
        np.random.seed(42)
        w_pos = 0.5 + np.random.rand()
        w_neg = 1.0
        nonuniform_weights = _setup_training_weights(Y, w_pos=w_pos, w_neg=w_neg, w_total_target=2.0)
        value = weighted.log_loss_value(Z_py, nonuniform_weights, np.sum(nonuniform_weights), rho_py)
        cut_value, _ = weighted.log_loss_value_and_slope(
            Z_py, nonuniform_weights, np.sum(nonuniform_weights), rho_py
        )
        assert np.isclose(value, cut_value)

    def test_nonuniform_value_from_scores(self):
        np.random.seed(42)
        w_pos = 0.5 + np.random.rand()
        w_neg = 1.0
        nonuniform_weights = _setup_training_weights(Y, w_pos=w_pos, w_neg=w_neg, w_total_target=2.0)
        value = weighted.log_loss_value(Z_py, nonuniform_weights, np.sum(nonuniform_weights), rho_py)
        value_from_scores = weighted.log_loss_value_from_scores(
            nonuniform_weights, np.sum(nonuniform_weights), scores_py
        )
        assert np.isclose(value, value_from_scores)
