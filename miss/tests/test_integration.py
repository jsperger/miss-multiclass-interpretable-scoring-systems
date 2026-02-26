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
    assert model._model is not None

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
