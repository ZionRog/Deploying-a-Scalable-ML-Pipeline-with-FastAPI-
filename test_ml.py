import os

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from ml.data import process_data
from ml.model import compute_model_metrics, inference, train_model

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


@pytest.fixture(scope="module")
def data():
    """Load the census dataset for use across the tests."""
    project_path = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_path, "data", "census.csv")
    return pd.read_csv(data_path)


@pytest.fixture(scope="module")
def processed_train(data):
    """Return processed training arrays and the fitted encoders."""
    X, y, encoder, lb = process_data(
        data,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    return X, y, encoder, lb


def test_train_model_returns_random_forest(processed_train):
    """train_model should return a fitted RandomForestClassifier."""
    X, y, _, _ = processed_train
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    # A fitted estimator exposes the classes_ attribute.
    assert hasattr(model, "classes_")


def test_inference_returns_expected_shape_and_values(processed_train):
    """inference should return one binary prediction per input row."""
    X, y, _, _ = processed_train
    model = train_model(X, y)
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape[0] == X.shape[0]
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_model_metrics_known_values():
    """compute_model_metrics should return expected precision/recall/F1."""
    y = np.array([0, 1, 1, 0, 1])
    preds = np.array([0, 1, 0, 0, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    # Two true positives, zero false positives -> precision 1.0
    assert precision == pytest.approx(1.0)
    # Two of three positives recovered -> recall 2/3
    assert recall == pytest.approx(2 / 3)
    assert fbeta == pytest.approx(0.8)


def test_process_data_shapes_and_label_binarization(data):
    """process_data should align feature/label rows and binarize labels."""
    X, y, encoder, lb = process_data(
        data,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    assert X.shape[0] == y.shape[0] == data.shape[0]
    assert set(np.unique(y)).issubset({0, 1})
    assert encoder is not None and lb is not None
