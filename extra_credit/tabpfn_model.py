"""Extra credit: TabPFN (Hollmann et al., a pre-trained transformer for small tables) predicting goodput with no tuning on our data."""
from __future__ import annotations

import numpy as np

MAX_CPU_TRAIN_ROWS = 1000  # TabPFN v2 limit on CPU (README of PriorLabs/TabPFN); the newer default allows 5,000


def predict_tabpfn(train_features: np.ndarray, train_goodput: np.ndarray, test_features: np.ndarray, version: str = "v2") -> np.ndarray:
    """Fit TabPFN on the training windows and predict the whole test set in one call.
    Raw, unscaled features are passed on purpose: TabPFN does its own preprocessing. Zero-shot means no hyperparameter search."""
    from tabpfn import TabPFNRegressor  # imported here so that nothing outside extra_credit needs the package
    from tabpfn.constants import ModelVersion

    if version == "v2":
        model = TabPFNRegressor.create_default_for_version(ModelVersion.V2)  # Apache 2.0 weights, no license click-through
    else:
        model = TabPFNRegressor()  # the default newer model; its license needs a browser click-through or the TABPFN_TOKEN variable
    if len(train_features) > MAX_CPU_TRAIN_ROWS and version == "v2":
        print(f"warning: {len(train_features)} training rows is above the {MAX_CPU_TRAIN_ROWS} row CPU limit of TabPFN v2")
    model.fit(np.asarray(train_features, dtype=np.float64), np.asarray(train_goodput, dtype=np.float64))
    return np.asarray(model.predict(np.asarray(test_features, dtype=np.float64)), dtype=np.float64)  # one call for every test window
