"""Tests for the TabPFN extra credit: the wrapper against a fake model, and the real model when installed."""
import importlib.util
import sys
import types
import unittest

import numpy as np


class FakeTabPFN:
    """Stands in for the tabpfn package, recording how it was called."""
    calls = []

    def __init__(self, version="default"):
        self.version = version

    @classmethod
    def create_default_for_version(cls, version):
        return cls(version)

    def fit(self, x, y):
        FakeTabPFN.calls.append(("fit", x.shape, y.shape, float(x[0, 0])))
        self.mean = float(np.mean(y))
        return self

    def predict(self, x):
        FakeTabPFN.calls.append(("predict", x.shape))
        return np.full(len(x), self.mean)


class TabPFNWrapperTests(unittest.TestCase):
    def setUp(self):
        FakeTabPFN.calls = []
        fake = types.ModuleType("tabpfn")
        fake.TabPFNRegressor = FakeTabPFN
        constants = types.ModuleType("tabpfn.constants")
        constants.ModelVersion = types.SimpleNamespace(V2="v2")
        saved = {name: sys.modules.get(name) for name in ("tabpfn", "tabpfn.constants")}
        sys.modules["tabpfn"], sys.modules["tabpfn.constants"] = fake, constants
        self.addCleanup(lambda: [sys.modules.__setitem__(n, m) if m else sys.modules.pop(n, None) for n, m in saved.items()])

    def test_one_fit_one_predict_on_raw_features(self):
        from goodput.models.tabpfn_model import predict_tabpfn
        x_train, x_test = np.array([[1000.0, 2.0], [5.0, 3.0], [7.0, 4.0]]), np.zeros((4, 2))
        predicted = predict_tabpfn(x_train, np.array([1.0, 2.0, 3.0]), x_test)
        self.assertEqual(predicted.tolist(), [2.0] * 4)
        self.assertEqual(FakeTabPFN.calls, [("fit", (3, 2), (3,), 1000.0), ("predict", (4, 2))])  # raw values, whole test set in one call

    def test_works_inside_the_training_pipeline(self):
        from goodput.models.tabpfn_model import predict_tabpfn
        from goodput.models import training
        from support.helpers import synthetic_table
        train, validation, test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        report, table = training.train_and_score(train, validation, test, use_grid=False, extra_models={"tabpfn": predict_tabpfn})
        self.assertIn("tabpfn", report["models"])
        self.assertIn("pred_tabpfn", table.columns)


@unittest.skipUnless(importlib.util.find_spec("tabpfn"), "tabpfn is not installed (last line of requirements.txt)")
class RealTabPFNTests(unittest.TestCase):
    def test_predicts_one_value_per_row(self):
        from goodput.models.tabpfn_model import predict_tabpfn
        rng = np.random.default_rng(0)
        x = rng.random((60, 3))
        predicted = predict_tabpfn(x, x[:, 0] * 2, x[:10])
        self.assertEqual(predicted.shape, (10,))


if __name__ == "__main__":
    unittest.main()
