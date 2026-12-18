"""Tests for the TabPFN extra credit (with a fake module) and for the import rules of the course code."""
import ast
import importlib.util
import sys
import types
import unittest

import numpy as np

import config

BANNED_OUTSIDE_EXTRA_CREDIT = {"tabpfn", "transformers", "torchvision", "sklearn"}
COURSE_ALLOWED = set(sys.stdlib_module_names) | {"numpy", "pandas", "matplotlib", "torch", "httpx", "config", "goodput", "extra_credit"}


def imported_modules(path):
    """Top-level names imported by one Python file (relative imports are skipped)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def python_files(*folders):
    return sorted(p for folder in folders for p in (config.PROJECT_DIR / folder).rglob("*.py") if "__pycache__" not in p.parts)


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
        from extra_credit.tabpfn_model import predict_tabpfn
        x_train, x_test = np.array([[1000.0, 2.0], [5.0, 3.0], [7.0, 4.0]]), np.zeros((4, 2))
        predicted = predict_tabpfn(x_train, np.array([1.0, 2.0, 3.0]), x_test)
        self.assertEqual(predicted.tolist(), [2.0] * 4)
        self.assertEqual(FakeTabPFN.calls, [("fit", (3, 2), (3,), 1000.0), ("predict", (4, 2))])  # raw values, whole test set in one call

    def test_default_version_is_the_permissive_v2(self):
        from extra_credit import tabpfn_model
        seen = []
        FakeTabPFN.create_default_for_version = classmethod(lambda cls, v: seen.append(v) or cls(v))
        self.addCleanup(lambda: setattr(FakeTabPFN, "create_default_for_version", classmethod(lambda cls, v: cls(v))))
        tabpfn_model.predict_tabpfn(np.ones((2, 1)), np.ones(2), np.ones((1, 1)))
        self.assertEqual(seen, ["v2"])

    def test_works_inside_the_training_pipeline(self):
        from extra_credit.tabpfn_model import predict_tabpfn
        from goodput import training
        from test_evaluation_training import synthetic_table
        train, validation, test = synthetic_table("train", 1, 8), synthetic_table("validation", 2, 4), synthetic_table("test", 3, 4)
        report, table = training.train_and_score(train, validation, test, use_grid=False, extra_models={"tabpfn": predict_tabpfn})
        self.assertIn("tabpfn", report["models"])
        self.assertIn("pred_tabpfn", table.columns)


@unittest.skipUnless(importlib.util.find_spec("tabpfn"), "tabpfn is not installed (last line of requirements.txt)")
class RealTabPFNTests(unittest.TestCase):
    def test_predicts_one_value_per_row(self):
        from extra_credit.tabpfn_model import predict_tabpfn
        rng = np.random.default_rng(0)
        x = rng.random((60, 3))
        predicted = predict_tabpfn(x, x[:, 0] * 2, x[:10])
        self.assertEqual(predicted.shape, (10,))


class ImportRuleTests(unittest.TestCase):
    def test_the_banned_packages_appear_only_in_extra_credit_and_tests(self):
        for path in python_files(".", ):
            relative = path.relative_to(config.PROJECT_DIR)
            if relative.parts[0] in ("extra_credit", "tests", "data", "results"):
                continue
            self.assertFalse(imported_modules(path) & BANNED_OUTSIDE_EXTRA_CREDIT, f"{relative} imports a banned package")

    def test_course_code_imports_only_allowed_modules(self):
        for path in python_files("goodput", "scripts"):
            unknown = imported_modules(path) - COURSE_ALLOWED
            self.assertFalse(unknown, f"{path.relative_to(config.PROJECT_DIR)} imports {sorted(unknown)}")

    def test_the_checker_catches_a_banned_import(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.py"
            bad.write_text("import os\nfrom sklearn.linear_model import Ridge\ndef f():\n    import tabpfn\n")
            self.assertEqual(imported_modules(bad), {"os", "sklearn", "tabpfn"})

    def test_extra_credit_is_only_loaded_when_asked_for(self):
        source = (config.PROJECT_DIR / "scripts" / "train_models.py").read_text()
        self.assertIn("    if args.tabpfn:\n        from extra_credit", source)  # the import sits inside the branch
        self.assertNotIn("import tabpfn", (config.PROJECT_DIR / "goodput" / "training.py").read_text())

    def test_tabpfn_is_the_last_requirement(self):
        lines = [line for line in (config.PROJECT_DIR / "requirements.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
        self.assertTrue(lines[-1].startswith("tabpfn"))
        self.assertEqual(sum("tabpfn" in line for line in lines), 1)


if __name__ == "__main__":
    unittest.main()
