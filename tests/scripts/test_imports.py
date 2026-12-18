"""Tests for the import rules of the course code."""
import ast
import sys
import unittest

import config


BANNED_OUTSIDE_EXTRA_CREDIT = {"tabpfn", "transformers", "torchvision", "sklearn"}
COURSE_ALLOWED = set(sys.stdlib_module_names) | {"numpy", "pandas", "matplotlib", "torch", "httpx", "config", "goodput"}
EXTRA_CREDIT_FILE = config.PROJECT_DIR / "goodput" / "models" / "tabpfn_model.py"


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


class ImportRuleTests(unittest.TestCase):
    def test_the_banned_packages_appear_only_in_the_extra_credit_module_and_tests(self):
        for path in python_files("."):
            relative = path.relative_to(config.PROJECT_DIR)
            if path == EXTRA_CREDIT_FILE or relative.parts[0] in ("tests", "data", "results"):
                continue
            self.assertFalse(imported_modules(path) & BANNED_OUTSIDE_EXTRA_CREDIT, f"{relative} imports a banned package")

    def test_course_code_imports_only_allowed_modules(self):
        for path in python_files("goodput", "scripts"):
            if path == EXTRA_CREDIT_FILE:
                continue
            unknown = imported_modules(path) - COURSE_ALLOWED
            self.assertFalse(unknown, f"{path.relative_to(config.PROJECT_DIR)} imports {sorted(unknown)}")

    def test_extra_credit_is_only_loaded_when_asked_for(self):
        source = (config.PROJECT_DIR / "scripts" / "train_models.py").read_text()
        self.assertIn("    if args.tabpfn:\n        from goodput.models.tabpfn_model", source)  # the import sits inside the branch
        self.assertNotIn("import tabpfn", (config.PROJECT_DIR / "goodput" / "models" / "training.py").read_text())

    def test_tabpfn_is_the_last_requirement(self):
        lines = [line for line in (config.PROJECT_DIR / "requirements.txt").read_text().splitlines() if line.strip() and not line.startswith("#")]
        self.assertTrue(lines[-1].startswith("tabpfn"))
        self.assertEqual(sum("tabpfn" in line for line in lines), 1)


if __name__ == "__main__":
    unittest.main()
