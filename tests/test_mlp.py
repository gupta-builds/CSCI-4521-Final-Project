"""Tests for goodput.mlp: architecture, forward pass against a NumPy reference, seeding, training and early stopping."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch import nn

import config
from goodput import mlp
from goodput.metrics import mean_absolute_error, mean_baseline
from goodput.ridge import RidgeRegression


def nonlinear_data(n, seed):
    """Target with an absolute value and an interaction: a linear model cannot fit it."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4))
    y = np.abs(x[:, 0]) + x[:, 1] * x[:, 2]
    return x, y


class ArchitectureTests(unittest.TestCase):
    def test_built_from_nn_linear_only(self):
        model = mlp.FeedForward(10, (16, 8))
        kinds = {type(m) for m in model.modules()}
        self.assertEqual(kinds, {mlp.FeedForward, nn.ModuleList, nn.Linear})
        linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
        self.assertEqual([(l.in_features, l.out_features) for l in linears], [(10, 16), (16, 8), (8, 1)])

    def test_forward_matches_numpy_reference(self):
        model = mlp.FeedForward(5, (7, 3))
        x = np.random.default_rng(0).normal(size=(11, 5)).astype(np.float32)
        h = x
        for layer in model.hidden:
            h = np.maximum(h @ layer.weight.detach().numpy().T + layer.bias.detach().numpy(), 0.0)  # Linear then ReLU
        expected = (h @ model.output.weight.detach().numpy().T + model.output.bias.detach().numpy())[:, 0]
        np.testing.assert_allclose(mlp.predict_network(model, x), expected, rtol=1e-5, atol=1e-5)

    def test_output_is_one_value_per_row(self):
        out = mlp.FeedForward(3)(torch.zeros(9, 3))
        self.assertEqual(tuple(out.shape), (9,))

    def test_default_hidden_sizes_come_from_config(self):
        linears = [m for m in mlp.FeedForward(6).modules() if isinstance(m, nn.Linear)]
        self.assertEqual([l.out_features for l in linears], [*config.HIDDEN_SIZES, 1])


class DatasetTests(unittest.TestCase):
    def test_dataset_has_len_and_getitem_with_float32_tensors(self):
        x, y = nonlinear_data(10, 0)
        data = mlp.WindowData(x, y)
        self.assertIsInstance(data, torch.utils.data.Dataset)
        self.assertEqual(len(data), 10)
        features, target = data[3]
        self.assertEqual((features.dtype, target.dtype), (torch.float32, torch.float32))
        np.testing.assert_allclose(features.numpy(), x[3], rtol=1e-6)
        self.assertAlmostEqual(float(target), y[3], places=5)

    def test_dataloader_gives_every_window_once_per_epoch_in_a_shuffled_order(self):
        x, y = nonlinear_data(50, 1)
        loader = torch.utils.data.DataLoader(mlp.WindowData(x, y), batch_size=16, shuffle=True)
        sizes, seen = [], []
        for features, target in loader:
            sizes.append(len(target))
            seen.extend(target.tolist())
        self.assertEqual(sizes, [16, 16, 16, 2])  # the short last batch is kept
        self.assertEqual(sorted(seen), sorted(np.float32(y).tolist()))
        self.assertNotEqual(seen, np.float32(y).tolist())  # shuffled, not in the original order


class SeedTests(unittest.TestCase):
    def test_same_seed_same_weights_and_different_seed_differs(self):
        a, b, c = mlp.FeedForward(4, seed=1), mlp.FeedForward(4, seed=1), mlp.FeedForward(4, seed=2)
        self.assertTrue(torch.equal(a.hidden[0].weight, b.hidden[0].weight))
        self.assertFalse(torch.equal(a.hidden[0].weight, c.hidden[0].weight))

    def test_weights_do_not_depend_on_earlier_use_of_the_generator(self):
        first = mlp.FeedForward(4, seed=3)
        torch.rand(100)  # unrelated draws, then another network, then the same seed again
        mlp.FeedForward(4, seed=8)
        second = mlp.FeedForward(4, seed=3)
        for a, b in zip(first.state_dict().values(), second.state_dict().values()):
            self.assertTrue(torch.equal(a, b))


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.x_train, self.y_train = nonlinear_data(600, 1)
        self.x_val, self.y_val = nonlinear_data(200, 2)
        self.x_test, self.y_test = nonlinear_data(400, 3)

    def fit(self, **kwargs):
        model = mlp.FeedForward(4, (32, 16))
        history = mlp.train_network(model, self.x_train, self.y_train, self.x_val, self.y_val, learning_rate=0.01, batch_size=32, **kwargs)
        return model, history

    def test_learns_a_nonlinear_target_and_beats_both_references(self):
        model, history = self.fit()
        network = mean_absolute_error(self.y_test, mlp.predict_network(model, self.x_test))
        baseline = mean_absolute_error(self.y_test, mean_baseline(self.y_train, len(self.y_test)))
        ridge = mean_absolute_error(self.y_test, RidgeRegression(0.0).fit(self.x_train, self.y_train).predict(self.x_test))
        self.assertLess(network, 0.5 * baseline)
        self.assertLess(network, 0.8 * ridge)  # a linear model cannot capture the interaction
        self.assertLess(history.train_loss[-1], history.train_loss[0])

    def test_max_epochs_is_respected(self):
        _, history = self.fit(max_epochs=3)
        self.assertEqual(history.epochs_run, 3)
        self.assertEqual((len(history.train_loss), len(history.validation_loss)), (3, 3))

    def test_early_stopping_stops_patience_epochs_after_the_best(self):
        rng = np.random.default_rng(4)
        x_noise, y_noise = rng.normal(size=(60, 4)), rng.normal(size=60)  # nothing to learn: validation loss soon stops improving
        x_val_noise, y_val_noise = rng.normal(size=(60, 4)), rng.normal(size=60)
        model = mlp.FeedForward(4, (64, 64))
        history = mlp.train_network(model, x_noise, y_noise, x_val_noise, y_val_noise, learning_rate=0.01, batch_size=16, max_epochs=100, patience=5)
        self.assertLess(history.epochs_run, 100)
        self.assertEqual(history.epochs_run - history.best_epoch, 5)

    def test_best_weights_are_restored(self):
        rng = np.random.default_rng(5)
        x, y = rng.normal(size=(60, 4)), rng.normal(size=60)
        xv, yv = rng.normal(size=(60, 4)), rng.normal(size=60)
        model = mlp.FeedForward(4, (64, 64))
        history = mlp.train_network(model, x, y, xv, yv, learning_rate=0.01, batch_size=16, patience=3)
        restored = float(np.mean((mlp.predict_network(model, xv) - yv) ** 2))
        self.assertAlmostEqual(restored, history.validation_loss[history.best_epoch - 1], places=5)
        self.assertEqual(history.validation_loss[history.best_epoch - 1], min(history.validation_loss))

    def test_best_weights_go_to_a_file_and_come_back_from_it(self):
        rng = np.random.default_rng(6)
        x, y, xv, yv = rng.normal(size=(60, 4)), rng.normal(size=60), rng.normal(size=(60, 4)), rng.normal(size=60)
        model = mlp.FeedForward(4, (32, 32))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "best.pt"  # the folder does not exist yet
            history = mlp.train_network(model, x, y, xv, yv, learning_rate=0.01, batch_size=16, patience=3, path=path)
            self.assertTrue(path.exists())
            saved = torch.load(path)
            self.assertEqual(list(saved), list(model.state_dict()))
            for name, value in model.state_dict().items():
                self.assertTrue(torch.equal(saved[name], value))  # the model holds exactly what the file holds
        self.assertGreater(history.epochs_run, history.best_epoch)  # training went on past the best epoch, so the restore did something
        restored = float(np.mean((mlp.predict_network(model, xv) - yv) ** 2))
        self.assertAlmostEqual(restored, min(history.validation_loss), places=5)

    def test_two_runs_with_one_seed_use_different_files_that_are_cleaned_up(self):
        self.assertEqual(mlp.CHECKPOINT_DIR, config.RESULTS_DIR / "checkpoints")
        names, real = [], tempfile.mkstemp

        def spy(*args, **kwargs):
            handle, name = real(*args, **kwargs)
            names.append(Path(name))
            return handle, name
        with mock.patch("tempfile.mkstemp", side_effect=spy):
            self.fit(max_epochs=1, seed=4521)
            self.fit(max_epochs=1, seed=4521)
        self.assertEqual(len(set(names)), 2)
        for name in names:
            self.assertEqual(name.parent, mlp.CHECKPOINT_DIR)
            self.assertTrue(name.name.startswith("best_seed4521_"))
            self.assertFalse(name.exists())  # removed once the weights are back in the model

    def test_the_file_is_removed_when_training_fails(self):
        names, real = [], tempfile.mkstemp

        def spy(*args, **kwargs):
            handle, name = real(*args, **kwargs)
            names.append(Path(name))
            return handle, name
        model = mlp.FeedForward(4, (8,))
        with mock.patch("tempfile.mkstemp", side_effect=spy), self.assertRaises(RuntimeError):
            mlp.train_network(model, np.zeros((10, 3)), np.zeros(10), np.zeros((5, 3)), np.zeros(5), max_epochs=1)  # 3 features, not 4
        self.assertEqual(len(names), 1)
        self.assertFalse(names[0].exists())

    def test_default_file_is_ignored_by_git(self):
        try:
            ignored = subprocess.run(["git", "check-ignore", "-q", "results/checkpoints/best_seed4521_x.pt"], cwd=config.PROJECT_DIR)
        except FileNotFoundError:
            self.skipTest("git is not installed")
        if ignored.returncode == 128:  # git's code for an error such as "not a git repository"
            self.skipTest("this folder is not a git repository")
        self.assertEqual(ignored.returncode, 0)

    def test_training_is_reproducible(self):
        first, _ = self.fit(max_epochs=5)
        second, _ = self.fit(max_epochs=5)
        np.testing.assert_array_equal(mlp.predict_network(first, self.x_test), mlp.predict_network(second, self.x_test))

    def train_one(self, seed, **kwargs):
        """a network built and trained with one seed, returned with its predictions"""
        model = mlp.FeedForward(4, (16, 8), seed=seed)
        mlp.train_network(model, self.x_train, self.y_train, self.x_val, self.y_val, learning_rate=0.01, batch_size=32, max_epochs=4, seed=seed, **kwargs)
        return model, mlp.predict_network(model, self.x_test)

    def test_same_seed_gives_the_same_trained_weights(self):
        a, _ = self.train_one(4521)
        b, _ = self.train_one(4521)
        for x, y in zip(a.state_dict().values(), b.state_dict().values()):
            self.assertTrue(torch.equal(x, y))
        c, _ = self.train_one(4522)
        self.assertFalse(torch.equal(a.hidden[0].weight, c.hidden[0].weight))

    def test_two_models_in_one_process_do_not_disturb_each_other(self):
        _, alone = self.train_one(4521)  # the reference: seed 4521 trained with nothing else going on
        _, other_first = self.train_one(4522)  # train a different model first ...
        _, after = self.train_one(4521)  # ... then seed 4521 again
        np.testing.assert_array_equal(after, alone)
        model_a = mlp.FeedForward(4, (16, 8), seed=4521)  # interleaved: build A, build and train B, then train A
        model_b = mlp.FeedForward(4, (16, 8), seed=4522)
        mlp.train_network(model_b, self.x_train, self.y_train, self.x_val, self.y_val, learning_rate=0.01, batch_size=32, max_epochs=4, seed=4522)
        torch.rand(50)  # and some unrelated use of the generator in between
        mlp.train_network(model_a, self.x_train, self.y_train, self.x_val, self.y_val, learning_rate=0.01, batch_size=32, max_epochs=4, seed=4521)
        np.testing.assert_array_equal(mlp.predict_network(model_a, self.x_test), alone)
        np.testing.assert_array_equal(mlp.predict_network(model_b, self.x_test), other_first)

    def test_defaults_match_the_decisions_table(self):
        self.assertEqual((config.PATIENCE, config.MAX_EPOCHS), (5, 100))

    def test_predict_returns_float64_numpy(self):
        model, _ = self.fit(max_epochs=1)
        out = mlp.predict_network(model, self.x_test)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual((out.dtype, out.shape), (np.float64, (400,)))


if __name__ == "__main__":
    unittest.main()
