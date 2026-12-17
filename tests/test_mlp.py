"""Tests for goodput.mlp: architecture, forward pass against a NumPy reference, seeding, training and early stopping."""
import unittest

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


class SeedTests(unittest.TestCase):
    def test_same_seed_same_weights_and_different_seed_differs(self):
        a, b, c = mlp.FeedForward(4, seed=1), mlp.FeedForward(4, seed=1), mlp.FeedForward(4, seed=2)
        self.assertTrue(torch.equal(a.hidden[0].weight, b.hidden[0].weight))
        self.assertFalse(torch.equal(a.hidden[0].weight, c.hidden[0].weight))

    def test_building_a_network_leaves_the_global_generator_alone(self):
        torch.manual_seed(123)
        expected = torch.rand(3)
        torch.manual_seed(123)
        mlp.FeedForward(4, seed=9)
        self.assertTrue(torch.equal(torch.rand(3), expected))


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

    def test_training_is_reproducible(self):
        first, _ = self.fit(max_epochs=5)
        second, _ = self.fit(max_epochs=5)
        np.testing.assert_array_equal(mlp.predict_network(first, self.x_test), mlp.predict_network(second, self.x_test))

    def test_training_leaves_global_generator_alone(self):
        torch.manual_seed(7)
        expected = torch.rand(2)
        torch.manual_seed(7)
        self.fit(max_epochs=2)
        self.assertTrue(torch.equal(torch.rand(2), expected))

    def test_defaults_match_the_decisions_table(self):
        self.assertEqual((config.PATIENCE, config.MAX_EPOCHS), (5, 100))

    def test_predict_returns_float64_numpy(self):
        model, _ = self.fit(max_epochs=1)
        out = mlp.predict_network(model, self.x_test)
        self.assertIsInstance(out, np.ndarray)
        self.assertEqual((out.dtype, out.shape), (np.float64, (400,)))


if __name__ == "__main__":
    unittest.main()
