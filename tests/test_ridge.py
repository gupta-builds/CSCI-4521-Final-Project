"""Tests for ridge regression: penalty 0 must match numpy.linalg.lstsq, penalty > 0 independent references, and gradient descent the closed form."""
import unittest

import numpy as np
from sklearn.linear_model import Ridge  # reference implementation, used only inside this test

from goodput.ridge import RidgeRegression, fit_ridge_gd, select_penalty
from goodput.windows import Standardizer


def make_data(n=300, p=6, noise=0.1, seed=0):
    """Linear data with a known truth."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, p)) * rng.uniform(0.5, 4.0, size=p) + rng.normal(size=p) * 5
    true_coef = rng.normal(size=p)
    y = x @ true_coef + 3.0 + rng.normal(scale=noise, size=n)
    return x, y, true_coef


class PenaltyZeroTests(unittest.TestCase):
    def test_matches_lstsq(self):
        x, y, _ = make_data()
        model = RidgeRegression(penalty=0.0).fit(x, y)
        design = np.column_stack([np.ones(len(x)), x])  # intercept column
        reference, *_ = np.linalg.lstsq(design, y, rcond=None)
        np.testing.assert_allclose(model.intercept_, reference[0], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(model.coef_, reference[1:], rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(model.predict(x), design @ reference, rtol=1e-8, atol=1e-8)

    def test_recovers_noiseless_truth(self):
        x, y, true_coef = make_data(noise=0.0)
        model = RidgeRegression(0.0).fit(x, y)
        np.testing.assert_allclose(model.coef_, true_coef, atol=1e-8)
        self.assertAlmostEqual(model.intercept_, 3.0, places=8)

    def test_matches_lstsq_on_a_new_sample(self):
        x, y, _ = make_data(seed=1)
        x_new = make_data(seed=2)[0]
        model = RidgeRegression(0.0).fit(x, y)
        reference, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)
        np.testing.assert_allclose(model.predict(x_new), np.column_stack([np.ones(len(x_new)), x_new]) @ reference, rtol=1e-7, atol=1e-7)


class PenaltyPositiveTests(unittest.TestCase):
    def test_matches_stacked_lstsq_reference(self):
        x, y, _ = make_data(seed=3)
        penalty = 7.5
        model = RidgeRegression(penalty).fit(x, y)
        xc, yc = x - x.mean(axis=0), y - y.mean()
        stacked_x = np.vstack([xc, np.sqrt(penalty) * np.eye(x.shape[1])])  # ridge as least squares on augmented data
        stacked_y = np.concatenate([yc, np.zeros(x.shape[1])])
        reference, *_ = np.linalg.lstsq(stacked_x, stacked_y, rcond=None)
        np.testing.assert_allclose(model.coef_, reference, rtol=1e-8, atol=1e-8)

    def test_matches_sklearn_ridge(self):
        x, y, _ = make_data(seed=4)
        for penalty in (0.1, 1.0, 100.0):
            ours = RidgeRegression(penalty).fit(x, y)
            theirs = Ridge(alpha=penalty).fit(x, y)  # same objective, intercept not penalised
            np.testing.assert_allclose(ours.coef_, theirs.coef_, rtol=1e-7, atol=1e-9)
            np.testing.assert_allclose(ours.intercept_, theirs.intercept_, rtol=1e-7, atol=1e-7)

    def test_larger_penalty_shrinks_coefficients(self):
        x, y, _ = make_data(seed=5)
        norms = [np.linalg.norm(RidgeRegression(p).fit(x, y).coef_) for p in (0.0, 1.0, 10.0, 1000.0)]
        self.assertTrue(all(a > b for a, b in zip(norms, norms[1:])))

    def test_huge_penalty_predicts_the_training_mean(self):
        x, y, _ = make_data(seed=6)
        model = RidgeRegression(1e12).fit(x, y)
        np.testing.assert_allclose(model.predict(x), y.mean(), atol=1e-4)

    def test_shifting_targets_only_moves_the_intercept(self):
        x, y, _ = make_data(seed=7)
        a, b = RidgeRegression(2.0).fit(x, y), RidgeRegression(2.0).fit(x, y + 100.0)
        np.testing.assert_allclose(a.coef_, b.coef_, atol=1e-10)
        self.assertAlmostEqual(b.intercept_ - a.intercept_, 100.0, places=8)

    def test_fixes_collinear_features(self):
        x, y, _ = make_data(seed=8)
        x = np.column_stack([x, x[:, 0]])  # an exact copy makes the unpenalised problem singular
        model = RidgeRegression(1.0).fit(x, y)
        self.assertTrue(np.all(np.isfinite(model.coef_)))
        np.testing.assert_allclose(model.coef_[0], model.coef_[-1])  # ridge splits the weight equally


class GradientDescentTests(unittest.TestCase):
    """gradient descent against the closed form on features standardized with the training rows"""
    TOLERANCE = 1e-6  # the two solutions must agree within this on every coefficient, the intercept and every prediction

    def closed_form(self, x, y, penalty):
        """the closed-form model on features standardized with the training rows, and a predict function for raw features"""
        scaler = Standardizer().fit(x)
        model = RidgeRegression(penalty).fit(scaler.transform(x), y)
        return model, lambda raw: model.predict(scaler.transform(raw))

    def test_agrees_with_the_closed_form_on_a_small_case(self):
        x, y, _ = make_data(n=120, p=4, noise=0.5, seed=10)
        x_new = make_data(n=50, p=4, seed=11)[0] * 1.5 + 2.0  # new rows on a different scale: only training statistics may be used
        for penalty in (0.0, 0.5, 5.0, 100.0):
            gd = fit_ridge_gd(x, y, penalty)
            closed, closed_predict = self.closed_form(x, y, penalty)
            scaler = Standardizer().fit(x)
            np.testing.assert_allclose(gd.coef_ * scaler.std, closed.coef_, atol=self.TOLERANCE)  # coefficients on the standardized scale
            np.testing.assert_allclose(gd.predict(x), closed_predict(x), atol=self.TOLERANCE)
            np.testing.assert_allclose(gd.predict(x_new), closed_predict(x_new), atol=self.TOLERANCE)
            self.assertAlmostEqual(gd.intercept_, float(closed.intercept_ - scaler.mean @ (closed.coef_ / scaler.std)), delta=self.TOLERANCE)

    def test_agrees_with_the_closed_form_on_correlated_features(self):
        x, y, _ = make_data(n=150, p=5, seed=12)
        x = np.column_stack([x, x[:, 0] + 0.05 * np.random.default_rng(0).normal(size=len(x))])  # a nearly repeated column
        gd = fit_ridge_gd(x, y, 1.0)
        _, closed_predict = self.closed_form(x, y, 1.0)
        np.testing.assert_allclose(gd.predict(x), closed_predict(x), atol=self.TOLERANCE)
        self.assertLess(gd.steps_, 100000)  # it stopped on the gradient rule, not on the step limit

    def test_step_size_is_one_over_the_largest_hessian_eigenvalue(self):
        x, y, _ = make_data(n=80, p=3, seed=13)
        z = (x - x.mean(axis=0)) / x.std(axis=0)
        hessian = 2 * (z.T @ z + 3.0 * np.eye(3))  # second derivative of rss + penalty * |w|^2
        self.assertAlmostEqual(fit_ridge_gd(x, y, 3.0).step_, 1.0 / np.linalg.eigvalsh(hessian).max(), places=12)

    def test_the_intercept_is_not_penalised(self):
        x, y, _ = make_data(n=100, p=3, seed=14)
        a, b = fit_ridge_gd(x, y, 50.0), fit_ridge_gd(x, y + 100.0, 50.0)
        np.testing.assert_allclose(a.coef_, b.coef_, atol=1e-9)
        self.assertAlmostEqual(b.intercept_ - a.intercept_, 100.0, places=8)
        huge = fit_ridge_gd(x, y, 1e9)  # a huge penalty flattens the weights but leaves the intercept at the training mean
        np.testing.assert_allclose(huge.predict(x), y.mean(), atol=1e-3)

    def test_it_is_not_the_default_and_rejects_a_negative_penalty(self):
        x, y, _ = make_data(n=60, p=3, seed=15)
        self.assertIsNone(getattr(RidgeRegression(1.0).fit(x, y), "steps_", None))  # the class and select_penalty still use the closed form
        with self.assertRaises(ValueError):
            fit_ridge_gd(x, y, -1.0)


class UsageTests(unittest.TestCase):
    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            RidgeRegression().predict(np.zeros((2, 2)))

    def test_negative_penalty_rejected(self):
        with self.assertRaises(ValueError):
            RidgeRegression(-1.0)

    def test_select_penalty_picks_lowest_validation_error(self):
        x, y, _ = make_data(n=40, p=30, noise=2.0, seed=9)  # few rows, many features: overfits without a penalty
        xv, yv, _ = make_data(n=400, p=30, noise=2.0, seed=9)
        penalties = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0)
        model, error = select_penalty(x, y, xv, yv, penalties)
        errors = [np.abs(yv - RidgeRegression(p).fit(x, y).predict(xv)).mean() for p in penalties]
        self.assertAlmostEqual(error, min(errors))
        self.assertEqual(model.penalty, penalties[int(np.argmin(errors))])
        self.assertGreater(model.penalty, 0.0)

    def test_select_penalty_needs_penalties(self):
        x, y, _ = make_data()
        with self.assertRaises(ValueError):
            select_penalty(x, y, x, y, penalties=())


if __name__ == "__main__":
    unittest.main()
