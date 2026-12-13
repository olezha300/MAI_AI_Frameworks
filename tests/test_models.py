import unittest
from unittest.mock import patch

import numpy as np

from src.experiments import (
    COUNTS,
    KNN,
    TASKS,
    Boosting,
    Forest,
    Regression,
    Tree,
    candidates,
    measure,
    split,
    tune,
)

X = np.arange(12.0).reshape(-1, 1)
y = (X[:, 0] > 5).astype(int)


class ModelTests(unittest.TestCase):
    def test_split(self):
        for task in TASKS:
            train, test, _, _ = split(task)
            self.assertTrue(train.index.intersection(test.index).empty)
            self.assertTrue(train.equals(split(task)[0]))

    def test_knn(self):
        for k in (0, 13):
            with self.assertRaises(ValueError):
                KNN(True, k).fit(X, y)
        m = KNN(True, 1).fit(X, y)
        np.testing.assert_array_equal(m.predict(X), y)
        with self.assertRaises(ValueError):
            m.predict([1])
        self.assertEqual(KNN(True, 12).fit(X, y).predict([[5]])[0], 0)
        self.assertEqual(
            KNN(False, 3, "distance").fit([[1], [1], [2]], [1, 3, 9]).predict([[1]])[0],
            2,
        )

    def test_gradient(self):
        A = np.column_stack((np.ones(len(X)), X))
        w = np.array([0.1, -0.2])
        for binary in (True, False):
            m = Regression(binary)
            grad = m.objective(A, y, w)[1]
            for j, h in enumerate(np.eye(2) * 1e-6):
                estimate = (
                    m.objective(A, y, w + h)[0] - m.objective(A, y, w - h)[0]
                ) / 2e-6
                self.assertAlmostEqual(grad[j], estimate, places=6)
            target = y if binary else 2 * X.ravel() + 1
            m.fit(X - 5.5, target)
            np.testing.assert_allclose(m.predict(X - 5.5), target, atol=1e-5)
            self.assertTrue(np.isfinite(m.history).all())

    def test_tree(self):
        np.testing.assert_array_equal(Tree(True).fit(X, y).predict(X), y)
        self.assertEqual(Tree(False).fit(X * 0, y).root, 0.5)
        self.assertEqual(Tree(True).fit(X, y * 0).root, 0)
        self.assertEqual(Tree(False, min_samples_leaf=7).fit(X, y).root, 0.5)
        self.assertEqual(Tree(False, min_samples_split=13).fit(X, y).root, 0.5)

    def test_forest(self):
        a, b = [Forest(True, 5, 3, "sqrt").fit(X, y) for _ in range(2)]
        self.assertEqual(len(a.trees), 5)
        np.testing.assert_array_equal(a.samples, b.samples)
        np.testing.assert_array_equal(a.predict(X), b.predict(X))
        self.assertFalse(np.array_equal(*a.samples[:2]))

    def test_boosting(self):
        for binary in (False, True):
            m = Boosting(binary, 10, 0.1, 2).fit(X, y)
            self.assertTrue(np.isfinite(m.predict(X)).all())
            self.assertLess(m.history[-1], m.history[0])
            if binary:
                for target in [y, y * 0, y * 0 + 1]:
                    p = m.fit(X, target).predict_proba(X)
                    self.assertTrue(((p >= 0) & (p <= 1)).all())
                    np.testing.assert_allclose(p.sum(axis=1), 1)

    def test_feature_budget(self):
        features = np.column_stack((X, X))
        first = np.random.default_rng(42).permutation(2)[0]
        features[:, first] = 0
        for limit in (1, "sqrt"):
            self.assertEqual(Tree(True, max_features=limit).fit(features, y).root, 0)
        np.testing.assert_array_equal(
            Tree(True, max_features=2).fit(features, y).predict(features), y
        )
        for limit in (0, -1, 3, "bad", True):
            with self.assertRaises(ValueError):
                Tree(True, max_features=limit).fit(features, y)

    def test_newton_leaves(self):
        target = np.array([0, 0, 0, 1])
        model = Boosting(True, 1, 0.1, 1).fit(X[:4], target)
        step = np.array([-4 / 3, -4 / 3, -4 / 3, 4])
        np.testing.assert_allclose(model.trees[0].predict(X[:4]), step)
        np.testing.assert_allclose(model.score_raw(X[:4]), np.log(1 / 3) + 0.1 * step)
        zero = Tree(False).fit(X, y, curvature=np.zeros(len(y)))
        np.testing.assert_array_equal(zero.predict(X), np.zeros(len(y)))
        np.testing.assert_array_equal(Boosting(True, 5, 0.2, 1).fit(X, y).predict(X), y)

    def test_confusion(self):
        truth = [0, 0, 1, 1, 1]
        scores = measure("classification", truth, [0, 1, 0, 0, 1])
        self.assertEqual([scores[k] for k in COUNTS], [1, 1, 2, 1])
        self.assertAlmostEqual(scores["Recall 0"], 1 / 2)
        self.assertAlmostEqual(scores["Recall 1"], 1 / 3)
        self.assertAlmostEqual(scores["Balanced Accuracy"], 5 / 12)
        self.assertAlmostEqual(scores["Macro F1"], 0.4)
        majority = measure("classification", truth, [1] * 5)
        self.assertAlmostEqual(majority["F1"], 0.75)
        self.assertAlmostEqual(majority["Macro F1"], 0.375)
        self.assertEqual(majority["Balanced Accuracy"], 0.5)

    def test_selection(self):
        for task, scoring, values, winner in [
            ("classification", "balanced_accuracy", [0.6, 0.5, 0.55, 0.51, 0.53], 0),
            ("classification", "balanced_accuracy", [0.6, 0.6, 0.5, 0.5, 0.5], 0),
            ("classification", "balanced_accuracy", [0.5, 0.7, 0.6, 0.5, 0.5], 1),
            ("regression", "neg_root_mean_squared_error", [-1, -2, -3, -4, -5], 0),
            ("regression", "neg_root_mean_squared_error", [-2, -3, -1, -4, -5], 2),
        ]:
            with (
                self.subTest(task=task, values=values),
                patch(
                    "src.experiments.cross_val_score",
                    side_effect=[np.full(5, v) for v in values],
                ) as cv,
                patch("pandas.DataFrame.to_csv"),
                patch("builtins.print"),
            ):
                params, table = tune(1, task)
                self.assertEqual(params, candidates(1, task)[winner])
                self.assertEqual(table.index[table.selected].tolist(), [winner])
                train, _, labels, _ = split(task)
                for call in cv.call_args_list:
                    self.assertEqual(call.kwargs["scoring"], scoring)
                    self.assertTrue(call.args[1].equals(train))
                    self.assertTrue(call.args[2].equals(labels))
