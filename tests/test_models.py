import unittest

import numpy as np

from src.experiments import KNN, TASKS, Boosting, Forest, Regression, Tree, split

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
