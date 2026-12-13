import numpy as np

from .decision_tree import Tree
from .regression import sigmoid


class Forest:
    def __init__(
        self, classification, n_estimators, max_depth, max_features, random_state=42
    ):
        self.classification = classification
        self.n = n_estimators
        self.depth = max_depth
        self.features = max_features
        self.seed = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        rng = np.random.default_rng(self.seed)
        self.trees, self.samples = [], []
        for _ in range(self.n):
            ids = rng.integers(len(y), size=len(y))
            self.samples.append(ids)
            model = Tree(
                self.classification,
                self.depth,
                max_features=self.features,
                random_state=rng.integers(2**31),
            )
            self.trees.append(model.fit(X[ids], y[ids]))
        return self

    def predict(self, X):
        mean = np.mean([tree.predict(X) for tree in self.trees], axis=0)
        return (mean > 0.5).astype(int) if self.classification else mean


class Boosting:
    def __init__(
        self, classification, n_estimators, learning_rate, max_depth, random_state=42
    ):
        self.classification = classification
        self.n = n_estimators
        self.rate = learning_rate
        self.depth = max_depth
        self.seed = random_state

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.start = y.mean()
        if self.classification:
            p = np.clip(self.start, 1e-10, 1 - 1e-10)
            self.start = np.log(p / (1 - p))
        z = np.full(len(y), self.start)
        self.trees, self.history = [], []
        for i in range(self.n):
            prediction = sigmoid(z) if self.classification else z
            residual = y - prediction
            curvature = prediction * (1 - prediction) if self.classification else None
            tree = Tree(False, self.depth, random_state=self.seed + i).fit(
                X, residual, curvature=curvature
            )
            self.trees.append(tree)
            z += self.rate * tree.predict(X)
            loss = np.logaddexp(0, z) - y * z if self.classification else (y - z) ** 2
            self.history.append(loss.mean())
        return self

    def score_raw(self, X):
        return self.start + self.rate * sum(tree.predict(X) for tree in self.trees)

    def predict_proba(self, X):
        if not self.classification:
            raise ValueError("Classification only")
        p = sigmoid(self.score_raw(X))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        z = self.score_raw(X)
        return (sigmoid(z) >= 0.5).astype(int) if self.classification else z
