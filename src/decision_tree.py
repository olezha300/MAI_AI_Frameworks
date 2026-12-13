import numpy as np


class Tree:
    def __init__(
        self,
        classification,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=None,
        random_state=42,
    ):
        self.classification = classification
        self.depth = max_depth
        self.min_split = min_samples_split
        self.leaf = min_samples_leaf
        self.features = max_features
        self.seed = random_state

    def fit(self, X, y, *, curvature=None):
        d = np.shape(X)[1]
        if self.features is None:
            self.count = d
        elif self.features == "sqrt":
            self.count = max(1, int(np.sqrt(d)))
        elif type(self.features) is int and 1 <= self.features <= d:
            self.count = self.features
        else:
            raise ValueError(
                "max_features must be None, 'sqrt' or an integer in [1, d]"
            )
        if curvature is not None:
            curvature = np.asarray(curvature, float)
            if (
                self.classification
                or curvature.shape != (len(y),)
                or np.any(curvature < 0)
            ):
                raise ValueError(
                    "Expected one nonnegative curvature per regression target"
                )
        self.rng = np.random.default_rng(self.seed)
        self.root = self.grow(np.asarray(X, float), np.asarray(y, float), 0, curvature)
        return self

    def grow(self, X, y, depth, curvature):
        n, d = X.shape
        mean = y.mean()
        value = int(mean > 0.5) if self.classification else mean
        if curvature is not None:
            denominator = curvature.sum()
            value = y.sum() / denominator if denominator > 1e-12 else 0.0
        if (
            depth == self.depth
            or n < max(self.min_split, 2 * self.leaf)
            or np.all(y == y[0])
        ):
            return value

        best = -1
        for j in self.rng.permutation(d)[: self.count]:
            order = X[:, j].argsort()
            x = X[order, j]
            k = np.flatnonzero(x[:-1] < x[1:]) + 1
            k = k[(k >= self.leaf) & (n - k >= self.leaf)]
            if not len(k):
                continue
            left = np.cumsum(y[order] - mean)[k - 1]
            gains = left**2 / (k * (n - k))
            if self.classification:
                gains *= 2
            i = gains.argmax()
            if gains[i] > best:
                best = gains[i]
                feature = j
                threshold = (x[k[i] - 1] + x[k[i]]) / 2
        if best < 0:
            return value
        mask = X[:, feature] <= threshold
        return (
            feature,
            threshold,
            self.grow(
                X[mask],
                y[mask],
                depth + 1,
                None if curvature is None else curvature[mask],
            ),
            self.grow(
                X[~mask],
                y[~mask],
                depth + 1,
                None if curvature is None else curvature[~mask],
            ),
        )

    def predict(self, X):
        output = []
        for row in np.asarray(X):
            node = self.root
            while isinstance(node, tuple):
                j, threshold, left, right = node
                node = left if row[j] <= threshold else right
            output.append(node)
        return np.asarray(output)
