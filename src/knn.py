import numpy as np


class KNN:
    def __init__(self, classification, n_neighbors=5, weights="uniform"):
        self.classification = classification
        self.k = n_neighbors
        self.weights = weights

    def fit(self, X, y):
        self.X = np.asarray(X, float)
        self.y = np.asarray(y, float)
        if self.X.ndim != 2 or self.y.shape != (len(self.X),):
            raise ValueError("Expected X[n,d] and y[n]")
        if not isinstance(self.k, int) or not 1 <= self.k <= len(self.X):
            raise ValueError("Invalid k")
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if X.ndim != 2 or X.shape[1] != self.X.shape[1]:
            raise ValueError("Unexpected feature shape")
        result = []
        for row in X:
            d = np.linalg.norm(self.X - row, axis=1)
            ids = np.argsort(d, kind="stable")[: self.k]
            w = None
            if self.weights == "distance":
                zero = d[ids] == 0
                w = zero.astype(float) if zero.any() else 1 / d[ids]
            result.append(np.average(self.y[ids], weights=w))
        values = np.array(result)
        return (values > 0.5).astype(int) if self.classification else values
