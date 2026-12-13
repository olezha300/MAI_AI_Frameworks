import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


class Regression:
    """Линейная или бинарная логистическая регрессия."""

    def __init__(self, classification, C=1.0):
        self.classification = classification
        self.C = C

    def objective(self, X, y, w):
        z = X @ w
        if self.classification:
            penalty = w.copy()
            penalty[0] = 0
            loss = np.sum(np.logaddexp(0, z) - y * z) + penalty @ penalty / (2 * self.C)
            grad = X.T @ (sigmoid(z) - y) + penalty / self.C
        else:
            loss = np.sum((z - y) ** 2)
            grad = 2 * X.T @ (z - y)
        return loss / len(y), grad / len(y)

    def fit(self, X, y):
        X = np.column_stack((np.ones(len(X)), X))
        y = np.asarray(y)
        self.w = np.zeros(X.shape[1])
        # Верхняя оценка кривизны задаёт безопасный шаг 1/L.
        norm2 = np.linalg.norm(X, 2) ** 2
        L = (0.25 * norm2 + 1 / self.C if self.classification else 2 * norm2) / len(y)
        self.history = []
        for _ in range(70000):
            loss, grad = self.objective(X, y, self.w)
            self.history.append(loss)
            if np.linalg.norm(grad) < 1e-7:
                break
            self.w -= grad / L
        self.gradient_norm = np.linalg.norm(grad)
        return self

    def predict(self, X):
        z = np.asarray(X) @ self.w[1:] + self.w[0]
        return (sigmoid(z) >= 0.5).astype(int) if self.classification else z
