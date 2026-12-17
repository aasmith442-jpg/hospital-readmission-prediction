"""Closed-form Ridge regression implementation used in the project."""
import numpy as np

class RidgeScratch:
    """Ridge regression with centered predictors and an unpenalized intercept."""
    def __init__(self, alpha=1.0):
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        self.x_mean = X.mean(axis=0)
        self.y_mean = y.mean()
        Xc = X - self.x_mean
        yc = y - self.y_mean
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        b = Xc.T @ yc
        self.coef_ = np.linalg.solve(A, b)
        self.intercept_ = self.y_mean - self.x_mean @ self.coef_
        return self

    def predict(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Call fit before predict.")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
