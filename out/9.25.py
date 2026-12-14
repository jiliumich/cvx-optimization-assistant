import numpy as np
import cvxpy as cp


def build(data):
    Y = np.array(data['Y'], dtype=float)
    lam = float(data['lam'])
    M = float(data['M'])  # Huber threshold for the convex penalty psi
    n1, n2 = Y.shape

    X = cp.Variable((n1, n2), name="X")

    # psi = Huber penalty (convex), applied elementwise to X - Y
    fit = cp.sum(cp.huber(X - Y, M))
    # Smoothness: squared differences along both grid directions
    smooth = (cp.sum_squares(X[1:, :] - X[:-1, :])
              + cp.sum_squares(X[:, 1:] - X[:, :-1]))

    objective = cp.Minimize(fit + lam * smooth)
    # The problem is unconstrained; a trivial bound keeps the constraints dict non-empty
    constraints = {"X_bounded": cp.abs(X) <= float(data['bound'])}
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    n = 10
    t = np.linspace(0, 1, n)
    Y = np.outer(np.sin(2 * np.pi * t), np.cos(np.pi * t))
    Y = Y + 0.1 * rng.standard_normal((n, n))
    Y[2, 3] += 2.0  # an outlier
    return {'Y': Y, 'lam': 1.0, 'M': 0.5, 'bound': 100.0}
