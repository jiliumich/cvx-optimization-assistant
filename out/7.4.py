import numpy as np
import cvxpy as cp


def build(data):
    y = np.asarray(data['y'], dtype=float)   # N x n samples
    N, n = y.shape
    mu = y.mean(axis=0)
    D = y - mu
    Y = D.T @ D / N
    Y = (Y + Y.T) / 2

    # Change of variables: S = R^{-1}, t = R^{-1} a.
    # Then R <= 2Y  <=>  S >= (2Y)^{-1}, a linear matrix inequality, and
    # the log-likelihood is concave in (S, t).
    S = cp.Variable((n, n), symmetric=True)
    t = cp.Variable(n)

    Ylow = np.linalg.inv(2 * Y)
    Ylow = (Ylow + Ylow.T) / 2

    # l = -(N n/2) log(2 pi) + (N/2) [ logdet S - tr(S Y) - (a-mu)^T S (a-mu) ]
    # (a-mu)^T S (a-mu) = t^T S^{-1} t - 2 mu^T t + mu^T S mu
    quad = cp.matrix_frac(t, S) - 2 * (mu @ t) + cp.quad_form(mu, S)
    ll = (-(N * n / 2) * np.log(2 * np.pi)
          + (N / 2) * (cp.log_det(S) - cp.trace(S @ Y) - quad))

    objective = cp.Maximize(ll)
    constraints = {
        "R_preceq_2Y (S >= inv(2Y))": S - Ylow >> 0,
    }
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    n, N = 3, 200
    A = rng.standard_normal((n, n))
    R = A @ A.T + np.eye(n)
    a = np.array([1.0, -2.0, 0.5])
    y = rng.multivariate_normal(a, R, size=N)
    return {'y': y}
