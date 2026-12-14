import numpy as np
import cvxpy as cp


def build(data):
    A = np.asarray(data['A'], dtype=float)
    b = np.asarray(data['b'], dtype=float)
    y = np.asarray(data['y'], dtype=float)
    l = float(data['l'])
    u = float(data['u'])
    sigma = float(data['sigma'])
    m, n = A.shape

    # sort measurements by y; g = f^{-1} is sampled at the sorted y values
    idx = np.argsort(y)
    ys = y[idx]
    As = A[idx]
    bs = b[idx]
    dy = np.diff(ys)

    x = cp.Variable(n)
    g = cp.Variable(m)  # g_k = f^{-1}(y_(k))

    resid = g - As @ x - bs  # implied noise v_i
    d = cp.multiply(g[1:] - g[:-1], 1.0 / dy)  # secant slopes of f^{-1}

    # Gaussian noise log-likelihood + log-Jacobian (log of slope of f^{-1})
    loglik = -cp.sum_squares(resid) / (2 * sigma ** 2)
    logjac = cp.sum(cp.log(d)) + cp.log(d[m - 2])
    objective = cp.Maximize(loglik + logjac)

    constraints = {
        "slope_lower": d >= 1.0 / u,
        "slope_upper": d <= 1.0 / l,
    }
    return objective, constraints


def example_data():
    rng = np.random.RandomState(0)
    m, n = 40, 3
    A = rng.randn(m, n)
    x_true = rng.randn(n)
    b = rng.randn(m)
    sigma = 0.1
    v = sigma * rng.randn(m)
    t = A @ x_true + b + v
    y = 1.5 * t + 0.5 * np.sin(t)  # f' in [1, 2]
    return {'A': A, 'b': b, 'y': y, 'l': 1.0, 'u': 2.0, 'sigma': sigma}
