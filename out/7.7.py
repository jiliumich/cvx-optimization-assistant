import numpy as np
import cvxpy as cp


def build(data):
    P = np.asarray(data['P'])
    y = np.asarray(data['y'])
    m, n = P.shape
    mu = cp.Variable(n)
    lam = P @ mu
    # log-likelihood (dropping the constant -sum log(y_j!))
    loglik = y @ cp.log(lam) - cp.sum(lam)
    objective = cp.Maximize(loglik)
    constraints = {
        "mu_nonnegative": mu >= 0,
    }
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    m, n = 8, 4
    P = rng.random((m, n))
    P = P / P.sum(axis=0, keepdims=True) * 0.9  # column sums <= 1
    mu_true = rng.random(n) * 10 + 1
    y = rng.poisson(P @ mu_true).astype(float)
    y = np.maximum(y, 1.0)  # keep every detector count positive
    return {'P': P, 'y': y}
