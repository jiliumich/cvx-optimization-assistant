import numpy as np
import cvxpy as cp


def build(data):
    alpha = np.asarray(data['alpha'], dtype=float)
    beta = np.asarray(data['beta'], dtype=float)
    w = np.asarray(data['w'], dtype=float)
    Ptot = float(data['Ptot'])
    Wtot = float(data['Wtot'])
    n = len(alpha)

    P = cp.Variable(n, nonneg=True)
    W = cp.Variable(n, nonneg=True)

    # R_i = alpha_i * W_i * log(1 + beta_i P_i / W_i)   (concave, perspective)
    R = -cp.multiply(alpha, cp.rel_entr(W, W + cp.multiply(beta, P)))

    # concave nondecreasing utilities of concave rates
    utility = cp.sum(cp.multiply(w, cp.log(1 + R)))

    objective = cp.Maximize(utility)
    constraints = {
        "total_power": cp.sum(P) == Ptot,
        "total_bandwidth": cp.sum(W) == Wtot,
    }
    return objective, constraints


def example_data():
    return {
        'alpha': np.array([1.0, 2.0, 1.5, 0.8]),
        'beta': np.array([1.0, 0.5, 2.0, 3.0]),
        'w': np.array([1.0, 1.2, 0.8, 1.5]),
        'Ptot': 10.0,
        'Wtot': 5.0,
    }
