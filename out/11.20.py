import cvxpy as cp
import numpy as np


def build(data):
    # Dual of: maximize sum_i w_i log(x_i) s.t. A x <= c, x > 0  (U_i(x) = w_i log x).
    # Conjugate: V_i(lam) = sup_x (lam x + w_i log x) = w_i log(w_i) - w_i - w_i log(-lam), lam < 0.
    # Dual problem: minimize c^T mu + sum_i V_i(-(A^T mu)_i)  s.t. mu >= 0,
    # with dom V_i forcing (A^T mu)_i > 0 (enforced implicitly by the log).
    A = np.asarray(data['A'], dtype=float)
    c = np.asarray(data['c'], dtype=float)
    w = np.asarray(data['w'], dtype=float)
    m, n = A.shape

    mu = cp.Variable(m)
    s = A.T @ mu
    const = float(np.sum(w * np.log(w) - w))
    objective = cp.Minimize(c @ mu - w @ cp.log(s) + const)
    constraints = {
        "mu_nonnegative": mu >= 0,
    }
    return objective, constraints


def example_data():
    # 3 links, 4 flows; every flow uses at least one link, every link carries flows
    A = np.array([[1, 1, 0, 0],
                  [0, 1, 1, 0],
                  [1, 0, 1, 1]], dtype=float)
    c = np.array([1.0, 2.0, 1.5])
    w = np.array([1.0, 1.0, 2.0, 1.0])
    return {'A': A, 'c': c, 'w': w}
