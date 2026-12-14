import cvxpy as cp
import numpy as np


def build(data):
    A = np.asarray(data['A'], dtype=float)
    cmax = np.asarray(data['cmax'], dtype=float)
    p = np.asarray(data['p'], dtype=float)
    q = np.asarray(data['q'], dtype=float)
    pdisc = np.asarray(data['pdisc'], dtype=float)
    m, n = A.shape

    x = cp.Variable(n)
    r = cp.Variable(n)

    objective = cp.Maximize(cp.sum(r))
    constraints = {
        'nonneg_activity': x >= 0,
        'resource_limits': A @ x <= cmax,
        'revenue_basic_price': r <= cp.multiply(p, x),
        'revenue_discount_price': r <= cp.multiply(p, q) + cp.multiply(pdisc, x - q),
    }
    return objective, constraints


def example_data():
    np.random.seed(0)
    m, n = 5, 4
    A = np.abs(np.random.rand(m, n)) + 0.1
    A[0, 1] = -0.1  # a by-product generation example
    cmax = np.ones(m) * 10.0
    p = np.array([2.0, 3.0, 1.5, 2.5])
    q = np.array([1.0, 2.0, 1.5, 0.5])
    pdisc = 0.5 * p
    return {'A': A, 'cmax': cmax, 'p': p, 'q': q, 'pdisc': pdisc}
