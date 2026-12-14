import numpy as np
import cvxpy as cp


def build(data):
    C = np.asarray(data['c'], dtype=float)
    L = np.asarray(data['l'], dtype=float)
    U = np.asarray(data['u'], dtype=float)
    b = np.asarray(data['b'], dtype=float)
    n = len(b)

    x = cp.Variable((n, n))

    objective = cp.Minimize(cp.sum(cp.multiply(C, x)))

    # inflow from links + external supply - outflow = 0
    inflow = cp.sum(x, axis=0)    # sum_i x_ij for node j
    outflow = cp.sum(x, axis=1)   # sum_j x_ij for node i
    constraints = {
        "flow_conservation": inflow + b - outflow == 0,
        "lower_bound": x >= L,
        "upper_bound": x <= U,
    }
    return objective, constraints


def example_data():
    n = 4
    rng = np.random.RandomState(0)
    c = rng.uniform(1, 5, size=(n, n))
    np.fill_diagonal(c, 0.0)
    l = np.zeros((n, n))
    u = np.full((n, n), 10.0)
    np.fill_diagonal(u, 0.0)
    b = np.array([3.0, 1.0, -2.0, -2.0])
    return {'c': c, 'l': l, 'u': u, 'b': b}
