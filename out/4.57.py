import cvxpy as cp
import numpy as np


def build(data):
    P = np.asarray(data['P'], dtype=float)
    m, n = P.shape
    # c_j = sum_i p_ij log2 p_ij  (with 0 log 0 = 0)
    with np.errstate(divide='ignore', invalid='ignore'):
        L = np.where(P > 0, P * np.log2(np.where(P > 0, P, 1.0)), 0.0)
    c = L.sum(axis=0)

    x = cp.Variable(n)
    y = P @ x
    # I(X;Y) = c^T x - sum y_i log2 y_i  (concave in x)
    mutual_info = c @ x + cp.sum(cp.entr(y)) / np.log(2)
    objective = cp.Maximize(mutual_info)
    constraints = {
        "x_nonnegative": x >= 0,
        "x_sums_to_one": cp.sum(x) == 1,
    }
    return objective, constraints


def example_data():
    # Binary symmetric channel with crossover 0.1 plus a third noisy input
    P = np.array([[0.9, 0.1, 0.3],
                  [0.1, 0.9, 0.3],
                  [0.0, 0.0, 0.4]])
    return {'P': P}
