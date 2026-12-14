import numpy as np
import cvxpy as cp


def build(data):
    P = np.asarray(data['P'], dtype=float)    # m x n, scenario returns p_ij
    pi = np.asarray(data['pi'], dtype=float)  # m, scenario probabilities
    m, n = P.shape
    x = cp.Variable(n)
    objective = cp.Maximize(pi @ cp.log(P @ x))
    constraints = {
        "nonnegative_allocation": x >= 0,
        "budget_sum_to_one": cp.sum(x) == 1,
    }
    return objective, constraints


def example_data():
    P = np.array([
        [1.20, 1.05, 1.00],
        [0.80, 1.05, 1.00],
        [1.10, 1.05, 1.00],
        [0.90, 1.05, 1.00],
    ])
    pi = np.array([0.3, 0.2, 0.3, 0.2])
    return {'P': P, 'pi': pi}
