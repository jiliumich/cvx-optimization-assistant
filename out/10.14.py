import numpy as np
import cvxpy as cp


def build(data):
    P = np.asarray(data['P'])      # n x m, column j = return vector p_j of scenario j
    pi = np.asarray(data['pi'])    # m scenario probabilities
    n = P.shape[0]
    x = cp.Variable(n)
    # maximize expected log growth rate: sum_j pi_j log(p_j^T x)
    objective = cp.Minimize(-pi @ cp.log(P.T @ x))
    constraints = {
        "budget_sum_x_equals_1": cp.sum(x) == 1,
    }
    return objective, constraints


def example_data():
    P = np.array([[2.0, 2.0, 0.5, 0.5],
                  [1.3, 0.5, 1.3, 0.5],
                  [1.0, 1.0, 1.0, 1.0]])
    pi = np.array([1/3, 1/6, 1/3, 1/6])
    return {'P': P, 'pi': pi}
