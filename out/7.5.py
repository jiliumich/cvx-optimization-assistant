import cvxpy as cp
import numpy as np


def build(data):
    # N[i, j] = number of observed transitions from state j into state i
    N = np.asarray(data['N'], dtype=float)
    q = np.asarray(data['q'], dtype=float)
    n = N.shape[0]

    P = cp.Variable((n, n))

    # log-likelihood: sum_ij N_ij log P_ij (only entries with N_ij > 0 contribute)
    rows, cols = np.nonzero(N > 0)
    loglik = cp.sum(cp.multiply(N[rows, cols], cp.log(P[rows, cols])))
    objective = cp.Maximize(loglik)

    constraints = {
        "nonnegative": P >= 0,
        "columns_sum_to_one": cp.sum(P, axis=0) == np.ones(n),
        "equilibrium": P @ q == q,
    }
    return objective, constraints


def example_data():
    # Counts for a 3-state chain; q uniform (feasible, e.g. P = doubly stochastic).
    N = np.array([[10., 4., 3.],
                  [3., 9., 5.],
                  [4., 4., 8.]])
    q = np.ones(3) / 3.0
    return {'N': N, 'q': q}
