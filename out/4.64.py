import cvxpy as cp
import numpy as np


def build(data):
    A = data['A']      # (S, m, n)
    B = data['B']      # (S, m, q)
    c = data['c']      # (S, m)
    pi = data['pi']    # (S,)
    rho = data['rho']
    S = len(pi)
    n = A.shape[2]
    q = B.shape[2]

    x = cp.Variable(n)                      # first-stage variable
    Z = [cp.Variable(q) for _ in range(S)]  # recourse variable per scenario

    obj = 0
    for i in range(S):
        fi = cp.sum_squares(A[i] @ x + B[i] @ Z[i] - c[i]) + rho * cp.sum_squares(Z[i])
        obj = obj + pi[i] * fi

    return cp.Minimize(obj), {}


def example_data():
    rng = np.random.default_rng(0)
    S, m, n, q = 4, 5, 3, 2
    A = rng.standard_normal((S, m, n))
    B = rng.standard_normal((S, m, q))
    c = rng.standard_normal((S, m))
    pi = np.array([0.1, 0.2, 0.3, 0.4])
    return {'A': A, 'B': B, 'c': c, 'pi': pi, 'rho': 0.1}
