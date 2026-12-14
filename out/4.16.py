import numpy as np
import cvxpy as cp


def build(data):
    A = np.array(data['A'], dtype=float)
    b = np.array(data['b'], dtype=float).reshape(-1)
    xdes = np.array(data['xdes'], dtype=float).reshape(-1)
    N = int(data['N'])
    n = A.shape[0]

    # x(N) = sum_t A^(N-1-t) b u(t) = M u, with column t equal to A^(N-1-t) b
    M = np.zeros((n, N))
    v = b.copy()
    for k in range(N):          # k = N-1-t
        M[:, N - 1 - k] = v
        v = A @ v

    u = cp.Variable(N)
    t = cp.Variable(N)          # t >= f(u) = max(|u|, 2|u|-1)

    objective = cp.Minimize(cp.sum(t))
    constraints = {
        "final_state": M @ u == xdes,
        "fuel_pos_slope1": t >= u,
        "fuel_neg_slope1": t >= -u,
        "fuel_pos_slope2": t >= 2 * u - 1,
        "fuel_neg_slope2": t >= -2 * u - 1,
    }
    return objective, constraints


def example_data():
    n, N = 3, 20
    A = np.array([[1.0, 1.0, 0.0],
                  [0.0, 1.0, 1.0],
                  [0.0, 0.0, 0.9]]) * 0.95
    b = np.array([0.0, 0.5, 1.0])
    xdes = np.array([1.0, 0.5, 0.2])
    return {'A': A, 'b': b, 'xdes': xdes, 'N': N}
