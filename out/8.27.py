import numpy as np
import cvxpy as cp


def build(data):
    N = int(data['N'])
    Dmin = float(data['Dmin'])
    P = np.asarray(data['P'])        # N x k target positions
    a = np.asarray(data['a'])        # N x N x k, unit vectors a[i,j] used for i<j
    R = float(data['R'])             # convex constraint f_i: ||x_i||_2 <= R

    k = P.shape[1]
    x = cp.Variable((N, k))

    # convex objective: stay close to target positions
    objective = cp.Minimize(cp.sum_squares(x - P))

    constraints = {}
    for i in range(N):
        constraints[f'norm_ball_{i}'] = cp.norm(x[i], 2) <= R
    # linearized (restricted) minimum-distance constraints:
    # a_ij^T (x_i - x_j) >= Dmin  implies ||x_i - x_j||_2 >= Dmin (Cauchy-Schwarz)
    for i in range(N):
        for j in range(i + 1, N):
            constraints[f'min_dist_{i}_{j}'] = a[i, j] @ (x[i] - x[j]) >= Dmin
    return objective, constraints


def example_data():
    N, k = 3, 2
    P = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    a = np.zeros((N, N, k))
    for i in range(N):
        for j in range(i + 1, N):
            d = P[i] - P[j]
            a[i, j] = d / np.linalg.norm(d)
    return {'N': N, 'Dmin': 2.0, 'P': P, 'a': a, 'R': 10.0}
