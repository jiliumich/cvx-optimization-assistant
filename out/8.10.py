import cvxpy as cp
import numpy as np


def build(data):
    A = data['A']      # shape (m, k, n)
    b = data['b']      # shape (m, k)
    z = data['z']      # shape (m, k)
    F = data['F']      # linear constraints on x: F x <= g
    g = data['g']
    gamma = data['gamma']   # gamma = cos(theta), level in [0, 1]
    m, k, n = A.shape

    x = cp.Variable(n)
    constraints = {}
    for i in range(m):
        y = A[i] @ x + b[i]
        zn = float(np.linalg.norm(z[i]))
        # angle(y_i, z_i) <= theta = arccos(gamma), gamma >= 0:
        # gamma * ||z_i|| * ||y_i|| <= z_i^T y_i   (second-order cone constraint)
        constraints[f"angle_{i}"] = gamma * zn * cp.norm(y, 2) <= z[i] @ y
    constraints["linear_ineq"] = F @ x <= g
    return cp.Minimize(0), constraints


def bisect_range(data):
    # gamma = cos(theta), theta in [0, pi/2]  ->  gamma in [0, 1]
    # (feasible for small gamma; bisect for the largest feasible gamma)
    return (0.0, 1.0)


def example_data():
    rng = np.random.default_rng(0)
    m, k, n = 4, 3, 2
    A = rng.standard_normal((m, k, n))
    b = rng.standard_normal((m, k))
    x0 = np.array([0.5, -0.3])
    z = np.array([A[i] @ x0 + b[i] + 0.1 * rng.standard_normal(k) for i in range(m)])
    F = np.vstack([np.eye(n), -np.eye(n)])
    g = 5.0 * np.ones(2 * n)
    return {'A': A, 'b': b, 'z': z, 'F': F, 'g': g, 'gamma': 0.5}
