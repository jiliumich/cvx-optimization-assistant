import cvxpy as cp
import numpy as np


def build(data):
    T = int(data['T'])
    beta = float(data['beta'])
    k0 = float(data['k0'])
    R = float(data['R'])

    c = cp.Variable(T + 1)   # consumption c_0..c_T
    k = cp.Variable(T + 2)   # capital k_0..k_{T+1}

    disc = np.array([beta ** t for t in range(T + 1)])
    # u(c) = sqrt(c): increasing, concave
    objective = cp.Maximize(disc @ cp.sqrt(c))

    constraints = {
        'initial_capital': k[0] == k0,
        'consumption_nonneg': c >= 0,
        'capital_nonneg': k[1:] >= 0,
        # relaxed recursion: k_{t+1} <= k_t + f(k_t) - c_t, f(k) = (R/100) k (concave)
        'capital_recursion': k[1:] <= k[:-1] + (R / 100.0) * k[:-1] - c,
    }
    return objective, constraints


def example_data():
    return {'T': 10, 'beta': 0.9, 'k0': 10.0, 'R': 5.0}
