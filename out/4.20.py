import cvxpy as cp
import numpy as np


def build(data):
    G = np.array(data['G'], dtype=float)
    sigma = np.array(data['sigma'], dtype=float)
    Pmax = np.array(data['Pmax'], dtype=float)
    groups = data['groups']
    Pgp = np.array(data['Pgp'], dtype=float)
    Prc = np.array(data['Prc'], dtype=float)
    gamma = float(data['gamma'])
    n = G.shape[0]

    p = cp.Variable(n)
    diag = np.diag(G)
    offdiag = G - np.diag(diag)

    constraints = {}
    constraints['power_nonneg'] = p >= 0
    constraints['max_power'] = p <= Pmax
    # SINR_i >= gamma  <=>  G_ii p_i >= gamma (sum_{k != i} G_ik p_k + sigma_i)
    constraints['sinr_level'] = cp.multiply(diag, p) >= gamma * (offdiag @ p + sigma)
    for l, K in enumerate(groups):
        constraints['group_power_%d' % l] = cp.sum(p[list(K)]) <= Pgp[l]
    constraints['received_power'] = G @ p <= Prc

    objective = cp.Minimize(0)
    return objective, constraints


def bisect_range(data):
    G = np.array(data['G'], dtype=float)
    sigma = np.array(data['sigma'], dtype=float)
    Pmax = np.array(data['Pmax'], dtype=float)
    # SINR_i <= G_ii Pmax_i / sigma_i since interference >= 0
    hi = float(np.max(np.diag(G) * Pmax / sigma))
    return (0.0, hi)


def example_data():
    G = np.array([[1.0, 0.1, 0.05, 0.02],
                  [0.08, 0.9, 0.1, 0.03],
                  [0.04, 0.06, 1.1, 0.1],
                  [0.02, 0.05, 0.07, 0.8]])
    sigma = np.array([0.1, 0.1, 0.1, 0.1])
    Pmax = np.array([1.0, 1.0, 1.0, 1.0])
    groups = [[0, 1], [2, 3]]
    Pgp = np.array([1.5, 1.5])
    Prc = np.array([2.0, 2.0, 2.0, 2.0])
    return {'G': G, 'sigma': sigma, 'Pmax': Pmax, 'groups': groups,
            'Pgp': Pgp, 'Prc': Prc, 'gamma': 1.0}
