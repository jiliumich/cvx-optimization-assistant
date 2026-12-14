import cvxpy as cp
import numpy as np


def build(data):
    M = int(data['M'])
    N = int(data['N'])
    edges = data['edges']            # list of (i, j), 0-indexed, nodes 0..N-1
    xfixed = np.asarray(data['xfixed'], dtype=float)  # (N-M) x 2, nodes M..N-1

    E = len(edges)
    A = np.zeros((E, N))             # edge-node incidence matrix
    for k, (i, j) in enumerate(edges):
        A[k, i] = 1.0
        A[k, j] = -1.0

    X = cp.Variable((M, 2))          # columns are u and v
    Xall = cp.vstack([X, xfixed])
    objective = cp.Minimize(cp.sum_squares(A @ Xall))
    # Unconstrained problem: the optimum solves C u = d1, C v = d2, where
    # C = Laplacian block of free nodes: C_ii = degree(i), C_ij = -(number of edges between i,j).
    constraints = {}
    return objective, constraints


def example_data():
    M, N = 3, 6
    edges = [(0, 1), (1, 2), (0, 3), (1, 4), (2, 5), (0, 2), (2, 3)]
    xfixed = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 4.0]])
    return {'M': M, 'N': N, 'edges': edges, 'xfixed': xfixed}
