import numpy as np
import cvxpy as cp


def example_data():
    rng = np.random.default_rng(0)
    n = 6
    X = rng.standard_normal((2, n))
    D = np.linalg.norm(X[:, :, None] - X[:, None, :], axis=0)
    noise = 0.1 * rng.standard_normal((n, n))
    noise = (noise + noise.T) / 2
    dhat = np.maximum(D + noise, 0)
    dhat = (dhat + dhat.T) / 2
    np.fill_diagonal(dhat, 0.0)
    return {"dhat": dhat}


def build(data):
    dhat = np.array(data["dhat"], dtype=float)
    n = dhat.shape[0]
    iu, ju = np.triu_indices(n, k=1)  # off-diagonal pairs i<j (diagonal contributes d_hat_ii^2, constant)
    G = cp.Variable((n, n), PSD=True)
    g = cp.diag(G)
    # squared distances for each pair
    Dsq = g[iu] + g[ju] - 2 * cp.hstack([G[i, j] for i, j in zip(iu, ju)])
    dh = dhat[iu, ju]
    # symmetric pairs counted twice
    obj = 2 * (cp.sum(Dsq) - 2 * cp.sum(cp.multiply(dh, cp.sqrt(Dsq))) + np.sum(dh ** 2))
    obj = obj + np.sum(np.diag(dhat) ** 2)
    constraints = {
        "gram_psd": G >> 0,
        "gram_symmetric": G == G.T,
    }
    return cp.Minimize(obj), constraints
