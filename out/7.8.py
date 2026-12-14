import numpy as np
import cvxpy as cp


def build(data):
    # Sign measurements y_i = sign(a_i^T x + b_i + v_i), v_i IID logistic noise
    # with scale s (a log-concave density).  Then
    #   P(y_i = 1) = F(a_i^T x + b_i) = 1/(1 + exp(-(a_i^T x + b_i)/s)),
    # where F is the noise CDF, and P(y_i = -1) = 1 - F(a_i^T x + b_i).
    # F and 1-F are log-concave for any log-concave density, so the
    # log-likelihood
    #   sum_i log F(y_i (a_i^T x + b_i))
    # is concave in x.  With logistic noise it equals
    #   -sum_i logistic(-y_i (a_i^T x + b_i)/s),   logistic(u) = log(1+exp(u)),
    # so ML estimation is: minimize sum_i logistic(-y_i (a_i^T x + b_i)/s).
    A = np.asarray(data['A'])
    b = np.asarray(data['b'])
    y = np.asarray(data['y'])
    s = float(data['scale'])
    R = float(data['R'])
    n = A.shape[1]

    x = cp.Variable(n)
    z = cp.multiply(y, A @ x + b) / s
    objective = cp.Minimize(cp.sum(cp.logistic(-z)))
    constraints = {
        # box bound keeps the ML problem bounded when the data are separable
        "x_box": cp.norm(x, "inf") <= R,
    }
    return objective, constraints


def example_data():
    rng = np.random.default_rng(0)
    m, n = 100, 3
    A = rng.standard_normal((m, n))
    b = rng.standard_normal(m) * 0.5
    x_true = rng.standard_normal(n)
    s = 1.0
    v = rng.logistic(scale=s, size=m)
    y = np.sign(A @ x_true + b + v)
    y[y == 0] = 1.0
    return {'A': A, 'b': b, 'y': y, 'scale': s, 'R': 10.0}
