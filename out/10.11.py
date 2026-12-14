import numpy as np
import cvxpy as cp

# Resource allocation (Boyd & Vandenberghe Ex. 10.11 / Example 10.1):
#   minimize   sum_i f_i(x_i)
#   subject to sum_i x_i = b
# with strongly convex f_i. Here f_i(z) = 0.5*a_i z^2 + c_i z + exp(d_i z), so f_i'' >= a_i > 0.
#
# Complexity notes for the exercise:
# (a) Reduced problem (eliminate x_n = b - sum_{i<n} x_i): the Hessian is
#     diag(f_i'') + f_n'' * 1 1^T, i.e. diagonal plus rank one. A Newton step costs O(n)
#     via the matrix inversion lemma.
# (b) Dual: g(nu) = -b*nu - sum_i f_i^*(-nu) is a scalar problem. Evaluating g', g''
#     costs O(n) (solve f_i'(x_i) = -nu for each i), and the Newton step is a scalar
#     division, so O(n) in total.
# (c) KKT system [[H, 1],[1^T, 0]] with H diagonal: eliminate dx = -H^{-1}(g + 1*w), then
#     solve one scalar equation for w. The cost is O(n).

def build(data):
    a = np.asarray(data['a'], dtype=float)
    c = np.asarray(data['c'], dtype=float)
    d = np.asarray(data['d'], dtype=float)
    b = float(data['b'])
    n = a.shape[0]
    x = cp.Variable(n)
    obj = cp.sum(cp.multiply(0.5 * a, cp.square(x)) + cp.multiply(c, x)
                 + cp.exp(cp.multiply(d, x)))
    constraints = {"resource_budget": cp.sum(x) == b}
    return cp.Minimize(obj), constraints


def example_data():
    rng = np.random.RandomState(0)
    n = 10
    return {
        'a': 1.0 + rng.rand(n),
        'c': rng.randn(n),
        'd': 0.5 * rng.rand(n),
        'b': 3.0,
    }
