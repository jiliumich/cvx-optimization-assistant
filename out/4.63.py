import numpy as np
import cvxpy as cp


def example_data():
    # Yield Y(x) = exp(-||Q (x - x0)||^2): log-concave.  Cost c^T x.
    n = 2
    c = np.array([1.0, 2.0])
    A = np.vstack([-np.eye(n), np.eye(n)])
    b = np.concatenate([-0.2 * np.ones(n), 4.0 * np.ones(n)])  # 0.2 <= x <= 4
    x0 = np.array([3.0, 2.5])        # yield peak
    Q = np.array([[0.5, 0.1], [0.0, 0.4]])
    return {"c": c, "A": A, "b": b, "x0": x0, "Q": Q, "n": n,
            "n_grid": 40, "n_refine": 40}


def build(data):
    """Part (a): for a fixed cost level a = data['a'], maximize log Y(x)
    s.t. Ax <= b, c^T x = a.  log f(a) = optimal value (concave in x, so convex problem).
    f is log-concave since log Y(x) is jointly concave in (x) and the constraint
    set {(x,a): Ax<=b, c^T x = a} is convex: partial maximization of a concave
    function over a convex set preserves concavity of log f."""
    c, A, b = data["c"], data["A"], data["b"]
    x0, Q = data["x0"], data["Q"]
    x = cp.Variable(len(c))
    logY = -cp.sum_squares(Q @ (x - x0))
    objective = cp.Maximize(logY)
    constraints = {
        "polyhedron": A @ x <= b,
        "cost_level": c @ x == data["a"],
    }
    return objective, constraints


def _solve_level(data, a):
    d = dict(data)
    d["a"] = a
    obj, cons = build(d)
    prob = cp.Problem(obj, list(cons.values()))
    try:
        prob.solve()
    except Exception:
        return None
    if prob.status not in ("optimal", "optimal_inaccurate") or prob.value is None:
        return None
    return float(prob.value)  # log f(a)


def solve(data):
    """Part (b): minimize a / f(a) over a, i.e. minimize a * exp(-log f(a))
    by 1-D search over the cost level a (grid, then refinement)."""
    c, A, b = data["c"], data["A"], data["b"]
    x = cp.Variable(len(c))
    lo_p = cp.Problem(cp.Minimize(c @ x), [A @ x <= b]); lo_p.solve()
    hi_p = cp.Problem(cp.Maximize(c @ x), [A @ x <= b]); hi_p.solve()
    lo, hi = float(lo_p.value), float(hi_p.value)
    lo = max(lo, 1e-9)  # assume c^T x > 0 on feasible set

    def cost_per_good(a):
        lf = _solve_level(data, a)
        if lf is None:
            return np.inf
        return a * np.exp(-lf)

    grid = np.linspace(lo, hi, int(data.get("n_grid", 40)))
    vals = np.array([cost_per_good(a) for a in grid])
    i = int(np.argmin(vals))
    # refine around best grid point
    l = grid[max(i - 1, 0)]
    h = grid[min(i + 1, len(grid) - 1)]
    fine = np.linspace(l, h, int(data.get("n_refine", 40)))
    fvals = np.array([cost_per_good(a) for a in fine])
    j = int(np.argmin(fvals))
    best_a, best_val = fine[j], fvals[j]
    if not np.isfinite(best_val):
        return {"value": float("nan"), "best_param": None, "status": "infeasible"}
    return {"value": float(best_val), "best_param": float(best_a),
            "status": "optimal"}
