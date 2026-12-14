"""Run a CVXPY model and explain infeasibility via slack analysis.

Model contract: build(data) -> (objective, {name: constraint})
"""
import time
import cvxpy as cp

_SOLVES = 0   # feasibility solves used by bisection (performance info)


def _slackened(constraints):
    """Relax each named constraint with nonnegative slack; return (cons, slack_vars)."""
    cons, slacks = [], {}
    for name, c in constraints.items():
        if isinstance(c, cp.constraints.Inequality):
            s = cp.Variable(nonneg=True, shape=c.expr.shape)
            cons.append(c.expr <= s)
            slacks[name] = s
        elif isinstance(c, cp.constraints.Equality):
            s1 = cp.Variable(nonneg=True, shape=c.expr.shape)
            s2 = cp.Variable(nonneg=True, shape=c.expr.shape)
            cons.append(c.expr == s1 - s2)
            slacks[name] = s1 + s2
        else:  # cone/other constraints stay hard
            cons.append(c)
    return cons, slacks


def _feasible(build, data):
    obj, cons = build(data)
    p = cp.Problem(obj, list(cons.values()))
    global _SOLVES
    _SOLVES += 1
    try:
        p.solve()
    except cp.error.SolverError:
        return False
    return p.status in ("optimal", "optimal_inaccurate")


def bisect_level(build, data, lo, hi, iters=40):
    """Find the boundary of feasibility of build(data|gamma) on [lo, hi].
    Feasible at hi only  -> smallest feasible gamma (minimize); feasible at lo only
    -> largest feasible gamma (maximize). Returns (gamma_on_feasible_side, sense)."""
    f_lo, f_hi = _feasible(build, {**data, "gamma": lo}), _feasible(build, {**data, "gamma": hi})
    if f_hi == f_lo:
        return None, None
    sense = "min" if f_hi else "max"
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = _feasible(build, {**data, "gamma": mid})
        if sense == "min":
            lo, hi = (lo, mid) if ok else (mid, hi)
        else:
            lo, hi = (mid, hi) if ok else (lo, mid)
    return (hi if sense == "min" else lo), sense


def diagnose(build, data, tol=1e-6, bisect_range=None):
    global _SOLVES
    _SOLVES = 0
    t_all = time.time()
    report = {"perf": {}}
    perf = report["perf"]
    if bisect_range is not None:  # quasiconvex via bisection on data["gamma"]
        lo, hi = bisect_range(data)
        t_b = time.time()
        g, sense = bisect_level(build, data, lo, hi)
        perf["bisect_s"], perf["bisect_solves"] = round(time.time() - t_b, 4), _SOLVES
        report["bisect_gamma"], report["bisect_sense"] = g, sense
        if g is None:
            report["status"] = "bisection_bracket_invalid"
            return report
        data = {**data, "gamma": g * (1 + 1e-6) + 1e-12 if sense == "min" else g * (1 - 1e-6)}
    t_b = time.time()
    obj, constraints = build(data)
    prob = cp.Problem(obj, list(constraints.values()))
    perf["build_s"] = round(time.time() - t_b, 4)
    perf["n_vars"] = int(sum(v.size for v in prob.variables()))
    perf["n_constraints"] = len(constraints)
    report["dcp"] = prob.is_dcp()
    qcp = False
    if not report["dcp"]:
        if prob.is_dqcp():
            qcp = True
        else:
            report["status"] = "not_dcp"
            return report
    t_s = time.time()
    prob.solve(qcp=True) if qcp else prob.solve()
    perf["solve_s"] = round(time.time() - t_s, 4)
    try:
        st_ = prob.solver_stats
        perf["solver"] = getattr(st_, "solver_name", None)
        perf["solver_time_s"] = getattr(st_, "solve_time", None)
        perf["iterations"] = getattr(st_, "num_iters", None)
    except Exception:
        pass
    report["status"] = prob.status
    if prob.status in ("optimal", "optimal_inaccurate") and (prob.value is None or prob.value != prob.value):
        report["status"] = "nan_objective"
        return report
    if prob.status in ("optimal", "optimal_inaccurate"):
        report["objective"] = prob.value
        report["violations"] = {
            n: float(abs(c.violation()).max())
            for n, c in constraints.items()
        }
        report["max_violation"] = max(report["violations"].values(), default=0.0)
        report["variables"] = {v.name(): v.value.tolist() if hasattr(v.value, "tolist") else v.value
                               for v in prob.variables() if v.value is not None}
        duals = {}
        for n, c in constraints.items():
            dv = getattr(c, "dual_value", None)
            if dv is not None:
                duals[n] = float(abs(dv).max()) if hasattr(dv, "max") else float(abs(dv))
        report["duals"] = duals
        # suspicious-optimum flags
        flags = []
        if abs(prob.value) < 1e-6 and bisect_range is None:
            flags.append("objective_is_zero")
        if all(v.value is not None and abs(v.value).max() < 1e-6 for v in prob.variables()):
            flags.append("all_variables_zero")
        report["flags"] = flags
    elif prob.status == "infeasible":
        t_i = time.time()
        cons, slacks = _slackened(constraints)
        total = sum(cp.sum(s) for s in slacks.values())
        p2 = cp.Problem(cp.Minimize(total), cons)
        p2.solve()
        report["conflicts"] = {
            n: float(cp.sum(s).value) for n, s in slacks.items()
            if cp.sum(s).value is not None and cp.sum(s).value > tol
        }
        perf["infeasibility_diag_s"] = round(time.time() - t_i, 4)
    perf["diagnose_total_s"] = round(time.time() - t_all, 4)
    return report
