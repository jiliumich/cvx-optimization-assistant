import cvxpy as cp
from cvx_diag import diagnose

def build(d):
    x = cp.Variable(2, nonneg=True)
    cons = {"capacity": cp.sum(x) <= 10, "demand": cp.sum(x) >= d["demand"]}
    return cp.Minimize(cp.sum(x)), cons

print(diagnose(build, {"demand": 5}))
print(diagnose(build, {"demand": 15}))
