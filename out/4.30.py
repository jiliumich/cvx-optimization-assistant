import cvxpy as cp
import numpy as np


def build(data):
    a1, a2, a3, a4 = data['alpha1'], data['alpha2'], data['alpha3'], data['alpha4']
    Cmax = data['Cmax']
    Tmin, Tmax = data['Tmin'], data['Tmax']
    rmin, rmax = data['rmin'], data['rmax']
    wmin, wmax = data['wmin'], data['wmax']

    # log-transformed variables: t = log T, s = log r, v = log w
    t = cp.Variable(name="logT")
    s = cp.Variable(name="logr")
    v = cp.Variable(name="logw")

    # maximize log(a4 T r^2) = log a4 + t + 2 s
    objective = cp.Maximize(np.log(a4) + t + 2 * s)

    cost_terms = cp.hstack([
        np.log(a1) + t + s - v,
        np.log(a2) + s,
        np.log(a3) + s + v,
    ])

    constraints = {
        "cost_limit": cp.log_sum_exp(cost_terms) <= np.log(Cmax),
        "T_min": t >= np.log(Tmin),
        "T_max": t <= np.log(Tmax),
        "r_min": s >= np.log(rmin),
        "r_max": s <= np.log(rmax),
        "w_min": v >= np.log(wmin),
        "w_max": v <= np.log(wmax),
        "w_le_0.1r": v <= np.log(0.1) + s,
    }
    return objective, constraints


def example_data():
    return {
        'alpha1': 1.0,
        'alpha2': 1.0,
        'alpha3': 1.0,
        'alpha4': 1.0,
        'Cmax': 100.0,
        'Tmin': 1.0,
        'Tmax': 10.0,
        'rmin': 1.0,
        'rmax': 10.0,
        'wmin': 0.01,
        'wmax': 1.0,
    }
