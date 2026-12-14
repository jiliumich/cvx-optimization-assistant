import cvxpy as cp
import numpy as np


def build(data):
    T = int(data['T'])
    preq = np.asarray(data['p_req'], dtype=float)
    Peng_max = data['P_eng_max']
    Pmg_min = data['P_mg_min']
    Pmg_max = data['P_mg_max']
    Ebatt_max = data['E_batt_max']
    eta = data['eta']
    alpha, beta, gamma = data['alpha'], data['beta'], data['gamma_fuel']

    peng = cp.Variable(T)
    pmg = cp.Variable(T)
    pbr = cp.Variable(T)
    E = cp.Variable(T + 1)

    # Fuel use: convex, increasing on p >= 0 (quadratic model)
    fuel = cp.sum(alpha * cp.square(peng) + beta * peng + gamma)
    objective = cp.Minimize(fuel)

    constraints = {
        "power_balance": preq == peng + pmg - pbr,
        "brake_nonneg": pbr >= 0,
        "engine_min": peng >= 0,
        "engine_max": peng <= Peng_max,
        "motor_min": pmg >= Pmg_min,
        "motor_max": pmg <= Pmg_max,
        # convex relaxation of E(t+1) = E(t) - pmg - eta|pmg| (tight at optimum)
        "battery_dynamics": E[1:] <= E[:-1] - pmg - eta * cp.abs(pmg),
        "battery_lower": E >= 0,
        "battery_upper": E <= Ebatt_max,
        "periodic_battery": E[0] == E[T],
    }
    return objective, constraints


def example_data():
    T = 30
    t = np.arange(T)
    p_req = 30 * np.sin(2 * np.pi * t / 15) + 10
    return {
        'T': T,
        'p_req': p_req,
        'P_eng_max': 60.0,
        'P_mg_min': -25.0,
        'P_mg_max': 25.0,
        'E_batt_max': 200.0,
        'eta': 0.1,
        'alpha': 0.02,
        'beta': 1.0,
        'gamma_fuel': 0.0,
    }
