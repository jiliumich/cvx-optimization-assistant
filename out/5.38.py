import cvxpy as cp
import numpy as np


def build(data):
    r = data['r']
    S = data['S']
    K = data['K']
    u = data['u']
    d = data['d']

    # State-price vector y >= 0 (no-arbitrage certificate, V^T y = p)
    y = cp.Variable(2, nonneg=False)
    C = cp.Variable()

    payoff_up = max(0.0, S * u - K)
    payoff_down = max(0.0, S * d - K)

    constraints = {
        "state_prices_nonneg": y >= 0,
        "riskless_asset_price": r * (y[0] + y[1]) == 1,
        "stock_price": S * (u * y[0] + d * y[1]) == S,
        "option_price": C == payoff_up * y[0] + payoff_down * y[1],
    }
    # The feasible C is a single point (y is uniquely determined since u != d),
    # so minimizing or maximizing C yields the same value.
    objective = cp.Minimize(C)
    return objective, constraints


def example_data():
    return {
        'r': 1.05,
        'S': 100.0,
        'K': 100.0,
        'u': 1.2,
        'd': 0.9,
    }
