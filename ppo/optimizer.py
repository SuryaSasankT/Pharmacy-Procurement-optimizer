"""Scenario-based (stochastic) purchase planning, solved as a linear program with OR-Tools.

At the end of each week the pharmacy decides how many units of every product to order.
The model looks H weeks ahead over S scenarios. Each scenario draws:
  * demand from the demand-quantile forecasts
  * supply: whether the product goes into shortage (from the risk model). In normal weeks the
    wholesaler ships ~98.5% of an order. In a shortage it ALLOCATES: each pharmacy gets at most a
    share of its own recent (13-week) usage, however much it orders. So extra stock has to be
    bought BEFORE a shortage starts; that is what the risk model enables.

    Delivered quantity:  y_pks = FILL_NORMAL * x_pk            if no shortage in scenario s
                         y_pks <= x_pk,  y_pks <= alloc_pks    if shortage in scenario s
    min  (1/S) sum_s sum_p,k  price_pk * y_pks                          purchase cost (pay for delivered)
       + (1/S) sum_s sum_p,k ( hold_p * I_pks + penalty_p * u_pks )     holding + lost sales
       - (1/S) sum_s sum_p    salvage_p * I_pHs                         value of stock left over
    s.t. I_pks = I_p,k-1,s + y_pks - demand_pks + u_pks                 inventory balance
         0 <= u_pks <= demand_pks                                       unmet demand
         I_pks <= shelf_cap_p                                           shelf / expiry limit
         sum_p price_pk * x_pk <= budget                                weekly purchasing budget
         x_pk >= 0

Only the first week's orders are placed; the plan is rebuilt next week (rolling horizon).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from ortools.linear_solver import pywraplp

from .config import SETTINGS

FILL_NORMAL = 0.985        # mean wholesaler fill rate outside shortages (matches the simulator)
ALLOCATION = (0.0, 0.35)   # in a shortage: weekly allocation as a share of recent usage
MEAN_SHORTAGE_WEEKS = 14


@dataclass
class PlanInputs:
    inventory: np.ndarray          # [P] units on hand now
    prices: np.ndarray             # [P, H] expected price per unit in each future week
    demand: np.ndarray             # [P, H, S] demand scenarios
    short: np.ndarray              # [P, H, S] True if the product is in shortage in that scenario-week
    alloc: np.ndarray              # [P, H, S] max units deliverable when short (allocation)
    hold: np.ndarray               # [P] holding cost per unit-week
    penalty: np.ndarray            # [P] cost per unit of unmet demand
    salvage: np.ndarray            # [P] value per unit left at the end of the horizon
    shelf_cap: np.ndarray          # [P] max units on hand
    budget: float                  # $ per week


def sample_demand(quantiles: np.ndarray, n_scen: int, rng: np.random.Generator) -> np.ndarray:
    """Turn [P, H, Q] quantile forecasts into [P, H, S] samples (piecewise-linear inverse CDF)."""
    qs = np.array(SETTINGS.quantiles)
    lo = np.clip(quantiles[..., :1] - (quantiles[..., 1:2] - quantiles[..., :1]), 0, None)   # ~q0
    hi = quantiles[..., -1:] + (quantiles[..., -1:] - quantiles[..., -2:-1])                  # ~q100
    grid = np.concatenate([[0.0], qs, [1.0]])
    vals = np.concatenate([lo, quantiles, hi], axis=-1)
    u = rng.random(quantiles.shape[:2] + (n_scen,))
    idx = np.clip(np.searchsorted(grid, u) - 1, 0, len(grid) - 2)
    w = (u - grid[idx]) / (grid[idx + 1] - grid[idx])
    v0 = np.take_along_axis(vals, idx, axis=-1)
    v1 = np.take_along_axis(vals, idx + 1, axis=-1)
    return v0 + w * (v1 - v0)


def sample_supply(risk_8w: np.ndarray, in_shortage: np.ndarray, usage: np.ndarray, H: int, n_scen: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Supply scenarios: a product in shortage stays short (geometric duration); one that is not
    enters a shortage each week with the weekly hazard implied by the 8-week risk score.
    Returns (short [P,H,S] bool, allocation [P,H,S] units)."""
    P = len(risk_8w)
    weekly = 1 - (1 - np.clip(risk_8w, 0, 0.999)) ** (1 / SETTINGS.risk_horizon)
    state = np.repeat(in_shortage[:, None].astype(bool), n_scen, axis=1)
    short = np.empty((P, H, n_scen), dtype=bool)
    for k in range(H):
        start = rng.random((P, n_scen)) < weekly[:, None]
        end = rng.random((P, n_scen)) < 1 / MEAN_SHORTAGE_WEEKS
        state = np.where(state, ~end, start)
        short[:, k, :] = state
    alloc = rng.uniform(*ALLOCATION, (P, H, n_scen)) * usage[:, None, None]
    return short, alloc


def solve_plan(inp: PlanInputs) -> np.ndarray:
    """Return order quantities for the first planning week (units, rounded up)."""
    P, H, S = inp.demand.shape
    solver = pywraplp.Solver.CreateSolver("GLOP")
    inf = solver.infinity()
    x = [[solver.NumVar(0, inf, "") for _ in range(H)] for _ in range(P)]
    objective = solver.Objective()
    for k in range(H):
        budget = solver.Constraint(-inf, inp.budget)
        for p in range(P):
            budget.SetCoefficient(x[p][k], float(inp.prices[p, k]))
            normal_share = 1.0 - inp.short[p, k].mean()          # pay for deliveries in normal scenarios
            # + a tiny cost per unit ordered so the plan never orders more than can be delivered
            objective.SetCoefficient(x[p][k], float(inp.prices[p, k] * (FILL_NORMAL * normal_share + 1e-4)))
    for p in range(P):
        cap = float(max(inp.shelf_cap[p], inp.inventory[p]))
        for s in range(S):
            prev = None
            for k in range(H):
                d = float(inp.demand[p, k, s])
                inv = solver.NumVar(0, cap, "")
                lost = solver.NumVar(0, d, "")
                # inv - prev - delivered - lost = -demand   (prev = starting stock when k == 0)
                rhs = -d + (float(inp.inventory[p]) if prev is None else 0.0)
                c = solver.Constraint(rhs, rhs)
                c.SetCoefficient(inv, 1.0)
                if prev is not None:
                    c.SetCoefficient(prev, -1.0)
                if inp.short[p, k, s]:
                    y = solver.NumVar(0, float(inp.alloc[p, k, s]), "")    # allocation cap
                    link = solver.Constraint(-inf, 0.0)                     # y <= x
                    link.SetCoefficient(y, 1.0)
                    link.SetCoefficient(x[p][k], -1.0)
                    c.SetCoefficient(y, -1.0)
                    objective.SetCoefficient(y, float(inp.prices[p, k] / S))
                else:
                    c.SetCoefficient(x[p][k], -FILL_NORMAL)
                c.SetCoefficient(lost, -1.0)
                hold = inp.hold[p] / S - (inp.salvage[p] / S if k == H - 1 else 0.0)
                objective.SetCoefficient(inv, float(hold))
                objective.SetCoefficient(lost, float(inp.penalty[p] / S))
                prev = inv
    objective.SetMinimization()
    status = solver.Solve()
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"planning LP failed with status {status}")
    return np.ceil(np.array([x[p][0].solution_value() for p in range(P)]) - 1e-6)
