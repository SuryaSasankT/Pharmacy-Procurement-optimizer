"""Replay the held-out year week by week and compare ordering policies on identical conditions.

Policies
  par_level           common pharmacy rule: order up to 2 weeks of recent average demand
  deterministic_lp    the LP with one scenario: median demand, today's price, no shortage risk
  stochastic_no_risk  the LP with demand scenarios and price forecasts, shortage risk switched off
  stochastic_risk     full model: demand scenarios + price forecasts + shortage-risk supply scenarios

Each week: forecasts use data up to week t, orders arrive in week t+1, then actual demand is
served. Normal weeks: the wholesaler ships ~97-100% of the order. Shortage weeks: it ships at
most an ALLOCATION = (0-35%) x the pharmacy's recent 13-week average usage, however much is ordered.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import SETTINGS
from .features import PRICE_FEATURES, time_split
from .models import Models, demand_quantiles, risk_probability
from .optimizer import ALLOCATION, PlanInputs, sample_demand, sample_supply, solve_plan

POLICIES = ["par_level", "deterministic_lp", "stochastic_no_risk", "stochastic_risk"]
PAR_WEEKS = 2.0


def economics(products: pd.DataFrame, price: np.ndarray) -> dict:
    crit = np.where(products["critical"].to_numpy() == 1, SETTINGS.critical_multiplier, 1.0)
    return {"hold": price * SETTINGS.holding_rate_annual / 52,
            "penalty": (price * (1 + SETTINGS.lost_sale_markup) + SETTINGS.dispensing_margin) * crit}


def run_backtest(products: pd.DataFrame, df: pd.DataFrame, models: Models,
                 policies=POLICIES, verbose: bool = True, max_weeks: int | None = None
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    H, S = SETTINGS.plan_horizon, SETTINGS.n_scenarios
    products = products.set_index("product_id").loc[df["product_id"].unique()].reset_index()
    weeks = np.sort(df["week"].unique())
    _, _, test_start = time_split(df, 0)
    first = int(np.searchsorted(weeks, np.datetime64(test_start))) - 1   # decide at end of this week

    # weekly budget from training-period spending
    train = df[df["week"] < test_start]
    budget = SETTINGS.budget_multiplier * (train["price"] * train["demand"]).groupby(train["week"]).sum().mean()

    by_week = {w: g.set_index("product_id").loc[products["product_id"]] for w, g in df.groupby("week")}
    start_rows = by_week[weeks[first]]
    inv = {p: (PAR_WEEKS * start_rows["ma_4"].to_numpy()).round() for p in policies}
    log, plans = [], []
    t0 = time.time()

    last = len(weeks) - 1 if max_weeks is None else min(len(weeks) - 1, first + max_weeks)
    for i in range(first, last):
        now, nxt = by_week[weeks[i]], by_week[weeks[i + 1]]
        price_now = now["price"].to_numpy()
        econ = economics(products, price_now)
        q = demand_quantiles(models, now.reset_index())                    # [P, H, Q]
        risk = risk_probability(models.risk, now.reset_index())
        risk = np.where(now["in_shortage"].to_numpy() == 1, 0.0, risk)
        ratio = models.price.predict(now.reset_index()[PRICE_FEATURES])    # log change over H weeks
        price_path = price_now[:, None] * np.exp(ratio[:, None] * np.arange(1, H + 1)[None, :] / H)
        mean_dem = q[:, :, 2].mean(axis=1)
        shelf = SETTINGS.max_weeks_of_supply * np.maximum(mean_dem, 1)
        in_short = now["in_shortage"].to_numpy()
        usage = now["ma_13"].to_numpy()                                    # basis for allocations

        orders = {}
        for pol in policies:
            if pol == "par_level":
                par = np.maximum(0, np.ceil(PAR_WEEKS * now["ma_4"].to_numpy() - inv[pol]))
                spend = float(par @ price_now)
                if spend > budget:            # same weekly budget as the optimizer: scale orders down
                    par = np.floor(par * budget / spend)
                orders[pol] = par
                continue
            if pol == "deterministic_lp":     # one scenario: median demand, today's supply state persists
                dem = q[:, :, 2:3]
                short = np.repeat(in_short[:, None, None] == 1, H, axis=1)
                alloc = np.mean(ALLOCATION) * usage[:, None, None] * np.ones_like(dem)
                prices = np.repeat(price_now[:, None], H, axis=1)
            else:
                # common random numbers: both stochastic policies see identical demand scenarios
                week_rng = np.random.default_rng([SETTINGS.seed, i])
                dem = sample_demand(q, S, week_rng)
                use_risk = pol == "stochastic_risk"
                short, alloc = sample_supply(risk if use_risk else np.zeros_like(risk),
                                             in_short if use_risk else np.zeros_like(in_short), usage, H, S,
                                             week_rng)
                prices = price_path
            inp = PlanInputs(inventory=inv[pol], prices=prices, demand=dem, short=short, alloc=alloc,
                             hold=econ["hold"], penalty=econ["penalty"],
                             salvage=SETTINGS.salvage_fraction * prices[:, -1], shelf_cap=shelf, budget=budget)
            orders[pol] = solve_plan(inp)

        # ---- realize week t+1 ----
        fill_act, dem_act, price_act = (nxt["supply_fill"].to_numpy(), nxt["demand"].to_numpy(),
                                        nxt["price"].to_numpy())
        econ_act = economics(products, price_act)
        short_act = nxt["in_shortage"].to_numpy() == 1
        allocation = np.floor(fill_act * usage)
        for pol in policies:
            delivered = np.where(short_act, np.minimum(orders[pol], allocation), np.floor(orders[pol] * fill_act))
            avail = inv[pol] + delivered
            served = np.minimum(avail, dem_act)
            lost = dem_act - served
            inv[pol] = avail - served
            log.append(pd.DataFrame({
                "week": weeks[i + 1], "policy": pol, "product_id": products["product_id"],
                "ordered": orders[pol], "delivered": delivered, "demand": dem_act, "served": served,
                "lost": lost, "end_inventory": inv[pol], "purchase_cost": delivered * price_act,
                "holding_cost": inv[pol] * econ_act["hold"], "lost_sale_cost": lost * econ_act["penalty"],
                "in_shortage": nxt["in_shortage"].to_numpy(), "critical": products["critical"].to_numpy(),
            }))
        plans.append(pd.DataFrame({"week": weeks[i], "product_id": products["product_id"],
                                   "risk_8w": risk, "price_change_4w": np.expm1(ratio),
                                   "demand_p50_next": q[:, 0, 2], "order_stochastic_risk":
                                   orders.get("stochastic_risk", np.nan), "order_par_level": orders["par_level"]}))
        if verbose and (i - first) % 13 == 0:
            print(f"  backtest week {i - first + 1:>2}/{len(weeks) - 1 - first}  ({time.time() - t0:.0f}s)")
    return pd.concat(log, ignore_index=True), pd.concat(plans, ignore_index=True)


def summarize(log: pd.DataFrame) -> pd.DataFrame:
    g = log.groupby("policy")
    out = pd.DataFrame({
        "purchase_cost": g["purchase_cost"].sum(),
        "holding_cost": g["holding_cost"].sum(),
        "lost_units": g["lost"].sum(),
        "fill_rate": g["served"].sum() / g["demand"].sum(),
        "fill_rate_in_shortage": log[log["in_shortage"] == 1].groupby("policy").apply(
            lambda d: d["served"].sum() / d["demand"].sum()),
        "fill_rate_critical": log[log["critical"] == 1].groupby("policy").apply(
            lambda d: d["served"].sum() / d["demand"].sum()),
        "lost_sale_cost": g["lost_sale_cost"].sum(),
        "avg_weeks_of_supply": g.apply(lambda d: d["end_inventory"].sum() / d["demand"].sum()),
    })
    # stock still on the shelf at the end of the backtest is usable: credit it at its cost
    last = log[log["week"] == log["week"].max()]
    unit_cost = (log.groupby(["policy", "product_id"])["purchase_cost"].sum()
                 / log.groupby(["policy", "product_id"])["delivered"].sum().replace(0, np.nan))
    end_val = (last.set_index(["policy", "product_id"])["end_inventory"] * unit_cost).groupby(level=0).sum()
    out["ending_stock_value"] = end_val
    out["total_cost"] = (out["purchase_cost"] + out["holding_cost"] + out["lost_sale_cost"]
                         - out["ending_stock_value"])
    out["cost_per_unit_served"] = (out["purchase_cost"] + out["holding_cost"]) / g["served"].sum()
    return out.loc[[p for p in POLICIES if p in out.index]]
