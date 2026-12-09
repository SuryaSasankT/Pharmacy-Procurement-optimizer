"""Simulated pharmacy dataset with the same schema as the real-data pipeline.

Why simulate? Public data gives drug prices (CMS NADAC) and shortage events (FDA), but no
public source gives a single pharmacy's weekly dispensing volume. The simulator produces all
three so the whole project runs offline and is fully reproducible; `sources.py` swaps in the
real prices and shortages when you have them.

The shortage process is built around patterns reported in drug-shortage research:
generic, low-price, sterile injectable products with few manufacturers fail most often, and a
manufacturer leaving the market or a falling price often comes before a shortage. These
signals are only *partly* predictive, so the risk model has a realistic, imperfect job.

Output schema
  products: product_id, description, generic, dosage_form, ther_class, critical
  panel:    product_id, week, price, n_suppliers, in_shortage, demand, supply_fill
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SETTINGS

FORMS = {"tablet": 0.45, "capsule": 0.20, "injection": 0.22, "oral liquid": 0.08, "inhaler": 0.05}
CLASSES = {"cardiovascular": 0.20, "anti-infective": 0.16, "cns": 0.18, "diabetes": 0.10,
           "respiratory": 0.10, "oncology": 0.08, "pain": 0.10, "gastro": 0.08}
SEASONAL_CLASSES = {"anti-infective": 0.35, "respiratory": 0.30}   # winter peak amplitude
NAME_PARTS = ["amlo", "metro", "cefa", "lido", "vanco", "sertra", "predni", "ondan", "furo",
              "lisino", "atorva", "gaba", "cipro", "hepa", "dexa", "levo", "fluo", "cyclo",
              "pro", "carbo", "mor", "tram", "omep", "pantro", "insu", "albu", "budes", "doxo"]
SUFFIXES = ["dipine", "formin", "zolin", "caine", "mycin", "line", "sone", "setron", "semide",
        "pril", "statin", "pentin", "floxacin", "rin", "methasone", "tirazine", "xetine", "phine",
        "dol", "prazole", "lin", "terol", "nide", "rubicin", "platin"]


def _draw(rng, options: dict, n: int):
    keys = list(options)
    return rng.choice(keys, size=n, p=np.array(list(options.values())) / sum(options.values()))


def make_products(n_products: int, rng: np.random.Generator) -> pd.DataFrame:
    names = set()
    while len(names) < n_products:
        names.add(rng.choice(NAME_PARTS) + rng.choice(SUFFIXES))
    forms = _draw(rng, FORMS, n_products)
    classes = _draw(rng, CLASSES, n_products)
    strength = rng.choice([5, 10, 20, 25, 40, 50, 100, 250, 500], n_products)
    desc = [f"{n.upper()} {s} MG {f.upper()}" for n, s, f in zip(sorted(names), strength, forms)]
    generic = (rng.random(n_products) < 0.82).astype(int)
    return pd.DataFrame({
        "product_id": [f"P{i:03d}" for i in range(n_products)],
        "description": desc,
        "generic": generic,
        "dosage_form": forms,
        "ther_class": classes,
        "critical": np.isin(classes, SETTINGS.critical_classes).astype(int),
    })


def simulate_demand(products: pd.DataFrame, weeks: pd.DatetimeIndex, rng: np.random.Generator,
                    unit_price: np.ndarray | None = None) -> np.ndarray:
    """Weekly units dispensed at one pharmacy: level x seasonality x trend, negative-binomial noise.
    Expensive products sell in lower volumes (volume falls with the square root of unit price)."""
    n, t = len(products), len(weeks)
    level = np.exp(rng.normal(np.log(120), 0.9, n))                 # ~20 to ~700 units/week
    if unit_price is not None:
        level *= np.clip((np.asarray(unit_price) / 0.6) ** -0.5, 0.05, 3.0)
    level = np.where(products["dosage_form"].eq("injection"), level / 6, level)
    trend = rng.normal(0.0, 0.08, n)                                  # +/- yearly growth
    woy = weeks.isocalendar().week.to_numpy().astype(float)
    amp = products["ther_class"].map(SEASONAL_CLASSES).fillna(0.03).to_numpy()
    season = 1 + amp[:, None] * np.cos(2 * np.pi * (woy[None, :] - 3) / 52)  # peak in mid-January
    years = np.arange(t) / 52
    mean = level[:, None] * season * np.exp(trend[:, None] * years[None, :])
    dispersion = 8.0
    p = dispersion / (dispersion + mean)
    return rng.negative_binomial(dispersion, p)


def supply_fill_from_shortage(in_shortage: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Normal weeks: share of an order delivered (97-100%).
    Shortage weeks: allocation as a share of the pharmacy's recent usage (0-35%)."""
    normal = rng.uniform(0.97, 1.0, in_shortage.shape)
    short = rng.uniform(0.0, 0.35, in_shortage.shape)
    return np.where(in_shortage == 1, short, normal)


def simulate(n_products: int = 120, n_weeks: int = 156, start: str = "2023-01-02",
             seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SETTINGS.seed if seed is None else seed)
    products = make_products(n_products, rng)
    weeks = pd.date_range(start, periods=n_weeks, freq="W-MON")
    n, t = n_products, n_weeks
    generic = products["generic"].to_numpy()
    inject = products["dosage_form"].eq("injection").to_numpy()
    risky_class = products["ther_class"].isin(["oncology", "anti-infective"]).to_numpy()

    # --- base prices (per unit) ---
    base = np.where(generic == 1, np.exp(rng.normal(np.log(0.35), 1.0, n)),
                    np.exp(rng.normal(np.log(12.0), 0.8, n)))
    base = np.where(inject, base * 8, base)
    drift = np.where(generic == 1, rng.normal(-0.04, 0.03, n), rng.normal(0.06, 0.02, n)) / 52

    # --- suppliers and shortages, simulated week by week ---
    suppliers = np.zeros((n, t), dtype=int)
    suppliers[:, 0] = np.where(generic == 1, rng.integers(1, 8, n), 1)
    in_short = np.zeros((n, t), dtype=int)
    shock = np.zeros((n, t))                       # log-price shock from shortages
    exit_pending = np.full(n, -1)                  # week when a pre-shortage exit happened
    remaining = np.zeros(n, dtype=int)
    low_price = base < np.quantile(base, 0.3)

    for w in range(1, t):
        s = suppliers[:, w - 1].copy()
        # background market entries / exits
        s += (rng.random(n) < 0.004) * (generic == 1)
        s -= (rng.random(n) < 0.003) * (s > 1)
        # shortage onset hazard (weekly)
        logit = (-7.0 + 1.3 * inject + 0.9 * (s <= 2) - 0.25 * s + 0.9 * generic
                 + 0.8 * low_price + 0.5 * risky_class
                 + 1.6 * (exit_pending >= 0) * ((w - exit_pending) <= 12))
        p_on = 1 / (1 + np.exp(-logit))
        # some shortages are preceded by a visible supplier exit 3-10 weeks earlier
        warn = (remaining == 0) & (exit_pending < 0) & (rng.random(n) < p_on * 6) & (s > 1)
        s[warn] -= 1
        exit_pending[warn] = w
        start_now = (remaining == 0) & (rng.random(n) < p_on)
        remaining[start_now] = rng.geometric(1 / 14, start_now.sum())      # mean ~14 weeks
        exit_pending[start_now] = -1
        in_short[:, w] = (remaining > 0).astype(int)
        remaining = np.maximum(remaining - 1, 0)
        exit_pending[(exit_pending >= 0) & (w - exit_pending > 12)] = -1
        suppliers[:, w] = np.maximum(s, 1)

    # shortage price shock: ramps up during a shortage, decays afterwards
    peak = rng.uniform(0.2, 0.9, n)
    for w in range(1, t):
        target = np.where(in_short[:, w] == 1, peak, 0.0)
        shock[:, w] = shock[:, w - 1] + 0.25 * (target - shock[:, w - 1])

    # NADAC is resurveyed roughly monthly, so prices move in steps every 4 weeks
    noise = rng.normal(0, 0.015, (n, t)).cumsum(axis=1)
    log_p = np.log(base)[:, None] + drift[:, None] * np.arange(t)[None, :] + noise + shock
    # before shortages, generic prices often slide (margin squeeze): add a dip in the 12 weeks prior
    onsets = np.argwhere(np.diff(in_short, axis=1, prepend=0) == 1)
    for i, w in onsets:
        lo = max(0, w - 12)
        log_p[i, lo:w] -= np.linspace(0, rng.uniform(0.05, 0.2), w - lo) * generic[i]
    step = (np.arange(t) // 4) * 4
    price = np.exp(log_p[:, step])

    demand = simulate_demand(products, weeks, rng, unit_price=base)
    fill = supply_fill_from_shortage(in_short, rng)

    panel = pd.DataFrame({
        "product_id": np.repeat(products["product_id"].to_numpy(), t),
        "week": np.tile(weeks, n),
        "price": price.ravel().round(4),
        "n_suppliers": suppliers.ravel(),
        "in_shortage": in_short.ravel(),
        "demand": demand.ravel(),
        "supply_fill": fill.ravel().round(3),
    })
    return products, panel
