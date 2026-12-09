"""Correctness tests.  Run:  pytest -q"""
import json

import numpy as np
import pandas as pd
import pytest

from ppo.config import SETTINGS
from ppo.features import RISK_FEATURES, build_features
from ppo.ndc import product_code, to_ndc11
from ppo.optimizer import FILL_NORMAL, PlanInputs, sample_demand, solve_plan
from ppo.simulate import simulate


# ------------------------------------------------------------------ NDC handling
@pytest.mark.parametrize("raw, expected", [
    ("0002-1433-80", "00002143380"),     # 4-4-2
    ("12345-678-90", "12345067890"),     # 5-3-2
    ("50090-2875-0", "50090287500"),     # 5-4-1
    ("00002143380", "00002143380"),      # already 11 digits
    (2143380, "00002143380"),            # leading zeros lost in a CSV
    ("abc", None), ("123-45", None), (None, None),
])
def test_ndc_normalization(raw, expected):
    assert to_ndc11(raw) == expected


def test_product_code_ignores_package():
    assert product_code("00002143380") == product_code("00002143399") == "000021433"


# ------------------------------------------------------------------ features
@pytest.fixture(scope="module")
def small():
    products, panel = simulate(n_products=25, n_weeks=120, seed=3)
    return products, panel


def test_features_do_not_use_future_data(small):
    products, panel = small
    cutoff = panel["week"].sort_values().unique()[70]
    base = build_features(products, panel)
    changed = panel.copy()
    future = changed["week"] > cutoff
    changed.loc[future, ["price", "demand", "n_suppliers", "in_shortage"]] = \
        changed.loc[future, ["price", "demand", "n_suppliers", "in_shortage"]].sample(frac=1, random_state=0).values
    alt = build_features(products, changed)
    cols = [c for c in RISK_FEATURES if c not in ("dosage_form", "ther_class")] + ["lag_1", "ma_4", "ma_13"]
    a, b = base[base["week"] <= cutoff][cols], alt[alt["week"] <= cutoff][cols]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_risk_label_means_onset_within_horizon(small):
    products, panel = small
    df = build_features(products, panel)
    H = SETTINGS.risk_horizon
    for pid, g in df.groupby("product_id"):
        onset = g["onset"].to_numpy()
        lab = g["risk_label"].to_numpy()
        for t in range(len(g) - H):
            if not np.isnan(lab[t]):
                assert lab[t] == float(onset[t + 1:t + H + 1].any())


# ------------------------------------------------------------------ optimizer
def _inputs(P=1, H=4, S=1, demand=100.0, price=1.0, short=False, alloc=0.0, inventory=0.0, budget=1e9, cap=1e6):
    return PlanInputs(
        inventory=np.full(P, inventory), prices=np.full((P, H), price), demand=np.full((P, H, S), demand),
        short=np.full((P, H, S), short), alloc=np.full((P, H, S), alloc), hold=np.full(P, price * 0.005),
        penalty=np.full(P, price * 2 + 0.3), salvage=np.full(P, price * 0.97), shelf_cap=np.full(P, cap),
        budget=budget)


def test_orders_cover_known_demand():
    x = solve_plan(_inputs(demand=100))
    assert x[0] == np.ceil(100 / FILL_NORMAL)


def test_buys_ahead_of_a_certain_shortage():
    inp = _inputs(demand=100, H=4)
    inp.short[:, 1:, :] = True          # shortage from week 2, nothing allocated
    x = solve_plan(inp)
    assert x[0] >= 4 * 100 / FILL_NORMAL - 1     # covers all 4 weeks up front


def test_never_orders_more_than_allocation_in_a_shortage():
    x = solve_plan(_inputs(demand=100, short=True, alloc=30))
    assert x[0] <= 31


def test_respects_weekly_budget():
    inp = _inputs(P=3, demand=100, price=2.0, budget=300)
    x = solve_plan(inp)
    assert x @ inp.prices[:, 0] <= 300 + 2 * 3       # rounding up adds at most one unit per product


def test_scenario_sampling_matches_quantiles():
    rng = np.random.default_rng(0)
    q = np.array([[[50, 80, 100, 120, 150]]], dtype=float)
    draws = sample_demand(q, 20000, rng)
    assert abs(np.median(draws) - 100) < 2
    assert abs(np.mean(draws <= 150) - 0.9) < 0.01


# ------------------------------------------------------------------ real-data loader
def test_real_panel_from_nadac_and_openfda_files(tmp_path):
    from ppo.sources import build_real_panel
    weeks = pd.date_range("2024-01-01", periods=30, freq="W-MON")
    rows = []
    for w in weeks[::4]:            # NADAC changes roughly monthly
        for ndc, desc, price in [("00002143380", "ACME 10 MG TAB", 0.50), ("11111222233", "ACME 10 MG TAB", 0.55),
                                 ("33333444455", "ZETA 5 MG VIAL", 12.0)]:
            rows.append({"NDC": ndc, "NDC Description": desc, "NADAC Per Unit": price,
                         "Effective Date": w.strftime("%m/%d/%Y"), "Pricing Unit": "EA", "OTC": "N",
                         "Explanation Code": "1", "Classification for Rate Setting": "G",
                         "As of Date": w.strftime("%m/%d/%Y")})
    nadac = tmp_path / "nadac.csv"
    pd.DataFrame(rows).to_csv(nadac, index=False)
    shortages = tmp_path / "shortages.json"
    shortages.write_text(json.dumps([{
        "package_ndc": "33333-4444-55", "generic_name": "Zeta", "status": "Resolved",
        "initial_posting_date": "03/04/2024", "update_date": "04/01/2024",
        "therapeutic_category": ["Oncology"]}]))
    products, panel = build_real_panel([nadac], shortages, min_weeks=10)
    assert set(products["description"]) == {"ACME 10 MG TAB", "ZETA 5 MG VIAL"}
    zeta = products.set_index("description").loc["ZETA 5 MG VIAL"]
    assert zeta["dosage_form"] == "injection" and zeta["critical"] == 1
    z = panel[panel["product_id"] == zeta["product_id"]].set_index("week")["in_shortage"]
    assert z[(z.index >= "2024-03-04") & (z.index <= "2024-04-01")].eq(1).all()
    assert z[z.index > "2024-04-01"].eq(0).all()
    acme_id = products.set_index("description").loc["ACME 10 MG TAB", "product_id"]
    acme = panel[panel["product_id"] == acme_id]
    assert acme["n_suppliers"].max() == 2                   # two labelers
    assert np.isclose(acme["price"].iloc[-1], 0.525)        # median of 0.50 and 0.55


# ------------------------------------------------------------------ end to end (quick)
def test_pipeline_smoke(small):
    from ppo.backtest import run_backtest, summarize
    from ppo.models import train_all
    products, panel = small
    df = build_features(products, panel)
    models = train_all(df)
    log, plans = run_backtest(products, df, models, policies=["par_level", "stochastic_risk"],
                              verbose=False, max_weeks=3)
    s = summarize(log)
    assert set(s.index) == {"par_level", "stochastic_risk"}
    assert (log["served"] <= log["demand"]).all() and (log["end_inventory"] >= 0).all()
    assert plans["risk_8w"].between(0, 1).all()
