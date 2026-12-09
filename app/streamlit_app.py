"""Pharmacy Procurement Optimizer dashboard.

Run the pipeline first (python -m ppo.pipeline), then:  streamlit run app/streamlit_app.py
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "results"
POLICY_NAMES = {"par_level": "Pharmacy rule (2-week par)", "deterministic_lp": "Optimizer, single forecast",
                "stochastic_no_risk": "Optimizer, scenarios", "stochastic_risk": "Optimizer, scenarios + risk"}

st.set_page_config(page_title="Pharmacy Procurement Optimizer", layout="wide")


@st.cache_data
def load():
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    products = pd.read_csv(RESULTS / "products.csv")
    plans = pd.read_csv(RESULTS / "weekly_plans.csv.gz", parse_dates=["week"])
    summary = pd.read_csv(RESULTS / "backtest_summary.csv", index_col=0)
    return metrics, products, plans, summary


if not (RESULTS / "metrics.json").exists():
    st.error("No results yet. Run `python -m ppo.pipeline` first.")
    st.stop()

metrics, products, plans, summary = load()
head = metrics["headline"]

st.title("Pharmacy Procurement Optimizer")
st.caption(f"Data: {head['data_source']}. Forecasts drug prices, demand and shortage risk, "
           "then plans weekly orders with a scenario-based optimization model.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Units not dispensed vs. pharmacy rule", f"{head['lost_units_change_pct']:.1f}%")
c2.metric("Demand served during shortages", f"{100 * head['fill_rate_in_shortage']['optimizer']:.1f}%",
          f"{100 * (head['fill_rate_in_shortage']['optimizer'] - head['fill_rate_in_shortage']['par_level']):.1f} pts")
c3.metric("Total cost vs. pharmacy rule", f"{head['total_cost_change_pct']:.1f}%")
c4.metric("Shortage-risk model PR-AUC", f"{metrics['models']['risk']['lightgbm_pr_auc']:.3f}",
          f"vs {metrics['models']['risk']['test_positive_rate']:.3f} random")

tab_plan, tab_backtest, tab_models = st.tabs(["Weekly order plan", "Backtest results", "Model quality"])

with tab_plan:
    weeks = sorted(plans["week"].dt.date.unique())
    week = st.select_slider("Planning week", options=weeks, value=weeks[-1])
    view = (plans[plans["week"].dt.date == week].merge(products, on="product_id")
            .assign(risk_pct=lambda d: 100 * d["risk_8w"], price_change_pct=lambda d: 100 * d["price_change_4w"]))
    col_a, col_b = st.columns([1, 3])
    critical_only = col_a.checkbox("Critical drugs only")
    min_risk = col_a.slider("Minimum shortage risk (%)", 0, 100, 0)
    if critical_only:
        view = view[view["critical"] == 1]
    view = view[view["risk_pct"] >= min_risk].sort_values("risk_pct", ascending=False)
    col_b.dataframe(
        view[["product_id", "description", "ther_class", "risk_pct", "price_change_pct", "demand_p50_next",
              "order_stochastic_risk", "order_par_level"]].rename(columns={
                  "product_id": "ID", "description": "Product", "ther_class": "Class",
                  "risk_pct": "Shortage risk, 8 wks (%)", "price_change_pct": "Expected price change (%)",
                  "demand_p50_next": "Forecast demand next wk", "order_stochastic_risk": "Optimizer order",
                  "order_par_level": "Par-rule order"}),
        hide_index=True, width="stretch",
        column_config={"Shortage risk, 8 wks (%)": st.column_config.ProgressColumn(format="%.1f", min_value=0,
                                                                                    max_value=100),
                       "Expected price change (%)": st.column_config.NumberColumn(format="%.1f"),
                       "Forecast demand next wk": st.column_config.NumberColumn(format="%.0f")})
    st.caption("Optimizer orders are higher than the par rule when a shortage or price rise is likely "
               "(buying ahead), and lower when stock on hand already covers expected demand.")

with tab_backtest:
    table = summary.rename(index=POLICY_NAMES)[
        ["fill_rate", "fill_rate_in_shortage", "fill_rate_critical", "lost_units", "purchase_cost",
         "holding_cost", "lost_sale_cost", "total_cost", "avg_weeks_of_supply"]]
    st.dataframe(table.style.format({"fill_rate": "{:.1%}", "fill_rate_in_shortage": "{:.1%}",
                                     "fill_rate_critical": "{:.1%}", "lost_units": "{:,.0f}",
                                     "purchase_cost": "${:,.0f}", "holding_cost": "${:,.0f}",
                                     "lost_sale_cost": "${:,.0f}", "total_cost": "${:,.0f}",
                                     "avg_weeks_of_supply": "{:.2f}"}), width="stretch")
    for img in ["fill_rates.png", "cumulative_lost_units.png", "shortage_example.png"]:
        if (RESULTS / img).exists():
            st.image(str(RESULTS / img), width="stretch")

with tab_models:
    m = metrics["models"]
    st.subheader("Shortage risk (shortage starts within 8 weeks)")
    st.dataframe(pd.DataFrame({
        "ROC-AUC": [m["risk"][f"{k}_roc_auc"] for k in ("rule", "logistic", "lightgbm")],
        "PR-AUC": [m["risk"][f"{k}_pr_auc"] for k in ("rule", "logistic", "lightgbm")],
        "Hit rate in top 10%": [m["risk"][f"{k}_precision_top10pct"] for k in ("rule", "logistic", "lightgbm")],
    }, index=["Rule: injectable or <= 2 suppliers", "Logistic regression", "LightGBM"]).style.format("{:.3f}"))
    if (RESULTS / "risk_model.png").exists():
        st.image(str(RESULTS / "risk_model.png"), width=520)
    st.subheader("Price and demand forecasts")
    st.json({"price": m["price"], "demand": m["demand"]})
