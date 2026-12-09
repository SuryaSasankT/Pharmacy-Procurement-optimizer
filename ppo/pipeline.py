"""End-to-end run: data -> features -> models -> backtest -> results/ (JSON, CSV, charts).

  python -m ppo.pipeline                                   # simulated data (default, ~4 minutes)
  python -m ppo.pipeline --nadac data/nadac_*.csv --shortages data/shortages.json   # real prices
"""
from __future__ import annotations

import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import POLICIES, run_backtest, summarize
from .config import RESULTS_DIR, SETTINGS
from .features import build_features
from .models import train_all

LABELS = {"par_level": "Pharmacy rule (2-week par level)", "deterministic_lp": "Optimizer, single forecast",
          "stochastic_no_risk": "Optimizer, scenarios (no risk model)",
          "stochastic_risk": "Optimizer, scenarios + shortage risk"}
COLORS = {"par_level": "#9E9E9E", "deterministic_lp": "#E0A458", "stochastic_no_risk": "#7FA7D1",
          "stochastic_risk": "#1F4E79"}


def charts(summary: pd.DataFrame, log: pd.DataFrame, metrics: dict) -> None:
    pols = [p for p in POLICIES if p in summary.index]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for j, (col, title) in enumerate([("fill_rate", "All weeks"), ("fill_rate_in_shortage", "During drug shortages"),
                                      ("fill_rate_critical", "Critical drugs")]):
        vals = summary.loc[pols, col] * 100
        bars = ax[j].bar(range(len(pols)), vals, color=[COLORS[p] for p in pols])
        ax[j].bar_label(bars, fmt="%.1f%%", fontsize=9)
        ax[j].set_xticks(range(len(pols)), [LABELS[p].replace(", ", ",\n").replace(" (", "\n(") for p in pols],
                         fontsize=7.5)
        ax[j].set(title=f"Share of demand served: {title}", ylim=(0, 105), ylabel="%")
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "fill_rates.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for p in pols:
        cum = log[log["policy"] == p].groupby("week")["lost"].sum().cumsum() / 1000
        ax.plot(cum.index, cum.values, label=LABELS[p], color=COLORS[p], lw=2)
    ax.set(title="Cumulative units NOT dispensed (patients turned away), test year",
           ylabel="Thousand units", xlabel="")
    ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cumulative_lost_units.png", dpi=150); plt.close(fig)

    r = metrics["risk"]
    names = ["Rule: injectable or\n<= 2 suppliers", "Logistic\nregression", "LightGBM"]
    vals = [r["rule_pr_auc"], r["logistic_pr_auc"], r["lightgbm_pr_auc"]]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    bars = ax.bar(names, vals, color=["#9E9E9E", "#7FA7D1", "#1F4E79"])
    ax.axhline(r["test_positive_rate"], ls="--", c="crimson", label="Random guessing")
    ax.bar_label(bars, fmt="%.3f")
    ax.set(title="Shortage-risk model: PR-AUC on the held-out year\n(predicting a shortage within 8 weeks)",
           ylabel="PR-AUC (higher is better)")
    ax.legend(); fig.tight_layout(); fig.savefig(RESULTS_DIR / "risk_model.png", dpi=150); plt.close(fig)

    # one product through a real shortage: stock on hand, par rule vs full optimizer
    L = log.sort_values(["policy", "product_id", "week"])
    L["onset"] = L.groupby(["policy", "product_id"])["in_shortage"].diff().eq(1)
    cand = L[(L["policy"] == "stochastic_risk") & L["onset"]]
    if not cand.empty:
        gains = []
        for _, row in cand.iterrows():
            win = L[(L["product_id"] == row["product_id"]) & (L["week"] >= row["week"] - pd.Timedelta(weeks=10))
                    & (L["week"] <= row["week"] + pd.Timedelta(weeks=12))]
            lost = win.groupby("policy")["lost"].sum()
            gains.append((lost.get("par_level", 0) - lost.get("stochastic_risk", 0), row["product_id"], row["week"]))
        _, pid, onset = max(gains)
        win = L[(L["product_id"] == pid) & (L["week"] >= onset - pd.Timedelta(weeks=10))
                & (L["week"] <= onset + pd.Timedelta(weeks=12))]
        fig, ax = plt.subplots(figsize=(9, 4))
        short = win[win["policy"] == "par_level"].set_index("week")["in_shortage"]
        for w, s in short.items():
            if s:
                ax.axvspan(w - pd.Timedelta(days=3.5), w + pd.Timedelta(days=3.5), color="#F4CCCC", lw=0)
        for p in ["par_level", "stochastic_risk"]:
            d = win[win["policy"] == p].set_index("week")
            ax.plot(d.index, d["end_inventory"], label=f"{LABELS[p]}: stock on hand", color=COLORS[p], lw=2)
            ax.plot(d.index, d["lost"], ls=":", color=COLORS[p], label=f"{LABELS[p]}: units turned away")
        ax.plot(win[win["policy"] == "par_level"].groupby("week")["demand"].first(), color="black", lw=1,
                alpha=0.6, label="Weekly demand")
        ax.set(title=f"Example: product {pid} before and during a shortage (pink = shortage weeks)", ylabel="Units")
        ax.legend(fontsize=7, loc="upper right"); fig.autofmt_xdate(); fig.tight_layout()
        fig.savefig(RESULTS_DIR / "shortage_example.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nadac", nargs="*", help="NADAC CSV files (real prices)")
    ap.add_argument("--shortages", help="openFDA shortages JSON (from python -m ppo.sources --fetch-shortages)")
    ap.add_argument("--demand", help="optional CSV with your own weekly demand: product_id, week, units")
    args = ap.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)
    t0 = time.time()

    if args.nadac:
        from .sources import build_real_panel, load_demand_csv
        products, panel = build_real_panel(args.nadac, args.shortages)
        if args.demand:
            panel = load_demand_csv(args.demand, panel)
        source = "real NADAC prices + FDA shortages (simulated demand)" if not args.demand else "real data"
    else:
        from .simulate import simulate
        products, panel = simulate()
        source = "simulated"
    print(f"[1/4] data: {source}, {panel['product_id'].nunique()} products x {panel['week'].nunique()} weeks")

    df = build_features(products, panel)
    models = train_all(df)
    print(f"[2/4] models trained ({time.time() - t0:.0f}s)")

    log, plans = run_backtest(products, df, models)
    summary = summarize(log)
    print(f"[3/4] backtest done ({time.time() - t0:.0f}s)")

    base, full = summary.loc["par_level"], summary.loc["stochastic_risk"]
    headline = {
        "data_source": source,
        "lost_units_change_pct": 100 * (full["lost_units"] / base["lost_units"] - 1),
        "total_cost_change_pct": 100 * (full["total_cost"] / base["total_cost"] - 1),
        "fill_rate_in_shortage": {"par_level": base["fill_rate_in_shortage"], "optimizer": full["fill_rate_in_shortage"]},
        "risk_model_extra_lost_units_avoided_pct":
            100 * (1 - full["lost_units"] / summary.loc["stochastic_no_risk", "lost_units"]),
    }
    products.to_csv(RESULTS_DIR / "products.csv", index=False)
    summary.to_csv(RESULTS_DIR / "backtest_summary.csv")
    log.to_csv(RESULTS_DIR / "backtest_log.csv.gz", index=False)
    plans.to_csv(RESULTS_DIR / "weekly_plans.csv.gz", index=False)
    with open(RESULTS_DIR / "metrics.json", "w") as fh:
        json.dump({"headline": headline, "models": models.metrics, "settings": SETTINGS.__dict__}, fh,
                  indent=2, default=lambda v: float(v) if isinstance(v, (np.floating, np.integer)) else str(v))
    charts(summary, log, models.metrics)
    print(f"[4/4] results saved to {RESULTS_DIR} ({time.time() - t0:.0f}s)")
    print(summary.round(3).T.to_string())
    print(json.dumps(headline, indent=2, default=float))


if __name__ == "__main__":
    main()
