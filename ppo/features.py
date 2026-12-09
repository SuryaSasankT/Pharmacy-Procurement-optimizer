"""Feature engineering for the weekly product panel.

Convention: a row for (product, week t) describes what is known at the END of week t.
Every target refers to weeks after t, so no future information leaks into the features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SETTINGS

CATEGORICAL = ["dosage_form", "ther_class"]
RISK_FEATURES = ["generic", "critical", "dosage_form", "ther_class", "log_price", "price_rank",
                 "ret_4", "ret_13", "ret_26", "vol_13", "n_suppliers", "d_sup_13", "d_sup_26",
                 "in_shortage", "past_shortages", "weeks_since_shortage"]
PRICE_FEATURES = RISK_FEATURES + ["weeks_in_shortage"]
DEMAND_FEATURES = ["horizon", "lag_1", "lag_2", "lag_4", "ma_4", "ma_13", "ma_52", "woy_sin", "woy_cos",
                   "ther_class", "dosage_form", "in_shortage"]


def build_features(products: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    df = panel.merge(products, on="product_id", how="left").sort_values(["product_id", "week"])
    df = df.reset_index(drop=True)
    g = df.groupby("product_id", sort=False)

    df["log_price"] = np.log(df["price"])
    for k in (4, 13, 26):
        df[f"ret_{k}"] = df["log_price"] - g["log_price"].shift(k)
    df["vol_13"] = g["log_price"].diff().groupby(df["product_id"]).rolling(13, min_periods=4).std() \
        .reset_index(level=0, drop=True)
    df["price_rank"] = df.groupby("week")["price"].rank(pct=True)     # cheap products squeeze margins
    for k in (13, 26):
        df[f"d_sup_{k}"] = df["n_suppliers"] - g["n_suppliers"].shift(k)

    onset = (df["in_shortage"].eq(1) & g["in_shortage"].shift(1).fillna(0).eq(0)).astype(int)
    df["onset"] = onset
    df["past_shortages"] = onset.groupby(df["product_id"]).cumsum() - onset   # before this week
    last_short_week = df["week"].where(df["in_shortage"].eq(1)).groupby(df["product_id"]).ffill()
    df["weeks_since_shortage"] = ((df["week"] - last_short_week).dt.days / 7).fillna(260).clip(upper=260)
    run_id = (df["in_shortage"] != g["in_shortage"].shift(1)).groupby(df["product_id"]).cumsum()
    df["weeks_in_shortage"] = df.groupby(["product_id", run_id]).cumcount().add(1) * df["in_shortage"]

    for k in (1, 2, 4):
        df[f"lag_{k}"] = g["demand"].shift(k - 1)           # lag_1 = this week's demand
    for k in (4, 13, 52):
        df[f"ma_{k}"] = g["demand"].rolling(k, min_periods=1).mean().reset_index(level=0, drop=True)
    woy = df["week"].dt.isocalendar().week.astype(float)
    df["woy_sin"], df["woy_cos"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)

    # ---- targets (future only) ----
    H = SETTINGS.risk_horizon
    fut_onset = sum(g["onset"].shift(-k) for k in range(1, H + 1))
    full_window = g["week"].shift(-H).notna()
    df["risk_label"] = np.where(full_window, (fut_onset > 0).astype(float), np.nan)
    df.loc[df["in_shortage"].eq(1), "risk_label"] = np.nan    # only score products not already short
    hp = SETTINGS.plan_horizon
    df["price_target"] = g["log_price"].shift(-hp) - df["log_price"]

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


def demand_frame(df: pd.DataFrame, horizons=range(1, SETTINGS.plan_horizon + 1)) -> pd.DataFrame:
    """Stack the panel once per forecast horizon h, with target = demand in week t+h."""
    g = df.groupby("product_id", sort=False)
    parts = []
    for h in horizons:
        part = df.copy()
        part["horizon"] = h
        part["demand_target"] = g["demand"].shift(-h)
        target_week = part["week"] + pd.Timedelta(weeks=h)
        woy = target_week.dt.isocalendar().week.astype(float)   # seasonality of the target week
        part["woy_sin"], part["woy_cos"] = np.sin(2 * np.pi * woy / 52), np.cos(2 * np.pi * woy / 52)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def time_split(df: pd.DataFrame, gap_weeks: int):
    """Train on weeks before the test period, leaving a gap so training targets never reach into it."""
    weeks = np.sort(df["week"].unique())
    test_start = weeks[-SETTINGS.test_weeks]
    train_end = test_start - np.timedelta64(7 * gap_weeks, "D")
    return df["week"] < train_end, df["week"] >= test_start, pd.Timestamp(test_start)
