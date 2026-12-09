"""Three forecasting models, each compared against a simple baseline on held-out weeks.

1. Shortage risk  - P(shortage starts within 8 weeks), LightGBM classifier
                    baselines: logistic regression; rule "injectable or <= 2 suppliers"
2. Price change   - log(price in 4 weeks / price now), LightGBM regressor
                    baseline: no change (today's NADAC price persists)
3. Demand         - quantiles (10/30/50/70/90%) of units in each of the next 4 weeks,
                    LightGBM quantile regressors; baseline: 4-week moving average
"""
from __future__ import annotations

from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, mean_absolute_error,
                             roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import SETTINGS
from .features import (CATEGORICAL, DEMAND_FEATURES, PRICE_FEATURES, RISK_FEATURES, demand_frame,
                       time_split)

LGB_BASE = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                random_state=SETTINGS.seed, verbose=-1)


@dataclass
class Models:
    risk: lgb.LGBMClassifier
    price: lgb.LGBMRegressor
    demand: dict = field(default_factory=dict)     # quantile -> regressor
    metrics: dict = field(default_factory=dict)


def _pinball(y, q_pred, q):
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def _precision_at(y, p, frac=0.1):
    k = max(1, int(len(p) * frac))
    top = np.argsort(-p)[:k]
    return float(np.mean(np.asarray(y)[top]))


def train_risk(df: pd.DataFrame, metrics: dict) -> lgb.LGBMClassifier:
    tr, te, _ = time_split(df, gap_weeks=SETTINGS.risk_horizon)
    d_tr = df[tr & df["risk_label"].notna()]
    d_te = df[te & df["risk_label"].notna()]
    y_tr, y_te = d_tr["risk_label"].astype(int), d_te["risk_label"].astype(int)

    # no class re-weighting: keeps the scores usable as probabilities for the optimizer
    model = lgb.LGBMClassifier(**LGB_BASE)
    model.fit(d_tr[RISK_FEATURES], y_tr)
    p = model.predict_proba(d_te[RISK_FEATURES])[:, 1]

    num = [c for c in RISK_FEATURES if c not in CATEGORICAL]
    logreg = make_pipeline(
        ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                           ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)]),
        LogisticRegression(max_iter=2000, class_weight="balanced"))
    as_obj = {c: "object" for c in CATEGORICAL}
    logreg.fit(d_tr[RISK_FEATURES].astype(as_obj), y_tr)
    p_lr = logreg.predict_proba(d_te[RISK_FEATURES].astype(as_obj))[:, 1]
    rule = ((d_te["dosage_form"] == "injection") | (d_te["n_suppliers"] <= 2)).astype(float).to_numpy()

    metrics["risk"] = {
        "test_rows": int(len(d_te)), "test_positive_rate": float(y_te.mean()),
        "lightgbm_mean_predicted": float(p.mean()), "lightgbm_brier": float(brier_score_loss(y_te, p)),
        **{f"{name}_{m}": f(y_te, s) for name, s in [("lightgbm", p), ("logistic", p_lr), ("rule", rule)]
           for m, f in [("roc_auc", roc_auc_score), ("pr_auc", average_precision_score),
                        ("precision_top10pct", _precision_at)]},
    }
    return model


def risk_probability(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(X[RISK_FEATURES])[:, 1]


def train_price(df: pd.DataFrame, metrics: dict) -> lgb.LGBMRegressor:
    tr, te, _ = time_split(df, gap_weeks=SETTINGS.plan_horizon)
    d_tr, d_te = df[tr & df["price_target"].notna()], df[te & df["price_target"].notna()]
    model = lgb.LGBMRegressor(**LGB_BASE)
    model.fit(d_tr[PRICE_FEATURES], d_tr["price_target"])
    pred = model.predict(d_te[PRICE_FEATURES])
    y = d_te["price_target"].to_numpy()
    big = np.abs(y) > 0.10
    metrics["price"] = {
        "mae_pct_lightgbm": float(mean_absolute_error(y, pred) * 100),
        "mae_pct_no_change": float(np.mean(np.abs(y)) * 100),
        "big_moves_share": float(big.mean()),
        "big_moves_direction_accuracy": float(np.mean(np.sign(pred[big]) == np.sign(y[big]))) if big.any() else None,
    }
    return model


def train_demand(df: pd.DataFrame, metrics: dict) -> dict:
    stacked = demand_frame(df)
    tr, te, _ = time_split(stacked, gap_weeks=SETTINGS.plan_horizon)
    d_tr, d_te = stacked[tr & stacked["demand_target"].notna()], stacked[te & stacked["demand_target"].notna()]
    models, m = {}, {}
    for q in SETTINGS.quantiles:
        reg = lgb.LGBMRegressor(objective="quantile", alpha=q, **LGB_BASE)
        reg.fit(d_tr[DEMAND_FEATURES], d_tr["demand_target"])
        pred = reg.predict(d_te[DEMAND_FEATURES])
        m[f"coverage_q{int(q * 100)}"] = float(np.mean(d_te["demand_target"] <= pred))
        if q == 0.5:
            m["mae_lightgbm_median"] = float(mean_absolute_error(d_te["demand_target"], pred))
            m["pinball_q50_lightgbm"] = _pinball(d_te["demand_target"].to_numpy(), pred, 0.5)
        models[q] = reg
    m["mae_moving_avg_4w"] = float(mean_absolute_error(d_te["demand_target"], d_te["ma_4"]))
    m["pinball_q50_moving_avg"] = _pinball(d_te["demand_target"].to_numpy(), d_te["ma_4"].to_numpy(), 0.5)
    metrics["demand"] = m
    return models


def train_all(df: pd.DataFrame) -> Models:
    metrics: dict = {}
    risk = train_risk(df, metrics)
    price = train_price(df, metrics)
    demand = train_demand(df, metrics)
    return Models(risk=risk, price=price, demand=demand, metrics=metrics)


def demand_quantiles(models: Models, rows: pd.DataFrame) -> np.ndarray:
    """Return array [n_products, horizon, n_quantiles] of non-negative, non-crossing forecasts."""
    stacked = demand_frame(rows)
    n, H = len(rows), SETTINGS.plan_horizon
    preds = np.stack([models.demand[q].predict(stacked[DEMAND_FEATURES]) for q in SETTINGS.quantiles], axis=1)
    preds = np.sort(np.clip(preds, 0, None), axis=1)
    return preds.reshape(H, n, -1).transpose(1, 0, 2)
