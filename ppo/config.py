"""Project-wide settings. Every assumption that drives results lives here."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Settings:
    seed: int = 7

    # --- modelling horizons (weeks) ---
    risk_horizon: int = 8          # predict "shortage starts within the next 8 weeks"
    plan_horizon: int = 8          # optimizer looks 8 weeks ahead (same as the risk horizon)
    test_weeks: int = 52           # last 52 weeks are held out for testing and the backtest

    # --- economics (per unit dispensed) ---
    holding_rate_annual: float = 0.25   # cost of capital + storage + expiry risk, % of price per year
    lost_sale_markup: float = 1.0       # lost-sale penalty = price * (1 + markup) + dispensing margin
    dispensing_margin: float = 0.30     # $ lost per unit when a patient is turned away
    critical_multiplier: float = 2.0    # penalty multiplier for critical therapeutic classes
    critical_classes: tuple = ("oncology", "cardiovascular", "anti-infective")
    salvage_fraction: float = 0.97      # value of stock left at the end of the plan (still usable)

    # --- operating limits ---
    max_weeks_of_supply: float = 10.0   # shelf / expiry limit per product
    budget_multiplier: float = 1.5      # weekly budget = multiplier x average weekly spend
    n_scenarios: int = 30

    quantiles: tuple = field(default=(0.1, 0.3, 0.5, 0.7, 0.9))


SETTINGS = Settings()
