# Pharmacy Procurement Optimizer

**Forecast drug prices, demand and shortage risk, then decide what a pharmacy should order each week, using stochastic optimization so patients aren't turned away when drugs go into shortage.**

Machine learning (LightGBM) + operations research (scenario-based linear programming with Google OR-Tools), backtested week by week over a held-out year.

![Fill rates](results/fill_rates.png)

## Results (held-out test year, 120 products, simulated data*)

| Ordering policy | Demand served | Served **during shortages** | Critical drugs served | Units not dispensed | Total cost** |
|---|---|---|---|---|---|
| Pharmacy rule (order up to 2 weeks of recent demand) | 87.5% | 21.9% | 82.3% | 136,520 | $1,228,934 |
| Optimizer, single forecast | 72.1% | 15.1% | 67.2% | 305,431 | $1,690,158 |
| Optimizer, scenarios | 90.0% | 41.8% | 83.9% | 109,814 | $1,216,586 |
| **Optimizer, scenarios + shortage risk** | **90.2%** | **42.4%** | **84.0%** | **107,165** | **$1,215,766** |

**Headline:** compared with the common par-level rule, the full model turns away **21.5% fewer units** of medication, nearly **doubles the share of demand served during shortages** (21.9% → 42.4%), and costs **1.1% less** overall.

\* *Pharmacy-level dispensing data is not public, so the default run uses a built-in simulator (see [Data](#data)). The same pipeline runs on real CMS NADAC prices and FDA shortage records.*
\** *Purchases + holding + lost-sale penalty (2x the drug's price + $0.30 lost dispensing margin per unit, doubled for critical drugs) − value of stock left at the end.*

### What drives the improvement
- **Uncertainty matters more than forecasts.** The same optimizer fed a single "most likely" forecast performs *worst* of all (72% served). It plans for exactly the median demand and keeps no buffer, the classic "flaw of averages". Optimizing over 30 demand and supply scenarios fixes this.
- **Buying ahead of shortages.** During a shortage the wholesaler only *allocates* a small share of the pharmacy's normal usage, however much it orders. So the only defense is stock bought **before** the shortage. Before the 29 shortages in the test year, the optimizers held 6.3-6.6 weeks of stock vs 0.8 for the par rule.
- **The shortage-risk model adds a modest extra gain.** With identical demand scenarios, adding risk-based supply scenarios avoids a further **2.4%** of lost units. Much of the early-warning signal is already captured by the price forecasts, since prices tend to move around shortages.

![Example](results/shortage_example.png)

*One product through a shortage: the optimizer built stock while the risk was high and kept serving patients for about 9 weeks; the par rule ran out the first week.*

## How it works

```
 NADAC prices ─┐                         ┌─ Shortage risk (8 weeks ahead) ──┐
 FDA shortages ├─► weekly product panel ─┼─ Price change (8 weeks ahead) ───┼─► Scenario LP ─► weekly orders
 Demand ───────┘   (leakage-safe          └─ Demand quantiles (1-8 weeks) ───┘   (OR-Tools)
                    features)                                                       │
                                                         rolling 52-week backtest ◄─┘
```

### 1. Forecasting models (`ppo/models.py`)

| Model | Target | Result on held-out year | Baseline |
|---|---|---|---|
| Shortage risk (LightGBM classifier) | A shortage starts within 8 weeks | ROC-AUC **0.812**, PR-AUC **0.203** (random = 0.043); top-10% risk list hit rate 20% | Logistic regression: 0.761 / 0.113; rule "injectable or ≤ 2 suppliers": 0.604 / 0.054 |
| Price change (LightGBM regressor) | log price change over 8 weeks | Direction of large moves (>10%) correct **74%** of the time; average error 6.31% | "No change": 6.32% |
| Demand (5 LightGBM quantile models) | Units in each of the next 1-8 weeks | Well calibrated: the 10/30/50/70/90% forecasts cover 10/30/50/69/90% of outcomes; median error 52 units | 4-week moving average: 56 units |

![Risk model](results/risk_model.png)

**Features:** supplier count and recent exits, price level and percentile, 4/13/26-week price changes and volatility, generic/brand, dosage form, therapeutic class, shortage history, demand lags, moving averages and seasonality. Every feature uses only information available at decision time; this is unit-tested by shuffling all future data and confirming the features don't change.

### 2. Ordering optimizer (`ppo/optimizer.py`)
Each week, for all products at once, over an 8-week horizon and 30 scenarios:

- **Decision:** `x[p,k]` = units of product *p* to order in week *k*
- **Scenarios:** demand drawn from the quantile forecasts; supply drawn from the shortage-risk model (shortages start with the predicted probability and last about 14 weeks on average)
- **Supply rules:** normal weeks deliver about 98.5% of the order. In a shortage the wholesaler **allocates** at most 0-35% of recent usage, so `delivered ≤ min(order, allocation)`
- **Objective:** minimize expected purchase cost (using forecast prices) + holding cost (25%/year) + lost-sale penalty − value of stock left at the end
- **Constraints:** inventory balance per scenario, weekly purchasing budget, shelf/expiry limit (10 weeks of supply)
- **Solver:** OR-Tools GLOP. Only week 1's orders are placed; the plan is re-solved every week (rolling horizon).

### 3. Backtest (`ppo/backtest.py`)
The last 52 weeks are never used for training. Each week every policy orders using only past data; then actual deliveries (with real allocation limits during shortages), demand and prices are applied. All policies face the same weekly budget, and both scenario-based optimizers see identical demand scenarios (common random numbers), so differences come from the policies, not luck.

## Data

| Source | Used for | Access |
|---|---|---|
| **CMS NADAC** (National Average Drug Acquisition Cost), weekly | Drug prices per unit, generic/brand flag, number of labelers (suppliers) | data.medicaid.gov, CSV, public domain |
| **openFDA Drug Shortages API** | Shortage start/end dates, therapeutic class | api.fda.gov/drug/shortages.json, public domain |
| Pharmacy dispensing volumes | Weekly demand | Not public, so simulated (or bring your own file) |

**Simulated mode (default):** `ppo/simulate.py` generates 120 products over 3 years using the same schema. Shortages follow patterns reported in the FDA's 2019 report *Drug Shortages: Root Causes and Potential Solutions*: low-price generics, sterile injectables and products with few manufacturers fail most often, and a supplier leaving the market often comes before a shortage. These signals are deliberately only partly predictive.

**Real-data mode:**
```bash
python -m ppo.sources --fetch-shortages            # downloads all FDA shortage records to data/
# download NADAC yearly CSV files from data.medicaid.gov (search "NADAC") into data/
python -m ppo.pipeline --nadac data/nadac_2023.csv data/nadac_2024.csv data/nadac_2025.csv \
                       --shortages data/shortages.json
# optional: --demand my_demand.csv   (columns: product_id, week, units)
```
The loader converts FDA's 10-digit hyphenated NDCs to CMS's 11-digit format, groups NDCs into products, and takes the weekly median NADAC price across manufacturers.

## Run it

```bash
pip install -r requirements.txt
python -m ppo.pipeline            # about 4 minutes; writes metrics, tables and charts to results/
pytest -q                         # 18 tests
streamlit run app/streamlit_app.py
```

The **Streamlit dashboard** shows each week's order plan (shortage risk, expected price change, forecast demand, recommended order vs. par rule), the backtest results and model quality.

## Project structure
```
ppo/
  config.py      all assumptions in one place (costs, horizons, limits)
  simulate.py    simulated pharmacy dataset (prices, suppliers, shortages, demand, allocation)
  sources.py     real data: NADAC + openFDA loaders, NDC matching, weekly panel
  ndc.py         NDC normalization (10-digit FDA <-> 11-digit CMS)
  features.py    leakage-safe features and targets, time-based split
  models.py      shortage-risk, price and demand-quantile models with baselines
  optimizer.py   scenario LP (OR-Tools) and scenario sampling
  backtest.py    rolling 52-week simulation of four ordering policies
  pipeline.py    end-to-end run, results and charts
app/streamlit_app.py   dashboard
tests/test_core.py     NDC rules, no-leakage, label definition, optimizer behaviour, loader, smoke test
```

## Design decisions worth noting
- **Wholesaler allocation, not proportional fill.** An earlier version let the optimizer "beat" shortages by ordering 5x more, which doesn't work in reality. Modeling allocation as a share of historical usage made the results honest: you can only protect patients by buying *before* a shortage.
- **Calibrated probabilities.** The risk model is trained without class re-weighting so its scores work as probabilities in the scenarios (mean predicted 3.4% vs actual 4.3%).
- **Fair comparisons.** Same budget for every policy, credit for leftover stock, common random numbers.

## Limitations and next steps
- Results above are on simulated demand and supply. Run real-data mode to measure real prices and shortages; demand remains simulated unless you supply a dispensing file.
- Practical ordering rules such as package sizes, minimum order quantities and wholesaler contract tiers are not modeled.
- The risk model's early-warning signal is moderate (PR-AUC 0.20). Adding FDA recall/enforcement data and manufacturing-site inspections could strengthen it.
- Next: package-size integer constraints (MILP), multi-wholesaler sourcing, and a distributionally robust version of the ordering model.

## Tools
Python · pandas · NumPy · LightGBM · scikit-learn · Google OR-Tools · Matplotlib · Streamlit · pytest

## License
MIT. See [LICENSE](LICENSE). Data sources are U.S. government public-domain datasets.

**Author:** Surya Sasank Tadepalli
