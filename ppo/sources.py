"""Real public data: CMS NADAC drug prices + FDA drug shortages (openFDA).

Download (run on your own computer):
  * NADAC weekly files (CSV), one per year: data.medicaid.gov -> search "NADAC"
    Columns used: NDC, NDC Description, NADAC Per Unit, Effective Date, Pricing Unit,
                  Classification for Rate Setting (G = generic, B = brand), As of Date
  * FDA drug shortages:  python -m ppo.sources --fetch-shortages
    (pulls https://api.fda.gov/drug/shortages.json page by page into data/shortages.json)

Then build the same weekly panel the simulator produces:
  products, panel = build_real_panel(["data/nadac_2024.csv", ...], "data/shortages.json")

Pharmacy dispensing volumes are not public, so weekly demand is simulated for each real
product (or load your own permitted, de-identified dispensing file with load_demand_csv).
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, SETTINGS
from .ndc import product_code, to_ndc11
from .simulate import simulate_demand, supply_fill_from_shortage

OPENFDA_URL = "https://api.fda.gov/drug/shortages.json"
FORM_PATTERNS = [("injection", r"\b(INJ|VIAL|AMPUL|SYRINGE|SYR|IV)\b"), ("inhaler", r"\b(INH|INHAL|HFA|NEB)\b"),
                 ("oral liquid", r"\b(SOLN|SOL|SUSP|SYRUP|LIQ|ELIXIR)\b"), ("capsule", r"\b(CAP|CAPSULE)S?\b"),
                 ("tablet", r"\b(TAB|TABLET)S?\b")]


# ----------------------------------------------------------------------------- NADAC
def load_nadac(paths: list[str | Path]) -> pd.DataFrame:
    cols = {"NDC": "ndc", "NDC Description": "description", "NADAC Per Unit": "price",
            "Effective Date": "effective", "Classification for Rate Setting": "classification",
            "As of Date": "as_of"}
    frames = [pd.read_csv(p, dtype={"NDC": str}, usecols=list(cols), low_memory=False).rename(columns=cols)
              for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["ndc"] = df["ndc"].map(to_ndc11)
    df["effective"] = pd.to_datetime(df["effective"], format="%m/%d/%Y", errors="coerce")
    df["as_of"] = pd.to_datetime(df["as_of"], format="%m/%d/%Y", errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["ndc", "effective", "price"])
    # the same NDC appears in every weekly file; keep one row per (NDC, effective date)
    return df.sort_values("as_of").drop_duplicates(["ndc", "effective"], keep="last")


def dosage_form(description: str) -> str:
    text = description.upper()
    for form, pattern in FORM_PATTERNS:
        if re.search(pattern, text):
            return form
    return "other"


def _product_key(description: str) -> str:
    return re.sub(r"\s+", " ", description.upper()).strip()


# ----------------------------------------------------------------------------- openFDA
def fetch_shortages(out: Path = DATA_DIR / "shortages.json", page: int = 1000, pause: float = 0.3) -> Path:
    """Download every FDA drug-shortage record (openFDA limits pages to 1,000 records)."""
    records, skip = [], 0
    while True:
        query = urllib.parse.urlencode({"limit": page, "skip": skip})
        with urllib.request.urlopen(f"{OPENFDA_URL}?{query}", timeout=60) as resp:
            body = json.load(resp)
        batch = body.get("results", [])
        records.extend(batch)
        total = body.get("meta", {}).get("results", {}).get("total", len(records))
        skip += page
        if not batch or skip >= total:
            break
        time.sleep(pause)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records))
    print(f"saved {len(records):,} shortage records to {out}")
    return out


def load_shortages(path: str | Path) -> pd.DataFrame:
    """One row per shortage record: 9-digit product code, generic name, start, end, class."""
    raw = pd.DataFrame(json.loads(Path(path).read_text()))
    raw["ndc11"] = raw.get("package_ndc", pd.Series(dtype=str)).map(to_ndc11)
    raw["product9"] = raw["ndc11"].map(product_code)
    start = pd.to_datetime(raw.get("initial_posting_date"), errors="coerce", format="mixed")
    updated = pd.to_datetime(raw.get("update_date"), errors="coerce", format="mixed")
    status = raw.get("status", pd.Series("", index=raw.index)).fillna("").str.lower()
    resolved = status.str.contains("resolved")
    raw["start"] = start
    raw["end"] = np.where(resolved, updated, pd.NaT)           # open-ended if still current
    raw["generic_name"] = raw.get("generic_name", pd.Series("", index=raw.index)).fillna("").str.upper()
    cat = raw.get("therapeutic_category", pd.Series([[]] * len(raw)))
    raw["ther_class"] = cat.map(lambda c: str(c[0]).lower() if isinstance(c, list) and c else "other")
    return raw[["product9", "generic_name", "start", "end", "ther_class", "status"]].dropna(subset=["start"])


# ----------------------------------------------------------------------------- panel
def build_real_panel(nadac_paths: list, shortages_path: str | Path, min_weeks: int = 104,
                     max_products: int = 300, seed: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SETTINGS.seed if seed is None else seed)
    nadac = load_nadac(nadac_paths)
    nadac["key"] = nadac["description"].map(_product_key)
    nadac["labeler"] = nadac["ndc"].str[:5]
    nadac["product9"] = nadac["ndc"].map(product_code)
    weeks = pd.date_range(nadac["effective"].min().normalize(), nadac["effective"].max(), freq="W-MON")

    # weekly price per product = median NADAC across its NDCs (carry each price forward until it changes)
    pieces = []
    for key, g in nadac.groupby("key"):
        wide = (g.pivot_table(index="effective", columns="ndc", values="price", aggfunc="last")
                .reindex(weeks.union(g["effective"].unique())).sort_index().ffill().reindex(weeks))
        n_sup = wide.notna().T.groupby(g.drop_duplicates("ndc").set_index("ndc")["labeler"]).any().sum()
        pieces.append(pd.DataFrame({"key": key, "week": weeks, "price": wide.median(axis=1).to_numpy(),
                                    "n_suppliers": n_sup.reindex(weeks).to_numpy()}))
    panel = pd.concat(pieces, ignore_index=True).dropna(subset=["price"])

    counts = panel.groupby("key").size()
    keep = counts[counts >= min_weeks].index
    info = (nadac[nadac["key"].isin(keep)].groupby("key")
            .agg(generic=("classification", lambda s: int((s == "G").mean() > 0.5)),
                 product9=("product9", lambda s: set(s))))
    if len(info) > max_products:     # a pharmacy-sized formulary; sample reproducibly
        info = info.loc[rng.choice(info.index.to_numpy(), max_products, replace=False)]

    # map shortages to products: by 9-digit product code, else by generic name in the description
    sh = load_shortages(shortages_path)
    flags, classes = {}, {}
    for key, row in info.iterrows():
        hit = sh[sh["product9"].isin(row["product9"])]
        if hit.empty:
            first_word = key.split(" ")[0]
            hit = sh[sh["generic_name"].str.split(" ").str[0] == first_word]
        classes[key] = hit["ther_class"].mode().iat[0] if not hit.empty else "other"
        flag = np.zeros(len(weeks), dtype=int)
        for _, ev in hit.iterrows():
            end = ev["end"] if pd.notna(ev["end"]) else weeks[-1]
            flag |= ((weeks >= ev["start"]) & (weeks <= end)).astype(int)
        flags[key] = flag

    products = info.reset_index().rename(columns={"key": "description"}).drop(columns="product9")
    products.insert(0, "product_id", [f"R{i:04d}" for i in range(len(products))])
    products["dosage_form"] = products["description"].map(dosage_form)
    products["ther_class"] = products["description"].map(classes)
    products["critical"] = products["ther_class"].str.contains(
        "|".join(SETTINGS.critical_classes + ("antibacter", "antineoplast", "cardio")), case=False).astype(int)

    panel = panel[panel["key"].isin(products["description"])].copy()
    panel = (products[["product_id", "description"]].merge(weeks.to_frame(name="week"), how="cross")
             .merge(panel, left_on=["description", "week"], right_on=["key", "week"], how="left"))
    panel["price"] = panel.groupby("product_id")["price"].ffill().bfill()
    panel["n_suppliers"] = panel.groupby("product_id")["n_suppliers"].ffill().fillna(1).clip(lower=1)
    id_to_key = dict(zip(products["product_id"], products["description"]))
    panel["in_shortage"] = np.concatenate([flags[id_to_key[p]] for p in products["product_id"]])
    typical_price = panel.groupby("product_id", sort=False)["price"].median().to_numpy()
    demand = simulate_demand(products, weeks, rng, unit_price=typical_price)
    panel["demand"] = demand.ravel()
    panel["supply_fill"] = supply_fill_from_shortage(panel["in_shortage"].to_numpy(), rng).round(3)
    cols = ["product_id", "week", "price", "n_suppliers", "in_shortage", "demand", "supply_fill"]
    return products, panel[cols]


def load_demand_csv(path: str | Path, panel: pd.DataFrame) -> pd.DataFrame:
    """Replace simulated demand with your own weekly file: product_id, week, units."""
    own = pd.read_csv(path, parse_dates=["week"])
    out = panel.drop(columns="demand").merge(own.rename(columns={"units": "demand"}),
                                             on=["product_id", "week"], how="left")
    out["demand"] = out["demand"].fillna(0).astype(int)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-shortages", action="store_true")
    if ap.parse_args().fetch_shortages:
        fetch_shortages()
