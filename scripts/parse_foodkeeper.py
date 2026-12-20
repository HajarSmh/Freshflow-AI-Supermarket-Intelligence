#!/usr/bin/env python3
"""Aplatit foodkeeper.json (USDA) en CSV exploitable : durées de conservation en jours.

Sortie : data/raw/foodkeeper/foodkeeper_products.csv
"""
import json
import sys
from pathlib import Path

import pandas as pd

SRC = Path("data/raw/foodkeeper/foodkeeper.json")
DST = Path("data/raw/foodkeeper/foodkeeper_products.csv")

METRIC_DAYS = {"hour": 1 / 24, "day": 1, "week": 7, "month": 30, "year": 365}


def sheet_to_df(sheet: dict) -> pd.DataFrame:
    """Une ligne FoodKeeper = liste de dictionnaires à une clé : on les fusionne."""
    rows = []
    for row in sheet.get("data", []):
        merged = {}
        for cell in row:
            merged.update(cell)
        rows.append(merged)
    return pd.DataFrame(rows)


def to_days(value, metric):
    if pd.isna(value) or pd.isna(metric):
        return float("nan")
    m = str(metric).strip().lower().rstrip("s")
    factor = METRIC_DAYS.get(m)
    try:
        return float(value) * factor if factor is not None else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def duration_days(df: pd.DataFrame, prefix: str, side: str) -> pd.Series:
    """Durée en jours pour un préfixe (ex. 'Refrigerate') et un côté ('Min'/'Max')."""
    val, met = f"{prefix}_{side}", f"{prefix}_Metric"
    if val not in df.columns or met not in df.columns:
        return pd.Series(float("nan"), index=df.index)
    return pd.Series([to_days(v, m) for v, m in zip(df[val], df[met])], index=df.index)


def main() -> int:
    if not SRC.exists():
        print(f"{SRC} introuvable : lancez d'abord scripts/download_data.py", file=sys.stderr)
        return 1
    sheets = {s["name"]: sheet_to_df(s) for s in json.loads(SRC.read_text(encoding="utf-8"))["sheets"]}
    print("Feuilles :", {k: v.shape for k, v in sheets.items()})

    prod = sheets["Product"].copy()
    cat = sheets.get("Category")
    if cat is not None and {"ID", "Category_Name"} <= set(cat.columns):
        prod = prod.merge(cat[["ID", "Category_Name"]].rename(columns={"ID": "Category_ID"}),
                          on="Category_ID", how="left")

    # On privilégie la durée "à partir de la date d'achat" (DOP_) quand elle existe.
    for label, prefixes in {"refrigerate": ["DOP_Refrigerate", "Refrigerate"],
                            "pantry": ["DOP_Pantry", "Pantry"],
                            "freeze": ["DOP_Freeze", "Freeze"]}.items():
        for side in ("Min", "Max"):
            series = [duration_days(prod, p, side) for p in prefixes]
            prod[f"{label}_days_{side.lower()}"] = series[0].fillna(series[1])

    keep = [c for c in ["ID", "Category_ID", "Category_Name", "Name", "Name_subtitle", "Keywords"] if c in prod.columns]
    keep += [c for c in prod.columns if c.endswith(("_days_min", "_days_max"))]
    prod[keep].to_csv(DST, index=False)
    print(f"{len(prod)} produits -> {DST}")
    print(prod[keep].describe(include="all").T.head(15))
    return 0


if __name__ == "__main__":
    sys.exit(main())
