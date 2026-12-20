#!/usr/bin/env python3
"""Génère un échantillon SYNTHÉTIQUE au même schéma que FreshRetailNet-50K.

Sert à développer et tester les pipelines (Phases 3-5) sans attendre le vrai
téléchargement. Ne JAMAIS l'utiliser pour des résultats : les données sont fictives.

  python scripts/make_sample_data.py --series 300 --days 90
  -> data/sample/train.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HOUR_PROFILE = np.array([0, 0, 0, 0, 0, 0.5, 1, 2, 3, 3, 2, 2, 2.5, 2, 1.5, 1.5, 2, 3, 4, 3.5, 2.5, 1.5, 0.5, 0.1])
HOUR_PROFILE = HOUR_PROFILE / HOUR_PROFILE.sum()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=int, default=300)
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--out", default="data/sample/train.parquet")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    n_stores, n_products = max(5, a.series // 10), max(10, a.series // 3)
    pairs = {(int(rng.integers(n_stores)), int(rng.integers(n_products))) for _ in range(a.series * 2)}
    pairs = list(pairs)[: a.series]
    start = pd.Timestamp("2024-03-28")
    rows = []
    for store, prod in pairs:
        base = rng.gamma(2.0, 3.0)
        stock_cap = base * rng.uniform(0.8, 1.8)
        cat1 = prod % 5
        for d in range(a.days):
            day = start + pd.Timedelta(days=d)
            wd = day.weekday()
            holiday = int(rng.random() < 0.05)
            discount = float(rng.choice([1.0, 1.0, 1.0, 0.9, 0.8]))
            temp = 15 + 10 * np.sin(d / 90 * np.pi) + rng.normal(0, 2)
            precpt = float(max(0, rng.normal(0, 2)))
            demand = base * (1.25 if wd >= 5 else 1.0) * (1.4 if discount < 1 else 1.0) * (1 + 0.02 * (temp - 20)) * rng.lognormal(0, 0.2)
            latent = demand * HOUR_PROFILE
            hourly = rng.poisson(latent * 5) / 5.0
            cum, status, sales = 0.0, np.zeros(24, dtype=np.int32), hourly.copy()
            for h in range(24):
                if cum >= stock_cap:
                    status[h], sales[h] = 1, 0.0   # rupture : la demande est censurée
                else:
                    cum += sales[h]
            rows.append({
                "city_id": store % 18, "store_id": store, "management_group_id": store % 4,
                "first_category_id": cat1, "second_category_id": cat1 * 10 + prod % 3,
                "third_category_id": cat1 * 100 + prod % 7, "product_id": prod,
                "dt": day.strftime("%Y-%m-%d"), "sale_amount": float(sales.sum()),
                "hours_sale": sales.tolist(), "stock_hour6_22_cnt": int(status[6:22].sum()),
                "hours_stock_status": status.tolist(), "discount": discount,
                "holiday_flag": holiday, "activity_flag": int(discount < 1), "precpt": precpt,
                "avg_temperature": float(temp), "avg_humidity": float(rng.uniform(40, 90)),
                "avg_wind_level": float(rng.uniform(0, 4)),
            })
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out, index=False)
    print(f"{len(rows)} lignes synthétiques -> {out}")


if __name__ == "__main__":
    main()
