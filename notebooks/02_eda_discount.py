#!/usr/bin/env python3
"""Complément EDA : effet des remises corrigé du biais produit + anomalie discount == 0.

  python notebooks/02_eda_discount.py            # vrai jeu
  python notebooks/02_eda_discount.py data/sample

Principe : pour chaque série (magasin, produit), on prend comme référence la vente moyenne
des jours SANS remise et SANS rupture, puis on mesure les ventes relatives = ventes / référence.
Cela compare chaque série à elle-même et évite de comparer des produits différents.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/freshretailnet")
OUT = Path("data/eda")
OUT.mkdir(parents=True, exist_ok=True)
LINES: list[str] = []


def say(t: str = "") -> None:
    print(t)
    LINES.append(t)


cols = ["store_id", "product_id", "first_category_id", "dt", "sale_amount",
        "stock_hour6_22_cnt", "discount", "activity_flag", "holiday_flag"]
df = pq.read_table(RAW / "train.parquet", columns=cols).to_pandas()
key = ["store_id", "product_id"]

say("# Complément EDA : remises\n")

# --- 1. discount == 0 : code spécial ?
z = df[df["discount"] == 0]
say("## 1. Lignes avec discount == 0")
say(f"- {len(z):,} lignes ({len(z) / len(df):.2%}) sur {z.groupby(key).ngroups:,} séries et {z['product_id'].nunique()} produits")
say(f"- Ventes moyennes : {z['sale_amount'].mean():.2f} (global : {df['sale_amount'].mean():.2f}) | activity_flag moyen : {z['activity_flag'].mean():.2f} | part avec rupture : {(z['stock_hour6_22_cnt'] > 0).mean():.1%}")
say(f"- Catégories les plus concernées : " + ", ".join(f"cat {k}: {v:,}" for k, v in z["first_category_id"].value_counts().head(5).items()))
say(f"- Jours les plus concernés : " + ", ".join(f"{k.date()}: {v:,}" for k, v in pd.to_datetime(z["dt"]).value_counts().head(3).items()))

# --- 2. effet relatif par tranche de remise (hors discount == 0)
d = df[df["discount"] > 0].copy()
ref = (d[(d["discount"] >= 0.999) & (d["stock_hour6_22_cnt"] == 0)]
       .groupby(key)["sale_amount"].mean().rename("ref"))
d = d.join(ref, on=key)
d = d[d["ref"] > 0]
d["rel"] = d["sale_amount"] / d["ref"]
bins = [0, 0.5, 0.7, 0.9, 0.999, 1.0]
labels = ["<=0.5", "0.5-0.7", "0.7-0.9", "0.9-0.999", "aucune (1.0)"]
d["tranche"] = pd.cut(d["discount"], bins=bins, labels=labels, include_lowest=True)

say("\n## 2. Ventes relatives à la référence de la série (jours sans remise ni rupture = 1.00)")
say(f"- Séries avec référence exploitable : {d.groupby(key).ngroups:,}")
rows = []
for t, g in d.groupby("tranche", observed=True):
    sans_rupture = g[g["stock_hour6_22_cnt"] == 0]
    rows.append((t, len(g), g["rel"].mean(), g["rel"].median(), sans_rupture["rel"].mean(), (g["stock_hour6_22_cnt"] > 0).mean()))
tab = pd.DataFrame(rows, columns=["tranche", "n", "rel_moy", "rel_med", "rel_moy_sans_rupture", "part_rupture"])
try:
    say(tab.to_markdown(index=False, floatfmt=".3f"))
except ImportError:  # tabulate absent
    say(tab.round(3).to_string(index=False))
say("- Lecture : rel_moy_sans_rupture compare des jours sans rupture, donc moins biaisé par la censure ; "
    "une valeur > 1 pour une tranche indique une hausse des ventes par rapport au niveau habituel de la même série.")

# --- 3. jours fériés, toujours relatifs à la série
h = d[d["discount"] >= 0.999].groupby("holiday_flag")["rel"].mean()
say("\n## 3. Jour férié (jours sans remise), ventes relatives : " + ", ".join(f"{'férié' if k else 'normal'} {v:.3f}" for k, v in h.items()))

(OUT / "report_discount.md").write_text("\n".join(LINES), encoding="utf-8")
print(f"\nRapport : {OUT / 'report_discount.md'}")  