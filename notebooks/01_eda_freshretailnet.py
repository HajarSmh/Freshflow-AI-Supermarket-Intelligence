#!/usr/bin/env python3
"""Analyse exploratoire FreshRetailNet-50K (Phase 2).

  python notebooks/01_eda_freshretailnet.py                      # vrai jeu : data/raw/freshretailnet
  python notebooks/01_eda_freshretailnet.py data/sample          # échantillon synthétique

Sorties : data/eda/*.png et data/eda/report.md
Les cellules "# %%" s'ouvrent aussi dans VS Code / Jupyter.
"""
# %% Imports et chemins
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/freshretailnet")
OUT = Path("data/eda")
OUT.mkdir(parents=True, exist_ok=True)
LINES: list[str] = []


def say(text: str = "") -> None:
    print(text)
    LINES.append(text)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)


# %% 1. Chargement (colonnes scalaires seulement : les listes horaires sont traitées en flux plus bas)
pf = pq.ParquetFile(RAW / "train.parquet")
LIST_COLS = ["hours_sale", "hours_stock_status"]
scalar_cols = [c for c in pf.schema_arrow.names if c not in LIST_COLS]
df = pf.read(columns=scalar_cols).to_pandas()
df["dt"] = pd.to_datetime(df["dt"])
df["weekday"] = df["dt"].dt.dayofweek

say("# Analyse exploratoire FreshRetailNet-50K\n")
say("## 1. Structure")
say(f"- Lignes (magasin x produit x jour) : {len(df):,}")
say(f"- Magasins : {df.store_id.nunique()} | Produits : {df.product_id.nunique()} | Villes : {df.city_id.nunique()}")
say(f"- Séries (magasin, produit) : {df.groupby(['store_id', 'product_id']).ngroups:,}")
say(f"- Période : {df.dt.min().date()} -> {df.dt.max().date()} ({df.dt.nunique()} jours)")
nulls = df.isna().mean()
say(f"- Colonnes avec valeurs manquantes : {', '.join(f'{c} ({v:.1%})' for c, v in nulls[nulls > 0].items()) or 'aucune'}")

ev_path = RAW / "eval.parquet"
if ev_path.exists():
    ev = pq.read_table(ev_path, columns=["dt"]).to_pandas()
    ev["dt"] = pd.to_datetime(ev["dt"])
    say(f"- Fichier eval : {len(ev):,} lignes, {ev.dt.min().date()} -> {ev.dt.max().date()}")

# %% 2. Demande : distribution et concentration
say("\n## 2. Demande (sale_amount, valeurs normalisées)")
s = df["sale_amount"]
say(f"- Moyenne {s.mean():.3f} | médiane {s.median():.3f} | p95 {s.quantile(.95):.3f} | max {s.max():.3f}")
say(f"- Part de ventes nulles : {(s == 0).mean():.1%}")
by_prod = df.groupby("product_id")["sale_amount"].sum().sort_values(ascending=False)
top10 = by_prod.head(max(1, int(len(by_prod) * 0.1))).sum() / by_prod.sum()
say(f"- Concentration : les 10 % de produits les plus vendus font {top10:.1%} du volume (longue traîne)")

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(s.clip(upper=s.quantile(.99)), bins=60)
ax.set(title="Distribution de sale_amount (tronquée au p99)", xlabel="sale_amount", ylabel="lignes")
save(fig, "01_distribution_ventes.png")

# %% 3. Ruptures de stock et censure de la demande
say("\n## 3. Ruptures de stock (censure)")
so = df["stock_hour6_22_cnt"]
say(f"- Lignes avec au moins 1 h de rupture (6h-22h) : {(so > 0).mean():.1%}")
say(f"- Heures de rupture moyennes (6h-22h) : {so.mean():.2f} | lignes avec >= 8 h de rupture : {(so >= 8).mean():.1%}")
cat_so = df.groupby("first_category_id")["stock_hour6_22_cnt"].apply(lambda x: (x > 0).mean()).sort_values(ascending=False)
say("- Taux de lignes en rupture par catégorie (top 5) : " + ", ".join(f"cat {k}: {v:.1%}" for k, v in cat_so.head(5).items()))

bucket = pd.cut(so, [-1, 0, 2, 5, 8, 17], labels=["0 h", "1-2 h", "3-5 h", "6-8 h", ">8 h"])
cens = df.groupby(bucket, observed=True)["sale_amount"].mean()
say("- Ventes moyennes selon les heures de rupture : " + ", ".join(f"{k}: {v:.3f}" for k, v in cens.items()))
say("  -> à interpréter avec prudence : ventes observées != demande. En rupture, une vente nulle ou faible n'est pas une absence de demande (censure).")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
so.value_counts().sort_index().plot.bar(ax=axes[0])
axes[0].set(title="Heures de rupture (6h-22h) par ligne", xlabel="heures", ylabel="lignes")
cens.plot.bar(ax=axes[1], rot=0)
axes[1].set(title="Ventes moyennes selon la durée de rupture", ylabel="sale_amount")
save(fig, "02_ruptures.png")

# %% 4. Saisonnalité, promotions, jours fériés, météo
say("\n## 4. Facteurs explicatifs")
wd = df.groupby("weekday")["sale_amount"].mean()
names = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
say("- Ventes moyennes par jour : " + ", ".join(f"{names[i]} {v:.3f}" for i, v in wd.items()))
hol = df.groupby("holiday_flag")["sale_amount"].mean()
say("- Jour férié vs normal : " + ", ".join(f"{'férié' if k else 'normal'} {v:.3f}" for k, v in hol.items()))
disc = df.assign(d=df["discount"].round(2)).groupby("d")["sale_amount"].agg(["mean", "size"])
say("- Ventes selon la remise (1.0 = aucune) : " + ", ".join(f"{k}: {r['mean']:.3f} (n={int(r['size']):,})" for k, r in disc.iterrows() if r["size"] > 100))
for c in ["avg_temperature", "precpt", "avg_humidity", "avg_wind_level"]:
    if c in df:
        say(f"- Corrélation sale_amount ~ {c} : {df[['sale_amount', c]].corr().iloc[0, 1]:+.3f}")

daily = df.groupby("dt").agg(ventes=("sale_amount", "sum"), rupture=("stock_hour6_22_cnt", lambda x: (x > 0).mean()))
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
wd.plot.bar(ax=axes[0], rot=0); axes[0].set_xticklabels(names); axes[0].set(title="Ventes moyennes par jour de semaine")
disc[disc["size"] > 100]["mean"].plot.bar(ax=axes[1], rot=0); axes[1].set(title="Ventes moyennes selon la remise", xlabel="discount")
daily["ventes"].plot(ax=axes[2], title="Ventes totales par jour"); ax2 = axes[2].twinx()
daily["rupture"].plot(ax=ax2, color="tab:red", alpha=.6); ax2.set_ylabel("part en rupture", color="tab:red")
save(fig, "03_facteurs.png")

# %% 5. Profil horaire (traitement en flux des listes de 24 valeurs)
say("\n## 5. Profil horaire")
sale_h, stock_h, n_rows = np.zeros(24), np.zeros(24), 0
sum_ok, cnt_ok, n_checked = 0, 0, 0
for batch in pf.iter_batches(batch_size=200_000, columns=LIST_COLS + ["sale_amount", "stock_hour6_22_cnt"]):
    hs, st = batch.column("hours_sale"), batch.column("hours_stock_status")
    n = len(hs)
    a = hs.flatten().to_numpy(zero_copy_only=False)
    b = st.flatten().to_numpy(zero_copy_only=False)
    if a.size != n * 24 or b.size != n * 24:
        continue  # liste de longueur inattendue : lot ignoré
    a, b = a.reshape(n, 24), b.reshape(n, 24)
    sale_h += np.nansum(a, axis=0); stock_h += np.nansum(b == 1, axis=0); n_rows += n
    sa = batch.column("sale_amount").to_numpy(zero_copy_only=False)
    cn = batch.column("stock_hour6_22_cnt").to_numpy(zero_copy_only=False)
    sum_ok += int(np.isclose(np.nansum(a, axis=1), sa, rtol=1e-3, atol=1e-3).sum())
    cnt_ok += int(((b[:, 6:22] == 1).sum(axis=1) == cn).sum()); n_checked += n
if n_rows:
    sale_h /= n_rows; stock_h /= n_rows
    say(f"- Lignes analysées : {n_rows:,}")
    say(f"- Heure de pic des ventes : {int(sale_h.argmax())} h | heure de pic des ruptures : {int(stock_h.argmax())} h")
    say(f"- Contrôle qualité : sum(hours_sale) == sale_amount sur {sum_ok / n_checked:.1%} des lignes ; "
        f"sum(status[6:22]==1) == stock_hour6_22_cnt sur {cnt_ok / n_checked:.1%} (si < 100 %, le code 1 n'est peut-être pas 'rupture' : vérifier la doc)")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(24), sale_h); ax.set(title="Ventes moyennes par heure et taux de rupture", xlabel="heure", ylabel="ventes")
    ax2 = ax.twinx(); ax2.plot(range(24), stock_h, color="tab:red"); ax2.set_ylabel("part en rupture", color="tab:red")
    save(fig, "04_profil_horaire.png")

# %% 6. Découpage temporel proposé (jamais aléatoire)
say("\n## 6. Découpage temporel proposé")
days = np.sort(df["dt"].unique())
if len(days) >= 28:
    test_start, val_start = days[-7], days[-14]
    say(f"- Apprentissage : {pd.Timestamp(days[0]).date()} -> {pd.Timestamp(days[-15]).date()}")
    say(f"- Validation    : {pd.Timestamp(val_start).date()} -> {pd.Timestamp(days[-8]).date()} (7 jours)")
    say(f"- Test          : {pd.Timestamp(test_start).date()} -> {pd.Timestamp(days[-1]).date()} (7 jours)")
    say("- Les variables à retard (J-14 au plus) imposent d'écarter les 14 premiers jours des cibles d'apprentissage.")
else:
    say("- Moins de 28 jours : découpage non proposé.")

(OUT / "report.md").write_text("\n".join(LINES), encoding="utf-8")
print(f"\nRapport : {OUT / 'report.md'} | figures : {', '.join(p.name for p in sorted(OUT.glob('*.png')))}")
