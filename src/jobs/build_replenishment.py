"""Gold -> décisions : règle « réapprovisionner » (prévision de la demande à J+1 contre le stock disponible).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/jobs/build_replenishment.py [--carry 0] [--min-weight 1.0] [--no-save]

Entrées : gold/demand_predictions_h1 (modèle (a) : prévision `pred` du jour d'origine pour le jour cible, demande réelle `y`, références
baseline_ma7 et baseline_j7) et gold/lot_risk (stock par lot et par jour : remaining_qty, jours avant péremption, prix, coût).
Pour chaque série (magasin, produit) et chaque date d'origine d, le stock utilisable est la somme des quantités des lots encore vendables
le jour cible (jours avant péremption >= 1) à la date d ; on commande Q = max(0, k x prévision - stock).
Le coefficient de couverture k est choisi sur la VALIDATION (gain simulé maximal ; k = 0, « ne rien commander », fait partie des choix),
puis FIGÉ et mesuré une seule fois sur le TEST. Le gain est SIMULÉ (voir ml/replenish_helpers.py) : la demande réelle n'est observée que les
jours sans rupture, seules ces lignes (sample_weight >= --min-weight) servent au réglage et à la mesure.
Politiques comparées : aucune commande | références naïves (moyenne mobile 7 j, J-7, k = 1) | modèle (k = 1) | moyenne mobile 7 j réglée
(même règle, autre prévision : isole l'apport du modèle) | modèle réglé | référence idéale (prévision parfaite, non réalisable).
HYPOTHÈSE : --carry, part des unités commandées et non vendues le jour cible qui se vendra plus tard (0 = prudent). Une analyse de sensibilité est imprimée.
Sorties : gold/replenishment_decisions (commandes de la règle réglée), gold/replenishment_metrics (comparaison des politiques, ajout à chaque exécution).
"""
import argparse
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, LongType, StringType, StructField, StructType, TimestampType

from common.config import GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from ml.replenish_helpers import replenish_outcome, summarize, tune_coverage

ap = argparse.ArgumentParser()
ap.add_argument("--carry", type=float, default=0.0, help="HYPOTHÈSE : part des unités commandées non vendues le jour cible vendue plus tard (0 à 1)")
ap.add_argument("--min-weight", type=float, default=1.0, help="poids minimal d'une ligne (1 = jours sans rupture : demande réellement observée)")
ap.add_argument("--no-save", action="store_true")
args = ap.parse_args()
if not 0.0 <= args.carry <= 1.0:
    raise SystemExit("--carry doit être compris entre 0 et 1")

RUN_ID, RUN_TS = uuid.uuid4().hex[:12], datetime.now(timezone.utc).replace(tzinfo=None)
spark = get_spark("build_replenishment")
spark.sparkContext.setLogLevel("ERROR")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

# ------------------------------------------------------------------------------------------------ données
need = {"store_id", "product_id", "origin_dt", "target_dt", "split", "y", "sample_weight", "pred", "baseline_j7", "baseline_ma7", "run_id"}
dem = read_table(spark, f"{GOLD}/demand_predictions_h1")
if not need <= set(dem.columns):
    raise SystemExit(f"gold/demand_predictions_h1 : colonnes manquantes {sorted(need - set(dem.columns))}")
dem = (dem.where(F.col("split").isin("val", "test") & F.col("y").isNotNull() & (F.col("sample_weight") >= args.min_weight))
          .select("store_id", "product_id", "origin_dt", "target_dt", "split", "y", "pred", "baseline_ma7", "baseline_j7",
                  F.col("run_id").alias("demand_run_id")))
lots = read_table(spark, f"{GOLD}/lot_risk")
lot_need = {"store_id", "product_id", "date", "days_to_expiry", "remaining_qty", "unit_cost", "unit_price"}
if not lot_need <= set(lots.columns):
    raise SystemExit(f"gold/lot_risk : colonnes manquantes {sorted(lot_need - set(lots.columns))}")

series = lots.groupBy("store_id", "product_id").agg(F.avg("unit_price").alias("unit_price"), F.avg("unit_cost").alias("unit_cost"))
stock = (lots.where(F.col("days_to_expiry") >= 1).groupBy("store_id", "product_id", F.col("date").alias("origin_dt"))
             .agg(F.sum("remaining_qty").alias("stock_usable")))
data = dem.join(series, ["store_id", "product_id"], "inner").join(stock, ["store_id", "product_id", "origin_dt"], "left")
df = data.toPandas()
if df.empty:
    raise SystemExit("aucune ligne : aucune série de gold/lot_risk dans gold/demand_predictions_h1 (jours sans rupture, val/test)")
df["has_stock_row"] = df["stock_usable"].notna()
df["stock_usable"] = df["stock_usable"].fillna(0.0).astype(float)
for c in ("y", "pred", "baseline_ma7", "baseline_j7", "unit_price", "unit_cost"):
    df[c] = df[c].astype(float)
df = df.dropna(subset=["pred", "baseline_ma7", "baseline_j7"]).reset_index(drop=True)
df["origin_dt"], df["target_dt"] = pd.to_datetime(df["origin_dt"]), pd.to_datetime(df["target_dt"])
val, test = df[df.split == "val"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)

print(f"séries communes (stock simulé et prévision) : {df[['store_id', 'product_id']].drop_duplicates().shape[0]:,} | "
      f"val : {len(val):,} séries-jours | test : {len(test):,} séries-jours")
print(f"contrôle du stock : lignes avec au moins un lot vendable {df.has_stock_row.mean():.1%} (les autres comptent pour un stock de 0) | "
      f"stock médian / demande médiane : {df.stock_usable.median():.2f} / {df.y.median():.2f} | "
      f"séries-jours où le stock couvre déjà la demande : {(df.stock_usable >= df.y).mean():.1%}")
if df.has_stock_row.mean() < 0.5:
    print("  << ATTENTION : moins de la moitié des séries-jours ont un lot dans gold/lot_risk ; vérifier que cette table contient bien tous les "
          "lots vivants (et pas seulement ceux dont l'étiquette est résolue), sinon le stock est sous-estimé et les commandes surestimées")

# ------------------------------------------------------------------------------------------------ réglage sur la validation
tuned = tune_coverage(val, "pred", args.carry)
tuned_ma7 = tune_coverage(val, "baseline_ma7", args.carry)
print(f"\nréglage sur la validation (carry = {args.carry}) : modèle k = {tuned['k']:.2f} (gain simulé {tuned['gain']:,.2f}) | "
      f"moyenne mobile 7 j k = {tuned_ma7['k']:.2f} (gain {tuned_ma7['gain']:,.2f})"
      + ("  << aucune commande rentable" if tuned["k"] == 0.0 else ""))

# nom -> (colonne de prévision, k)
POLICIES = {
    "aucune_commande": ("pred", 0.0),
    "naive_MM7_k1": ("baseline_ma7", 1.0),
    "naive_J7_k1": ("baseline_j7", 1.0),
    "modele_k1": ("pred", 1.0),
    "MM7_reglee": ("baseline_ma7", tuned_ma7["k"]),
    "modele_regle": ("pred", tuned["k"]),
}
rows, orders, outs = [], [], {}
for split, d in (("val", val), ("test", test)):
    d = d.assign(y_perfect=d["y"])
    for name, (col, k) in POLICIES.items():
        out = replenish_outcome(d, col, k, args.carry)
        rows.append({"split": split, "politique": name, "coverage_k": k, **summarize(d, out)})
        if name == "modele_regle":
            outs[split] = out
            orders.append(d.join(out)[out["order_qty"] > 1e-9].assign(coverage_k=k))
    rows.append({"split": split, "politique": "ideal_non_realisable", "coverage_k": 1.0,
                 **summarize(d, replenish_outcome(d, "y_perfect", 1.0, args.carry))})
metrics = pd.DataFrame(rows)
metrics["carry"], metrics["run_id"], metrics["run_ts"] = args.carry, RUN_ID, RUN_TS

show = ["politique", "coverage_k", "commandes", "unites_commandees", "gain", "part_utile", "manque_avant", "manque_apres",
        "surplus_avant", "surplus_apres", "taux_service_avant", "taux_service_apres"]
for split in ("val", "test"):
    print(f"\n  {split.upper()} ({'réglage' if split == 'val' else 'mesure unique, paramètres figés'}) :")
    print(metrics[metrics.split == split][show].round(3).to_string(index=False))
t = metrics[metrics.split == "test"].set_index("politique")
r, m7 = t.loc["modele_regle"], t.loc["MM7_reglee"]
print(f"\n  TEST modèle réglé (k = {r['coverage_k']:.2f}) : {int(r['commandes']):,} commandes sur {int(r['series_jours']):,} séries-jours ; "
      f"manque {r['manque_avant']:,.1f} -> {r['manque_apres']:,.1f} unités ; taux de service {r['taux_service_avant']:.1%} -> {r['taux_service_apres']:.1%} ; "
      f"gain simulé {r['gain']:,.2f} (moyenne mobile 7 j réglée : {m7['gain']:,.2f} ; naïve k = 1 : {t.loc['naive_MM7_k1', 'gain']:,.2f})")

# sensibilité à l'hypothèse « carry » (réglage refait sur la validation pour chaque valeur)
sens = []
for cy in (0.0, 0.25, 0.5):
    tv = tune_coverage(val, "pred", cy)
    tt = summarize(test, replenish_outcome(test, "pred", tv["k"], cy))
    sens.append({"carry": cy, "k": tv["k"], "gain_val": tv["gain"], "gain_test": tt["gain"], "commandes_test": tt["commandes"],
                 "manque_apres_test": tt["manque_apres"]})
print("\n  Sensibilité du modèle réglé à « carry » (part des invendus du jour cible vendue plus tard) :")
print(pd.DataFrame(sens).round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ sorties
DEC_SCHEMA = StructType([StructField(n, t_, True) for n, t_ in (
    ("store_id", LongType()), ("product_id", LongType()), ("origin_dt", DateType()), ("target_dt", DateType()), ("split", StringType()),
    ("forecast", DoubleType()), ("stock_usable", DoubleType()), ("coverage_k", DoubleType()), ("order_qty", DoubleType()),
    ("unit_price", DoubleType()), ("unit_cost", DoubleType()), ("y", DoubleType()), ("sim_gain", DoubleType()),
    ("short_before", DoubleType()), ("short_after", DoubleType()), ("demand_run_id", StringType()),
    ("run_id", StringType()), ("run_ts", TimestampType()))])


def _py(v):
    """Types Python natifs pour Spark (Timestamp pandas et scalaires numpy refusés par un schéma explicite)."""
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and np.isnan(v) else v


if not args.no_save:
    if orders and sum(len(o) for o in orders):
        o = pd.concat(orders, ignore_index=True)
        o = o.assign(origin_dt=o["origin_dt"].dt.date, target_dt=o["target_dt"].dt.date, forecast=o["pred"], sim_gain=o["gain"],
                     run_id=RUN_ID, run_ts=RUN_TS)[[f.name for f in DEC_SCHEMA]]
        dec_df = spark.createDataFrame([tuple(_py(v) for v in row) for row in o.itertuples(index=False, name=None)], schema=DEC_SCHEMA)
    else:
        dec_df = spark.createDataFrame([], DEC_SCHEMA)
    write_table(dec_df, f"{GOLD}/replenishment_decisions", partition_by=["split"])
    write_table(spark.createDataFrame(metrics), f"{GOLD}/replenishment_metrics", mode="append", merge_schema=True)
    print(f"\n  commandes -> {GOLD}/replenishment_decisions ({sum(len(x) for x in orders):,} lignes) | métriques -> {GOLD}/replenishment_metrics (run {RUN_ID})")
spark.stop()
