"""Gold -> décisions : règles « solder » et « redistribuer » réglées sur la validation, comparées à des politiques naïves, mesurées sur le test.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/jobs/build_decisions.py [--naive-delta 0.25] [--rho 0.5] [--transfer-cost 0.05] [--no-save]

Entrées : gold/lot_risk_predictions (modèle (b) : score de risque par lot et par jour) et gold/lot_risk (invendus réels du lot,
pour mesurer le gain). Une décision porte sur un lot, au premier jour où le score dépasse le seuil ; le seuil et la remise sont
choisis sur la VALIDATION (gain simulé maximal), puis figés et mesurés sur le TEST. « Redistribuer » (don ou transfert) vise les lots
trop proches de la péremption pour solder : jours restants <= d_max, score >= seuil, retrait d'une part du lot. Sa valeur repose sur
deux HYPOTHÈSES (--rho : valeur récupérée par unité, en part du coût d'achat ; --transfer-cost : manutention, en part du prix) :
une analyse de sensibilité à rho est imprimée.
Politiques comparées : aucune action | naïve (tout lot à J-2 ou moins, remise fixe) | alerte du modèle (seuil F1) |
seuil réglé sur le gain | solder + redistribuer | référence idéale (lots réellement à risque, non réalisable : borne haute).
Sorties : gold/decisions (lots soldés ou redistribués), gold/decision_metrics (comparaison des politiques).
Le gain est SIMULÉ (voir ml/decision_helpers.py) : les lots ne réagissent pas réellement aux remises.
"""
import argparse
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyspark.sql import functions as F
from pyspark.sql.types import (DateType, DoubleType, LongType, StringType, StructField, StructType, TimestampType)

from common.config import GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from ml.decision_helpers import (DISCOUNT_LEVELS, apply_combined, apply_policy, best_delta, prepare, redis_or_none,
                                 summarize, threshold_grid, tune_redistribution, tune_threshold)

ap = argparse.ArgumentParser()
ap.add_argument("--naive-delta", type=float, default=0.25, help="remise de la politique naïve (J-2 ou moins)")
ap.add_argument("--naive-days", type=float, default=2.0, help="jours avant péremption du déclencheur naïf")
ap.add_argument("--rho", type=float, default=0.5, help="HYPOTHÈSE : valeur récupérée par unité redistribuée, en part du coût d'achat")
ap.add_argument("--transfer-cost", type=float, default=0.05, help="HYPOTHÈSE : manutention par unité redistribuée, en part du prix")
ap.add_argument("--no-save", action="store_true")
args = ap.parse_args()

RUN_ID, RUN_TS = uuid.uuid4().hex[:12], datetime.now(timezone.utc).replace(tzinfo=None)
spark = get_spark("build_decisions")
spark.sparkContext.setLogLevel("ERROR")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)

# ------------------------------------------------------------------------------------------------ données
preds = read_table(spark, f"{GOLD}/lot_risk_predictions").select(
    "lot_id", "store_id", "product_id", "date", "split", "days_to_expiry", "remaining_qty", "unit_cost", "unit_price",
    "label", "risk_score", "pred", "threshold", "run_id").withColumnRenamed("run_id", "model_run_id")
risk = read_table(spark, f"{GOLD}/lot_risk")
if "unsold_at_expiry" not in risk.columns:
    raise SystemExit(f"gold/lot_risk n'a pas de colonne unsold_at_expiry (colonnes : {risk.columns})")
truth = risk.where(F.col("split").isin("val", "test")).select("lot_id", "date", "unsold_at_expiry")
joined = preds.join(truth, ["lot_id", "date"], "inner")
n_p, n_j = preds.count(), joined.count()
print(f"instantanés scorés : {n_p:,} | avec invendus réels : {n_j:,}" + ("  << ATTENTION : instantanés sans vérité" if n_j < n_p else ""))
snap = prepare(joined.toPandas())
val, test = snap[snap.split == "val"].reset_index(drop=True), snap[snap.split == "test"].reset_index(drop=True)
thr_model = float(snap["threshold"].iloc[0])
print(f"val : {val.lot_id.nunique():,} lots, {len(val):,} instantanés | test : {test.lot_id.nunique():,} lots, {len(test):,} instantanés")
print(f"invendus réels (unités) : val {val.groupby('lot_id').unsold_at_expiry.max().sum():,.1f} | test {test.groupby('lot_id').unsold_at_expiry.max().sum():,.1f}")

# ------------------------------------------------------------------------------------------------ réglage sur la validation
nd = (args.naive_delta, dict(DISCOUNT_LEVELS).get(args.naive_delta))
if nd[1] is None:
    raise SystemExit(f"--naive-delta doit être l'un de {[d for d, _ in DISCOUNT_LEVELS]}")
grid = threshold_grid(val["risk_score"], extra=[thr_model])
tuned = tune_threshold(val, grid)
red = tune_redistribution(val, tuned, grid, args.rho, args.transfer_cost)
red_rule = redis_or_none(red)
alert_delta = best_delta(val, val["pred"] == 1)
oracle_delta = best_delta(val, val["label"] == 1)
print(f"\nréglage sur la validation : solder dès un score de {tuned['tau']:.3f}, remise {tuned['delta']:.0%} (gain simulé {tuned['gain']:,.2f})"
      + ("  << aucune action rentable" if np.isinf(tuned["tau"]) else ""))
if red_rule:
    print(f"  redistribuer : jours restants <= {red['d_max']}, score >= {red['tau']:.3f}, {red['share']:.0%} du lot "
          f"(gain total {red['gain']:,.2f} contre {red['gain_solder_seul']:,.2f} en solder seul ; rho = {args.rho}, manutention = {args.transfer_cost})")
else:
    print(f"  redistribuer : aucun réglage n'améliore le gain avec rho = {args.rho} et manutention = {args.transfer_cost}")

# nom -> (fonction lot-jours -> lots traités, remise affichée, seuil affiché)
POLICIES = {
    "naive_J2": (lambda d: apply_policy(d, d["days_to_expiry"] <= args.naive_days, *nd), nd[0], float("nan")),
    "alerte_modele": (lambda d: apply_policy(d, d["pred"] == 1, *alert_delta), alert_delta[0], thr_model),
    "seuil_regle": (lambda d: apply_policy(d, d["risk_score"] >= tuned["tau"], tuned["delta"], tuned["mult"]), tuned["delta"], tuned["tau"]),
    "solder_et_redistribuer": (lambda d: apply_combined(d, tuned, red_rule, args.rho, args.transfer_cost), tuned["delta"], tuned["tau"]),
    "ideal_non_realisable": (lambda d: apply_policy(d, d["label"] == 1, *oracle_delta), oracle_delta[0], float("nan")),
}

rows, decisions = [], []
for split, d in (("val", val), ("test", test)):
    base = summarize(d, d.iloc[0:0].assign(w=0.0, w_after=0.0, gain=0.0, given=0.0))
    rows.append({"split": split, "politique": "aucune_action", "remise": 0.0, "seuil": float("nan"), **base})
    for name, (run, delta, thr) in POLICIES.items():
        treated = run(d)
        rows.append({"split": split, "politique": name, "remise": delta, "seuil": thr, **summarize(d, treated)})
        if name == "solder_et_redistribuer" and len(treated):
            decisions.append(treated)
metrics = pd.DataFrame(rows)
metrics["run_id"], metrics["run_ts"] = RUN_ID, RUN_TS

show = ["split", "politique", "remise", "lots_traites", "lots_redistribues", "part_utile", "gain", "gain_par_lot", "invendus_avant", "invendus_apres",
        "cout_perte_avant", "cout_perte_apres", "remise_accordee"]
for split in ("val", "test"):
    print(f"\n  {split.upper()} ({'réglage' if split == 'val' else 'mesure unique, paramètres figés'}) :")
    print(metrics[metrics.split == split][show[1:]].round(3).to_string(index=False))
t = metrics[metrics.split == "test"].set_index("politique")
for name in ("seuil_regle", "solder_et_redistribuer"):
    r = t.loc[name]
    print(f"\n  TEST {name} : évite {r['invendus_avant'] - r['invendus_apres']:,.1f} unités d'invendus sur {r['invendus_avant']:,.1f} "
          f"(gain simulé {r['gain']:,.2f} ; politique naïve : {t.loc['naive_J2', 'gain']:,.2f})")

# sensibilité à l'hypothèse de valorisation de la redistribution (réglage refait sur la validation pour chaque rho)
sens = []
for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
    rd = tune_redistribution(val, tuned, grid, rho, args.transfer_cost)
    tt = summarize(test, apply_combined(test, tuned, redis_or_none(rd), rho, args.transfer_cost))
    sens.append({"rho": rho, "d_max": rd["d_max"], "seuil": rd["tau"], "part": rd["share"], "gain_val": rd["gain"],
                 "gain_test": tt["gain"], "lots_redistribues_test": tt["lots_redistribues"],
                 "invendus_apres_test": tt["invendus_apres"]})
print("\n  Sensibilité de « solder + redistribuer » à rho (valeur récupérée par unité, part du coût ; solder seul : "
      f"gain test {t.loc['seuil_regle', 'gain']:,.2f}) :")
print(pd.DataFrame(sens).round(3).to_string(index=False))

# ------------------------------------------------------------------------------------------------ sorties
DEC_SCHEMA = StructType([StructField(n, t_, True) for n, t_ in (
    ("lot_id", LongType()), ("store_id", LongType()), ("product_id", LongType()), ("date", DateType()), ("split", StringType()),
    ("action", StringType()), ("discount", DoubleType()), ("transfer_share", DoubleType()), ("days_to_expiry", DoubleType()), ("remaining_qty", DoubleType()),
    ("unit_price", DoubleType()), ("risk_score", DoubleType()), ("threshold_rule", DoubleType()), ("sim_gain", DoubleType()),
    ("sim_waste_before", DoubleType()), ("sim_waste_after", DoubleType()), ("model_run_id", StringType()),
    ("run_id", StringType()), ("run_ts", TimestampType()))])
def _py(v):
    """Types Python natifs pour Spark (Timestamp pandas et scalaires numpy refusés par un schéma explicite)."""
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, np.generic):
        v = v.item()
    return None if isinstance(v, float) and np.isnan(v) else v


if not args.no_save:
    if decisions:
        dec = pd.concat(decisions, ignore_index=True)
        dec = dec.assign(date=dec["date"].dt.date, threshold_rule=tuned["tau"], sim_waste_before=dec["w"],
                         sim_waste_after=dec["w_after"], sim_gain=dec["gain"], run_id=RUN_ID, run_ts=RUN_TS)[[f.name for f in DEC_SCHEMA]]
        dec_df = spark.createDataFrame([tuple(_py(v) for v in r) for r in dec.itertuples(index=False, name=None)],
                                       schema=DEC_SCHEMA)
    else:
        dec_df = spark.createDataFrame([], DEC_SCHEMA)
    write_table(dec_df, f"{GOLD}/decisions", partition_by=["split"])
    write_table(spark.createDataFrame(metrics), f"{GOLD}/decision_metrics", mode="append", merge_schema=True)
    print(f"\n  décisions -> {GOLD}/decisions ({sum(len(x) for x in decisions):,} lots traités) | métriques -> {GOLD}/decision_metrics (run {RUN_ID})")
spark.stop()
