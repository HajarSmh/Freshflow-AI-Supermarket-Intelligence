"""Tests unitaires du modèle (b) : métriques, seuil, poids de classe, absence de fuite, variables de température.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_lot_risk.py
"""
import sys

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession

from ml.lot_helpers import average_precision, best_f1_threshold, class_weight, evaluate_scores, roc_auc, threshold_metrics
from transformations.lot_model import (CAT_FEATURES, FORBIDDEN, LOT_FEATURES, TEMP_FEATURES, add_sensor_features)

FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


# ---- métriques : valeurs connues
y, s = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
check("AUC-ROC = 0,75", abs(roc_auc(y, s) - 0.75) < 1e-12)
check("AUC-PR (précision moyenne) = 5/6", abs(average_precision(y, s) - 5 / 6) < 1e-12)
check("scores tous égaux : AUC-ROC = 0,5", abs(roc_auc([0, 1, 0, 1], [0.3] * 4) - 0.5) < 1e-12)
check("une seule classe : AUC indéfinie", np.isnan(roc_auc([0, 0, 0], [0.1, 0.2, 0.3])))
check("classement parfait : AUC-ROC = 1 et AUC-PR = 1", roc_auc([0, 0, 1, 1], [.1, .2, .8, .9]) == 1.0
      and abs(average_precision([0, 0, 1, 1], [.1, .2, .8, .9]) - 1.0) < 1e-12)
check("seuil F1 maximal sur un cas séparable", abs(best_f1_threshold([0, 0, 1, 1, 1], [.1, .2, .7, .8, .9]) - 0.7) < 1e-12)
m = threshold_metrics([0, 0, 1, 1, 1, 0], [.1, .6, .7, .2, .9, .8], 0.5)       # alertes : 4 ; vrais positifs : 2
check("précision = 2/4, rappel = 2/3, taux d'alerte = 4/6",
      abs(m["precision"] - 0.5) < 1e-12 and abs(m["recall"] - 2 / 3) < 1e-12 and abs(m["flag_rate"] - 4 / 6) < 1e-12)
df = pd.DataFrame({"label": [0, 1, 0, 1, 0, 1], "score": [.1, .9, .2, .8, .3, .4], "days_to_expiry": [1, 1, 3, 3, 6, 6]})
e = evaluate_scores(df, 0.5)
g = lambda sub, met: e[(e.subset == sub) & (e.metric == met)]["value"].iloc[0]       # noqa: E731
check("tranches de péremption : J-1 à J-2 (2 lignes), J-5+ (rappel 0 car 0,4 < seuil)",
      g("J-1 à J-2", "n") == 2 and g("J-5 et plus", "recall") == 0.0 and g("ALL", "n") == 6)
check("poids de classe : (1-p)/p plafonné, jamais < 1",
      abs(class_weight(0.1) - 9.0) < 1e-12 and class_weight(0.001, 25) == 25.0 and class_weight(0.6) == 1.0)

# ---- anti-fuite et cohérence des listes
feats = LOT_FEATURES + TEMP_FEATURES + CAT_FEATURES
check("aucune variable interdite (étiquette, issue du lot, identifiants, dates)", not (FORBIDDEN & set(feats)))
check("variables sans doublon", len(feats) == len(set(feats)))

# ---- température : fenêtre passée uniquement, jointure à gauche
spark = SparkSession.builder.master("local[2]").appName("tests-lot").config("spark.ui.enabled", "false") \
    .config("spark.sql.shuffle.partitions", "4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
sd = spark.createDataFrame(pd.DataFrame({
    "store_id": [1, 1, 1, 1, 2], "dt": pd.to_datetime(["2024-06-01", "2024-06-02", "2024-06-03", "2024-06-06", "2024-06-01"]).date,
    "temp_mean": [3.0, 4.0, 5.0, 9.0, 3.5], "temp_max": [4.0, 5.0, 9.0, 12.0, 4.0], "share_above_6c": [0.0, 0.0, 0.1, 0.5, 0.0]}))
lots = spark.createDataFrame(pd.DataFrame({
    "lot_id": [10, 11, 12, 13], "store_id": [1, 1, 1, 3],
    "date": pd.to_datetime(["2024-06-01", "2024-06-03", "2024-06-06", "2024-06-01"]).date}))
r = add_sensor_features(lots, sd).toPandas().set_index("lot_id")
check("jointure : une ligne par lot, magasin sans capteur -> NULL", len(r) == 4 and pd.isna(r.loc[13, "temp_mean"]))
check("température du jour", r.loc[11, "temp_mean"] == 5.0 and r.loc[12, "temp_max"] == 12.0)
check("3 jours : moyenne des jours 1 à 3 (3, 4, 5) = 4", abs(r.loc[11, "temp_mean_3d"] - 4.0) < 1e-12)
check("3 jours : max = 9 ; part > 6 °C = 0,1/3", r.loc[11, "temp_max_3d"] == 9.0 and abs(r.loc[11, "share_above_6c_3d"] - 0.1 / 3) < 1e-12)
check("aucun jour futur : le 1er jour ne voit que lui-même", r.loc[10, "temp_max_3d"] == 4.0)
check("fenêtre calendaire : le 6 juin ne voit pas le 3 juin (jour manquant)", r.loc[12, "temp_max_3d"] == 12.0)

print("\n%d échec(s)" % len(FAILED))
spark.stop()
sys.exit(1 if FAILED else 0)
