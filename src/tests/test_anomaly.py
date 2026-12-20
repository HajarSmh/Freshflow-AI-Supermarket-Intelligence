"""Tests unitaires du modèle (c) : variables de fenêtre, z-score, KMeans, persistance, évaluation (Spark local).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_anomaly.py
"""
import sys

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, functions as F

from ml.anomaly_eval import evaluate, summary_table
from transformations.anomaly import add_alerts, add_kmeans_score, add_window_features, kmeans_pipeline, main_clusters

spark = SparkSession.builder.master("local[2]").appName("tests-anomaly").config("spark.ui.enabled", "false") \
    .config("spark.sql.shuffle.partitions", "4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


# ---- série synthétique : 8 h, bruit normal ; panne 300-360 (+8 °C) ; capteur bloqué 420-480
rng = np.random.default_rng(1)
n = 540
x = 3.0 + rng.normal(0, 0.25, n)
x[300:360] += 8.0
x[420:480] = x[420]
start = pd.Timestamp("2024-06-01 00:00:00")
pdf = pd.DataFrame({"sensor_id": "S1", "store_id": 1,
                    "event_ts": [(start + pd.Timedelta(minutes=i)).strftime("%Y-%m-%d %H:%M:%S") for i in range(n)],
                    "temperature_c": x})
df = spark.createDataFrame(pdf).withColumn("event_ts", F.to_timestamp("event_ts"))
f = add_window_features(df).orderBy("event_ts").toPandas()
f["m"] = ((pd.to_datetime(f["event_ts"]) - start).dt.total_seconds() // 60).astype(int)

check("variables : une ligne par minute, sans doublon", len(f) == n and f["m"].is_unique)
check("valid : faux sur les 30 premières minutes, vrai ensuite", not f[f.m < 29]["valid"].any() and f[f.m >= 60]["valid"].all())
check("z-score : faible hors anomalie", f[(f.m >= 60) & (f.m < 300)]["z"].abs().max() < 4.5)
check("z-score : très élevé au début de la panne", f[(f.m >= 300) & (f.m < 305)]["z"].min() > 15)
check("w_logmad : plancher (log 0,01) sur le capteur bloqué", f[(f.m >= 455) & (f.m < 480)]["w_logmad"].max() < -4.6)
check("w_delta : ~ +8 °C quand la panne démarre", f[f.m == 310]["w_delta"].iloc[0] > 7)

# ---- KMeans sans étiquette : ajusté sur la partie normale, seuil = quantile 0.99 du score d'apprentissage
ordered = add_window_features(df).where("valid").orderBy("event_ts")
train = spark.createDataFrame(ordered.toPandas().iloc[:240])
model = kmeans_pipeline(k=3, seed=1).fit(train)
keep = main_clusters(model, train, 0.05)
thr = add_kmeans_score(train, model, keep).approxQuantile("km_score", [0.99], 0.0)[0]
check("clusters normaux : au moins un conservé", len(keep) >= 1)
alerts = add_alerts(ordered, model, thr, z_threshold=4.0, persist=10, km_keep=keep).orderBy("event_ts").toPandas()
alerts["m"] = ((pd.to_datetime(alerts["event_ts"]) - pd.to_datetime(alerts["event_ts"]).min()).dt.total_seconds() // 60).astype(int) \
    + int(f[f.valid].m.min())
check("alertes : aucune fausse alerte (z-score et KMeans) avant la panne", not alerts[alerts.m < 300][["alert_z", "alert_km"]].any().any())
check("persistance : pas d'alerte z avant 10 minutes de drapeau", not alerts[(alerts.m >= 300) & (alerts.m < 309)]["alert_z"].any())
check("persistance : alerte z levée après 10 minutes de panne", alerts[(alerts.m >= 309) & (alerts.m < 330)]["alert_z"].any())
check("KMeans : alerte pendant la panne", alerts[(alerts.m >= 300) & (alerts.m < 360)]["alert_km"].any())
check("KMeans : alerte pendant le blocage", alerts[(alerts.m >= 440) & (alerts.m < 480)]["alert_km"].any())
check("z-score : aveugle au blocage (limite connue)", not alerts[(alerts.m >= 420) & (alerts.m < 480)]["alert_z"].any())

# ---- évaluation : 2 événements, le z-score n'en détecte qu'un, le KMeans les deux
scored = spark.createDataFrame(alerts[["sensor_id", "event_ts", "alert_z", "alert_km"]])
truth = spark.createDataFrame(pd.DataFrame({
    "sensor_id": ["S1", "S1"], "start_ts": [str(start + pd.Timedelta(minutes=300)), str(start + pd.Timedelta(minutes=420))],
    "end_ts": [str(start + pd.Timedelta(minutes=360)), str(start + pd.Timedelta(minutes=480))], "kind": ["failure", "stuck"]})) \
    .withColumn("start_ts", F.to_timestamp("start_ts")).withColumn("end_ts", F.to_timestamp("end_ts"))
m = evaluate(scored, truth, tolerance_min=30)
g = lambda det, kind, metric: m[(m.detector == det) & (m.kind == kind) & (m.metric == metric)]["value"].iloc[0]   # noqa: E731
check("évaluation : 2 événements", g("zscore", "ALL", "n_events") == 2)
check("évaluation : rappel z = 0,5 (panne vue, blocage manqué)", abs(g("zscore", "ALL", "event_recall") - 0.5) < 1e-9)
check("évaluation : rappel KMeans = 1", abs(g("kmeans", "ALL", "event_recall") - 1.0) < 1e-9)
check("évaluation : rappel z par type", g("zscore", "failure", "event_recall") == 1 and g("zscore", "stuck", "event_recall") == 0)
check("évaluation : délai médian z de la panne ~ 9-12 min", 8 <= g("zscore", "failure", "median_delay_min") <= 13)
check("évaluation : précision z = 1 (aucune alerte hors fenêtre)", abs(g("zscore", "ALL", "precision_min") - 1.0) < 1e-9)
check("évaluation : tableau de synthèse", len(summary_table(m)) == 2)

print("\n%d échec(s)" % len(FAILED))
spark.stop()
sys.exit(1 if FAILED else 0)