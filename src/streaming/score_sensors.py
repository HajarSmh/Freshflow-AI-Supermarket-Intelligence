"""Structured Streaming : scoring continu des températures (z-score glissant + KMeans) -> alertes Gold.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/streaming/score_sensors.py [--once]

Lit bronze/sensor_readings (alimenté par kafka_to_bronze.py) en flux. Pour chaque micro-lot, les variables de fenêtre
ont besoin des minutes précédentes : on relit dans Bronze le contexte (--context-min avant le micro-lot), on calcule les
MÊMES variables et alertes que l'entraînement (transformations/anomaly.py), puis on ne garde que les mesures du micro-lot.
Écriture idempotente (txnAppId/txnVersion Delta) : un micro-lot rejoué ne crée pas de doublons.
Modèle et seuils : gold/models/sensor_kmeans et gold/models/sensor_detector_params (écrits par ml/train_anomaly.py).
"""
import argparse

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from common.config import BRONZE, CHECKPOINTS, GOLD, TABLE_FORMAT
from common.io import read_stream, read_table
from common.spark_session import get_spark
from transformations.anomaly import add_alerts, add_window_features

ap = argparse.ArgumentParser()
ap.add_argument("--once", action="store_true", help="traite le retard puis s'arrête")
ap.add_argument("--context-min", type=int, default=150, help="minutes de contexte relues avant chaque micro-lot (>= fenêtre z 120 + persistance)")
ap.add_argument("--trigger-seconds", type=int, default=10)
args = ap.parse_args()

spark = get_spark("score_sensors")
spark.sparkContext.setLogLevel("WARN")
params = read_table(spark, f"{GOLD}/models/sensor_detector_params").orderBy(F.col("run_ts").desc()).first()
model = PipelineModel.load(f"{GOLD}/models/sensor_kmeans")
KM_THR, Z_THR, PERSIST = params["km_threshold"], params["z_threshold"], params["persist_min"]
KM_KEEP = [int(c) for c in params["km_keep"].split(",")]
print(f"modèle {params['run_id']} | seuil KMeans {KM_THR:.3f} | seuil z {Z_THR} | persistance {PERSIST} min", flush=True)
SRC = f"{BRONZE}/sensor_readings"
OUT = f"{GOLD}/sensor_alerts_stream"


def process(batch, batch_id):
    lo, hi = batch.agg(F.min("event_ts"), F.max("event_ts")).first()
    if lo is None:
        return
    ctx_from = F.lit(lo) - F.expr(f"INTERVAL {args.context_min} MINUTES")
    ctx = (read_table(spark, SRC).where((F.col("event_ts") >= ctx_from) & (F.col("event_ts") <= F.lit(hi)))
           .select("sensor_id", "store_id", "event_ts", "temperature_c"))
    scored = add_alerts(add_window_features(ctx), model, KM_THR, Z_THR, PERSIST, KM_KEEP).where(F.col("event_ts") >= F.lit(lo))
    alerts = (scored.where("alert_z OR alert_km")
                    .select("sensor_id", "store_id", "event_ts", "level", "z", "km_score", "alert_z", "alert_km")
                    .withColumn("_scored_ts", F.current_timestamp())).cache()
    w = alerts.write.format(TABLE_FORMAT).mode("append")
    if TABLE_FORMAT == "delta":
        w = w.option("txnAppId", "score_sensors").option("txnVersion", int(batch_id))
    w.save(OUT)
    print(f"[micro-lot {batch_id}] {lo} -> {hi} | alertes écrites : {alerts.count():,}", flush=True)
    alerts.unpersist()


w = (read_stream(spark, SRC).writeStream.foreachBatch(process)
     .option("checkpointLocation", f"{CHECKPOINTS}/gold/sensor_scoring"))
w = w.trigger(availableNow=True) if args.once else w.trigger(processingTime=f"{args.trigger_seconds} seconds")
q = w.start()
q.awaitTermination()
if args.once:
    spark.stop()