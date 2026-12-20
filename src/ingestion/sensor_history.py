"""Historique des capteurs sur toute la période (97 jours) -> Bronze + agrégat journalier Gold.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      --conf spark.driver.memory=2g /opt/freshflow/src/ingestion/sensor_history.py [--days 97] [--stores 20]

Même simulateur que le rejeu Kafka (ingestion/sensor_sim.py), mais sur toute la période et en batch : une mesure par
minute et par capteur. Les magasins sont ceux des lots générés (data/generated/lots.parquet) quand ce fichier existe,
sinon les N plus petits store_id. Sorties :
  - bronze/sensor_history        : mesures minute (event_ts, sensor_id, store_id, temperature_c)
  - gold/sensor_daily            : par magasin et jour (moyenne, max, écart-type, part des minutes > 6 °C), pour le modèle (b)
  - data/ground_truth/sensor_anomalies_history.csv : vérité terrain des anomalies injectées (jamais dans le lac)
Les données sont SIMULÉES (graine différente du rejeu Kafka : les deux jeux ne se recouvrent pas).
"""
import argparse
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import functions as F

from common.config import BRONZE, GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from ingestion.sensor_sim import simulate

BASE = Path("/opt/freshflow") if Path("/opt/freshflow").exists() else Path(".")
ap = argparse.ArgumentParser()
ap.add_argument("--start", default="2024-03-28")
ap.add_argument("--days", type=int, default=97)
ap.add_argument("--stores", type=int, default=20)
ap.add_argument("--sensors-per-store", type=int, default=2)
ap.add_argument("--seed", type=int, default=21)
ap.add_argument("--anomalies-per-sensor-day", type=float, default=0.25)
ap.add_argument("--data-dir", default=str(BASE / "data/raw/freshretailnet"))
ap.add_argument("--lots-file", default=str(BASE / "data/generated/lots.parquet"))
ap.add_argument("--out-dir", default=str(BASE / "data/generated"))
ap.add_argument("--truth-out", default=str(BASE / "data/ground_truth/sensor_anomalies_history.csv"))
args = ap.parse_args()


def pick_stores():
    try:
        ids = pq.read_table(args.lots_file, columns=["store_id"]).column("store_id").unique().to_pylist()
        ids = sorted(int(i) for i in ids)
        print(f"magasins repris de {args.lots_file} : {len(ids)}")
        return ids
    except Exception as e:                                       # noqa: BLE001
        print(f"lots.parquet inutilisable ({type(e).__name__}) : les {args.stores} plus petits store_id")
        t = pq.read_table(Path(args.data_dir) / "train.parquet", columns=["store_id"]).column("store_id").unique()
        return sorted(int(i) for i in t.to_pylist())[: args.stores]


stores = pick_stores()
start = pd.Timestamp(args.start)
sensors, temps, truth = simulate(stores, start, args.days, args.sensors_per_store, args.seed,
                                 args.anomalies_per_sensor_day)
Path(args.truth_out).parent.mkdir(parents=True, exist_ok=True)
truth.to_csv(args.truth_out, index=False)
print(f"{len(sensors)} capteurs x {temps.shape[1]:,} minutes | {len(truth)} anomalies injectées -> {args.truth_out}")
print(truth["kind"].value_counts().to_dict())

# -------------------------------------------------------------------- parquet intermédiaire (un capteur à la fois)
Path(args.out_dir).mkdir(parents=True, exist_ok=True)
pq_path = Path(args.out_dir) / "sensor_history.parquet"
ts_str = (start + pd.to_timedelta(np.arange(temps.shape[1]), unit="m")).strftime("%Y-%m-%dT%H:%M:%S").to_numpy()
schema = pa.schema([("sensor_id", pa.string()), ("store_id", pa.int64()), ("event_ts", pa.string()),
                    ("temperature_c", pa.float64())])
with pq.ParquetWriter(pq_path, schema) as w:
    for k, (sid, store) in enumerate(sensors):
        w.write_table(pa.table({"sensor_id": [sid] * temps.shape[1], "store_id": [store] * temps.shape[1],
                                "event_ts": ts_str, "temperature_c": np.round(temps[k], 2)}, schema=schema))
print(f"parquet intermédiaire : {pq_path}")

# -------------------------------------------------------------------- Bronze puis Gold quotidien
spark = get_spark("sensor_history")
spark.sparkContext.setLogLevel("WARN")
BATCH_ID = uuid.uuid4().hex[:12]
src = spark.read.parquet(f"file://{pq_path}")
bronze = (src.withColumn("event_ts", F.to_timestamp("event_ts")).withColumn("_event_date", F.to_date("event_ts"))
             .withColumn("_ingest_ts", F.current_timestamp()).withColumn("_source", F.lit("sensor_sim_history"))
             .withColumn("_batch_id", F.lit(BATCH_ID)))
write_table(bronze, f"{BRONZE}/sensor_history", partition_by=["_event_date"])
b = read_table(spark, f"{BRONZE}/sensor_history")
n = b.count()
print(f"[bronze] sensor_history : {n:,} mesures (attendu {len(sensors) * temps.shape[1]:,})")
assert n == len(sensors) * temps.shape[1], "effectif Bronze différent de la source"

daily = (b.groupBy("store_id", F.col("_event_date").alias("dt"))
          .agg(F.count("*").alias("n_readings"), F.round(F.avg("temperature_c"), 3).alias("temp_mean"),
               F.round(F.max("temperature_c"), 3).alias("temp_max"), F.round(F.stddev("temperature_c"), 3).alias("temp_std"),
               F.round(F.avg((F.col("temperature_c") > 6.0).cast("double")), 4).alias("share_above_6c")))
write_table(daily, f"{GOLD}/sensor_daily")
print(f"[gold] sensor_daily : {read_table(spark, f'{GOLD}/sensor_daily').count():,} lignes (magasin, jour)")
spark.stop()