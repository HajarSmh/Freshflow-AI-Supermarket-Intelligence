"""Ingestion batch des fichiers GÉNÉRÉS (historique complet des lots et des stocks) vers Bronze.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/ingestion/ingest_generated.py

Tables : bronze/generated/lots, bronze/generated/stock_daily, bronze/generated/lot_daily
(Données SIMULÉES : source = lot_generator. La dernière semaine est aussi rejouée dans PostgreSQL puis captée
par Debezium ; la couche Gold réconcilie les deux chemins.)
"""
import argparse
import os
import uuid

from pyspark.sql import functions as F

from common.config import BRONZE
from common.io import read_table, write_table
from common.spark_session import get_spark

ap = argparse.ArgumentParser()
ap.add_argument("--gen-dir", default="/opt/freshflow/data/generated")
args = ap.parse_args()

BATCH_ID = uuid.uuid4().hex[:12]
spark = get_spark("ingest_generated")
spark.sparkContext.setLogLevel("WARN")

for name in ("lots", "stock_daily", "lot_daily"):
    path = os.path.join(args.gen_dir, f"{name}.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} introuvable : lancez scripts/generate_lots.py")
    src = spark.read.parquet(f"file://{path}")
    n_src = src.count()
    df = (src.withColumn("_ingest_ts", F.current_timestamp()).withColumn("_source", F.lit("lot_generator"))
             .withColumn("_source_file", F.lit(f"{name}.parquet")).withColumn("_batch_id", F.lit(BATCH_ID)))
    target = f"{BRONZE}/generated/{name}"
    write_table(df, target)
    n_out = read_table(spark, target).count()
    print(f"[generated] {name:12s}: source {n_src:>9,} | bronze {n_out:>9,}  [{'OK' if n_src == n_out else 'ECART'}]")
    assert n_src == n_out, f"effectifs différents pour {name}"
spark.stop()
