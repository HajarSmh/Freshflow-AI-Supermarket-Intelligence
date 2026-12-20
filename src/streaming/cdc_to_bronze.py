"""Structured Streaming : événements CDC Debezium (topics cdc.retail.*) -> Bronze (Delta, brut).

Bronze conserve l'enveloppe Debezium telle quelle (colonne payload, JSON) plus quelques colonnes techniques ;
le décodage par table (before/after) se fait en Silver.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/streaming/cdc_to_bronze.py --once

Table produite : s3a://bronze/cdc_events (partitionnée par table_name)
  op : c = insertion, u = mise à jour, d = suppression, r = lecture du snapshot initial
"""
import argparse

from pyspark.sql import functions as F

from common.config import BRONZE, CHECKPOINTS, KAFKA_BOOTSTRAP
from common.spark_session import get_spark

ap = argparse.ArgumentParser()
ap.add_argument("--once", action="store_true", help="traite le retard puis s'arrête")
args = ap.parse_args()

spark = get_spark("cdc_to_bronze")
spark.sparkContext.setLogLevel("WARN")

raw = (spark.readStream.format("kafka")
       .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
       .option("subscribePattern", r"cdc\.retail\..*")
       .option("startingOffsets", "earliest").option("failOnDataLoss", "false").load())

events = (raw.where(F.col("value").isNotNull())                      # on ignore les tombstones
          .select("topic", F.col("key").cast("string").alias("_key"), F.col("value").cast("string").alias("payload"),
                  F.col("partition").alias("_kafka_partition"), F.col("offset").alias("_kafka_offset"))
          .withColumn("table_name", F.regexp_extract("topic", r"cdc\.retail\.(.*)", 1))
          # enveloppe avec schéma ({"schema":..,"payload":{..}}) ou sans
          .withColumn("op", F.coalesce(F.get_json_object("payload", "$.payload.op"), F.get_json_object("payload", "$.op")))
          .withColumn("source_ts_ms", F.coalesce(F.get_json_object("payload", "$.payload.ts_ms"),
                                                  F.get_json_object("payload", "$.ts_ms")).cast("long"))
          .withColumn("_ingest_ts", F.current_timestamp())
          .withColumn("_source", F.lit("debezium_postgres")))

w = (events.writeStream.format("delta").outputMode("append")
     .option("checkpointLocation", f"{CHECKPOINTS}/bronze/cdc_events").partitionBy("table_name"))
w = w.trigger(availableNow=True) if args.once else w.trigger(processingTime="10 seconds")
q = w.start(f"{BRONZE}/cdc_events")

if args.once:
    q.awaitTermination()
    out = spark.read.format("delta").load(f"{BRONZE}/cdc_events")
    print(f"\ncdc_events : {out.count():,} événements")
    out.groupBy("table_name", "op").count().orderBy("table_name", "op").show(30, truncate=False)
    spark.stop()
else:
    q.awaitTermination()
