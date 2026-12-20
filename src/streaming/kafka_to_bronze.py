"""Structured Streaming : Kafka -> Bronze (Delta), avec pseudonymisation des identifiants.

  # en continu
  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/streaming/kafka_to_bronze.py
  # traiter le retard accumulé puis s'arrêter (utile pour tester)
  ... kafka_to_bronze.py --once

Tables : s3a://bronze/sales_stream et s3a://bronze/sensor_readings (partitionnées par _event_date).
Les identifiants carte fidélité et caissier sont remplacés par SHA-256(sel || identifiant) AVANT l'écriture :
les valeurs en clair n'atteignent jamais le lac. Sel : variable d'environnement PSEUDO_SALT.
"""
import argparse
import os

from pyspark.sql import functions as F, types as T

from common.config import BRONZE, CHECKPOINTS, KAFKA_BOOTSTRAP, TOPIC_SALES, TOPIC_SENSORS
from common.spark_session import get_spark

ap = argparse.ArgumentParser()
ap.add_argument("--once", action="store_true", help="traite le retard puis s'arrête")
args = ap.parse_args()

SALT = os.getenv("PSEUDO_SALT", "freshflow-dev-salt-change-me")
spark = get_spark("kafka_to_bronze")
spark.sparkContext.setLogLevel("WARN")

SALES_SCHEMA = T.StructType([
    T.StructField("event_id", T.StringType()), T.StructField("store_id", T.LongType()),
    T.StructField("product_id", T.LongType()), T.StructField("event_ts", T.StringType()),
    T.StructField("quantity", T.DoubleType()), T.StructField("discount", T.DoubleType()),
    T.StructField("loyalty_card_id", T.StringType()), T.StructField("cashier_id", T.StringType()),
])
SENSOR_SCHEMA = T.StructType([
    T.StructField("sensor_id", T.StringType()), T.StructField("store_id", T.LongType()),
    T.StructField("event_ts", T.StringType()), T.StructField("temperature_c", T.DoubleType()),
])


def read_topic(topic, schema, source):
    raw = (spark.readStream.format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP).option("subscribe", topic)
           .option("startingOffsets", "earliest").option("failOnDataLoss", "false").load())
    return (raw.select(F.from_json(F.col("value").cast("string"), schema).alias("j"),
                       F.col("partition").alias("_kafka_partition"), F.col("offset").alias("_kafka_offset"))
            .select("j.*", "_kafka_partition", "_kafka_offset")
            .withColumn("event_ts", F.to_timestamp("event_ts"))
            .withColumn("_event_date", F.to_date("event_ts"))
            .withColumn("_ingest_ts", F.current_timestamp())
            .withColumn("_source", F.lit(source)))


def pseudonymize(col):
    return F.sha2(F.concat(F.lit(SALT), F.col(col)), 256)   # NULL reste NULL


sales = (read_topic(TOPIC_SALES, SALES_SCHEMA, "pos_replay")
         .withColumn("loyalty_card_pseudo", pseudonymize("loyalty_card_id"))
         .withColumn("cashier_pseudo", pseudonymize("cashier_id"))
         .drop("loyalty_card_id", "cashier_id"))
sensors = read_topic(TOPIC_SENSORS, SENSOR_SCHEMA, "sensor_sim")


def start(df, name):
    w = (df.writeStream.format("delta").outputMode("append")
         .option("checkpointLocation", f"{CHECKPOINTS}/bronze/{name}").partitionBy("_event_date"))
    w = w.trigger(availableNow=True) if args.once else w.trigger(processingTime="10 seconds")
    return w.start(f"{BRONZE}/{name}")


queries = [start(sales, "sales_stream"), start(sensors, "sensor_readings")]
if args.once:
    for q in queries:
        q.awaitTermination()
    s = spark.read.format("delta").load(f"{BRONZE}/sales_stream")
    r = spark.read.format("delta").load(f"{BRONZE}/sensor_readings")
    print(f"\nsales_stream    : {s.count():,} lignes | colonnes sensibles en clair : "
          f"{[c for c in s.columns if c in ('loyalty_card_id', 'cashier_id')] or 'aucune'}")
    s.select("event_id", "quantity", "loyalty_card_pseudo", "cashier_pseudo").show(3, truncate=30)
    print(f"sensor_readings : {r.count():,} lignes | capteurs : {r.select('sensor_id').distinct().count()}")
    spark.stop()
else:
    spark.streams.awaitAnyTermination()
