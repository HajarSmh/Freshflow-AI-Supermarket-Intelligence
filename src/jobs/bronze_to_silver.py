"""Bronze -> Silver (batch) : nettoyage, typage, décodage CDC, quarantaine et contrôle qualité (Great Expectations).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/jobs/bronze_to_silver.py [--only sales_daily,cdc] [--skip-dq]

Cibles : sales_daily, sales_events, sensor_readings, cdc (lot_history, lot_current, write_off, stock_snapshot,
dim_store, dim_product), foodkeeper, lots (lot_ledger, stock_daily, lot_daily : historique complet généré). Les lignes invalides vont dans silver/_quarantine/<table> avec leur motif ;
les résultats des règles qualité sont ajoutés à silver/_dq_results. Code de sortie 1 si une règle "error" échoue.
"""
import argparse
import sys
import uuid

from pyspark.sql import functions as F

from common.config import BRONZE, SILVER
from common.io import read_table, write_table
from common.spark_session import get_spark
from transformations.cdc import CDC_TABLES, KEYS, current_state, decode_cdc
from transformations.common import dedupe_latest
from transformations.lots import clean_lot_daily, clean_lot_ledger, clean_stock_daily
from transformations.sales import clean_sales_daily, clean_sales_events
from transformations.sensors import clean_sensor_readings

ALL = ["sales_daily", "sales_events", "sensor_readings", "cdc", "foodkeeper", "lots"]
ap = argparse.ArgumentParser()
ap.add_argument("--only", help=f"liste séparée par des virgules parmi : {','.join(ALL)}")
ap.add_argument("--skip-dq", action="store_true", help="n'exécute pas les règles Great Expectations")
args = ap.parse_args()
targets = args.only.split(",") if args.only else ALL

RUN_ID = uuid.uuid4().hex[:12]
spark = get_spark("bronze_to_silver")
spark.sparkContext.setLogLevel("WARN")
summary = {}          # table -> (lignes valides, lignes rejetées)


def publish(name, valid, rejected=None, partition_by=None):
    path = f"{SILVER}/{name}"
    write_table(valid, path, partition_by=partition_by)
    n_valid = read_table(spark, path).count()
    n_rej = 0
    if rejected is not None:
        rejected = rejected.withColumn("_run_id", F.lit(RUN_ID))
        n_rej = rejected.count()
        if n_rej:
            write_table(rejected, f"{SILVER}/_quarantine/{name}", mode="append")
    summary[name] = (n_valid, n_rej)
    print(f"[silver] {name:18s}: {n_valid:>10,} valides | {n_rej:>8,} en quarantaine", flush=True)


if "sales_daily" in targets:
    b = dedupe_latest(read_table(spark, f"{BRONZE}/freshretailnet/sales_daily"), ["store_id", "product_id", "dt", "_split"])
    valid, rej = clean_sales_daily(b)
    publish("sales_daily", valid, rej, partition_by=["dt"])

if "sales_events" in targets:
    b = dedupe_latest(read_table(spark, f"{BRONZE}/sales_stream"), ["event_id"])
    valid, rej = clean_sales_events(b)
    publish("sales_events", valid, rej, partition_by=["event_date"])

if "sensor_readings" in targets:
    b = dedupe_latest(read_table(spark, f"{BRONZE}/sensor_readings"), ["sensor_id", "event_ts"])
    valid, rej = clean_sensor_readings(b)
    publish("sensor_readings", valid, rej, partition_by=["event_date"])

if "cdc" in targets:
    bronze = read_table(spark, f"{BRONZE}/cdc_events")
    for table in CDC_TABLES:
        hist = decode_cdc(bronze, table)
        if hist.limit(1).count() == 0:
            print(f"[silver] {table}: aucun événement CDC, ignoré")
            continue
        if table == "lot":
            publish("lot_history", hist)
            name = "lot_current"
        else:
            name = table
        cur = (current_state(hist, KEYS[table]).withColumnRenamed("_source_ts", "_last_event_ts")
               .drop("_op", "_kafka_partition", "_kafka_offset"))
        publish(name, cur)

if "foodkeeper" in targets:
    fk = read_table(spark, f"{BRONZE}/foodkeeper/products")
    fk = (fk.withColumnRenamed("ID", "foodkeeper_id").withColumnRenamed("Category_ID", "category_id")
            .withColumnRenamed("Category_Name", "category_name").withColumnRenamed("Name", "name"))
    fk = dedupe_latest(fk.select("foodkeeper_id", "category_id", "category_name", "name",
                                 *[c for c in fk.columns if c.endswith(("_days_min", "_days_max"))], "_ingest_ts"),
                       ["foodkeeper_id"])
    publish("foodkeeper_products", fk)

if "lots" in targets:
    ledger = dedupe_latest(read_table(spark, f"{BRONZE}/generated/lots"), ["lot_id"])
    valid, rej = clean_lot_ledger(ledger)
    publish("lot_ledger", valid, rej)
    stock = dedupe_latest(read_table(spark, f"{BRONZE}/generated/stock_daily"), ["store_id", "product_id", "date"])
    valid, rej = clean_stock_daily(stock)
    publish("stock_daily", valid, rej)
    ld = dedupe_latest(read_table(spark, f"{BRONZE}/generated/lot_daily"), ["lot_id", "date"])
    valid, rej = clean_lot_daily(ld)
    publish("lot_daily", valid, rej)

# ------------------------------------------------------------------ qualité
failures = []
if not args.skip_dq:
    from quality.job import evaluate_tables
    failures = evaluate_tables(spark, {n: f"{SILVER}/{n}" for n in summary}, f"{SILVER}/_dq_results", RUN_ID, "silver")

print(f"\nRun {RUN_ID} terminé : {len(summary)} tables Silver, {len(failures)} règle(s) 'error' en échec")
spark.stop()
sys.exit(1 if failures else 0)
