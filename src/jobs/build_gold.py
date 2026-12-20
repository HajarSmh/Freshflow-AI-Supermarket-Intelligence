"""Silver -> Gold : cube analytique, variables d'apprentissage, étiquettes de risque, réconciliation batch/CDC.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/jobs/build_gold.py [--only cube,demand,lot_risk,reconciliation] [--skip-dq]

Tables Gold : sales_cube, sales_cube_agg, features_demand, lot_risk, lot_state_reconciliation ;
résultats des règles qualité dans gold/_dq_results. Code de sortie 1 si une règle "error" échoue.
"""
import argparse
import sys
import uuid

from pyspark.sql import functions as F
from pyspark.sql.utils import AnalysisException

from common.config import GOLD, SILVER
from common.io import read_table, write_table
from common.spark_session import get_spark
from transformations.features import (build_cube_agg, build_demand_features, build_lot_risk, build_sales_cube,
                                      reconcile_lot_state)

ALL = ["cube", "demand", "lot_risk", "reconciliation"]
ap = argparse.ArgumentParser()
ap.add_argument("--only", help=f"liste séparée par des virgules parmi : {','.join(ALL)}")
ap.add_argument("--skip-dq", action="store_true")
args = ap.parse_args()
targets = args.only.split(",") if args.only else ALL

RUN_ID = uuid.uuid4().hex[:12]
spark = get_spark("build_gold")
spark.sparkContext.setLogLevel("WARN")
summary = {}


def silver(name):
    return read_table(spark, f"{SILVER}/{name}")


def publish(name, df, partition_by=None):
    path = f"{GOLD}/{name}"
    write_table(df, path, partition_by=partition_by)
    summary[name] = read_table(spark, path).count()
    print(f"[gold] {name:26s}: {summary[name]:>11,} lignes", flush=True)


if "cube" in targets:
    publish("sales_cube", build_sales_cube(silver("sales_daily")), ["dt"])
    publish("sales_cube_agg", build_cube_agg(read_table(spark, f"{GOLD}/sales_cube")))

if "demand" in targets:
    publish("features_demand", build_demand_features(silver("sales_daily")), ["horizon", "split"])
    d = read_table(spark, f"{GOLD}/features_demand")
    print("\n  Variables de demande par horizon et période (poids effectif = somme des poids) :")
    (d.groupBy("horizon", "split")
      .agg(F.count("*").alias("lignes"), F.round(F.sum("sample_weight"), 0).alias("poids_effectif"),
           F.round(F.avg(F.col("is_censored_heavy").cast("double")), 3).alias("part_censure_forte"),
           F.round(F.avg("y"), 3).alias("y_moyen"))
      .orderBy("horizon", "split").show(truncate=False))

if "lot_risk" in targets:
    risk = build_lot_risk(silver("lot_ledger"), silver("lot_daily"), silver("stock_daily"), silver("sales_daily"))
    publish("lot_risk", risk, ["split"])
    r = read_table(spark, f"{GOLD}/lot_risk")
    print("\n  Risque d'invendus par période (étiquette résolue dans la période) :")
    (r.groupBy("split")
      .agg(F.count("*").alias("instantanes"), F.countDistinct("lot_id").alias("lots"),
           F.round(F.avg("label"), 4).alias("part_positifs"),
           F.countDistinct(F.when(F.col("label") == 1, F.col("lot_id"))).alias("lots_positifs"))
      .orderBy("split").show(truncate=False))

if "reconciliation" in targets:
    try:
        rec = reconcile_lot_state(silver("lot_current"), silver("lot_daily"))
        publish("lot_state_reconciliation", rec)
        total = summary["lot_state_reconciliation"]
        bad = read_table(spark, f"{GOLD}/lot_state_reconciliation").where(~F.col("match"))
        n_bad = bad.count()
        print(f"\n  Réconciliation CDC / batch : {total - n_bad:,}/{total:,} lots identiques, {n_bad:,} écarts")
        if n_bad:
            bad.show(5, truncate=False)
    except AnalysisException as e:
        print(f"[gold] réconciliation ignorée (table Silver absente) : {str(e).splitlines()[0]}")

failures = []
if not args.skip_dq:
    from quality.job import evaluate_tables
    failures = evaluate_tables(spark, {n: f"{GOLD}/{n}" for n in summary}, f"{GOLD}/_dq_results", RUN_ID, "gold")

print(f"\nRun {RUN_ID} terminé : {len(summary)} tables Gold, {len(failures)} règle(s) 'error' en échec")
spark.stop()
sys.exit(1 if failures else 0)
