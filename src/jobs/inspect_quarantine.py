"""Affiche le contenu des tables de quarantaine Silver : motifs de rejet et exemples.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      /opt/freshflow/src/jobs/inspect_quarantine.py
"""
from pyspark.sql import functions as F
from pyspark.sql.utils import AnalysisException

from common.config import SILVER
from common.io import read_table
from common.spark_session import get_spark

spark = get_spark("inspect_quarantine")
spark.sparkContext.setLogLevel("ERROR")
for name in ("sales_daily", "sales_events", "sensor_readings", "lot_ledger", "stock_daily", "lot_daily"):
    try:
        q = read_table(spark, f"{SILVER}/_quarantine/{name}")
    except AnalysisException:
        print(f"[quarantaine] {name:16s}: aucune ligne rejetée")
        continue
    print(f"\n[quarantaine] {name} : {q.count():,} lignes")
    q.groupBy("_reject_reason").count().orderBy(F.desc("count")).show(truncate=False)
    cols = [c for c in ("store_id", "product_id", "dt", "date", "sale_amount", "hours_sale_total", "discount",
                        "stock_hour6_22_cnt", "_reject_reason") if c in q.columns]
    q.select(*cols).show(5, truncate=40)
spark.stop()
