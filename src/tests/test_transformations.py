"""Tests unitaires des transformations Silver (Spark local, sans Delta ni MinIO).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_transformations.py
"""
import json
import sys

from pyspark.sql import SparkSession, functions as F

from transformations.cdc import current_state, decode_cdc
from transformations.sales import clean_sales_daily, clean_sales_events
from transformations.sensors import clean_sensor_readings

spark = SparkSession.builder.master("local[2]").appName("tests").config("spark.ui.enabled", "false").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


# ---- ventes journalières
H = [0.1] + [0.0] * 23
S = [0] * 24
cols = ["store_id", "product_id", "dt", "sale_amount", "hours_sale", "hours_stock_status", "stock_hour6_22_cnt", "discount"]
rows = [(1, 1, "2024-06-26", 0.1, H, S, 0, 1.0),          # valide
        (1, 2, "2024-06-26", 0.1, H, S, 0, 0.0),          # discount spécial : valide mais marquée
        (1, 3, "2024-06-26", -0.1, H, S, 0, 1.0),         # ventes négatives
        (1, 4, "2024-06-26", 0.1, H[:23], S, 0, 1.0),     # liste horaire tronquée
        (1, 5, "2024-06-26", 0.1, H, S, 17, 1.0),         # heures de rupture impossibles
        (1, 6, "2024-06-26", 0.1, H, S, 0, 1.2),          # remise > 1
        (1, 7, "2024-06-26", 5.0, H, S, 0, 1.0),          # total horaire incohérent
        (None, 8, "2024-06-26", 0.1, H, S, 0, 1.0)]       # clé nulle
valid, rej = clean_sales_daily(spark.createDataFrame(rows, cols))
check("ventes : 2 lignes valides", valid.count() == 2)
check("ventes : 6 lignes rejetées", rej.count() == 6)
check("ventes : discount == 0 marqué is_discount_special", valid.where("is_discount_special").count() == 1)
reasons = {r["_reject_reason"] for r in rej.collect()}
check("ventes : motifs attendus", {"negative_sales,hours_sum_mismatch", "bad_hours_length", "bad_stockout_hours",
                                  "bad_discount", "hours_sum_mismatch", "null_key"} <= reasons)

# ---- événements de vente
ev = spark.createDataFrame(
    [("a", 1, 1, "2024-06-26 10:00:00", 0.3, 1.0), ("b", 1, 1, "2024-06-26 10:00:00", 0.0, 1.0),
     ("c", None, 1, "2024-06-26 10:00:00", 0.3, 1.0)],
    "event_id string, store_id long, product_id long, event_ts string, quantity double, discount double"
).withColumn("event_ts", F.to_timestamp("event_ts"))
v, r = clean_sales_events(ev)
check("événements : 1 valide, 2 rejetés", v.count() == 1 and r.count() == 2)

# ---- capteurs
se = spark.createDataFrame([("S1", "2024-06-26 10:00:00", 3.0), ("S1", "2024-06-26 10:01:00", 99.0),
                            ("S1", "2024-06-26 10:02:00", None)], "sensor_id string, event_ts string, temperature_c double"
                           ).withColumn("event_ts", F.to_timestamp("event_ts"))
v, r = clean_sensor_readings(se)
check("capteurs : 1 valide, 2 rejetées", v.count() == 1 and r.count() == 2)

# ---- CDC : deux encodages (jours-époque / ISO) et enveloppe avec ou sans schéma
def lot(i, rem, rec, exp, upd):
    return {"lot_id": i, "product_id": 1, "store_id": 1, "received_date": rec, "expiry_date": exp,
            "initial_qty": 10, "remaining_qty": rem, "unit_cost": 2.5, "unit_price": 3.4, "updated_at": upd}


def event(op, after, before, off, with_schema):
    body = {"before": before, "after": after, "op": op, "ts_ms": 1719400000000 + off}
    payload = json.dumps({"schema": {}, "payload": body} if with_schema else body)
    return ("lot", op, 1719400000000 + off, payload, 0, off, None)


events = [event("c", lot(1, 10, 19900, 19905, 1719400000000000), None, 1, True),
          event("u", lot(1, 4, 19900, 19905, 1719400000000000), lot(1, 10, 19900, 19905, 1719400000000000), 2, True),
          event("c", lot(2, 10, "2024-06-26", "2024-07-01", "2024-06-26T10:00:00"), None, 3, False),
          event("c", lot(3, 10, 19900, 19905, 1719400000000000), None, 4, True),
          event("d", None, lot(3, 10, 19900, 19905, 1719400000000000), 5, True)]
bronze = spark.createDataFrame(events, "table_name string, op string, source_ts_ms long, payload string, "
                                       "_kafka_partition int, _kafka_offset long, _ingest_ts timestamp")
hist = decode_cdc(bronze, "lot")
cur = {r["lot_id"]: r for r in current_state(hist, ["lot_id"]).collect()}
check("CDC : historique de 5 versions", hist.count() == 5)
check("CDC : dernière version retenue (restant 4)", cur[1]["remaining_qty"] == 4)
check("CDC : date en jours-époque décodée", str(cur[1]["received_date"]) == "2024-06-26")   # 19900 j depuis 1970
check("CDC : date ISO et enveloppe sans schéma", str(cur[2]["received_date"]) == "2024-06-26" and cur[2]["remaining_qty"] == 10)
check("CDC : lot supprimé absent de l'état courant", 3 not in cur)
check("CDC : horodatage en microsecondes", cur[1]["updated_at"].year == 2024)

print("\n%d échec(s)" % len(FAILED))
spark.stop()
sys.exit(1 if FAILED else 0)
