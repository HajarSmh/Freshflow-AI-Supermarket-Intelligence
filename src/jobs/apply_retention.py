"""Limitation de la conservation : supprime les lignes plus anciennes que la durée de rétention de leur table, puis VACUUM.

  ... apply_retention.py                      # simulation : combien de lignes seraient supprimées
  ... apply_retention.py --apply              # exécution
Options : --as-of max|today|AAAA-MM-JJ (défaut max)  --days N (même durée pour toutes les tables, utile en démonstration)  --vacuum-hours 168
--as-of max : la date de référence est la donnée la plus récente de la table. Les données du projet datent de 2024 : avec « today »,
tout serait supprimé. En production, utiliser --as-of today.
Seules les tables qui contiennent (ou peuvent contenir) des données personnelles sont limitées dans le temps ; Gold agrégé est conservé.
"""
import argparse
from datetime import datetime, timedelta, timezone

from pyspark.sql import functions as F, types as T

from common.config import BRONZE, SILVER, GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from governance.ops import count_where, delete_where, vacuum

# (couche, table, colonne de date, jours) : durées PROPOSÉES, à valider (voir docs/GOUVERNANCE_RGPD.md)
POLICIES = [
    ("bronze", "sales_stream", "event_ts", 90),                   # événements de vente avec identifiants pseudonymisés : fenêtre de retraitement
    ("silver", "sales_events", "event_ts", 180),
    ("silver", "_quarantine/sales_events", "event_ts", 30),       # lignes brutes rejetées : durée courte
]
ROOT = {"bronze": BRONZE, "silver": SILVER}

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--as-of", default="max")
ap.add_argument("--days", type=int, default=0)
ap.add_argument("--vacuum-hours", type=int, default=168)
args = ap.parse_args()

spark = get_spark("apply_retention")
spark.sparkContext.setLogLevel("WARN")
audit, total_deleted = [], 0
for layer, table, col, days in POLICIES:
    days = args.days or days
    path, label = f"{ROOT[layer]}/{table}", f"{layer}/{table}"
    try:
        df = read_table(spark, path)
    except Exception as e:
        print(f"  [ignoré] {label} : {type(e).__name__} (table absente)")
        continue
    if col not in df.columns:
        print(f"  [à configurer] {label} : colonne de date « {col} » absente (colonnes : {', '.join(df.columns[:8])}...)")
        continue
    dtype = df.schema[col].dataType
    if args.as_of == "max":
        ref = df.agg(F.max(F.col(col).cast("timestamp"))).first()[0]      # cast : la colonne peut être du texte en Bronze
    elif args.as_of == "today":
        ref = datetime.now(timezone.utc)
    else:
        ref = datetime.fromisoformat(args.as_of)
    if ref is None:
        print(f"  [vide] {label}")
        continue
    cutoff = (ref - timedelta(days=days))
    lit = cutoff.strftime("%Y-%m-%d") if isinstance(dtype, T.DateType) else cutoff.strftime("%Y-%m-%d %H:%M:%S")
    cond = f"`{col}` < '{lit}'" if isinstance(dtype, T.DateType) else f"CAST(`{col}` AS TIMESTAMP) < '{lit}'"
    n, n_all = count_where(spark, path, cond), df.count()
    nulls = df.filter(F.col(col).isNull()).count()
    print(f"  {label:34s} rétention {days:>3} j, coupure {lit} : {n:>8,} / {n_all:,} ligne(s) à supprimer" + (f" ({nulls:,} sans date, conservées)" if nulls else ""))
    if args.apply and n:
        delete_where(spark, path, cond)
        vacuum(spark, path, args.vacuum_hours)
        total_deleted += n
        audit.append((datetime.now(timezone.utc).isoformat(), "retention", label, f"{col} < {lit}", int(n)))

if args.apply and audit:
    schema = T.StructType([T.StructField("ts", T.StringType()), T.StructField("action", T.StringType()), T.StructField("table_name", T.StringType()),
                           T.StructField("condition", T.StringType()), T.StructField("rows_deleted", T.LongType())])
    write_table(spark.createDataFrame(audit, schema), f"{GOLD}/_governance_audit_retention", mode="append", merge_schema=True)
print(f"{total_deleted:,} ligne(s) supprimée(s)" if args.apply else "simulation terminée : rien n'a été modifié (--apply pour exécuter)")
