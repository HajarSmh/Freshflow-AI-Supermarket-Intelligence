"""Contrôle de confidentialité de tout le lac : aucune donnée personnelle en clair, aucune colonne d'identité ou de paiement.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/jobs/check_privacy.py
Options : --layers bronze,silver,gold  --allow store_name,silver/dim_store.store_name  --sample 50000
Code de sortie 1 si une anomalie est trouvée (utilisable dans Airflow). Les tables de quarantaine (silver/_quarantine/*) sont incluses :
elles contiennent les lignes brutes rejetées et sont donc un endroit classique de fuite.
"""
import argparse
import sys

from common.io import read_table
from common.spark_session import get_spark
from governance.privacy import check_table
from governance.scan import all_tables

ap = argparse.ArgumentParser()
ap.add_argument("--layers", default="bronze,silver,gold")
ap.add_argument("--allow", default="", help="colonnes à ignorer : 'colonne' ou 'couche/table.colonne' (faux positifs justifiés)")
ap.add_argument("--sample", type=int, default=50_000)
args = ap.parse_args()

spark = get_spark("check_privacy")
spark.sparkContext.setLogLevel("WARN")
allow = frozenset(a.strip() for a in args.allow.split(",") if a.strip())

tables = all_tables(spark, tuple(args.layers.split(",")))
print(f"{len(tables)} tables trouvées", flush=True)
all_problems = []
for layer, label, path in tables:
    try:
        probs = check_table(read_table(spark, path), label, allow, args.sample)
    except Exception as e:                       # table illisible : à signaler, pas à ignorer
        probs = [{"table": label, "column": "-", "problem": f"illisible ({type(e).__name__})", "count": -1}]
    status = "OK " if not probs else "KO "
    print(f"[{status}] {label}", flush=True)
    for p in probs:
        print(f"       - {p['column']} : {p['problem']}" + (f" ({p['count']:,} lignes)" if p["count"] >= 0 else ""), flush=True)
    all_problems += probs

print(f"\n{len(tables)} tables contrôlées, {len(all_problems)} anomalie(s)")
sys.exit(1 if all_problems else 0)
