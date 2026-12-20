"""Gold (Delta) -> couche de service PostgreSQL pour Grafana et Superset.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      [--packages org.postgresql:postgresql:42.7.4] /opt/freshflow/src/jobs/export_serving.py [--only decisions,sensor_alerts] [--strict]

Ni Grafana ni Superset ne lisent Delta Lake directement : les tables Gold utiles aux tableaux de bord sont copiées (écrasées à chaque
exécution) dans une base PostgreSQL « freshflow_serving », qui joue le rôle de couche de service de l'architecture Lambda. Les vues
(docker/serving/init.sql) en tirent les indicateurs prêts à afficher. Les tables absentes de Gold sont ignorées (avertissement) sauf avec --strict.

Connexion (variables d'environnement du conteneur Spark, valeurs de développement par défaut) :
  SERVING_JDBC_URL   jdbc:postgresql://postgres-meta:5432/freshflow_serving
  SERVING_USER       freshflow
  SERVING_PASSWORD   freshflow
Le pilote JDBC PostgreSQL doit être disponible : jar dans /opt/spark/jars (Dockerfile) ou option --packages.
"""
import argparse
import os
import sys

from pyspark.sql import DataFrame, functions as F

from common.config import BRONZE, GOLD
from common.io import read_table
from common.spark_session import get_spark

ap = argparse.ArgumentParser()
ap.add_argument("--only", default="", help="liste de tables cibles séparées par des virgules (défaut : toutes)")
ap.add_argument("--strict", action="store_true", help="code de sortie 1 si une table source est absente")
args = ap.parse_args()

URL = os.environ.get("SERVING_JDBC_URL", "jdbc:postgresql://postgres-meta:5432/freshflow_serving")
PROPS = {"user": os.environ.get("SERVING_USER", "freshflow"), "password": os.environ.get("SERVING_PASSWORD", "freshflow"),
         "driver": "org.postgresql.Driver"}
spark = get_spark("export_serving")
spark.sparkContext.setLogLevel("WARN")

ALERT_COLS = ["sensor_id", "store_id", "event_ts", "level", "z", "km_score", "alert_z", "alert_km"]
READING_COLS = {"sensor_id", "store_id", "event_ts", "temperature_c"}


def sensor_alerts() -> DataFrame:
    """Alertes du rejeu en flux et de l'évaluation batch, avec leur origine."""
    parts = []
    for name, path in (("batch", f"{GOLD}/sensor_alerts_batch"), ("stream", f"{GOLD}/sensor_alerts_stream")):
        try:
            parts.append(read_table(spark, path).select(*ALERT_COLS).withColumn("source", F.lit(name)))
        except Exception as e:                                                   # table absente : on exporte l'autre
            print(f"  [ignoré] {path} : {type(e).__name__}", flush=True)
    if not parts:
        raise FileNotFoundError("aucune table d'alertes capteurs")
    out = parts[0]
    for p in parts[1:]:
        out = out.unionByName(p)
    return out.dropDuplicates(["sensor_id", "event_ts", "source"])


def sensor_hourly() -> DataFrame:
    """Température moyenne, minimale et maximale par capteur et par heure (flux rejoué et historique de 97 jours si présents)."""
    parts = []
    for path in (f"{BRONZE}/sensor_history", f"{BRONZE}/sensor_readings"):
        try:
            d = read_table(spark, path)
            if READING_COLS <= set(d.columns):
                parts.append(d.select("sensor_id", "store_id", F.col("event_ts").cast("timestamp").alias("event_ts"), "temperature_c"))
        except Exception as e:
            print(f"  [ignoré] {path} : {type(e).__name__}", flush=True)
    if not parts:
        raise FileNotFoundError("aucune table de mesures capteurs")
    raw = parts[0]
    for p in parts[1:]:
        raw = raw.unionByName(p)
    return (raw.dropDuplicates(["sensor_id", "event_ts"]).groupBy("sensor_id", "store_id", F.date_trunc("hour", "event_ts").alias("hour_ts"))
               .agg(F.count("*").alias("n"), F.round(F.avg("temperature_c"), 3).alias("temp_avg"),
                    F.round(F.min("temperature_c"), 3).alias("temp_min"), F.round(F.max("temperature_c"), 3).alias("temp_max")))


def gold(name):
    return lambda: read_table(spark, f"{GOLD}/{name}")


# table cible -> fonction qui construit le DataFrame
TABLES = {
    "decisions": gold("decisions"),
    "decision_metrics": gold("decision_metrics"),
    "replenishment_decisions": gold("replenishment_decisions"),
    "replenishment_metrics": gold("replenishment_metrics"),
    "model_metrics": gold("model_metrics"),
    "lot_model_metrics": gold("lot_model_metrics"),
    "sensor_anomaly_metrics": gold("sensor_anomaly_metrics"),
    "sensor_daily": gold("sensor_daily"),
    "sensor_alerts": sensor_alerts,
    "sensor_hourly": sensor_hourly,
}
wanted = [t.strip() for t in args.only.split(",") if t.strip()] or list(TABLES)
unknown = [t for t in wanted if t not in TABLES]
if unknown:
    raise SystemExit(f"tables inconnues : {unknown} (disponibles : {list(TABLES)})")

def root_cause(e: Exception) -> str:
    """Dernière ligne « Caused by » de la trace Java (la première ligne d'une Py4JJavaError ne dit rien)."""
    lines = [l.strip() for l in str(e).splitlines() if l.strip()]
    causes = [l for l in lines if l.startswith("Caused by:")]
    if causes:
        return causes[-1][:300]
    for l in lines:
        if "Exception" in l or "Error" in l:
            return l[:300]
    return lines[0][:300] if lines else type(e).__name__


# Contrôle du pilote avant de commencer : évite dix échecs identiques (le pilote doit aussi être présent sur les exécuteurs)
try:
    spark._jvm.java.lang.Class.forName("org.postgresql.Driver")
except Exception:
    sys.exit("Pilote JDBC PostgreSQL introuvable dans le driver Spark. Relancer avec : --packages org.postgresql:postgresql:42.7.4 "
             "(ou ajouter le jar postgresql-42.7.4.jar à /opt/spark/jars dans l'image du master ET du worker, puis reconstruire).")

done, skipped, failed = [], [], []
for target in wanted:
    try:
        df = TABLES[target]()
    except Exception as e:                                                       # source absente (modèle jamais entraîné, par exemple)
        print(f"[ignoré] {target} : source indisponible ({type(e).__name__}: {str(e).splitlines()[0][:120]})", flush=True)
        skipped.append(target)
        continue
    try:
        # truncate : conserve la table et les vues qui en dépendent ; la table est créée au premier passage
        n = df.count()
        df.write.jdbc(URL, target, mode="overwrite", properties={**PROPS, "truncate": "true"})
        print(f"[ok] {target} : {n:,} lignes -> {URL.rsplit('/', 1)[-1]}.{target}", flush=True)
        done.append(target)
    except Exception as e:
        print(f"[ÉCHEC] {target} : {root_cause(e)}", flush=True)
        failed.append(target)

print(f"\nexportées : {len(done)} | ignorées : {len(skipped)} {skipped} | en échec : {len(failed)} {failed}")
if failed or (args.strict and skipped):
    sys.exit(1)
spark.stop()