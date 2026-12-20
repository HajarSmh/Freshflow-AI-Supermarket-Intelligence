"""Évaluation a posteriori des alertes de température contre la vérité terrain injectée (jamais passée par Kafka).

Définitions (par détecteur) :
  - rappel d'événement : part des anomalies injectées avec au moins une minute d'alerte dans [début, fin) ;
  - délai de détection : minutes entre le début de l'anomalie et la première alerte (médiane, anomalies détectées) ;
  - rappel par minute : minutes d'alerte dans [début, fin) / minutes scorées dans [début, fin) ;
  - précision par minute : minutes d'alerte dans [début, fin + tolérance) / toutes les minutes d'alerte ;
  - fausses alertes : minutes d'alerte hors de toute fenêtre [début, fin + tolérance), par capteur et par jour.
La tolérance (défaut 30 min) évite de compter comme fausses les alertes qui s'éteignent après la fin de l'anomalie
(les variables de fenêtre ont de la mémoire).
"""
import pandas as pd
from pyspark.sql import DataFrame, SparkSession, functions as F

DETECTORS = {"zscore": "alert_z", "kmeans": "alert_km"}


def load_truth(spark: SparkSession, path: str) -> DataFrame:
    pdf = pd.read_csv(path, dtype=str)
    sdf = spark.createDataFrame(pdf[["sensor_id", "start_ts", "end_ts", "kind"]])
    return sdf.withColumn("start_ts", F.to_timestamp("start_ts")).withColumn("end_ts", F.to_timestamp("end_ts"))


def evaluate(scored: DataFrame, truth: DataFrame, tolerance_min: int = 30, detectors=None) -> pd.DataFrame:
    """scored : lignes valides avec sensor_id, event_ts et les colonnes d'alerte. Retourne un tableau long
    (detector, kind, metric, value)."""
    detectors = detectors or DETECTORS
    lo, hi = scored.agg(F.min("event_ts"), F.max("event_ts")).first()
    tr = (truth.where((F.col("start_ts") >= F.lit(lo)) & (F.col("end_ts") <= F.lit(hi)))
               .select(F.col("sensor_id").alias("t_sensor"), F.col("start_ts").alias("t_start"),
                       F.col("end_ts").alias("t_end"), "kind")
               .withColumn("t_ext", F.col("t_end") + F.expr(f"INTERVAL {int(tolerance_min)} MINUTES"))).cache()
    n_events = tr.count()
    n_sensors = scored.select("sensor_id").distinct().count()
    sensor_days = max(n_sensors * (hi - lo).total_seconds() / 86400.0, 1e-9)
    cols = list(detectors.values())
    j = (scored.select("sensor_id", "event_ts", *cols)
               .join(F.broadcast(tr), (F.col("sensor_id") == F.col("t_sensor")) & (F.col("event_ts") >= F.col("t_start"))
                     & (F.col("event_ts") < F.col("t_ext")), "left")
               .select("sensor_id", "event_ts", *cols, "t_sensor", "t_start", "t_end", "kind")).cache()
    rows = []
    in_ext, in_core = F.col("kind").isNotNull(), F.col("kind").isNotNull() & (F.col("event_ts") < F.col("t_end"))
    for name, col in detectors.items():
        a = F.col(col)
        m = j.agg(F.sum(a.cast("int")).alias("alert_min"),
                  F.sum(F.when(a & in_ext, 1).otherwise(0)).alias("alert_in_ext"),
                  F.sum(F.when(a & ~in_ext, 1).otherwise(0)).alias("fp_min"),
                  F.sum(F.when(a & in_core, 1).otherwise(0)).alias("alert_core"),
                  F.sum(F.when(in_core, 1).otherwise(0)).alias("core_min")).first()
        alert_min = m["alert_min"] or 0
        rows += [(name, "ALL", "alert_minutes", float(alert_min)),
                 (name, "ALL", "precision_min", (m["alert_in_ext"] or 0) / alert_min if alert_min else float("nan")),
                 (name, "ALL", "recall_min", (m["alert_core"] or 0) / m["core_min"] if m["core_min"] else float("nan")),
                 (name, "ALL", "false_alert_min_per_sensor_day", (m["fp_min"] or 0) / sensor_days)]
        first = (j.where(a & in_core).groupBy("t_sensor", "t_start").agg(F.min("event_ts").alias("first_alert"))
                  .withColumnRenamed("t_sensor", "f_sensor").withColumnRenamed("t_start", "f_start"))
        ev = (tr.join(first, (F.col("t_sensor") == F.col("f_sensor")) & (F.col("t_start") == F.col("f_start")), "left")
                .withColumn("detected", F.col("first_alert").isNotNull().cast("int"))
                .withColumn("delay_min", (F.col("first_alert").cast("long") - F.col("t_start").cast("long")) / 60.0))
        by_kind = ev.groupBy("kind").agg(F.count("*").alias("n"), F.sum("detected").alias("hit"),
                                         F.percentile_approx("delay_min", 0.5).alias("delay")).toPandas()
        tot_n, tot_hit = int(by_kind["n"].sum()), int(by_kind["hit"].sum())
        overall = ev.agg(F.percentile_approx("delay_min", 0.5).alias("delay")).first()["delay"]
        rows += [(name, "ALL", "n_events", float(tot_n)),
                 (name, "ALL", "event_recall", tot_hit / tot_n if tot_n else float("nan")),
                 (name, "ALL", "median_delay_min", float(overall) if overall is not None else float("nan"))]
        for r in by_kind.itertuples():
            rows += [(name, r.kind, "n_events", float(r.n)), (name, r.kind, "event_recall", r.hit / r.n),
                     (name, r.kind, "median_delay_min", float(r.delay) if r.delay is not None else float("nan"))]
    j.unpersist()
    tr.unpersist()
    return pd.DataFrame(rows, columns=["detector", "kind", "metric", "value"])


def summary_table(m: pd.DataFrame) -> pd.DataFrame:
    """Vue lisible : une ligne par détecteur, rappel d'événement par type d'anomalie et qualité des alertes."""
    out = []
    for det, g in m.groupby("detector"):
        v = lambda kind, metric: g[(g.kind == kind) & (g.metric == metric)]["value"].squeeze()     # noqa: E731
        row = {"détecteur": det, "événements": int(v("ALL", "n_events")),
               "rappel événements": round(v("ALL", "event_recall"), 3)}
        for kind in ("drift", "failure", "stuck"):
            sel = g[(g.kind == kind) & (g.metric == "event_recall")]["value"]
            row[f"rappel {kind}"] = round(float(sel.iloc[0]), 3) if len(sel) else float("nan")
        row.update({"délai médian (min)": round(v("ALL", "median_delay_min"), 1),
                    "précision (minutes)": round(v("ALL", "precision_min"), 3),
                    "rappel (minutes)": round(v("ALL", "recall_min"), 3),
                    "fausses alertes (min/capteur/jour)": round(v("ALL", "false_alert_min_per_sensor_day"), 2)})
        out.append(row)
    return pd.DataFrame(out)