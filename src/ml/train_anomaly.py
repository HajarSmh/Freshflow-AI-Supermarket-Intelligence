"""Modèle (c) : détection non supervisée d'anomalies de température (z-score glissant + KMeans).

  # entraînement (historique 97 jours : src/ingestion/sensor_history.py), puis évaluation sur la période de test
  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      --conf spark.executor.memory=2g --conf spark.driver.memory=2g \
      /opt/freshflow/src/ml/train_anomaly.py [--train-days 60] [--k 8] [--z 4] [--persist 10] [--quantile 0.97]
  # évaluation du modèle déjà entraîné sur d'autres mesures (ex. le flux rejoué dans bronze/sensor_readings)
  ... train_anomaly.py --eval-only --source s3a://bronze/sensor_readings --truth /opt/freshflow/data/ground_truth/sensor_anomalies.csv

Démarche : variables de fenêtre -> (apprentissage) KMeans sur un échantillon de la période d'apprentissage, seuil =
quantile du score sur cette période (aucune étiquette utilisée) -> (test) alertes sur les jours suivants -> rappel et
fausses alertes mesurés a posteriori avec la vérité terrain. Sorties : gold/sensor_features, gold/models/sensor_kmeans,
gold/models/sensor_detector_params, gold/sensor_anomaly_metrics, gold/sensor_alerts_batch, suivi MLflow.
"""
import argparse
import os
import uuid
from datetime import datetime, timezone

import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from common.config import BRONZE, GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from ml.anomaly_eval import evaluate, load_truth, summary_table
from ml.tracking import Tracker
from transformations.anomaly import (KM_FEATURES, KM_WINDOW_S, PERSIST_MIN, Z_LAG_S, Z_WINDOW_S, add_alerts,
                                     add_window_features, kmeans_pipeline, add_kmeans_score, main_clusters)

ap = argparse.ArgumentParser()
ap.add_argument("--source", default=f"{BRONZE}/sensor_history")
ap.add_argument("--truth", default="/opt/freshflow/data/ground_truth/sensor_anomalies_history.csv")
ap.add_argument("--train-days", type=int, default=60, help="jours d'apprentissage (le reste sert de test)")
ap.add_argument("--k", type=int, default=8)
ap.add_argument("--min-share", type=float, default=0.02, help="part minimale d'un cluster pour compter comme état normal")
ap.add_argument("--z", type=float, default=4.0, help="seuil du z-score (valeur absolue)")
ap.add_argument("--persist", type=int, default=PERSIST_MIN, help="minutes consécutives de drapeau pour une alerte")
ap.add_argument("--quantile", type=float, default=0.97, help="quantile du score KMeans (apprentissage) = seuil")
ap.add_argument("--km-sample", type=float, default=0.2, help="fraction des lignes d'apprentissage pour ajuster KMeans")
ap.add_argument("--tolerance", type=int, default=30, help="minutes après la fin d'une anomalie non comptées en fausses")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--eval-only", action="store_true", help="charge le modèle sauvegardé et évalue --source en entier")
ap.add_argument("--no-mlflow", action="store_true")
ap.add_argument("--no-save", action="store_true")
ap.add_argument("--tracking-uri", default=None)
args = ap.parse_args()

RUN_ID, RUN_TS = uuid.uuid4().hex[:12], datetime.now(timezone.utc).replace(tzinfo=None)
spark = get_spark("train_anomaly")
spark.sparkContext.setLogLevel("ERROR")
tracker = Tracker(args.tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"), "freshflow-anomaly",
                  enabled=not args.no_mlflow)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
MODEL_PATH, PARAMS_PATH = f"{GOLD}/models/sensor_kmeans", f"{GOLD}/models/sensor_detector_params"

raw = (read_table(spark, args.source).select("sensor_id", "store_id", F.col("event_ts").cast("timestamp").alias("event_ts"),
                                             "temperature_c"))
truth = load_truth(spark, args.truth)

if args.eval_only:
    p = read_table(spark, PARAMS_PATH).orderBy(F.col("run_ts").desc()).first()
    model = PipelineModel.load(MODEL_PATH)
    km_thr, z_thr, persist = p["km_threshold"], p["z_threshold"], p["persist_min"]
    km_keep = [int(c) for c in p["km_keep"].split(",")]
    print(f"modèle {p['run_id']} | seuil KMeans {km_thr:.3f} | seuil z {z_thr} | persistance {persist} min")
    scored = add_alerts(add_window_features(raw), model, km_thr, z_thr, persist, km_keep).cache()
    test = scored
else:
    # ---------------------------------------------------------------- variables (écrites une fois dans Gold)
    feats = add_window_features(raw)
    if not args.no_save:
        write_table(feats.where("valid"), f"{GOLD}/sensor_features", partition_by=None)
        feats = read_table(spark, f"{GOLD}/sensor_features")
    feats = feats.where("valid")
    t0 = feats.agg(F.min("event_ts")).first()[0]
    train_end = (pd.Timestamp(t0).normalize() + pd.Timedelta(days=args.train_days)).to_pydatetime()
    train = feats.where(F.col("event_ts") < F.lit(train_end))
    print(f"apprentissage : avant {train_end} ({args.train_days} jours) | test : après")

    # ---------------------------------------------------------------- KMeans (sans étiquette) et seuil
    sample = train.sample(False, args.km_sample, args.seed).cache()
    n_fit = sample.count()
    tracker.start(f"anomaly_kmeans_k{args.k}_{RUN_ID}")
    model = kmeans_pipeline(args.k, args.seed).fit(sample)
    km_keep = main_clusters(model, sample, args.min_share)
    sample.unpersist()
    km_thr = add_kmeans_score(train, model, km_keep).approxQuantile("km_score", [args.quantile], 0.001)[0]
    z_thr, persist = args.z, args.persist
    print(f"KMeans k={args.k} ajusté sur {n_fit:,} lignes | clusters « normaux » {km_keep} | "
          f"seuil (quantile {args.quantile}) = {km_thr:.3f}", flush=True)
    sizes = (model.transform(train.sample(False, 0.05, args.seed)).groupBy("km_cluster").count()
             .orderBy("km_cluster").toPandas())
    print("taille des clusters (5 % de l'apprentissage) :", dict(zip(sizes["km_cluster"], sizes["count"])))

    # ---------------------------------------------------------------- alertes sur la période de test
    test = add_alerts(feats.where(F.col("event_ts") >= F.lit(train_end)), model, km_thr, z_thr, persist, km_keep).cache()

n_test = test.count()
print(f"lignes scorées (test) : {n_test:,}", flush=True)
metrics_long = evaluate(test, truth, args.tolerance)
print("\nRésultats a posteriori (vérité terrain) :")
print(summary_table(metrics_long).to_string(index=False))
print("\nDétail par type d'anomalie :")
print(metrics_long[metrics_long.kind != "ALL"].pivot_table(index=["detector", "kind"], columns="metric",
                                                           values="value").round(3).to_string())

# -------------------------------------------------------------------- sorties
if not args.eval_only:
    tracker.params({"k": args.k, "min_share": args.min_share, "z_threshold": z_thr, "persist_min": persist, "quantile": args.quantile,
                    "train_days": args.train_days, "km_sample": args.km_sample, "n_fit": n_fit,
                    "z_window_s": Z_WINDOW_S, "z_lag_s": Z_LAG_S, "km_window_s": KM_WINDOW_S, "n_features": len(KM_FEATURES)})
    tracker.metrics({"km_threshold": km_thr})
    for r in metrics_long[(metrics_long.kind == "ALL") & (metrics_long.metric != "n_events")].itertuples():
        tracker.metrics({f"{r.detector}_{r.metric}": r.value})
    for r in metrics_long[(metrics_long.kind != "ALL") & (metrics_long.metric == "event_recall")].itertuples():
        tracker.metrics({f"{r.detector}_recall_{r.kind}": r.value})
    tracker.tags({"role": "selected", "run_id": RUN_ID})
    tracker.end()
    if not args.no_save:
        model.write().overwrite().save(MODEL_PATH)
        params = pd.DataFrame([{"run_id": RUN_ID, "run_ts": RUN_TS, "k": args.k, "km_threshold": float(km_thr),
                                "z_threshold": float(z_thr), "persist_min": int(persist), "km_keep": ",".join(map(str, km_keep)), "quantile": args.quantile,
                                "z_window_s": Z_WINDOW_S, "z_lag_s": Z_LAG_S, "km_window_s": KM_WINDOW_S, "train_end": str(train_end),
                                "source": args.source}])
        write_table(spark.createDataFrame(params), PARAMS_PATH, mode="append", merge_schema=True)
        print(f"\nmodèle -> {MODEL_PATH} | paramètres -> {PARAMS_PATH}")
if not args.no_save:
    m = metrics_long.assign(run_id=RUN_ID, run_ts=RUN_TS, mode="eval_only" if args.eval_only else "train",
                            source=args.source)
    write_table(spark.createDataFrame(m), f"{GOLD}/sensor_anomaly_metrics", mode="append", merge_schema=True)
    if not args.eval_only:
        alerts = (test.where("alert_z OR alert_km")
                      .select("sensor_id", "store_id", "event_ts", "level", "z", "km_score", "alert_z", "alert_km")
                      .withColumn("run_id", F.lit(RUN_ID)))
        write_table(alerts, f"{GOLD}/sensor_alerts_batch")
    print(f"Métriques -> {GOLD}/sensor_anomaly_metrics (run {RUN_ID})")
spark.stop()