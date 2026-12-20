"""Modèle (a) : prévision de la demande à J+1 et J+7 avec Spark MLlib.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      --conf spark.executor.memory=2g --conf spark.driver.memory=2g \
      /opt/freshflow/src/ml/train_demand.py [--horizon 1,7] [--models gbt,rf] [--targets log1p,ratio] \
      [--sample-series 0.1] [--max-iter 60] [--max-depth 5] [--no-mlflow]

Démarche : références (J-7, moyenne mobile 7 j) -> candidats MLlib entraînés sur un échantillon de séries de la
période d'apprentissage -> choix du meilleur sur la VALIDATION (WAPE sur les jours sans rupture) -> mesure UNIQUE
sur le TEST (fichier eval). Sorties : gold/model_metrics, gold/demand_predictions_h{1,7}, gold/models/*,
et le suivi MLflow (paramètres, métriques, importance des variables).
"""
import argparse
import os
import uuid
from datetime import datetime, timezone

import pandas as pd
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.sql import functions as F

from common.config import GOLD
from common.io import write_table, read_table
from common.spark_session import get_spark
from ml.helpers import FEATURES, SERIES, TARGETS, build_pipeline, metrics, prepare, sample_series, volume_tiers
from ml.tracking import Tracker

ap = argparse.ArgumentParser()
ap.add_argument("--horizon", default="1,7")
ap.add_argument("--models", default="gbt", help="gbt, rf (séparés par des virgules)")
ap.add_argument("--targets", default="log1p,ratio", help="raw, log1p, ratio")
ap.add_argument("--sample-series", type=float, default=0.1, help="fraction de séries utilisées pour l'apprentissage")
ap.add_argument("--max-iter", type=int, default=60)
ap.add_argument("--max-depth", type=int, default=5)
ap.add_argument("--num-trees", type=int, default=60)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no-mlflow", action="store_true")
ap.add_argument("--no-save", action="store_true", help="n'écrit ni modèle ni prédictions ni métriques")
ap.add_argument("--tracking-uri", default=None)
args = ap.parse_args()

RUN_ID = uuid.uuid4().hex[:12]
RUN_TS = datetime.now(timezone.utc).replace(tzinfo=None)
spark = get_spark("train_demand")
spark.sparkContext.setLogLevel("ERROR")
tracker = Tracker(args.tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"), "freshflow-demand",
                  enabled=not args.no_mlflow)
pd.set_option("display.width", 200)
all_rows = []          # métriques à persister


def regressor(kind):
    common = dict(featuresCol="features", labelCol="label", weightCol="sample_weight", maxBins=32, seed=args.seed,
                  subsamplingRate=0.8)
    if kind == "gbt":
        return GBTRegressor(maxIter=args.max_iter, maxDepth=args.max_depth, stepSize=0.1, **common)
    return RandomForestRegressor(numTrees=args.num_trees, maxDepth=args.max_depth, **common)


def evaluate(df, pred_col, split, name, horizon, target_mode, tiers):
    """Métriques globales et par tranche de volume, sur les jours sans rupture ('clean') et sur toutes les lignes."""
    rows = []
    d = df.join(F.broadcast(tiers), SERIES)
    for subset, sub in (("clean", d.where(F.col("sample_weight") == 1.0)), ("all", d)):
        g = metrics(sub, pred_col).assign(tier="ALL")
        t = metrics(sub, pred_col, by=["tier"])
        out = pd.concat([g, t], ignore_index=True)
        out.insert(0, "subset", subset)
        rows.append(out)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "split", split)
    out.insert(0, "target_mode", target_mode)
    out.insert(0, "model", name)
    out.insert(0, "horizon", horizon)
    return out


def pick(m, subset="clean", tier="ALL"):
    return m[(m["subset"] == subset) & (m["tier"] == tier)].iloc[0]


for h in [int(x) for x in args.horizon.split(",")]:
    print(f"\n{'=' * 100}\nHORIZON J+{h}\n{'=' * 100}", flush=True)
    data = prepare(read_table(spark, f"{GOLD}/features_demand").where(F.col("horizon") == h))
    train_full = data.where(F.col("split") == "train")
    val = data.where(F.col("split") == "val").cache()
    test = data.where(F.col("split") == "test").cache()
    tiers = volume_tiers(train_full)
    train = sample_series(train_full.where(F.col("sample_weight") > 0), args.sample_series, args.seed).cache()
    n_train, n_val, n_test = train.count(), val.count(), test.count()
    means = {s: d.agg(F.avg("y")).first()[0] for s, d in (("train", train_full), ("val", val), ("test", test))}
    print(f"lignes : apprentissage (échantillon) {n_train:,} | validation {n_val:,} | test {n_test:,}")
    print("niveau moyen des ventes : " + " | ".join(f"{s} {m:.3f}" for s, m in means.items())
          + f"  (val/train = {means['val'] / means['train']:.2f})")

    # ---------------------------------------------------------------- références
    base = {}
    for name, col in (("ref_J-7", "baseline_j7"), ("ref_MM7", "baseline_ma7")):
        m = pd.concat([evaluate(val.withColumn("pred", F.col(col)), "pred", "val", name, h, "-", tiers),
                       evaluate(test.withColumn("pred", F.col(col)), "pred", "test", name, h, "-", tiers)])
        all_rows.append(m)
        base[name] = m

    # ---------------------------------------------------------------- candidats (choix sur la validation)
    cands = []
    for kind in args.models.split(","):
        for tmode in args.targets.split(","):
            label_fn, back_fn = TARGETS[tmode]
            name = f"{kind}_{tmode}"
            tracker.start(f"{name}_h{h}_{RUN_ID}")
            model = build_pipeline(regressor(kind)).fit(train.withColumn("label", label_fn()).where(F.col("label").isNotNull()))
            pv = model.transform(val).withColumn("pred", F.greatest(back_fn(F.col("prediction")), F.lit(0.0)))
            mv = evaluate(pv, "pred", "val", name, h, tmode, tiers)
            r = pick(mv)
            cands.append((float(r["wape"]), name, kind, tmode, model, mv))
            print(f"  candidat {name:14s}: WAPE validation (jours sans rupture) = {r['wape']:.4f}", flush=True)
            tracker.params({"horizon": h, "model": kind, "target_mode": tmode, "sample_series": args.sample_series,
                            "n_train": n_train, "max_iter": args.max_iter, "max_depth": args.max_depth,
                            "num_trees": args.num_trees, "n_features": len(FEATURES)})
            tracker.metrics({"val_clean_wape": r["wape"], "val_clean_rmse": r["rmse"], "val_clean_bias": r["bias"]})
            tracker.end()
            all_rows.append(mv)

    cands.sort(key=lambda c: c[0])
    best_wape, best_name, kind, tmode, best, mv = cands[0]
    print(f"\n  >> retenu sur la validation : {best_name} (WAPE {best_wape:.4f})", flush=True)

    # ---------------------------------------------------------------- mesure unique sur le test
    _, back_fn = TARGETS[tmode]
    pt = best.transform(test).withColumn("pred", F.greatest(back_fn(F.col("prediction")), F.lit(0.0)))
    mt = evaluate(pt, "pred", "test", best_name, h, tmode, tiers)
    all_rows.append(mt)

    summary = []
    for lbl, m_val, m_test in (("ref_J-7", base["ref_J-7"], base["ref_J-7"]), ("ref_MM7", base["ref_MM7"], base["ref_MM7"]),
                               (best_name, mv, mt)):
        row = {"modèle": lbl}
        for sp, m in (("val", m_val), ("test", m_test)):
            m = m[m["split"] == sp]
            c, a = pick(m, "clean"), pick(m, "all")
            row[f"{sp} WAPE sans rupture"], row[f"{sp} WAPE toutes lignes"] = round(c["wape"], 4), round(a["wape"], 4)
            row[f"{sp} biais"], row[f"{sp} RMSE"] = round(c["bias"], 4), round(c["rmse"], 3)
        summary.append(row)
    print("\n  Comparaison (biais et RMSE sur les jours sans rupture) :")
    print(pd.DataFrame(summary).to_string(index=False))
    print("\n  WAPE du modèle retenu par tranche de volume (test, jours sans rupture) :")
    tt = mt[(mt["subset"] == "clean")][["tier", "n", "wape", "bias"]].round(4)
    tb = base["ref_MM7"][(base["ref_MM7"]["split"] == "test") & (base["ref_MM7"]["subset"] == "clean")][["tier", "wape"]] \
        .rename(columns={"wape": "wape_ref_MM7"}).round(4)
    print(tt.merge(tb, on="tier").to_string(index=False))

    imp = sorted(zip(FEATURES, best.stages[-1].featureImportances.toArray().tolist()), key=lambda x: -x[1])
    print("\n  Variables les plus importantes : " + ", ".join(f"{n} {v:.3f}" for n, v in imp[:8]))

    # ---------------------------------------------------------------- sorties
    model_path = f"{GOLD}/models/demand_{best_name}_h{h}"
    if not args.no_save:
        best.write().overwrite().save(model_path)
        pv_best = best.transform(val).withColumn("pred", F.greatest(back_fn(F.col("prediction")), F.lit(0.0)))
        preds = (pt.withColumn("split", F.lit("test")).unionByName(pv_best.withColumn("split", F.lit("val")))
                 .select(*SERIES, "origin_dt", "target_dt", "horizon", "split", "y", "sample_weight", "pred",
                         "baseline_j7", "baseline_ma7")
                 .withColumn("model", F.lit(best_name)).withColumn("run_id", F.lit(RUN_ID)))
        write_table(preds, f"{GOLD}/demand_predictions_h{h}", partition_by=["split"])
        print(f"\n  modèle -> {model_path} | prédictions -> {GOLD}/demand_predictions_h{h}")
    tracker.start(f"selected_{best_name}_h{h}_{RUN_ID}")
    tracker.params({"horizon": h, "model": kind, "target_mode": tmode, "sample_series": args.sample_series,
                    "n_train": n_train, "max_iter": args.max_iter, "max_depth": args.max_depth})
    tracker.tags({"role": "selected", "model_path": model_path, "run_id": RUN_ID})
    for sp, m in (("val", mv), ("test", mt)):
        c = pick(m)
        tracker.metrics({f"{sp}_clean_wape": c["wape"], f"{sp}_clean_rmse": c["rmse"], f"{sp}_clean_bias": c["bias"]})
    for name, m in base.items():
        c = pick(m[m["split"] == "test"])
        tracker.metrics({f"test_clean_wape_{name.replace('-', '')}": c["wape"]})
    tracker.dict(dict(imp), "feature_importance.json")
    tracker.end()
    for d in (val, test, train):
        d.unpersist()

if not args.no_save and all_rows:
    out = pd.concat(all_rows, ignore_index=True)
    out["run_id"], out["run_ts"] = RUN_ID, RUN_TS
    out = out.astype({"horizon": "int64", "n": "int64"})
    write_table(spark.createDataFrame(out), f"{GOLD}/model_metrics", mode="append", merge_schema=True)
    print(f"\nMétriques écrites dans {GOLD}/model_metrics (run {RUN_ID})")
spark.stop()
