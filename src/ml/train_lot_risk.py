"""Modèle (b) : risque d'invendus par lot (classification binaire sur gold/lot_risk).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 \
      --conf spark.executor.memory=2g --conf spark.driver.memory=2g \
      /opt/freshflow/src/ml/train_lot_risk.py [--models gbt,rf,lr] [--sample-lots 0.2] [--max-iter 60] [--no-mlflow]

Une ligne = (lot, jour) ; étiquette = au moins max(1, 5 %) des unités invendues à péremption. Trois algorithmes (GBT,
forêt aléatoire, régression logistique = référence linéaire interprétable), classes pondérées (peu de positifs).
Démarche identique au modèle (a) : référence naïve -> candidats entraînés sur l'apprentissage -> choix sur la VALIDATION
(AUC-PR par défaut) -> seuil d'alerte (F1 maximal) fixé sur la validation -> mesure UNIQUE sur le TEST.
L'exactitude n'est pas rapportée (un modèle qui répond toujours « non » en aurait ~96 %) : AUC, précision, rappel.
Une ablation (sans température) mesure l'apport des capteurs. Sorties : gold/lot_model_metrics, gold/lot_risk_predictions,
gold/models/lot_risk_*, suivi MLflow (expérience freshflow-lot-risk).
"""
import argparse
import os
import uuid
from datetime import datetime, timezone

import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler, VectorIndexer
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from common.config import GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from ml.lot_helpers import best_f1_threshold, class_weight, evaluate_scores
from ml.tracking import Tracker
from transformations.lot_model import (CAT_FEATURES, FORBIDDEN, LOT_FEATURES, TEMP_FEATURES, add_sensor_features,
                                       prepare)

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="gbt,rf,lr", help="gbt, rf, lr (séparés par des virgules)")
ap.add_argument("--select-by", default="auc_pr", choices=["auc_pr", "auc_roc"])
ap.add_argument("--sample-lots", type=float, default=1.0, help="fraction de LOTS conservée (lots entiers)")
ap.add_argument("--max-iter", type=int, default=60)
ap.add_argument("--max-depth", type=int, default=5)
ap.add_argument("--num-trees", type=int, default=100)
ap.add_argument("--reg-param", type=float, default=0.01)
ap.add_argument("--max-pos-weight", type=float, default=25.0)
ap.add_argument("--no-ablation", action="store_true", help="n'évalue pas le modèle sans température")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--no-mlflow", action="store_true")
ap.add_argument("--no-save", action="store_true")
ap.add_argument("--tracking-uri", default=None)
args = ap.parse_args()

RUN_ID, RUN_TS = uuid.uuid4().hex[:12], datetime.now(timezone.utc).replace(tzinfo=None)
spark = get_spark("train_lot_risk")
spark.sparkContext.setLogLevel("ERROR")
tracker = Tracker(args.tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"), "freshflow-lot-risk",
                  enabled=not args.no_mlflow)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
ALL_FEATURES = LOT_FEATURES + TEMP_FEATURES + CAT_FEATURES
assert not (FORBIDDEN & set(ALL_FEATURES)), "variable interdite (fuite) dans la liste"
NAMES = {"gbt": "gbt", "rf": "rf", "lr": "lr"}
rows_out = []


def build(kind, num, cat):
    """Imputation (médiane de l'apprentissage) -> vecteur -> classifieur. LR : variables standardisées, sans identifiants."""
    imp = Imputer(strategy="median", inputCols=num, outputCols=[c + "_i" for c in num])
    cols = [c + "_i" for c in num]
    common = dict(featuresCol="features", labelCol="label", weightCol="w", seed=args.seed)
    if kind == "lr":
        return Pipeline(stages=[imp, VectorAssembler(inputCols=cols, outputCol="raw"),
                                StandardScaler(inputCol="raw", outputCol="features", withMean=True, withStd=True),
                                LogisticRegression(maxIter=100, regParam=args.reg_param, elasticNetParam=0.0,
                                                   standardization=False, weightCol="w", labelCol="label",
                                                   featuresCol="features")]), cols
    cols = cols + cat
    stages = [imp, VectorAssembler(inputCols=cols, outputCol="raw", handleInvalid="keep"),
              VectorIndexer(inputCol="raw", outputCol="features", maxCategories=32, handleInvalid="keep")]
    clf = (GBTClassifier(maxIter=args.max_iter, maxDepth=args.max_depth, stepSize=0.1, subsamplingRate=0.8, **common)
           if kind == "gbt" else
           RandomForestClassifier(numTrees=args.num_trees, maxDepth=args.max_depth, subsamplingRate=0.8, **common))
    return Pipeline(stages=stages + [clf]), cols


def score(model, df):
    """Probabilité de la classe positive, rapatriée côté pandas avec ce qu'il faut pour les métriques."""
    t = model.transform(df).withColumn("score", vector_to_array("probability")[1])
    return t


def to_pdf(df, score_col="score"):
    return df.select("lot_id", "days_to_expiry", "label", F.col(score_col).alias("score")).toPandas()


def tag(m, model, split, thr):
    return m.assign(model=model, split=split, threshold=thr)


# -------------------------------------------------------------------- données
risk = read_table(spark, f"{GOLD}/lot_risk")
data = prepare(add_sensor_features(risk, read_table(spark, f"{GOLD}/sensor_daily")))
if args.sample_lots < 1.0:      # lots entiers, déterministe
    data = data.where(F.pmod(F.hash("lot_id", F.lit(args.seed)), F.lit(10000)) < int(args.sample_lots * 10000))
cov = data.agg(F.avg(F.col("temp_mean").isNotNull().cast("double"))).first()[0]
print(f"couverture température : {cov:.1%} des instantanés" + ("  << ATTENTION : magasins sans capteur" if cov < 0.95 else ""))
train = data.where("split = 'train'").withColumn("label", F.col("label").cast("double"))
val = data.where("split = 'val'").withColumn("label", F.col("label").cast("double")).cache()
test = data.where("split = 'test'").withColumn("label", F.col("label").cast("double")).cache()
st = {s: d.agg(F.count("*"), F.countDistinct("lot_id"), F.avg("label")).first() for s, d in
      (("train", train), ("val", val), ("test", test))}
for s, r in st.items():
    print(f"{s:5s}: {r[0]:>9,} instantanés | {r[1]:>7,} lots | part de positifs (instantanés) {r[2]:.4f}")
pos_w = class_weight(st["train"][2], args.max_pos_weight)
print(f"poids de la classe positive : {pos_w:.1f}")
train = train.withColumn("w", F.when(F.col("label") == 1.0, F.lit(pos_w)).otherwise(F.lit(1.0))).cache()
n_train = train.count()

# -------------------------------------------------------------------- référence naïve (aucun apprentissage)
vb = to_pdf(val.withColumn("score", F.col("expected_unsold_naive")))
thr_b = best_f1_threshold(vb["label"], vb["score"])
tb = to_pdf(test.withColumn("score", F.col("expected_unsold_naive")))
mb_val, mb_test = (tag(evaluate_scores(vb, thr_b), "ref_naive", "val", thr_b),
                   tag(evaluate_scores(tb, thr_b), "ref_naive", "test", thr_b))
rows_out += [mb_val, mb_test]


def get(m, metric, subset="ALL"):
    return float(m[(m.subset == subset) & (m.metric == metric)]["value"].iloc[0])


# -------------------------------------------------------------------- candidats (choix sur la validation)
cands = []
for kind in args.models.split(","):
    tracker.start(f"lot_{kind}_{RUN_ID}")
    pipe, cols = build(kind, LOT_FEATURES + TEMP_FEATURES, CAT_FEATURES)
    model = pipe.fit(train)
    vs = to_pdf(score(model, val))
    thr = best_f1_threshold(vs["label"], vs["score"])
    mv = tag(evaluate_scores(vs, thr), kind, "val", thr)
    cands.append((get(mv, args.select_by), kind, model, thr, mv, cols))
    print(f"  candidat {kind:4s}: validation AUC-PR {get(mv, 'auc_pr'):.4f} | AUC-ROC {get(mv, 'auc_roc'):.4f} | "
          f"précision {get(mv, 'precision'):.3f} | rappel {get(mv, 'recall'):.3f} (seuil {thr:.3f})", flush=True)
    tracker.params({"model": kind, "n_train": n_train, "pos_weight": pos_w, "max_iter": args.max_iter,
                    "max_depth": args.max_depth, "num_trees": args.num_trees, "reg_param": args.reg_param,
                    "sample_lots": args.sample_lots, "n_features": len(cols)})
    tracker.metrics({"val_auc_pr": get(mv, "auc_pr"), "val_auc_roc": get(mv, "auc_roc"),
                     "val_precision": get(mv, "precision"), "val_recall": get(mv, "recall"), "val_f1": get(mv, "f1")})
    tracker.end()
    rows_out.append(mv)

cands.sort(key=lambda c: -c[0])
_, best_name, best, thr, mv, cols = cands[0]
print(f"\n  >> retenu sur la validation : {best_name} (seuil d'alerte {thr:.3f}, fixé sur la validation)", flush=True)

# -------------------------------------------------------------------- mesure unique sur le test
ts = score(best, test)
tp = to_pdf(ts)
mt = tag(evaluate_scores(tp, thr), best_name, "test", thr)
rows_out.append(mt)
summary = []
for lbl, a, b in (("ref_naive", mb_val, mb_test), (best_name, mv, mt)):
    summary.append({"modèle": lbl, **{f"{sp} {k}": round(get(m, k), 4) for sp, m in (("val", a), ("test", b))
                                      for k in ("auc_roc", "auc_pr", "precision", "recall")}})
print("\n  Comparaison (AUC et seuil d'alerte figé sur la validation) :")
print(pd.DataFrame(summary).to_string(index=False))
print("\n  Modèle retenu, test, par proximité de la péremption (analyser la limite des périodes courtes) :")
bt = mt.pivot_table(index="subset", columns="metric", values="value")[["n", "pos_rate", "auc_roc", "auc_pr", "precision",
                                                                         "recall", "flag_rate"]].round(4)
print(bt.to_string())

last = best.stages[-1]
if best_name == "lr":
    imp = sorted(zip([c[:-2] for c in cols], last.coefficients.toArray().tolist()), key=lambda x: -abs(x[1]))
    print("\n  Coefficients (variables standardisées ; > 0 = augmente le risque) : "
          + ", ".join(f"{n} {v:+.3f}" for n, v in imp[:8]))
else:
    imp = sorted(zip([c[:-2] if c.endswith("_i") else c for c in cols], last.featureImportances.toArray().tolist()),
                 key=lambda x: -x[1])
    print("\n  Variables les plus importantes : " + ", ".join(f"{n} {v:.3f}" for n, v in imp[:8]))

# -------------------------------------------------------------------- ablation : apport de la température (diagnostic)
if not args.no_ablation:
    pipe0, cols0 = build(best_name, LOT_FEATURES, CAT_FEATURES)
    m0 = pipe0.fit(train)
    v0, t0 = to_pdf(score(m0, val)), to_pdf(score(m0, test))
    thr0 = best_f1_threshold(v0["label"], v0["score"])
    mv0, mt0 = evaluate_scores(v0, thr0), evaluate_scores(t0, thr0)
    print(f"\n  Ablation ({best_name}, sans température) : AUC-PR val {get(mv0, 'auc_pr'):.4f} -> avec {get(mv, 'auc_pr'):.4f} | "
          f"test {get(mt0, 'auc_pr'):.4f} -> avec {get(mt, 'auc_pr'):.4f} | AUC-ROC test {get(mt0, 'auc_roc'):.4f} -> "
          f"avec {get(mt, 'auc_roc'):.4f}")
    rows_out += [tag(mv0, best_name + "_sans_temperature", "val", thr0), tag(mt0, best_name + "_sans_temperature", "test", thr0)]

# -------------------------------------------------------------------- sorties
tracker.start(f"selected_{best_name}_{RUN_ID}")
tracker.params({"model": best_name, "n_train": n_train, "pos_weight": pos_w, "threshold": thr})
tracker.tags({"role": "selected", "run_id": RUN_ID})
for sp, m in (("val", mv), ("test", mt)):
    tracker.metrics({f"{sp}_{k}": get(m, k) for k in ("auc_roc", "auc_pr", "precision", "recall", "f1", "flag_rate")})
tracker.dict(dict(imp), "feature_importance.json")
tracker.end()
if not args.no_save:
    best.write().overwrite().save(f"{GOLD}/models/lot_risk_{best_name}")
    preds = (score(best, val).unionByName(score(best, test))
             .withColumn("pred", (F.col("score") >= F.lit(thr)).cast("int"))
             .select("lot_id", "store_id", "product_id", "date", "split", "days_to_expiry", "remaining_qty", "unit_cost",
                     "unit_price", "label", F.col("score").alias("risk_score"), "pred")
             .withColumn("model", F.lit(best_name)).withColumn("threshold", F.lit(float(thr)))
             .withColumn("run_id", F.lit(RUN_ID)))
    write_table(preds, f"{GOLD}/lot_risk_predictions", partition_by=["split"])
    out = pd.concat(rows_out, ignore_index=True).assign(run_id=RUN_ID, run_ts=RUN_TS)
    write_table(spark.createDataFrame(out), f"{GOLD}/lot_model_metrics", mode="append", merge_schema=True)
    print(f"\n  modèle -> {GOLD}/models/lot_risk_{best_name} | prédictions -> {GOLD}/lot_risk_predictions | "
          f"métriques -> {GOLD}/lot_model_metrics (run {RUN_ID})")
spark.stop()
