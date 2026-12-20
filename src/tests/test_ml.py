"""Tests unitaires du module de modélisation (Spark local).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_ml.py
"""
import sys

from pyspark.sql import SparkSession, functions as F

from ml.helpers import FEATURES, TARGETS, metrics, prepare, sample_series, volume_tiers

spark = SparkSession.builder.master("local[2]").appName("tests-ml").config("spark.ui.enabled", "false") \
    .config("spark.sql.shuffle.partitions", "4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


# ---- métriques : valeurs connues
df = spark.createDataFrame([(1, 1, 10.0, 8.0, "a"), (1, 2, 10.0, 12.0, "a"), (2, 1, 20.0, 20.0, "b")],
                           "store_id long, product_id long, y double, pred double, grp string")
m = metrics(df, "pred").iloc[0]
check("WAPE = somme|erreur| / somme(réel) = 4/40", abs(m["wape"] - 0.1) < 1e-12)
check("biais = somme(prévu - réel) / somme(réel) = 0", abs(m["bias"]) < 1e-12)
check("RMSE = racine de la moyenne des carrés", abs(m["rmse"] - (8 / 3) ** 0.5) < 1e-12)
g = metrics(df, "pred", by=["grp"]).set_index("grp")
check("métriques par groupe", abs(g.loc["a", "wape"] - 0.2) < 1e-12 and g.loc["b", "wape"] == 0)

# ---- transformations de la cible : aller-retour exact
base = spark.createDataFrame([(0.0, 2.0), (3.0, 4.0), (12.5, 6.0)], "y double, roll_mean_14 double").withColumn("base", F.col("roll_mean_14") + 0.1)
for mode, (lab, back) in TARGETS.items():
    out = base.withColumn("label", lab()).withColumn("rt", back(F.col("label"))).collect()
    check(f"cible '{mode}' : retour exact à l'échelle des ventes", all(abs(r["rt"] - r["y"]) < 1e-9 for r in out))

# ---- échantillon de séries : toutes les dates d'une série retenue, résultat reproductible
rows = [(s, p, d) for s in range(20) for p in range(20) for d in range(5)]
big = spark.createDataFrame(rows, "store_id long, product_id long, d long")
s1, s2 = sample_series(big, 0.25, 7), sample_series(big, 0.25, 7)
n_series = s1.select("store_id", "product_id").distinct().count()
check("échantillon : reproductible", s1.count() == s2.count())
check("échantillon : séries entières (5 jours chacune)", s1.count() == n_series * 5)
check("échantillon : fraction proche de 25 %", 0.15 < n_series / 400 < 0.35)
check("fraction 1.0 : tout est conservé", sample_series(big, 1.0).count() == big.count())

# ---- tranches de volume
hist = spark.createDataFrame([(i, 1, float(i + 1)) for i in range(100)], "store_id long, product_id long, y double")
tiers = volume_tiers(hist)
cnt = {r["tier"]: r["count"] for r in tiers.groupBy("tier").count().collect()}
check("tranches : environ 10 % gros, 40 % moyens, 50 % faibles", 8 <= cnt["gros"] <= 12 and 38 <= cnt["moyen"] <= 42 and 48 <= cnt["faible"] <= 52)

# ---- variables : aucune variable du jour cible inconnue à la prédiction
forbidden = {"y", "target_stockout_hours", "is_censored_heavy", "sample_weight", "baseline_j7", "baseline_ma7"}
check("variables : aucune fuite (rupture du jour cible, poids, cible)", not (forbidden & set(FEATURES)))
check("variables : 23 variables, sans doublon", len(FEATURES) == 23 and len(set(FEATURES)) == 23)

print("\n%d échec(s)" % len(FAILED))
spark.stop()
sys.exit(1 if FAILED else 0)
