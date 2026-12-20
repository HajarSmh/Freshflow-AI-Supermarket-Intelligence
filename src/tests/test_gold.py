"""Tests unitaires de la couche Gold (Spark local, sans Delta ni MinIO).

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_gold.py
"""
import datetime as dt
import sys

from pyspark.sql import SparkSession, functions as F

from transformations.features import build_cube_agg, build_demand_features, build_lot_risk, build_sales_cube, reconcile_lot_state

spark = SparkSession.builder.master("local[2]").appName("tests-gold").config("spark.ui.enabled", "false") \
    .config("spark.sql.shuffle.partitions", "4").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


D0 = dt.date(2024, 3, 28)


def day(i):
    return D0 + dt.timedelta(days=i)


# ---- série de 97 jours : ventes = 10 + numéro de jour, rupture 9 h le jour 40, remise spéciale le jour 50
def make_sales(skip=()):
    rows = []
    for i in range(97):
        if i in skip:
            continue
        rows.append((1, 1, day(i), 5, 50, 500, 500, 100.0 + i, 10.0 + i, 1 if i == 40 else 0, 9 if i == 40 else 0, 0.0 if i == 50 else 1.0,
                     0, 0, 0.0, 20.0, 60.0, i == 50, i == 40))
    cols = ["store_id", "product_id", "dt", "city_id", "first_category_id", "second_category_id", "third_category_id",
            "_x", "sale_amount", "_y", "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag", "precpt",
            "avg_temperature", "avg_humidity", "is_discount_special", "has_stockout"]
    return spark.createDataFrame(rows, cols).drop("_x", "_y").withColumn("avg_wind_level", F.lit(1.0))


sales = make_sales()
feats = build_demand_features(sales)
r1 = {r["origin_dt"]: r for r in feats.where("horizon = 1").collect()}
r7 = {r["origin_dt"]: r for r in feats.where("horizon = 7").collect()}
t = day(20)                                       # origine = jour 20 : ventes(i) = 10 + i
row = r1[t]
check("lags relatifs à l'origine (J, J-1, J-6, J-13)", (row["lag_0"], row["lag_1"], row["lag_6"], row["lag_13"]) == (30.0, 29.0, 24.0, 17.0))
check("moyenne mobile 7 j (jours 14 à 20 -> 27)", abs(row["roll_mean_7"] - 27.0) < 1e-9)
check("moyenne mobile 14 j (jours 7 à 20 -> 23,5)", abs(row["roll_mean_14"] - 23.5) < 1e-9)
check("cible h=1 = ventes du lendemain", row["y"] == 31.0 and row["target_dt"] == day(21))
check("cible h=7 = ventes à J+7", r7[t]["y"] == 37.0 and r7[t]["target_dt"] == day(27))
check("référence J-7 : lag_6 pour h=1, lag_0 pour h=7", row["baseline_j7"] == 24.0 and r7[t]["baseline_j7"] == 30.0)
check("aucune ligne sans 14 jours d'historique (première origine = jour 13)", min(r1) == day(13))
check("aucune fuite : target_dt > origin_dt partout", feats.where("target_dt <= origin_dt").count() == 0)
check("poids 1 en conditions normales", row["sample_weight"] == 1.0)
check("poids 0 si rupture >= 8 h le jour cible (jour 40)", r1[day(39)]["sample_weight"] == 0.0 and r1[day(39)]["is_censored_heavy"])
check("poids 0 si remise spéciale le jour cible (jour 50)", r1[day(49)]["sample_weight"] == 0.0)
check("rupture de la veille utilisée comme variable (origine = jour 40)", r1[day(40)]["stockout_hours_origin"] == 9)
check("découpage par date cible : train jusqu'au 18 juin", r1[day(81)]["split"] == "train" and r1[day(82)]["split"] == "val")   # jour 82 = 18 juin (dernier jour d'apprentissage)
check("découpage : test = 26 juin au 2 juillet", {r["split"] for r in feats.where("target_dt >= '2024-06-26'").collect()} == {"test"})
check("la dernière origine h=1 est la veille de la dernière cible", max(r1) == day(95) and max(r7) == day(89))

# jour manquant : les fenêtres restent exactes, les lignes sans historique complet sont écartées
gap = build_demand_features(make_sales(skip={30}))
g1 = {r["origin_dt"]: r for r in gap.where("horizon = 1").collect()}
check("jour manquant : lag exact (NULL) et ligne écartée tant que la fenêtre est incomplète", day(31) not in g1 and day(44) in g1)

# ---- cube
cube = build_sales_cube(sales)
check("cube : colonnes de calendrier", {"dow", "is_weekend", "month", "week"} <= set(cube.columns))
agg = build_cube_agg(cube)
total = agg.where("grouping_id = 7").collect()[0]["sales"]          # tout agrégé
check("cube agrégé : le total général égale la somme des ventes", abs(total - sales.agg(F.sum("sale_amount")).collect()[0][0]) < 1e-6)

# ---- risque d'invendus
ledger = spark.createDataFrame(
    [(1, 1, 1, dt.date(2024, 6, 10), dt.date(2024, 6, 14), 100, 8, 2.0, 3.0),     # 8 invendus sur 100 -> positif (seuil 5)
     (2, 1, 1, dt.date(2024, 6, 10), dt.date(2024, 6, 14), 100, 2, 2.0, 3.0),     # 2 invendus -> négatif
     (3, 1, 1, dt.date(2024, 6, 15), dt.date(2024, 6, 25), 10, 1, 2.0, 3.0)],     # périme APRES la fin de l'apprentissage
    "lot_id long, store_id long, product_id long, received_date date, expiry_date date, initial_qty long, "
    "written_off_qty long, unit_cost double, unit_price double")
daily = spark.createDataFrame(
    [(1, "2024-06-12", 40), (1, "2024-06-13", 20), (1, "2024-06-14", 8),
     (2, "2024-06-12", 30), (2, "2024-06-13", 10), (2, "2024-06-14", 2),
     (3, "2024-06-17", 9)], "lot_id long, date string, remaining_qty long").withColumn("date", F.to_date("date"))
stock = spark.createDataFrame([(1, 1, dt.date(2024, 6, 1) + dt.timedelta(days=i), 10, False) for i in range(30)],
                              "store_id long, product_id long, date date, sales_units long, real_stockout boolean")
risk = build_lot_risk(ledger, daily, stock, sales.select("store_id", "product_id", "dt", "discount", "first_category_id", "third_category_id"))
rr = {(r["lot_id"], r["date"]): r for r in risk.collect()}
check("risque : étiquette positive si invendu >= max(1, 5 % de la quantité)", rr[(1, dt.date(2024, 6, 12))]["label"] == 1)
check("risque : étiquette négative sinon", rr[(2, dt.date(2024, 6, 12))]["label"] == 0)
check("risque : pas d'instantané le jour de la péremption", (1, dt.date(2024, 6, 14)) not in rr)
check("risque : étiquette non résolue dans la période (péremption après le 18 juin) écartée", all(k[0] != 3 for k in rr))
check("risque : jours avant péremption et demande naïve", rr[(1, dt.date(2024, 6, 12))]["days_to_expiry"] == 2
      and abs(rr[(1, dt.date(2024, 6, 12))]["naive_demand_to_expiry"] - 20.0) < 1e-9)

# ---- réconciliation
lc = spark.createDataFrame([(1, dt.date(2024, 6, 14), 8), (2, dt.date(2024, 6, 14), 5)], "lot_id long, expiry_date date, remaining_qty long")
rec = {r["lot_id"]: r["match"] for r in reconcile_lot_state(lc, daily).collect()}
check("réconciliation : lot identique entre CDC et batch", rec[1] is True)
check("réconciliation : écart détecté (CDC 5, batch 2)", rec[2] is False)

print("\n%d échec(s)" % len(FAILED))
spark.stop()
sys.exit(1 if FAILED else 0)
