"""Modèle (b) : variables du risque d'invendus par lot (table Gold lot_risk + température de stockage).

Anti-fuite : lot_risk contient des colonnes qui décrivent l'ISSUE du lot ou la DÉFINITION de l'étiquette ; elles ne sont
jamais des variables :
  - label, unsold_at_expiry (= quantité périmée à la fin de vie du lot : c'est l'étiquette elle-même),
  - waste_threshold (seuil de l'étiquette, fonction de initial_qty),
  - identifiants et dates brutes (lot_id, store_id, product_id, date, received_date, expiry_date), split.
Température : agrégats de sensor_daily (gold) du MÊME magasin, au jour de l'instantané et sur les 3 derniers jours
(jamais de jour postérieur à la date de l'instantané).
"""
from pyspark.sql import DataFrame, Window, functions as F

LOT_FEATURES = ["days_to_expiry", "lot_age", "shelf_life_days", "initial_qty", "remaining_qty", "fill_ratio",
                "units_roll7", "units_roll14", "real_stockout_rate_7", "naive_demand_to_expiry", "coverage_days",
                "expected_unsold_naive", "unit_cost", "unit_price", "margin_pct", "discount_a"]
TEMP_FEATURES = ["temp_mean", "temp_max", "share_above_6c", "temp_mean_3d", "temp_max_3d", "share_above_6c_3d"]
CAT_FEATURES = ["first_category_id", "third_category_id"]      # identifiants de catégorie (arbres seulement)
FORBIDDEN = {"label", "unsold_at_expiry", "waste_threshold", "lot_id", "store_id", "product_id", "date",
             "received_date", "expiry_date", "split"}
KEY_COLS = ["lot_id", "store_id", "product_id", "date", "split", "label"]


def add_sensor_features(lots: DataFrame, sensor_daily: DataFrame) -> DataFrame:
    """Jointure à gauche (magasin, jour) avec la température du jour et des 3 derniers jours (fenêtre passée)."""
    w = Window.partitionBy("store_id").orderBy("day_num").rangeBetween(-2, 0)
    sd = (sensor_daily.withColumn("day_num", F.datediff(F.col("dt"), F.lit("1970-01-01").cast("date")))
          .withColumn("temp_mean_3d", F.avg("temp_mean").over(w))
          .withColumn("temp_max_3d", F.max("temp_max").over(w))
          .withColumn("share_above_6c_3d", F.avg("share_above_6c").over(w))
          .select("store_id", F.col("dt").cast("date").alias("date"), "temp_mean", "temp_max", "share_above_6c",
                  "temp_mean_3d", "temp_max_3d", "share_above_6c_3d"))
    return lots.join(sd, ["store_id", "date"], "left")


def prepare(df: DataFrame) -> DataFrame:
    """Colonnes numériques en double, identifiants de catégorie manquants -> -1."""
    for c in LOT_FEATURES + TEMP_FEATURES:
        if c in df.columns:
            df = df.withColumn(c, F.col(c).cast("double"))
    for c in CAT_FEATURES:
        df = df.withColumn(c, F.coalesce(F.col(c).cast("double"), F.lit(-1.0)))
    return df
