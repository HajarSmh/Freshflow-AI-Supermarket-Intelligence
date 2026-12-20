"""Briques communes de la modélisation : variables, transformations de la cible, métriques, segments."""
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, VectorIndexer
from pyspark.sql import DataFrame, functions as F

SERIES = ["store_id", "product_id"]

# Variables du modèle (a). Exclues volontairement : target_stockout_hours, is_censored_heavy, sample_weight
# (propriétés du jour cible, inconnues à la date de prédiction) et les références baseline_*.
FEATURES = ["lag_0", "lag_1", "lag_6", "lag_7", "lag_13", "roll_mean_7", "roll_std_7", "roll_mean_14", "roll_std_14",
            "zero_share_14", "stockout_hours_origin", "stockout_mean_7", "discount_origin", "discount_target",
            "holiday_target", "activity_target", "precpt_target", "temp_target", "humidity_target", "dow_target",
            "is_weekend_int", "first_category_id", "city_id"]

EPS = 0.1


def prepare(df: DataFrame) -> DataFrame:
    """Ajoute les colonnes dérivées nécessaires (booléen -> entier, base de normalisation)."""
    return (df.withColumn("is_weekend_int", F.col("is_weekend_target").cast("int"))
              .withColumn("base", F.col("roll_mean_14") + F.lit(EPS)))


# Transformations de la cible : (étiquette d'apprentissage, retour à l'échelle des ventes)
TARGETS = {
    "raw":   (lambda: F.col("y"),                         lambda p: p),
    "log1p": (lambda: F.log1p(F.col("y")),                lambda p: F.expm1(p)),
    "ratio": (lambda: F.col("y") / F.col("base"),         lambda p: p * F.col("base")),
}


def sample_series(df: DataFrame, fraction: float, seed: int = 0) -> DataFrame:
    """Échantillon de SÉRIES entières (déterministe) : on garde toutes les dates d'une série retenue."""
    if fraction >= 1.0:
        return df
    h = F.pmod(F.hash(*SERIES, F.lit(seed)), F.lit(10000))
    return df.where(h < int(fraction * 10000))


def build_pipeline(regressor, max_categories: int = 32) -> Pipeline:
    return Pipeline(stages=[
        VectorAssembler(inputCols=FEATURES, outputCol="features_raw", handleInvalid="keep"),
        VectorIndexer(inputCol="features_raw", outputCol="features", maxCategories=max_categories, handleInvalid="keep"),
        regressor])


def volume_tiers(history: DataFrame) -> DataFrame:
    """Tranche de volume par série, à partir de l'historique d'apprentissage : gros (top 10 %), moyen, faible (50 % bas)."""
    stats = history.groupBy(*SERIES).agg(F.avg("y").alias("series_mean"))
    q50, q90 = stats.approxQuantile("series_mean", [0.5, 0.9], 0.001)
    return stats.withColumn("tier", F.when(F.col("series_mean") >= q90, "gros")
                                     .when(F.col("series_mean") >= q50, "moyen").otherwise("faible")).select(*SERIES, "tier")


def metrics(df: DataFrame, pred: str, by=()) -> pd.DataFrame:
    """WAPE, RMSE, MAE, biais relatif, par groupe. WAPE = somme|erreur| / somme(réel) ; biais = somme(prévu - réel) / somme(réel)."""
    err = F.col(pred) - F.col("y")
    agg = (df.groupBy(*by) if by else df.groupBy()).agg(
        F.count("*").alias("n"), F.sum(F.abs(err)).alias("abs_err"), F.sum("y").alias("total"),
        F.sum(err).alias("signed_err"), F.sqrt(F.avg(err * err)).alias("rmse"), F.avg(F.abs(err)).alias("mae"))
    out = agg.toPandas()
    out["wape"] = out["abs_err"] / out["total"]
    out["bias"] = out["signed_err"] / out["total"]
    return out.drop(columns=["abs_err", "total", "signed_err"])
