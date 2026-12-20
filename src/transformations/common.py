"""Briques communes : séparation lignes valides / rejetées, dédoublonnage."""
from pyspark.sql import DataFrame, Window, functions as F


def split_valid(df: DataFrame, rules: dict):
    """rules : {nom_de_règle: condition Column VRAIE quand la ligne est invalide}.
    Retourne (valides, rejetées) ; les rejetées portent _reject_reason (règles séparées par des virgules).
    Sans état : utilisable sur un DataFrame batch comme sur un DataFrame streaming."""
    reasons = F.filter(F.array(*[F.when(c, F.lit(n)) for n, c in rules.items()]), lambda x: x.isNotNull())
    d = df.withColumn("_reasons", reasons)
    ok = F.size("_reasons") == 0
    valid = d.where(ok).drop("_reasons")
    rejected = d.where(~ok).withColumn("_reject_reason", F.concat_ws(",", "_reasons")).drop("_reasons")
    return valid, rejected


def dedupe_latest(df: DataFrame, keys, order_col="_ingest_ts") -> DataFrame:
    """Garde la ligne la plus récemment ingérée pour chaque clé (batch)."""
    w = Window.partitionBy(*keys).orderBy(F.col(order_col).desc())
    return df.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")
