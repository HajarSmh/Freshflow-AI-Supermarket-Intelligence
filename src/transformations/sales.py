"""Nettoyage des ventes : journalières (batch FreshRetailNet) et événements horaires (flux)."""
from pyspark.sql import DataFrame, functions as F

from transformations.common import split_valid


def clean_sales_daily(df: DataFrame):
    """Bronze -> (valides, rejetées). Typage, indicateurs et règles de validité."""
    d = (df.withColumn("dt", F.to_date("dt"))
           .withColumn("is_discount_special", F.col("discount") == 0)     # code spécial (cf. EDA : catégorie 21, début mai)
           .withColumn("has_stockout", F.col("stock_hour6_22_cnt") > 0)
           .withColumn("hours_sale_total", F.aggregate("hours_sale", F.lit(0.0), lambda a, x: a + x)))
    rules = {
        "null_key": F.col("store_id").isNull() | F.col("product_id").isNull() | F.col("dt").isNull(),
        "null_sale_amount": F.col("sale_amount").isNull(),
        "negative_sales": F.col("sale_amount") < 0,
        "bad_hours_length": (F.size("hours_sale") != 24) | (F.size("hours_stock_status") != 24),
        "bad_discount": F.col("discount").isNull() | (F.col("discount") < 0) | (F.col("discount") > 1),
        "bad_stockout_hours": F.col("stock_hour6_22_cnt").isNull() | ~F.col("stock_hour6_22_cnt").between(0, 16),
        "hours_sum_mismatch": F.abs(F.col("hours_sale_total") - F.col("sale_amount")) > 0.01,
    }
    return split_valid(d, rules)


def clean_sales_events(df: DataFrame):
    """Événements de vente (flux) : typage et règles de validité. Les identifiants sont déjà pseudonymisés."""
    d = df.withColumn("event_date", F.to_date("event_ts")).withColumn("event_hour", F.hour("event_ts"))
    rules = {
        "null_key": (F.col("event_id").isNull() | F.col("store_id").isNull()
                     | F.col("product_id").isNull() | F.col("event_ts").isNull()),
        "non_positive_quantity": F.col("quantity").isNull() | (F.col("quantity") <= 0),
        "bad_discount": F.col("discount").isNotNull() & ((F.col("discount") < 0) | (F.col("discount") > 1)),
    }
    return split_valid(d, rules)
