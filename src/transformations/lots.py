"""Nettoyage des tables de lots et de stocks (historique complet, généré)."""
from pyspark.sql import DataFrame, functions as F

from transformations.common import split_valid

STATUSES = ["sold_out", "expired_waste", "open"]


def clean_lot_ledger(df: DataFrame):
    """Un lot par ligne, avec son issue (vendu, périmé, encore ouvert). Contrôle la conservation des unités."""
    qty = ["initial_qty", "sold_qty", "written_off_qty", "remaining_qty_end"]
    rules = {
        "null_key": (F.col("lot_id").isNull() | F.col("store_id").isNull() | F.col("product_id").isNull()
                     | F.col("received_date").isNull() | F.col("expiry_date").isNull()),
        "bad_quantity": F.col("initial_qty").isNull() | (F.col("initial_qty") <= 0)
                        | (F.col("sold_qty") < 0) | (F.col("written_off_qty") < 0) | (F.col("remaining_qty_end") < 0),
        "unit_conservation": F.col("initial_qty") != F.col("sold_qty") + F.col("written_off_qty") + F.col("remaining_qty_end"),
        "expiry_before_received": F.col("expiry_date") < F.col("received_date"),
        "bad_status": ~F.col("status").isin(STATUSES),
        "bad_price": F.col("unit_cost").isNull() | (F.col("unit_cost") <= 0) | F.col("unit_price").isNull() | (F.col("unit_price") <= 0),
    }
    return split_valid(df, rules)


def clean_stock_daily(df: DataFrame):
    """Stock quotidien par série. Contrôle : stock d'ouverture + commandé - vendu - périmé = stock de clôture."""
    rules = {
        "null_key": F.col("store_id").isNull() | F.col("product_id").isNull() | F.col("date").isNull(),
        "negative_quantity": (F.col("open_stock") < 0) | (F.col("ordered_qty") < 0) | (F.col("sales_units") < 0)
                             | (F.col("waste_units") < 0) | (F.col("close_stock") < 0),
        "stock_conservation": (F.col("open_stock") + F.col("ordered_qty") - F.col("sales_units") - F.col("waste_units")
                               != F.col("close_stock")),
    }
    return split_valid(df, rules)


def clean_lot_daily(df: DataFrame):
    """Quantité restante d'un lot à la fin de chaque jour de sa vie."""
    d = df.withColumn("date", F.to_date("date"))
    rules = {
        "null_key": F.col("lot_id").isNull() | F.col("date").isNull(),
        "negative_remaining": F.col("remaining_qty").isNull() | (F.col("remaining_qty") < 0),
    }
    return split_valid(d, rules)
