"""Décodage des événements CDC Debezium (JSON brut de Bronze) en tables typées.

Tolère : enveloppe avec schéma ({"schema":..,"payload":{..}}) ou sans ; dates en jours depuis 1970
(io.debezium.time.Date) ou en ISO ; horodatages en microsecondes, millisecondes, secondes ou ISO.
"""
from pyspark.sql import DataFrame, Window, functions as F

CDC_TABLES = {
    "dim_store": {"store_id": "bigint", "city_id": "int", "store_name": "string"},
    "dim_product": {"product_id": "bigint", "product_name": "string", "category": "string",
                    "shelf_life_days": "int", "storage_temp_c": "double"},
    "lot": {"lot_id": "bigint", "product_id": "bigint", "store_id": "bigint", "received_date": "date",
            "expiry_date": "date", "initial_qty": "int", "remaining_qty": "int", "unit_cost": "double",
            "unit_price": "double", "updated_at": "timestamp"},
    "stock_snapshot": {"snapshot_id": "bigint", "snapshot_date": "date", "product_id": "bigint",
                       "store_id": "bigint", "stock_qty": "int"},
    "write_off": {"write_off_id": "bigint", "lot_id": "bigint", "written_off_date": "date",
                  "qty": "int", "reason": "string"},
}
KEYS = {"dim_store": ["store_id"], "dim_product": ["product_id"], "lot": ["lot_id"],
        "stock_snapshot": ["snapshot_id"], "write_off": ["write_off_id"]}


def _field(name: str):
    """Valeur (texte) d'un champ : image 'before' pour une suppression, 'after' sinon."""
    def img(image):
        return F.coalesce(F.get_json_object("payload", f"$.payload.{image}.{name}"),
                          F.get_json_object("payload", f"$.{image}.{name}"))
    return F.when(F.col("op") == "d", img("before")).otherwise(img("after"))


def _typed(col, typ: str):
    numeric = col.rlike(r"^-?\d+$")
    if typ == "date":
        return F.when(numeric, F.date_add(F.lit("1970-01-01").cast("date"), col.cast("int"))).otherwise(col.cast("date"))
    if typ == "timestamp":
        v = col.cast("long")
        return (F.when(numeric & (v > 10**14), F.timestamp_micros(v))
                 .when(numeric & (v > 10**11), F.timestamp_millis(v))
                 .when(numeric, F.timestamp_seconds(v))
                 .otherwise(col.cast("timestamp")))
    return col.cast(typ)


def decode_cdc(bronze_cdc: DataFrame, table: str) -> DataFrame:
    """Toutes les versions d'une table (historique), avec métadonnées de l'événement."""
    cols = [_typed(_field(c), t).alias(c) for c, t in CDC_TABLES[table].items()]
    return (bronze_cdc.where(F.col("table_name") == table)
            .select(*cols, F.col("op").alias("_op"),
                    (F.col("source_ts_ms") / 1000).cast("timestamp").alias("_source_ts"),
                    "_kafka_partition", "_kafka_offset", "_ingest_ts"))


def current_state(history: DataFrame, keys) -> DataFrame:
    """Dernière version de chaque clé ; les lignes supprimées disparaissent."""
    w = Window.partitionBy(*keys).orderBy(F.col("_source_ts").desc(), F.col("_kafka_offset").desc())
    return (history.withColumn("_rn", F.row_number().over(w)).where("_rn = 1").drop("_rn")
            .where(F.col("_op") != "d"))
