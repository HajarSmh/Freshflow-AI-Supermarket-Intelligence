"""Ingestion batch -> couche Bronze (Delta Lake sur MinIO).

Bronze = données brutes, non transformées, avec des colonnes techniques de traçabilité
(_ingest_ts, _source, _source_file, _batch_id). Le nettoyage se fait en Silver.

Lancement (depuis la racine du projet) :
  docker compose exec spark-master /opt/spark/bin/spark-submit \
      --master spark://spark-master:7077 /opt/freshflow/src/ingestion/batch_to_bronze.py

Tables produites :
  s3a://bronze/freshretailnet/sales_daily   (train + eval, partitionnée par _split)
  s3a://bronze/foodkeeper/products          (si data/raw/foodkeeper/foodkeeper_products.csv existe)
"""
import os
import uuid

from pyspark.sql import DataFrame, functions as F

from common.config import BRONZE
from common.spark_session import get_spark

RAW_DIR = "/opt/freshflow/data/raw"      # chemin monté dans les conteneurs Spark
BATCH_ID = uuid.uuid4().hex[:12]

spark = get_spark("batch_to_bronze")
spark.sparkContext.setLogLevel("WARN")


def add_meta(df: DataFrame, source: str, source_file: str) -> DataFrame:
    return (df.withColumn("_ingest_ts", F.current_timestamp())
              .withColumn("_source", F.lit(source))
              .withColumn("_source_file", F.lit(source_file))
              .withColumn("_batch_id", F.lit(BATCH_ID)))


# ---------------------------------------------------------------- FreshRetailNet-50K
parts, expected = [], {}
for split in ("train", "eval"):
    path = f"{RAW_DIR}/freshretailnet/{split}.parquet"
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} introuvable : lancez scripts/download_data.py")
    df = spark.read.parquet(f"file://{path}")
    expected[split] = df.count()
    parts.append(add_meta(df.withColumn("_split", F.lit(split)), "FreshRetailNet-50K", f"{split}.parquet"))

sales = parts[0].unionByName(parts[1])
target = f"{BRONZE}/freshretailnet/sales_daily"
(sales.repartition(8)
      .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
      .partitionBy("_split").save(target))

# Vérification : mêmes effectifs entre la source et Bronze
back = spark.read.format("delta").load(target)
got = {r["_split"]: r["count"] for r in back.groupBy("_split").count().collect()}
print(f"\n[FreshRetailNet] batch {BATCH_ID} -> {target}")
for split, n in expected.items():
    status = "OK" if got.get(split) == n else "ECART"
    print(f"  {split:5s}: source {n:>9,} | bronze {got.get(split, 0):>9,}  [{status}]")
assert got == expected, "Effectifs Bronze différents de la source"
back.printSchema()

# ---------------------------------------------------------------- FoodKeeper (optionnel)
fk_path = f"{RAW_DIR}/foodkeeper/foodkeeper_products.csv"
if os.path.exists(fk_path):
    fk = spark.read.csv(f"file://{fk_path}", header=True, inferSchema=True)
    fk = add_meta(fk, "USDA FoodKeeper", "foodkeeper_products.csv")
    fk_target = f"{BRONZE}/foodkeeper/products"
    fk.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(fk_target)
    print(f"[FoodKeeper] {fk.count()} produits -> {fk_target}")
else:
    print("[FoodKeeper] foodkeeper_products.csv absent : étape ignorée (voir docs/DATA_CATALOG.md)")

spark.stop()