"""Lecture/écriture de tables du lac, indépendantes du format (delta en production)."""
from common.config import TABLE_FORMAT


def read_table(spark, path):
    return spark.read.format(TABLE_FORMAT).load(path)


def read_stream(spark, path):
    if TABLE_FORMAT == "delta":
        return spark.readStream.format("delta").load(path)
    schema = spark.read.format(TABLE_FORMAT).load(path).schema      # tests locaux
    return spark.readStream.format(TABLE_FORMAT).schema(schema).load(path)


def write_table(df, path, mode="overwrite", partition_by=None, merge_schema=False):
    w = df.write.format(TABLE_FORMAT).mode(mode)
    if TABLE_FORMAT == "delta" and mode == "overwrite":
        w = w.option("overwriteSchema", "true")
    if TABLE_FORMAT == "delta" and mode == "append" and merge_schema:
        w = w.option("mergeSchema", "true")           # ajout de colonnes à une table existante
    if partition_by:
        w = w.partitionBy(*partition_by)
    w.save(path)
