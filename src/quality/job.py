"""Évaluation des règles Great Expectations sur des tables du lac, avec journalisation des résultats."""
from datetime import datetime, timezone

from pyspark.sql import functions as F, types as T

from common.io import read_table, write_table
from quality.runner import run_suite
from quality.suites import SUITES

_SCHEMA = T.StructType([
    T.StructField("table_name", T.StringType()), T.StructField("expectation", T.StringType()),
    T.StructField("column", T.StringType()), T.StructField("severity", T.StringType()),
    T.StructField("success", T.BooleanType()), T.StructField("element_count", T.LongType()),
    T.StructField("unexpected_count", T.LongType()), T.StructField("unexpected_percent", T.DoubleType()),
    T.StructField("observed_value", T.StringType()), T.StructField("raised_exception", T.BooleanType())])


def evaluate_tables(spark, tables: dict, results_path: str, run_id: str, layer: str):
    """tables : {nom: chemin}. Affiche le bilan, ajoute les résultats à results_path, retourne les échecs 'error'."""
    rows_all, failures = [], []
    for name, path in tables.items():
        if name not in SUITES:
            continue
        df = read_table(spark, path).cache()
        rows = run_suite(df, name, SUITES[name])
        df.unpersist()
        rows_all += rows
        bad = [r for r in rows if not r["success"]]
        print(f"[qualité] {name:24s}: {len(rows) - len(bad)}/{len(rows)} règles respectées", flush=True)
        for r in bad:
            print(f"   [{r['severity'].upper():5s}] {r['expectation']}({r['column']}) : "
                  f"{r['unexpected_count']:,}/{r['element_count']:,} non conformes ({r['unexpected_percent']:.2f} %)"
                  + (f" | valeur observée {r['observed_value']}" if r["observed_value"] else ""))
        failures += [r for r in bad if r["severity"] == "error"]
    if rows_all:
        dq = (spark.createDataFrame([tuple(r[f.name] for f in _SCHEMA.fields) for r in rows_all], _SCHEMA)
              .withColumn("run_id", F.lit(run_id)).withColumn("layer", F.lit(layer))
              .withColumn("run_ts", F.lit(datetime.now(timezone.utc).isoformat()).cast("timestamp")))
        write_table(dq, results_path, mode="append", merge_schema=True)
    return failures
