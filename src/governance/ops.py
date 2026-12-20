"""Opérations qui modifient les tables pour la gouvernance : suppression conditionnelle et purge physique."""
from common.config import TABLE_FORMAT
from common.io import read_table


def count_where(spark, path, cond_sql: str) -> int:
    return read_table(spark, path).filter(cond_sql).count()


def delete_where(spark, path, cond_sql: str):
    """Supprime les lignes où la condition est vraie (les lignes où elle est NULL sont conservées).
    Delta : DELETE SQL. Parquet (tests locaux uniquement) : réécriture du dossier."""
    if TABLE_FORMAT == "delta":
        spark.sql(f"DELETE FROM delta.`{path}` WHERE {cond_sql}")
        return
    keep = spark.read.parquet(path).filter(f"NOT COALESCE(({cond_sql}), false)")
    tmp = path.rstrip("/") + "__tmp"
    keep.write.mode("overwrite").parquet(tmp)
    fs, p = _fs(spark, path)
    jp_tmp = spark._jvm.org.apache.hadoop.fs.Path(tmp)
    fs.delete(p, True)
    fs.rename(jp_tmp, p)


def _fs(spark, path):
    p = spark._jvm.org.apache.hadoop.fs.Path(path)
    return p.getFileSystem(spark._jsc.hadoopConfiguration()), p


def vacuum(spark, path, hours: int):
    """Supprime physiquement les anciens fichiers Delta. hours = 0 exige de désactiver la garde de Delta (effacement réel)."""
    if TABLE_FORMAT != "delta":
        return
    if hours < 168:
        spark.conf.set("spark.databricks.delta.retentionDurationCheck.enabled", "false")
    spark.sql(f"VACUUM delta.`{path}` RETAIN {int(hours)} HOURS")
