"""Nettoyage des mesures de température. Sans état : réutilisable en streaming (Phase 7)."""
from pyspark.sql import DataFrame, functions as F

from transformations.common import split_valid

TEMP_MIN, TEMP_MAX = -40.0, 60.0    # bornes PHYSIQUES du capteur (les anomalies de chaîne du froid restent dans ces bornes)


def clean_sensor_readings(df: DataFrame):
    d = df.withColumn("event_date", F.to_date("event_ts"))
    rules = {
        "null_key": F.col("sensor_id").isNull() | F.col("event_ts").isNull(),
        "null_temperature": F.col("temperature_c").isNull() | F.isnan("temperature_c"),
        "out_of_physical_range": ~F.col("temperature_c").between(TEMP_MIN, TEMP_MAX),
    }
    return split_valid(d, rules)
