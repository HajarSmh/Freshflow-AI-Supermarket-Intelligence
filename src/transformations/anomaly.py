"""Détection d'anomalies de température : variables de fenêtre, z-score glissant, KMeans, règle de persistance.

Module SANS ÉTAT, partagé par l'entraînement (batch, ml/train_anomaly.py) et le scoring en continu
(streaming/score_sensors.py). Entrée : DataFrame avec sensor_id, store_id, event_ts (timestamp), temperature_c,
une mesure par minute et par capteur. Les fenêtres sont des fenêtres de TEMPS (en secondes), donc robustes aux
mesures manquantes.

Deux détecteurs non supervisés :
  - z-score glissant : (x - moyenne) / écart-type d'une fenêtre de référence qui va de t - Z_WINDOW_S à t - Z_LAG_S.
    Le décalage (Z_LAG_S) protège la référence : sans lui, une panne contamine sa propre moyenne et son écart-type en
    quelques minutes et le z-score retombe sous le seuil alors que l'anomalie continue ;
  - KMeans sur des statistiques de la fenêtre des KM_WINDOW_S dernières secondes ; le score est la distance au
    centre le plus proche, dans l'espace standardisé.
Une alerte exige que le drapeau soit levé pendant `persist` minutes consécutives : une ouverture de porte (pic de
quelques minutes) ne doit pas déclencher d'alerte, une panne ou une dérive si.
"""
from pyspark.ml import Pipeline
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, Window, functions as F

Z_WINDOW_S = 7200
Z_LAG_S = 900
KM_WINDOW_S = 1800
PERSIST_MIN = 10
MIN_Z_CTX = 30          # mesures minimum dans la fenêtre du z-score pour le calculer
MIN_KM_CTX = 20         # idem pour la fenêtre du KMeans
Z_STD_FLOOR = 0.1       # plancher de l'écart-type (évite la division par ~0 sur un signal plat)
MIN_CLUSTER_SHARE = 0.02    # un cluster plus petit que 2 % de l'apprentissage n'est pas un état « normal »
LOG_EPS = 0.01
# Les dispersions sont passées en log : un capteur bloqué (écart-type et variation ~ 0) devient très éloigné d'un
# fonctionnement normal (écart-type ~ 0,25), alors qu'en échelle linéaire l'écart est noyé par les pannes.
KM_FEATURES = ["level", "w_mean", "w_logstd", "w_min", "w_max", "w_logrange", "w_logmad", "w_delta"]


def _win(lo: int, hi: int):
    return Window.partitionBy("sensor_id").orderBy("ts_s").rangeBetween(lo, hi)


def add_window_features(df: DataFrame, z_window_s: int = Z_WINDOW_S, km_window_s: int = KM_WINDOW_S,
                        z_lag_s: int = Z_LAG_S) -> DataFrame:
    """Ajoute : z (z-score), variables KM_FEATURES, valid (assez d'historique pour scorer la ligne)."""
    x = F.col("temperature_c")
    d = (df.select("sensor_id", "store_id", "event_ts", "temperature_c")
           .dropDuplicates(["sensor_id", "event_ts"])
           .where(x.isNotNull())
           .withColumn("ts_s", F.col("event_ts").cast("long")))
    order = Window.partitionBy("sensor_id").orderBy("ts_s")
    d = d.withColumn("absdiff", F.coalesce(F.abs(x - F.lag(x).over(order)), F.lit(0.0)))
    wz, wk = _win(-z_window_s, -z_lag_s), _win(-(km_window_s - 60), 0)     # fenêtre KMeans : la mesure courante incluse
    d = (d.withColumn("z_mean", F.avg(x).over(wz)).withColumn("z_std", F.stddev(x).over(wz))
          .withColumn("z_n", F.count(x).over(wz))
          .withColumn("w_mean", F.avg(x).over(wk)).withColumn("w_std", F.stddev(x).over(wk))
          .withColumn("w_min", F.min(x).over(wk)).withColumn("w_max", F.max(x).over(wk))
          .withColumn("w_mad", F.avg("absdiff").over(wk))
          .withColumn("w_first", F.first(x).over(wk)).withColumn("w_n", F.count(x).over(wk)))
    return (d.withColumn("z", (x - F.col("z_mean")) / F.greatest(F.col("z_std"), F.lit(Z_STD_FLOOR)))
             .withColumn("level", x)
             .withColumn("w_logstd", F.log(F.col("w_std") + F.lit(LOG_EPS)))
             .withColumn("w_logmad", F.log(F.col("w_mad") + F.lit(LOG_EPS)))
             .withColumn("w_logrange", F.log(F.col("w_max") - F.col("w_min") + F.lit(LOG_EPS)))
             .withColumn("w_delta", x - F.col("w_first"))
             .withColumn("valid", (F.col("z_n") >= MIN_Z_CTX) & (F.col("w_n") >= MIN_KM_CTX)
                                   & F.col("z").isNotNull() & F.col("w_std").isNotNull())
             .drop("absdiff", "z_mean", "z_std", "z_n", "w_first", "w_n", "w_std", "w_mad"))


def kmeans_pipeline(k: int = 8, seed: int = 42, max_iter: int = 30) -> Pipeline:
    return Pipeline(stages=[
        VectorAssembler(inputCols=KM_FEATURES, outputCol="km_raw", handleInvalid="skip"),
        StandardScaler(inputCol="km_raw", outputCol="km_scaled", withMean=True, withStd=True),
        KMeans(k=k, seed=seed, maxIter=max_iter, featuresCol="km_scaled", predictionCol="km_cluster")])


def main_clusters(model, df: DataFrame, min_share: float = MIN_CLUSTER_SHARE) -> list:
    """Indices des clusters représentant au moins `min_share` des lignes de df (états de fonctionnement normaux).
    Les petits clusters captent les pannes de l'apprentissage : s'y rattacher ne doit pas rendre une mesure normale."""
    counts = model.transform(df).groupBy("km_cluster").count().toPandas()
    keep = sorted(int(c) for c, n in zip(counts["km_cluster"], counts["count"]) if n >= min_share * counts["count"].sum())
    return keep or sorted(int(c) for c in counts["km_cluster"])


def add_kmeans_score(df: DataFrame, model, keep=None) -> DataFrame:
    """km_score = distance euclidienne (espace standardisé) au centre le plus proche parmi les clusters `keep`
    (tous par défaut)."""
    centers = model.stages[-1].clusterCenters()
    keep = list(range(len(centers))) if keep is None else list(keep)
    t = model.transform(df).withColumn("km_vec", vector_to_array(F.col("km_scaled")))
    dists = [F.sqrt(F.aggregate(F.zip_with(F.col("km_vec"), F.array(*[F.lit(float(v)) for v in centers[i]]),
                                           lambda a, b: (a - b) * (a - b)), F.lit(0.0), lambda acc, v: acc + v))
             for i in keep]
    return t.withColumn("km_score", F.array_min(F.array(*dists))).drop("km_raw", "km_scaled", "km_vec")


def add_alerts(df: DataFrame, model, km_threshold: float, z_threshold: float = 4.0,
               persist: int = PERSIST_MIN, km_keep=None) -> DataFrame:
    """Lignes valides uniquement. Colonnes ajoutées : km_score, flag_z, flag_km, alert_z, alert_km."""
    d = add_kmeans_score(df.where("valid"), model, km_keep)
    d = (d.withColumn("flag_z", F.abs(F.col("z")) > F.lit(z_threshold))
          .withColumn("flag_km", F.col("km_score") > F.lit(km_threshold)))
    wp = _win(-(persist - 1) * 60, 0)
    for flag, alert in (("flag_z", "alert_z"), ("flag_km", "alert_km")):
        d = d.withColumn(alert, F.sum(F.col(flag).cast("int")).over(wp) >= F.lit(persist))
    return d