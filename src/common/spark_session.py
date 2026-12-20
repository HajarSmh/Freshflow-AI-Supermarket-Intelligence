"""Fabrique de SparkSession : Delta Lake + MinIO (S3A). Partagee par tous les jobs.

Phase 8 : plus aucun mot de passe par défaut dans le code. Les accès au lac se font avec MINIO_ACCESS_KEY / MINIO_SECRET_KEY
(compte de service à droits limités, voir governance/minio) ; à défaut, avec le compte racine MINIO_ROOT_USER / MINIO_ROOT_PASSWORD du fichier .env.
Un endpoint en https:// active TLS pour S3A automatiquement."""
import os
from pyspark.sql import SparkSession


def get_spark(app_name: str = "freshflow") -> SparkSession:
    delta = os.getenv("FRESHFLOW_FORMAT", "delta") == "delta"
    access = os.getenv("MINIO_ACCESS_KEY") or os.getenv("MINIO_ROOT_USER")
    secret = os.getenv("MINIO_SECRET_KEY") or os.getenv("MINIO_ROOT_PASSWORD")
    endpoint = os.getenv("MINIO_ENDPOINT", "http://minio:9000")
    if delta and not (access and secret):
        raise RuntimeError("identifiants MinIO absents : définir MINIO_ACCESS_KEY et MINIO_SECRET_KEY (ou MINIO_ROOT_USER et MINIO_ROOT_PASSWORD) dans .env")
    b = SparkSession.builder.appName(app_name).config("spark.ui.showConsoleProgress", "false")
    if access and secret:                         # absents seulement en tests locaux sur parquet
        b = (b.config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
              .config("spark.hadoop.fs.s3a.endpoint", endpoint)
              .config("spark.hadoop.fs.s3a.access.key", access)
              .config("spark.hadoop.fs.s3a.secret.key", secret)
              .config("spark.hadoop.fs.s3a.path.style.access", "true")
              .config("spark.hadoop.fs.s3a.connection.ssl.enabled", "true" if endpoint.startswith("https://") else "false"))
    if delta:
        b = (b.config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
              .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog"))
    return b.getOrCreate()
