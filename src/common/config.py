"""Chemins et constantes communs du lakehouse (architecture en médaillon).
Surchargeables par variables d'environnement (utile pour tester en local sans MinIO ni Delta)."""
import os

BRONZE = os.getenv("FRESHFLOW_BRONZE", "s3a://bronze")
SILVER = os.getenv("FRESHFLOW_SILVER", "s3a://silver")
GOLD = os.getenv("FRESHFLOW_GOLD", "s3a://gold")
CHECKPOINTS = os.getenv("FRESHFLOW_CHECKPOINTS", "s3a://checkpoints")
TABLE_FORMAT = os.getenv("FRESHFLOW_FORMAT", "delta")   # "parquet" pour les tests locaux

KAFKA_BOOTSTRAP = "kafka:9092"
TOPIC_SALES = "sales.raw"
TOPIC_SENSORS = "sensors.raw"
