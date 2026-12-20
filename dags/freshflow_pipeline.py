"""DAGs Airflow FreshFlow : pipeline quotidien (Bronze -> Silver -> Gold -> alertes -> décisions -> serving) et réentraînement hebdomadaire.

Chaque tâche lance un job spark-submit dans le conteneur spark-master. Le préfixe de commande est configurable (variables d'environnement
du conteneur Airflow) :

  FRESHFLOW_SPARK_EXEC     commande qui exécute dans le conteneur Spark. Défaut : « docker exec spark-master »
                           (le conteneur Airflow doit avoir le CLI docker et /var/run/docker.sock ; nom du conteneur : `docker ps`)
  FRESHFLOW_SPARK_MASTER   Défaut : spark://spark-master:7077
  FRESHFLOW_SRC            Chemin du code dans le conteneur Spark. Défaut : /opt/freshflow/src
  FRESHFLOW_SPARK_CONF     Options supplémentaires de spark-submit. Défaut : mémoire 2 Go (exécuteur et driver)

Hypothèse sur le jeu de données : les prédictions des modèles (a) et (b) sont écrites par leurs scripts d'entraînement ; il n'existe pas
(encore) de job qui score de nouvelles données avec les modèles sauvegardés. Le DAG quotidien rafraîchit donc les données, les alertes capteurs et
les décisions à partir des dernières prédictions ; le DAG hebdomadaire réentraîne les modèles puis régénère décisions et serving.
"""
import os
from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.utils.trigger_rule import TriggerRule


def _cfg(name: str, default: str) -> str:
    return os.environ.get(name) or default


EXEC = _cfg("FRESHFLOW_SPARK_EXEC", "docker exec spark-master")
MASTER = _cfg("FRESHFLOW_SPARK_MASTER", "spark://spark-master:7077")
SRC = _cfg("FRESHFLOW_SRC", "/opt/freshflow/src")
CONF = _cfg("FRESHFLOW_SPARK_CONF", "--conf spark.executor.memory=2g --conf spark.driver.memory=2g")
JDBC_PKG = _cfg("FRESHFLOW_JDBC_PACKAGES", "")          # ex. org.postgresql:postgresql:42.7.4 si le pilote n'est pas dans l'image Spark


def spark(script: str, args: str = "", extra: str = "") -> str:
    """Commande bash qui lance un job spark-submit dans le conteneur Spark."""
    return f"{EXEC} /opt/spark/bin/spark-submit --master {MASTER} {CONF} {extra} {SRC}/{script} {args}".replace("  ", " ").strip()


DEFAULTS = {
    "owner": "freshflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=2),
}


def task(task_id: str, script: str, args: str = "", extra: str = "", **kw) -> BashOperator:
    return BashOperator(task_id=task_id, bash_command=spark(script, args, extra), **kw)


def serving_task(task_id: str = "export_serving", **kw) -> BashOperator:
    extra = f"--packages {JDBC_PKG}" if JDBC_PKG else ""
    return task(task_id, "jobs/export_serving.py", extra=extra, **kw)


# ---------------------------------------------------------------------------------------------------------- quotidien
with DAG(
    dag_id="freshflow_daily",
    description="Ingestion -> Silver -> Gold -> alertes capteurs -> décisions (solder, redistribuer, réapprovisionner) -> serving",
    schedule="0 2 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULTS,
    tags=["freshflow", "quotidien"],
) as daily:
    # Flux : micro-lots Kafka -> Bronze (ventes, capteurs) et CDC PostgreSQL -> Bronze ; --once traite le retard puis s'arrête
    kafka_to_bronze = task("kafka_to_bronze", "streaming/kafka_to_bronze.py", "--once")
    cdc_to_bronze = task("cdc_to_bronze", "streaming/cdc_to_bronze.py", "--once")
    # Silver : code de sortie 1 si une règle de qualité de sévérité « error » échoue -> le DAG s'arrête, rien n'est publié en Gold
    bronze_to_silver = task("bronze_to_silver", "jobs/bronze_to_silver.py")
    build_gold = task("build_gold", "jobs/build_gold.py")
    score_sensors = task("score_sensors", "streaming/score_sensors.py", "--once")
    build_decisions = task("build_decisions", "jobs/build_decisions.py")
    build_replenishment = task("build_replenishment", "jobs/build_replenishment.py")
    # l'export lit les deux branches ; il s'exécute même si les alertes capteurs échouent (les autres tables restent à jour)
    export_serving = serving_task(trigger_rule=TriggerRule.ALL_DONE)

    [kafka_to_bronze, cdc_to_bronze] >> bronze_to_silver >> build_gold
    build_gold >> [score_sensors, build_decisions]
    build_decisions >> build_replenishment
    [score_sensors, build_replenishment] >> export_serving

# ---------------------------------------------------------------------------------------------------------- hebdomadaire
with DAG(
    dag_id="freshflow_weekly_retrain",
    description="Réentraînement hebdomadaire des modèles (a) demande, (b) risque d'invendus, (c) anomalies, puis décisions et serving",
    schedule="0 3 * * 0",
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={**DEFAULTS, "execution_timeout": timedelta(hours=4)},
    tags=["freshflow", "hebdomadaire", "ml"],
) as weekly:
    # Tests unitaires avant de réentraîner : un module cassé arrête le DAG avant de remplacer les modèles
    tests = BashOperator(
        task_id="tests_unitaires",
        bash_command=" && ".join(
            f"{EXEC} /opt/spark/bin/spark-submit --master local[2] {SRC}/tests/{t}.py"
            for t in ("test_ml", "test_lot_risk", "test_anomaly", "test_decisions", "test_replenishment")))
    train_demand = task("train_demand", "ml/train_demand.py")
    train_lot_risk = task("train_lot_risk", "ml/train_lot_risk.py", "--models gbt,rf,lr")
    train_anomaly = task("train_anomaly", "ml/train_anomaly.py")
    build_decisions = task("build_decisions", "jobs/build_decisions.py")
    build_replenishment = task("build_replenishment", "jobs/build_replenishment.py")
    export_serving = serving_task()

    # une seule tâche Spark à la fois (mémoire du worker) ; décisions après les modèles (a) et (b)
    tests >> train_demand >> train_lot_risk >> train_anomaly >> build_decisions >> build_replenishment >> export_serving
