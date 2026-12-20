.PHONY: up up-mlops up-viz down clean ps logs smoke connector

up:            ## coeur : Kafka, Debezium, Postgres, MinIO, Spark
	docker compose up -d --build
up-mlops:      ## + Airflow, MLflow
	docker compose --profile mlops up -d --build
up-viz:        ## + Superset, Grafana
	docker compose --profile viz up -d
down:
	docker compose --profile mlops --profile viz down
clean:         ## ATTENTION : supprime aussi les volumes (donnees)
	docker compose --profile mlops --profile viz down -v
ps:
	docker compose --profile mlops --profile viz ps
logs:
	docker compose logs -f --tail=100 $(s)
smoke:         ## verifie Spark + Delta + MinIO
	docker compose exec spark-master /opt/spark/bin/spark-submit \
	  --master spark://spark-master:7077 /opt/freshflow/src/jobs/smoke_test.py
connector:     ## enregistre Debezium
	./scripts/register_connector.sh
