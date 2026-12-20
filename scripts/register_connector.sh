#!/usr/bin/env bash
# Enregistre le connecteur Debezium (PostgreSQL -> Kafka)
set -euo pipefail
curl -sS -X POST -H "Content-Type: application/json" \
  --data @connectors/postgres-source.json http://localhost:8083/connectors
echo
curl -sS http://localhost:8083/connectors/freshflow-postgres-source/status
echo
