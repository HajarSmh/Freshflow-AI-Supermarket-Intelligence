#!/bin/sh
# Rôles MinIO + chiffrement au repos. Exécuté par le service governance-init (image minio/mc) ; relançable sans danger.
set -e
mc alias set local http://minio:9000 "$MINIO_ROOT_USER" "$MINIO_ROOT_PASSWORD"

for role in engineer analyst mlops; do
  mc admin policy create local "freshflow-$role" "/governance/policies/$role.json"      # recrée la politique si elle existe déjà
done

add_user() {  # $1 identifiant, $2 mot de passe, $3 rôle
  if [ -z "$1" ] || [ -z "$2" ]; then echo "[ignoré] compte $3 : variables absentes dans .env"; return; fi
  mc admin user add local "$1" "$2"
  mc admin policy attach local "freshflow-$3" --user "$1" || true
  echo "[ok] compte $1 -> rôle $3"
}
add_user "$LAKE_ENGINEER_USER" "$LAKE_ENGINEER_PASSWORD" engineer
add_user "$LAKE_ANALYST_USER"  "$LAKE_ANALYST_PASSWORD"  analyst
add_user "$LAKE_MLOPS_USER"    "$LAKE_MLOPS_PASSWORD"    mlops

# Chiffrement au repos (SSE-S3, clé gérée par MINIO_KMS_SECRET_KEY). Ne vaut que pour les objets écrits APRÈS cette commande.
if [ -n "$MINIO_KMS_SECRET_KEY" ]; then
  for b in bronze silver gold checkpoints mlflow; do mc encrypt set sse-s3 "local/$b" && echo "[ok] chiffrement SSE-S3 sur $b"; done
else
  echo "[ignoré] MINIO_KMS_SECRET_KEY absente : pas de chiffrement au repos"
fi
