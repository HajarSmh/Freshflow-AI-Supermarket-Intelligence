"""Catalogue automatique des tables du lac : couche, colonnes, classification, lignée déclarée, taille et dernière opération Delta.

  ... build_catalog.py [--count]            # --count ajoute le nombre de lignes (plus lent)
Sortie : data/catalog/CATALOGUE_TABLES.md (dossier monté dans le conteneur : visible depuis l'hôte).
Alternative légère à OpenMetadata / DataHub (trop lourds pour la machine du projet). Limite : la lignée est DÉCLARÉE à la main ci-dessous,
pas déduite des plans Spark ; une table non déclarée apparaît avec « lignée non déclarée ».
"""
import argparse
import os
from datetime import datetime, timezone

from common.config import TABLE_FORMAT
from common.io import read_table
from common.spark_session import get_spark
from governance.scan import all_tables, is_forbidden_column, is_personal_column

# table (couche/nom) -> sources. Tirée du README du projet ; à compléter pour les tables non listées.
LINEAGE = {
    "silver/sales_daily": ["bronze/freshretailnet/sales_daily"],
    "silver/sales_events": ["bronze/sales_stream"],
    "silver/sensor_readings": ["bronze/sensor_readings"],
    "silver/lot_history": ["bronze/cdc_events"], "silver/lot_current": ["bronze/cdc_events"],
    "silver/write_off": ["bronze/cdc_events"], "silver/stock_snapshot": ["bronze/cdc_events"],
    "silver/dim_store": ["bronze/cdc_events"], "silver/dim_product": ["bronze/cdc_events"],
    "silver/foodkeeper_products": ["bronze/foodkeeper/products"],
    "gold/sales_cube": ["silver/sales_daily"],
    "gold/sales_cube_agg": ["gold/sales_cube"],
    "gold/features_demand": ["silver/sales_daily"],
    "gold/lot_risk": ["silver/lot_ledger", "silver/lot_daily", "gold/sensor_daily"],
    "gold/sensor_daily": ["bronze/sensor_history"],
    "gold/lot_state_reconciliation": ["silver/lot_current", "silver/lot_ledger"],
    "gold/lot_risk_predictions": ["gold/lot_risk"],
    "gold/decisions": ["gold/lot_risk_predictions"],
    "gold/replenishment_decisions": ["gold/demand_predictions_h1", "gold/lot_risk"],
}

ap = argparse.ArgumentParser()
ap.add_argument("--count", action="store_true")
ap.add_argument("--out", default="/opt/freshflow/data/catalog/CATALOGUE_TABLES.md")
args = ap.parse_args()

spark = get_spark("build_catalog")
spark.sparkContext.setLogLevel("WARN")
lines = [f"# Catalogue automatique des tables (généré le {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "",
         "Généré par `src/jobs/build_catalog.py`. Lignée déclarée à la main dans le script (non déduite des plans Spark).", ""]
summary = ["| Table | Colonnes | Données personnelles | Sources déclarées |", "| --- | --- | --- | --- |"]
details = []
for layer, label, path in all_tables(spark):
    df = read_table(spark, path)
    cols = df.schema.fields
    perso = [f.name for f in cols if is_personal_column(f.name)]
    flag = "pseudonymisées : " + ", ".join(perso) if perso else "non"
    if any(is_forbidden_column(f.name) for f in cols):
        flag += " ; **colonne d'identité à examiner**"
    src = ", ".join(f"`{s}`" for s in LINEAGE.get(label, [])) or ("source externe / racine" if layer == "bronze" else "lignée non déclarée")
    summary.append(f"| `{label}` | {len(cols)} | {flag} | {src} |")
    d = [f"## `{label}`", "", f"- Chemin : `{path}`", f"- Sources : {src}", f"- Données personnelles : {flag}"]
    if args.count:
        d.append(f"- Lignes : {df.count():,}")
    if TABLE_FORMAT == "delta":
        try:
            det = spark.sql(f"DESCRIBE DETAIL delta.`{path}`").first()
            d.append(f"- Fichiers : {det['numFiles']}, taille : {det['sizeInBytes'] / 1e6:,.1f} Mo")
            h = spark.sql(f"DESCRIBE HISTORY delta.`{path}` LIMIT 1").first()
            d.append(f"- Dernière opération : {h['operation']} le {h['timestamp']} (version {h['version']})")
        except Exception as e:
            d.append(f"- Détail Delta indisponible ({type(e).__name__})")
    d += ["", "| Colonne | Type | Remarque |", "| --- | --- | --- |"]
    d += [f"| `{f.name}` | {f.dataType.simpleString()} | {'identifiant pseudonymisé' if is_personal_column(f.name) else ''} |" for f in cols]
    details += d + [""]
os.makedirs(os.path.dirname(args.out), exist_ok=True)
open(args.out, "w", encoding="utf-8").write("\n".join(lines + summary + [""] + details))
print(f"catalogue : {len(summary) - 2} tables -> {args.out}")
