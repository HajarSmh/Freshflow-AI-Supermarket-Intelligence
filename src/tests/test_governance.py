"""Tests unitaires de la gouvernance (phase 8), sur parquet local : aucun besoin de MinIO ni de Delta.
  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_governance.py
Limite : l'effacement réel sur Delta (DELETE + VACUUM) n'est pas couvert ici ; il se vérifie avec erase_subject.py sur le lac (voir docs/GOUVERNANCE_RGPD.md)."""
import hashlib
import os
import shutil
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="ff_gov_")
os.environ.update({"FRESHFLOW_FORMAT": "parquet", "FRESHFLOW_BRONZE": f"file://{TMP}/bronze",
                   "FRESHFLOW_SILVER": f"file://{TMP}/silver", "FRESHFLOW_GOLD": f"file://{TMP}/gold"})
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from common.spark_session import get_spark                                   # noqa: E402
from governance.ops import count_where, delete_where                         # noqa: E402
from governance.privacy import check_table                                   # noqa: E402
from governance.scan import (all_tables, is_forbidden_column, is_personal_column, is_pseudonym)  # noqa: E402

fails = []


def check(ok, msg):
    print(("OK    " if ok else "ECHEC ") + msg)
    if not ok:
        fails.append(msg)


def h(x):
    return hashlib.sha256(("sel|" + x).encode()).hexdigest()


# ---- classification des noms de colonnes
check(all(is_personal_column(c) for c in ["loyalty_card_id", "cashier_id", "customer_id", "card_hash", "id_caissier"]), "colonnes d'identifiant personnel reconnues")
check(not any(is_personal_column(c) for c in ["store_id", "product_id", "management_group_id", "event_ts", "sensor_id", "lot_id"]), "colonnes métier non prises pour des données personnelles")
check(all(is_forbidden_column(c) for c in ["email", "customer_email", "phone", "nom", "first_name", "iban", "address"]), "colonnes d'identité ou de paiement reconnues")
check(not any(is_forbidden_column(c) for c in ["store_id", "unit_price", "temperature_c", "dt"]), "colonnes ordinaires non signalées")
check(is_pseudonym(h("C123")) and is_pseudonym(h("C123")[:16]), "condensé complet ou tronqué (16) accepté")
check(not any(is_pseudonym(v) for v in ["C123", "1234567890123456", "alice@x.fr", "", None, 42]), "identifiants en clair, e-mail, vide et non texte refusés")

spark = get_spark("test_governance")
spark.sparkContext.setLogLevel("ERROR")

# ---- lac de test : Bronze conforme, quarantaine avec une carte en clair, Gold agrégé
ok_rows = [("e1", "2024-06-01 10:00:00", h("C1"), h("K1")), ("e2", "2024-06-20 10:00:00", h("C1"), h("K2")), ("e3", "2024-06-30 10:00:00", h("C2"), None)]
cols = ["event_id", "event_ts", "loyalty_card_id", "cashier_id"]
spark.createDataFrame(ok_rows, cols).write.parquet(f"{TMP}/bronze/sales_stream")
spark.createDataFrame([("e9", "2024-06-02 09:00:00", "C-0042", h("K1"))], cols).write.parquet(f"{TMP}/silver/_quarantine/sales_events")
spark.createDataFrame([("s1", 3.5)], ["store_id", "avg_temp"]).write.parquet(f"{TMP}/gold/sensor_daily")

tabs = {label: path for _, label, path in all_tables(spark)}
check(set(tabs) == {"bronze/sales_stream", "silver/_quarantine/sales_events", "gold/sensor_daily"}, f"découverte des tables, quarantaine incluse ({sorted(tabs)})")

# ---- contrôle de confidentialité
rd = lambda l: spark.read.parquet(tabs[l])                                    # noqa: E731
check(check_table(rd("bronze/sales_stream"), "bronze/sales_stream") == [], "table pseudonymisée conforme (valeurs nulles tolérées)")
p = check_table(rd("silver/_quarantine/sales_events"), "silver/_quarantine/sales_events")
check(len(p) == 1 and p[0]["column"] == "loyalty_card_id" and p[0]["count"] == 1, "carte en clair dans la quarantaine détectée")
check(check_table(rd("gold/sensor_daily"), "gold/sensor_daily") == [], "table Gold agrégée conforme")
p = check_table(spark.createDataFrame([("a", "bob@example.com")], ["k", "note"]), "t")
check(len(p) == 1 and "e-mail" in p[0]["problem"], "e-mail dans une colonne texte quelconque détecté")
p = check_table(spark.createDataFrame([("a", "Doe")], ["k", "last_name"]), "t")
check(len(p) == 1 and p[0]["column"] == "last_name", "colonne d'identité détectée")
p = check_table(spark.createDataFrame([("a", 123456)], ["k", "card_number"]), "t")
check(len(p) == 1 and "non textuel" in p[0]["problem"], "identifiant personnel numérique signalé")
check(check_table(spark.createDataFrame([("a", "Doe")], ["k", "last_name"]), "t", allow={"last_name"}) == [], "liste d'exceptions respectée")

# ---- effacement : suppression ciblée, autres lignes intactes, lignes sans valeur conservées
cond = f"`loyalty_card_id` = '{h('C1')}' OR `cashier_id` = '{h('C1')}'"
check(count_where(spark, tabs["bronze/sales_stream"], cond) == 2, "2 lignes concernent la personne C1")
delete_where(spark, tabs["bronze/sales_stream"], cond)
left = spark.read.parquet(tabs["bronze/sales_stream"]).collect()
check(count_where(spark, tabs["bronze/sales_stream"], cond) == 0, "plus aucune ligne de C1 après effacement")
check(len(left) == 1 and left[0]["event_id"] == "e3" and left[0]["cashier_id"] is None, "ligne d'une autre personne conservée, valeur nulle conservée")

# ---- rétention : coupure sur colonne texte convertie en horodatage
spark.createDataFrame(ok_rows, cols).write.mode("overwrite").parquet(f"{TMP}/bronze/sales_stream")
cut = "CAST(`event_ts` AS TIMESTAMP) < '2024-06-10 00:00:00'"
check(count_where(spark, tabs["bronze/sales_stream"], cut) == 1, "rétention : 1 ligne plus ancienne que la coupure")
delete_where(spark, tabs["bronze/sales_stream"], cut)
check(sorted(r["event_id"] for r in spark.read.parquet(tabs["bronze/sales_stream"]).collect()) == ["e2", "e3"], "rétention : les lignes récentes restent")

print(f"\n{len(fails)} échec(s)")
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if fails else 0)
