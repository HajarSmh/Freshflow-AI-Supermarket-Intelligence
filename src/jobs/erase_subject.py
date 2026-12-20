"""Droit à l'effacement : supprime toutes les lignes d'une personne (identifiant PSEUDONYMISÉ) dans le lac, puis purge physiquement.

  # 1. simulation (par défaut) : compte les lignes concernées dans chaque table, ne modifie rien
  ... erase_subject.py --hashed-id <condensé>
  # 2. exécution : DELETE + VACUUM + ligne dans gold/_governance_audit
  ... erase_subject.py --hashed-id <condensé> --apply [--vacuum-hours 0]

Le condensé se calcule avec la fonction de pseudonymisation de l'ingestion (même sel). Le lac ne contient jamais l'identifiant en clair :
c'est le condensé qui sert de clé. Les tables concernées sont celles qui ont une colonne d'identifiant personnel (motif de nom), y compris la quarantaine.
Hors lac : les messages Kafka expirent avec la rétention du topic ; les points de reprise (checkpoints) ne contiennent que des positions.
Arrêter les jobs en flux avant --apply (un VACUUM à 0 heure peut casser un lecteur en cours).
"""
import argparse
import hashlib
from datetime import datetime, timezone

from pyspark.sql import types as T

from common.config import GOLD
from common.io import read_table, write_table
from common.spark_session import get_spark
from governance.ops import count_where, delete_where, vacuum
from governance.scan import all_tables, is_personal_column

ap = argparse.ArgumentParser()
ap.add_argument("--hashed-id", required=True, help="identifiant pseudonymisé (condensé hexadécimal) de la personne")
ap.add_argument("--apply", action="store_true", help="exécute réellement (sinon simulation)")
ap.add_argument("--vacuum-hours", type=int, default=0, help="rétention conservée par VACUUM (0 = purge immédiate)")
args = ap.parse_args()

from governance.scan import is_pseudonym  # noqa: E402
if not is_pseudonym(args.hashed_id):
    raise SystemExit("--hashed-id doit être un condensé hexadécimal (16 à 64 caractères) : ne JAMAIS passer l'identifiant en clair")

spark = get_spark("erase_subject")
spark.sparkContext.setLogLevel("WARN")

plan = []                                         # (libellé, chemin, condition SQL, lignes concernées)
for layer, label, path in all_tables(spark):
    df = read_table(spark, path)
    cols = [f.name for f in df.schema.fields if is_personal_column(f.name) and isinstance(f.dataType, T.StringType)]
    if not cols:
        continue
    cond = " OR ".join(f"`{c}` = '{args.hashed_id}'" for c in cols)
    plan.append((label, path, cond, count_where(spark, path, cond)))

total = sum(n for *_, n in plan)
print(f"{'EXÉCUTION' if args.apply else 'SIMULATION'} : {len(plan)} tables avec identifiant personnel, {total} ligne(s) concernée(s)")
for label, _, _, n in plan:
    print(f"  {label:45s} {n:>8,}")

if args.apply:
    for label, path, cond, n in plan:
        if n:
            delete_where(spark, path, cond)
            vacuum(spark, path, args.vacuum_hours)
    remaining = sum(count_where(spark, p, c) for _, p, c, _ in plan)
    print(f"vérification : {remaining} ligne(s) restante(s)")
    schema = T.StructType([T.StructField("ts", T.StringType()), T.StructField("action", T.StringType()),
                           T.StructField("subject_fingerprint", T.StringType()), T.StructField("tables", T.StringType()),
                           T.StructField("rows_deleted", T.LongType()), T.StructField("rows_remaining", T.LongType())])
    # l'audit ne stocke que l'empreinte SHA-256 du condensé : on prouve l'effacement sans conserver l'identifiant
    row = (datetime.now(timezone.utc).isoformat(), "erase_subject", hashlib.sha256(args.hashed_id.encode()).hexdigest(),
           ",".join(l for l, _, _, n in plan if n), int(total - remaining), int(remaining))
    write_table(spark.createDataFrame([row], schema), f"{GOLD}/_governance_audit", mode="append", merge_schema=True)
    raise SystemExit(1 if remaining else 0)
