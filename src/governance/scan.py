"""Découverte des tables du lac et repérage des colonnes à caractère personnel (partagé par les jobs de gouvernance).

Les identifiants de carte de fidélité et de caissier sont les seules données personnelles (simulées) du projet : ils doivent exister
UNIQUEMENT sous forme pseudonymisée (condensé hexadécimal). Ce module ne connaît pas leurs noms exacts : il les repère par motif de nom,
ce qui permet aussi de détecter une colonne en clair ajoutée par erreur plus tard.
"""
import re

from common.config import BRONZE, SILVER, GOLD, TABLE_FORMAT

LAYERS = {"bronze": BRONZE, "silver": SILVER, "gold": GOLD}

# colonnes qui désignent une personne (identifiant de carte, de caissier, de client...) : doivent être pseudonymisées
PERSONAL_NAME_RE = re.compile(r"(card|loyalty|fidel|cashier|caissier|customer|client|member|membre|employee|operator)", re.I)
# colonnes qui ne devraient JAMAIS exister dans le lac (identité directe, paiement)
FORBIDDEN_NAME_RE = re.compile(
    r"(^|_)(name|nom|prenom|first_?name|last_?name|email|mail|phone|tel|telephone|address|adresse|iban|pan|cvv|ssn|passport|cin)($|_)", re.I)
# Condensé hexadécimal : SHA-256 complet (64 caractères), ou tronqué (16 à 63) à condition de contenir au moins une lettre a-f
# (sinon un numéro de carte de 16 chiffres passerait pour un condensé).
PSEUDONYM_SQL = r"(`{c}` rlike '^[0-9a-f]{{64}}$') OR (`{c}` rlike '^[0-9a-f]{{16,63}}$' AND `{c}` rlike '[a-f]')"
EMAIL_RE = r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}"


def is_personal_column(name: str) -> bool:
    return bool(PERSONAL_NAME_RE.search(name))


def is_forbidden_column(name: str) -> bool:
    return bool(FORBIDDEN_NAME_RE.search(name))


def is_pseudonym(value) -> bool:
    if not isinstance(value, str):
        return False
    if re.fullmatch(r"[0-9a-f]{64}", value):
        return True
    return re.fullmatch(r"[0-9a-f]{16,63}", value) is not None and re.search(r"[a-f]", value) is not None


def _fs(spark, path):
    p = spark._jvm.org.apache.hadoop.fs.Path(path)
    return p.getFileSystem(spark._jsc.hadoopConfiguration()), p


def discover_tables(spark, root: str, max_depth: int = 3):
    """[(chemin, chemin relatif à root)] des tables sous `root` (dossier contenant _delta_log, ou fichiers parquet en test local)."""
    fs, p = _fs(spark, root)
    found = []

    def walk(path, depth):
        try:
            entries = fs.listStatus(path)
        except Exception:                      # bucket vide ou absent
            return
        names = [e.getPath().getName() for e in entries]
        is_table = ("_delta_log" in names) if TABLE_FORMAT == "delta" else any(n.endswith(".parquet") for n in names)
        if is_table:
            found.append(str(path))
            return
        if depth >= max_depth:
            return
        for e in entries:
            n = e.getPath().getName()
            if e.isDirectory() and not n.startswith("."):
                walk(e.getPath(), depth + 1)

    walk(p, 0)
    base = str(p).rstrip("/")
    return sorted((f, f[len(base):].strip("/")) for f in found)


def all_tables(spark, layers=("bronze", "silver", "gold")):
    """[(couche, libellé 'couche/table', chemin)] pour toutes les tables des couches demandées."""
    out = []
    for layer in layers:
        for path, rel in discover_tables(spark, LAYERS[layer].rstrip("/")):
            out.append((layer, f"{layer}/{rel}", path))
    return out
