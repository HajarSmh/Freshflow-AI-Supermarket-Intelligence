"""Contrôle de confidentialité d'une table : aucune donnée personnelle en clair (fonction pure Spark, testable sans MinIO)."""
from pyspark.sql import functions as F, types as T

from governance.scan import EMAIL_RE, PSEUDONYM_SQL, is_forbidden_column, is_personal_column


def check_table(df, label: str, allow=frozenset(), sample_rows: int = 50_000):
    """Retourne la liste des anomalies : dicts {table, column, problem, count}. Liste vide = table conforme."""
    problems = []
    for f in df.schema.fields:
        if f.name in allow or f"{label}.{f.name}" in allow:
            continue
        if is_forbidden_column(f.name):
            problems.append({"table": label, "column": f.name, "problem": "colonne d'identité ou de paiement : ne doit pas exister", "count": -1})

    personal = [f for f in df.schema.fields if is_personal_column(f.name) and f.name not in allow and f"{label}.{f.name}" not in allow]
    for f in personal:
        if not isinstance(f.dataType, T.StringType):
            problems.append({"table": label, "column": f.name, "problem": f"identifiant personnel non textuel ({f.dataType.simpleString()}) : probablement en clair", "count": -1})
    str_personal = [f.name for f in personal if isinstance(f.dataType, T.StringType)]
    if str_personal:
        aggs = [F.sum(F.when(F.col(c).isNotNull() & ~F.expr(PSEUDONYM_SQL.format(c=c)), 1).otherwise(0)).alias(c) for c in str_personal]
        row = df.agg(*aggs).first()
        for c in str_personal:
            if (row[c] or 0) > 0:
                problems.append({"table": label, "column": c, "problem": "valeurs qui ne sont pas un condensé hexadécimal (pseudonymisation absente ou incomplète)", "count": int(row[c])})

    # adresses e-mail glissées dans une colonne texte quelconque (échantillon)
    str_cols = [f.name for f in df.schema.fields if isinstance(f.dataType, T.StringType)]
    if str_cols:
        sample = df.select(*str_cols).limit(sample_rows)
        aggs = [F.sum(F.when(F.col(c).rlike(EMAIL_RE), 1).otherwise(0)).alias(c) for c in str_cols]
        row = sample.agg(*aggs).first()
        for c in str_cols:
            if (row[c] or 0) > 0:
                problems.append({"table": label, "column": c, "problem": "adresse e-mail détectée dans le texte (échantillon)", "count": int(row[c])})
    return problems
