"""Superset : connexion à la couche de service, jeux de données, graphiques et tableau de bord « FreshFlow - Décisions » (API REST).

  python dashboards/superset/bootstrap_superset.py [--url http://localhost:8088] [--user admin] [--password admin]

Prérequis : export_serving.py exécuté et docker/serving/init.sql appliqué (les vues v_* doivent exister).
Le script est idempotent (ce qui existe déjà est conservé). Chaque étape affiche OK ou ÉCHEC avec la réponse de Superset ; en cas d'échec
d'un graphique, le créer à la main depuis le jeu de données (docs/PHASE7_DASHBOARDS.md liste les réglages). Dépendances : requests.
"""
import argparse
import json
import sys

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8088")
ap.add_argument("--user", default="admin")
ap.add_argument("--password", default="admin")
# URI vue depuis le conteneur Superset (nom de service Docker, pas localhost)
ap.add_argument("--db-uri", default="postgresql+psycopg2://meta:meta@postgres-meta:5432/freshflow_serving")
args = ap.parse_args()

S = requests.Session()
FAILED = []


def step(label, r, ok=(200, 201)):
    good = r.status_code in ok
    print(("OK    " if good else "ÉCHEC ") + label + ("" if good else f" -> {r.status_code} {r.text[:300]}"))
    if not good:
        FAILED.append(label)
    return r.json() if good and r.content else {}


# ---- authentification (jeton JWT + jeton CSRF + cookie de session)
r = S.post(f"{args.url}/api/v1/security/login", json={"username": args.user, "password": args.password, "provider": "db", "refresh": True})
if r.status_code != 200:
    sys.exit(f"connexion impossible à Superset ({r.status_code}) : {r.text[:200]}")
S.headers["Authorization"] = f"Bearer {r.json()['access_token']}"
S.headers["X-CSRFToken"] = S.get(f"{args.url}/api/v1/security/csrf_token/").json()["result"]
S.headers["Referer"] = args.url


def find(endpoint, column, value):
    q = json.dumps({"filters": [{"col": column, "opr": "eq", "value": value}]})
    res = S.get(f"{args.url}/api/v1/{endpoint}/", params={"q": q}).json().get("result", [])
    return res[0]["id"] if res else None


# ---- base de données
db_id = find("database", "database_name", "FreshFlow serving")
if db_id is None:
    db_id = step("base « FreshFlow serving »", S.post(f"{args.url}/api/v1/database/", json={
        "database_name": "FreshFlow serving", "sqlalchemy_uri": args.db_uri, "expose_in_sqllab": True})).get("id")
else:
    print(f"OK    base « FreshFlow serving » déjà présente (id {db_id})")
if db_id is None:
    sys.exit("pas de base : arrêt (le pilote PostgreSQL est-il installé dans l'image Superset ? voir docs/PHASE7_DASHBOARDS.md)")

# ---- jeux de données (vues du schéma public)
DATASETS = ["v_policy_comparison", "v_decisions_daily", "v_replenishment_policy", "v_replenishment_daily", "v_forecast_quality",
            "v_sensor_alerts_daily", "v_sensor_alert_ranking"]
ds = {}
for name in DATASETS:
    i = find("dataset", "table_name", name)
    if i is None:
        i = step(f"jeu de données {name}", S.post(f"{args.url}/api/v1/dataset/", json={"database": db_id, "schema": "public", "table_name": name})).get("id")
    else:
        print(f"OK    jeu de données {name} déjà présent (id {i})")
    ds[name] = i


# ---- graphiques
def metric(col, agg="SUM", label=None):
    return {"expressionType": "SIMPLE", "column": {"column_name": col}, "aggregate": agg, "label": label or f"{agg}({col})"}


def chart(name, viz, dataset, params):
    if ds.get(dataset) is None:
        print(f"IGNORÉ {name} (jeu de données manquant)")
        return None
    i = find("chart", "slice_name", name)
    if i is not None:
        print(f"OK    graphique « {name} » déjà présent (id {i})")
        return i
    params = {"viz_type": viz, "datasource": f"{ds[dataset]}__table", "adhoc_filters": [], "row_limit": 1000, **params}
    return step(f"graphique « {name} »", S.post(f"{args.url}/api/v1/chart/", json={
        "slice_name": name, "viz_type": viz, "datasource_id": ds[dataset], "datasource_type": "table", "params": json.dumps(params)})).get("id")


POL = {"adhoc_filters": [{"expressionType": "SIMPLE", "subject": "politique", "operator": "==", "comparator": "solder_et_redistribuer", "clause": "WHERE"}]}
charts = [
    chart("Invendus évités (unités, test)", "big_number_total", "v_policy_comparison", {**POL, "metric": metric("unites_evitees", "SUM", "unités évitées"), "y_axis_format": ",.0f"}),
    chart("Gain simulé : solder + redistribuer", "big_number_total", "v_policy_comparison", {**POL, "metric": metric("gain", "SUM", "gain simulé"), "y_axis_format": ",.0f"}),
    chart("Invendus avant / après par politique", "echarts_timeseries_bar", "v_policy_comparison", {
        "x_axis": "politique", "metrics": [metric("invendus_avant", "SUM", "avant"), metric("invendus_apres", "SUM", "après")], "groupby": [], "orientation": "vertical"}),
    chart("Gain simulé par politique", "echarts_timeseries_bar", "v_policy_comparison", {
        "x_axis": "politique", "metrics": [metric("gain", "SUM", "gain simulé")], "groupby": [], "orientation": "vertical"}),
    chart("Lots traités par jour", "echarts_timeseries_bar", "v_decisions_daily", {
        "x_axis": "day", "time_grain_sqla": "P1D", "metrics": [metric("lots", "SUM", "lots")], "groupby": ["action"], "stack": True}),
    chart("Réapprovisionnement : service avant / après", "echarts_timeseries_bar", "v_replenishment_policy", {
        "x_axis": "politique", "metrics": [metric("taux_service_avant", "MAX", "service avant"), metric("taux_service_apres", "MAX", "service après")],
        "groupby": [], "y_axis_format": ".0%"}),
    chart("Minutes en alerte par jour", "echarts_timeseries_bar", "v_sensor_alerts_daily", {
        "x_axis": "day", "time_grain_sqla": "P1D", "metrics": [metric("minutes_en_alerte", "SUM", "minutes")], "groupby": ["source"], "stack": True}),
    chart("WAPE des prévisions (test)", "echarts_timeseries_bar", "v_forecast_quality", {
        "x_axis": "model", "metrics": [metric("wape", "MAX", "WAPE")], "groupby": ["horizon"], "y_axis_format": ".3f"}),
]
chart_ids = [c for c in charts if c]

# ---- tableau de bord (disposition automatique : Superset range les graphiques liés s'il n'y a pas de position_json)
TITLE = "FreshFlow - Décisions"
dash_id = find("dashboard", "dashboard_title", TITLE)
if dash_id is None:
    dash_id = step(f"tableau de bord « {TITLE} »", S.post(f"{args.url}/api/v1/dashboard/", json={"dashboard_title": TITLE, "slug": "freshflow-decisions", "published": True})).get("id")
else:
    print(f"OK    tableau de bord « {TITLE} » déjà présent (id {dash_id})")
if dash_id is not None:
    for cid in chart_ids:
        step(f"graphique {cid} -> tableau de bord", S.put(f"{args.url}/api/v1/chart/{cid}", json={"dashboards": [dash_id]}))
    print(f"\nTableau de bord : {args.url}/superset/dashboard/{dash_id}/")
print(f"{len(FAILED)} étape(s) en échec" + (f" : {FAILED}" if FAILED else ""))
sys.exit(1 if FAILED else 0)
