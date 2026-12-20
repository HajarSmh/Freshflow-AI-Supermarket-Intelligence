-- Couche de service FreshFlow : base PostgreSQL lue par Grafana et Superset.
--
-- 1) Créer la base (une seule fois) :
--      docker compose exec postgres-meta psql -U freshflow -d postgres -c "CREATE DATABASE freshflow_serving"
-- 2) Lancer une fois jobs/export_serving.py : Spark crée les tables à partir des tables Gold.
-- 3) Créer les vues (idempotent, à relancer après toute modification) :
--      docker compose exec -T postgres-meta psql -U freshflow -d freshflow_serving < docker/serving/init.sql
--
-- Les tables sont rechargées par TRUNCATE + INSERT : les vues survivent aux exports suivants. Si le schéma d'une table Gold change
-- (nouvelle colonne), supprimer la table (DROP TABLE ... CASCADE) puis relancer l'export et ce fichier.
-- Une vue échoue si sa table source n'existe pas encore : lancer l'export d'abord ; les vues suivantes du fichier sont tout de même créées avec -v ON_ERROR_STOP=0 (défaut de psql).

-- Dernier réglage de chaque politique de décision, mesuré sur le test (lots, unités d'invendus, gain simulé)
CREATE OR REPLACE VIEW v_policy_comparison AS
SELECT politique, lots, lots_traites, lots_redistribues, part_traitee, part_utile, gain, gain_par_lot,
       invendus_avant, invendus_apres, invendus_avant - invendus_apres AS unites_evitees,
       cout_perte_avant, cout_perte_apres, cout_perte_avant - cout_perte_apres AS cout_evite, remise_accordee, remise, seuil, run_id, run_ts
FROM decision_metrics
WHERE split = 'test' AND run_id = (SELECT run_id FROM decision_metrics ORDER BY run_ts DESC LIMIT 1);

-- Décisions « solder » et « redistribuer » par jour et par action (dernière exécution)
CREATE OR REPLACE VIEW v_decisions_daily AS
SELECT date::timestamp AS day, split, action, count(*) AS lots, sum(sim_gain) AS gain_simule,
       sum(sim_waste_before - sim_waste_after) AS unites_evitees, sum(remaining_qty) AS unites_concernees
FROM decisions GROUP BY date, split, action;

-- Dernier réglage de la règle « réapprovisionner », mesuré sur le test
CREATE OR REPLACE VIEW v_replenishment_policy AS
SELECT politique, coverage_k, series_jours, commandes, part_commandee, unites_commandees, cout_commandes, gain, part_utile,
       manque_avant, manque_apres, manque_avant - manque_apres AS manque_evite, surplus_avant, surplus_apres,
       taux_service_avant, taux_service_apres, carry, run_id, run_ts
FROM replenishment_metrics
WHERE split = 'test' AND run_id = (SELECT run_id FROM replenishment_metrics ORDER BY run_ts DESC LIMIT 1);

-- Commandes proposées par jour d'origine
CREATE OR REPLACE VIEW v_replenishment_daily AS
SELECT origin_dt::timestamp AS day, split, count(*) AS commandes, sum(order_qty) AS unites_commandees,
       sum(sim_gain) AS gain_simule, sum(short_before - short_after) AS manque_evite
FROM replenishment_decisions GROUP BY origin_dt, split;

-- Qualité des prévisions (modèle (a)) : dernier entraînement, test, jours sans rupture, tous volumes
CREATE OR REPLACE VIEW v_forecast_quality AS
SELECT horizon, model, wape, bias, rmse, mae, n, run_id, run_ts
FROM model_metrics
WHERE split = 'test' AND subset = 'clean' AND tier = 'ALL' AND run_id = (SELECT run_id FROM model_metrics ORDER BY run_ts DESC LIMIT 1);

-- Alertes capteurs : minutes en alerte par jour, magasin et origine (batch ou flux)
CREATE OR REPLACE VIEW v_sensor_alerts_daily AS
SELECT date_trunc('day', event_ts) AS day, store_id, source, count(*) AS minutes_en_alerte, count(DISTINCT sensor_id) AS capteurs,
       count(*) FILTER (WHERE alert_km) AS minutes_kmeans, count(*) FILTER (WHERE alert_z) AS minutes_zscore
FROM sensor_alerts GROUP BY 1, 2, 3;

-- Une ligne par capteur : volume d'alertes et dernier horodatage
CREATE OR REPLACE VIEW v_sensor_alert_ranking AS
SELECT sensor_id, store_id, count(*) AS minutes_en_alerte, min(event_ts) AS premiere_alerte, max(event_ts) AS derniere_alerte
FROM sensor_alerts GROUP BY sensor_id, store_id;
