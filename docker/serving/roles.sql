-- Rôles de la couche de service : Grafana et Superset lisent, ne modifient rien.
--   Get-Content docker/serving/roles.sql | docker compose exec -T postgres-meta psql -U meta -d freshflow_serving `
--       -v owner=meta -v grafana_user=grafana_ro -v grafana_pw=... -v superset_user=superset_ro -v superset_pw=...
-- (les mots de passe viennent de .env ; ne pas les écrire dans la commande tapée à la main si l'historique du terminal est partagé)
\set ON_ERROR_STOP on
SELECT format('CREATE ROLE %I LOGIN', :'grafana_user')  WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = :'grafana_user') \gexec
SELECT format('CREATE ROLE %I LOGIN', :'superset_user') WHERE NOT EXISTS (SELECT FROM pg_roles WHERE rolname = :'superset_user') \gexec
ALTER ROLE :"grafana_user"  PASSWORD :'grafana_pw';
ALTER ROLE :"superset_user" PASSWORD :'superset_pw';

REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT CONNECT ON DATABASE freshflow_serving TO :"grafana_user", :"superset_user";
GRANT USAGE ON SCHEMA public TO :"grafana_user", :"superset_user";
GRANT SELECT ON ALL TABLES IN SCHEMA public TO :"grafana_user", :"superset_user";
-- les tables sont recréées par export_serving.py : les droits suivent
ALTER DEFAULT PRIVILEGES FOR ROLE :"owner" IN SCHEMA public GRANT SELECT ON TABLES TO :"grafana_user", :"superset_user";
