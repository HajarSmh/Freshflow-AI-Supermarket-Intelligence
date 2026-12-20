# FreshFlow - Intelligence décisionnelle contre le gaspillage alimentaire

Projet Processus Décisionnel BigData - 5ème année Ingénierie Informatique et Réseaux.
Architecture Lambda organisée en médaillon (Bronze / Silver / Gold) sur Delta Lake + MinIO.

## Démarrage rapide

Prérequis : Docker Desktop (8 Go de RAM alloués minimum, 12 Go si tout est lancé), `make`.

```bash
make up            # cœur de la stack (1er build : quelques minutes, télécharge les jars Spark)
make smoke         # vérifie Spark + Delta + MinIO
make connector     # enregistre Debezium (PostgreSQL -> Kafka)
make up-mlops      # + Airflow, MLflow   (optionnel au début)
make up-viz        # + Superset, Grafana (optionnel au début)
```

## Interfaces

| Service | URL | Identifiants |
| --- | --- | --- |
| MinIO (console) | http://localhost:9001 | freshflow / freshflow123 |
| Spark master | http://localhost:8081 | - |
| Kafka UI | http://localhost:8085 | - |
| Debezium (API) | http://localhost:8083 | - |
| PostgreSQL source | localhost:5433 | freshflow / freshflow |
| Airflow | http://localhost:8080 | admin / admin |
| MLflow | http://localhost:5000 | - |
| Superset | http://localhost:8088 | admin / admin |
| Grafana | http://localhost:3000 | admin / admin |

Kafka depuis la machine hôte : `localhost:29092` ; depuis un conteneur : `kafka:9092`.

## Structure

```
docker/        Dockerfiles et init SQL
connectors/    Config Debezium
src/common/    SparkSession, constantes (chemins Bronze/Silver/Gold, topics)
src/ingestion/ Jobs d'ingestion (batch + producers Kafka)
src/transformations/  Module de transformations PARTAGE batch/streaming
src/streaming/ Jobs Structured Streaming
src/ml/        Features, entrainement, scoring MLlib
src/jobs/      Points d'entree spark-submit
dags/          DAGs Airflow
data/raw/      Donnees telechargees (non versionnees)
```

## Phase du projet

- Phase 1 : environnement et squelette
- Phase 2 : acquisition et exploration des données
- Phase 3 : ingestion Bronze
- Phase 4 : Silver + qualité
- Phase 5 : Gold + features
- Phase 6 : modèles MLlib (a) demande, (b) invendus par lot, (c) anomalies capteurs
- Phase 7 : décision (solder, redistribuer, réapprovisionner), Airflow, dashboards Grafana et Superset
- Phase 8 : gouvernance et RGPD

## Phase 2 : données

```bash
pip install -r requirements-dev.txt
make data          # FreshRetailNet-50K (train + eval, plusieurs centaines de Mo) + FoodKeeper
make foodkeeper    # CSV des durées de conservation
make eda           # rapport et figures dans data/eda/
make sample        # (optionnel) échantillon synthétique pour développer sans le vrai jeu
```
Voir `docs/DATA_CATALOG.md` pour le schéma et les décisions (Kaufland -> plan B).

## Phase 3 : ingestion Bronze

```powershell
# 3a. Batch : FreshRetailNet + FoodKeeper -> Bronze (Delta/MinIO)
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/ingestion/batch_to_bronze.py

# 3b. Flux : rejeu des ventes + capteurs vers Kafka, puis Kafka -> Bronze
docker compose exec spark-master python3 /opt/freshflow/src/ingestion/stream_replay.py --days 1 --stores 20 --speedup 3600
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/streaming/kafka_to_bronze.py --once
```
La vérité terrain des anomalies capteurs est écrite dans `data/ground_truth/sensor_anomalies.csv` (jamais envoyée dans Kafka).

### 3c. Lots simulés, PostgreSQL et CDC Debezium

```powershell
pip install -r requirements-dev.txt
python scripts/generate_lots.py --stores 20            # lots + stocks simulés -> data/generated/ (lire generation_report.md)
python scripts/load_postgres.py --init                 # tables + dimensions (AVANT Debezium)
Invoke-RestMethod -Method Post -Uri http://localhost:8083/connectors -ContentType "application/json" -InFile connectors/postgres-source.json
python scripts/load_postgres.py --replay --speedup 3600    # 7 jours de vie des lots, ~3 min
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/streaming/cdc_to_bronze.py --once
```

## Phase 4 : Silver et qualité

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/jobs/bronze_to_silver.py
docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_transformations.py   # tests unitaires
```
Options du job : `--only sales_daily,cdc,...` et `--skip-dq`. Code de sortie 1 si une règle de sévérité "error" échoue.

| Table Silver | Source Bronze | Traitement |
| --- | --- | --- |
| sales_daily | freshretailnet/sales_daily | typage, doublons, indicateurs (`is_discount_special`, `has_stockout`), 7 règles de rejet |
| sales_events | sales_stream | doublons par `event_id`, quantité > 0 |
| sensor_readings | sensor_readings | doublons, bornes physiques -40/+60 °C |
| lot_history, lot_current | cdc_events | décodage Debezium, dernière version de chaque lot |
| write_off, stock_snapshot, dim_store, dim_product | cdc_events | décodage et état courant |
| foodkeeper_products | foodkeeper/products | renommage, doublons |

Lignes invalides : `silver/_quarantine/<table>` (colonne `_reject_reason`). Résultats des règles Great Expectations : `silver/_dq_results`.
Les règles sont dans `src/quality/suites.py` ; les transformations (`src/transformations/`) sont sans état et réutilisables en streaming.

## Phase 5 : Gold et variables

```powershell
# 1. Regénérer les lots AVEC LES MÊMES PARAMÈTRES (les lots restent identiques ; ajoute lot_daily.parquet)
python scripts/generate_lots.py --stores 20 --forecast-noise 0.5 --store-bias 0.4 --min-stock 6      # vérifier : 92 778 lots
# 2. Historique complet des lots -> Bronze -> Silver
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/ingestion/ingest_generated.py
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/jobs/bronze_to_silver.py --only lots
# 3. Gold
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/jobs/build_gold.py
# tests unitaires
docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_gold.py
```

| Table Gold | Grain | Rôle |
| --- | --- | --- |
| sales_cube | magasin, produit, jour | ventes enrichies (calendrier, remises, météo) |
| sales_cube_agg | magasin x catégorie x jour (cube, grouping_id 0 à 7) | indicateurs agrégés pour les tableaux de bord |
| features_demand | série, date d'origine, horizon (1 ou 7) | variables et cible du modèle (a) ; poids de censure ; découpage train/val/test |
| lot_risk | lot, jour | variables et étiquette du modèle (b) |
| lot_state_reconciliation | lot | écart entre l'état vu par le CDC et par l'historique batch |

Règles : aucune variable n'utilise d'information postérieure à la date d'origine ; poids 0 si rupture >= 8 h ou remise spéciale à la date cible, 0,5 si rupture de 3 à 7 h ; étiquette de risque résolue dans la période de l'instantané.

## Phase 6 : modèles

### Modèle (a) : prévision de la demande à J+1 et J+7

```powershell
# 1. Serveur MLflow (suivi des expériences) : démarre aussi postgres-meta et les buckets MinIO
docker compose --profile mlops up -d mlflow          # interface : http://localhost:5000
# 2. Essai rapide, puis entraînement complet
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --conf spark.executor.memory=2g --conf spark.driver.memory=2g /opt/freshflow/src/ml/train_demand.py --horizon 1 --sample-series 0.05 --max-iter 30
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --conf spark.executor.memory=2g --conf spark.driver.memory=2g /opt/freshflow/src/ml/train_demand.py
```
Options : `--models gbt,rf`, `--targets log1p,ratio,raw`, `--sample-series`, `--max-iter`, `--max-depth`, `--no-mlflow`. Sans serveur MLflow, l'entraînement continue (suivi désactivé).

Démarche : références J-7 et moyenne mobile 7 jours ; candidats MLlib (GBT, forêt aléatoire) avec trois transformations de la cible (brute, log1p, rapport à la moyenne 14 jours) ; choix sur la **validation** ; mesure unique sur le **test** (fichier eval). Métriques : WAPE, RMSE, biais, sur les jours sans rupture (la demande réelle y est observée) et sur toutes les lignes, globalement et par tranche de volume. Sorties : `gold/model_metrics`, `gold/demand_predictions_h1` et `_h7`, `gold/models/*`, runs MLflow.

Autres outils : `src/jobs/inspect_quarantine.py` (motifs de rejet des lignes écartées en Silver) ; tests `src/tests/test_ml.py`.

### Modèle (b) : risque d'invendus par lot

Classification binaire sur `gold/lot_risk` (une ligne = un lot, un jour) : au moins max(1, 5 %) des unités invendues à péremption. Trois algorithmes : GBT, forêt aléatoire, régression logistique (référence linéaire interprétable). Classes pondérées (peu de positifs) ; l'exactitude n'est pas rapportée (un modèle qui répond toujours « non » en aurait ~96 %).

```powershell
# 0. Historique des capteurs sur 97 jours -> bronze/sensor_history + gold/sensor_daily (nécessaire : variables de température)
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --conf spark.driver.memory=2g /opt/freshflow/src/ingestion/sensor_history.py
# 1. Tests unitaires
docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_lot_risk.py
# 2. Entraînement
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --conf spark.executor.memory=2g --conf spark.driver.memory=2g /opt/freshflow/src/ml/train_lot_risk.py --models gbt,rf,lr
```
Options : `--models`, `--select-by auc_pr|auc_roc`, `--sample-lots`, `--max-iter`, `--max-depth`, `--num-trees`, `--max-pos-weight`, `--no-ablation`, `--no-mlflow`.

Démarche : référence naïve ; trois candidats entraînés sur l'apprentissage ; choix sur la **validation** (AUC-PR) ; seuil d'alerte (F1 maximal) **fixé sur la validation** ; mesure unique sur le **test**. Anti-fuite : l'étiquette, la quantité périmée, le seuil de l'étiquette, les identifiants et les dates ne sont jamais des variables (liste `FORBIDDEN`, vérifiée par les tests). La température vient de `sensor_daily` (jour de l'instantané et 3 derniers jours, jamais de jour futur). Une ablation mesure l'apport de la température.
Sorties : `gold/lot_model_metrics`, `gold/lot_risk_predictions`, `gold/models/lot_risk_*`, expérience MLflow `freshflow-lot-risk`.

### Modèle (c) : anomalies de température

Détection non supervisée par deux détecteurs : z-score glissant (référence décalée de 15 min pour ne pas être contaminée par l'anomalie) et KMeans sur des statistiques de fenêtre (score = distance au centre le plus proche). Une alerte exige 10 minutes consécutives de drapeau (une ouverture de porte ne déclenche rien). Seuil KMeans = quantile 0,97 du score sur la période d'apprentissage : aucune étiquette n'est utilisée. La vérité terrain (dérive, panne, blocage) sert uniquement à mesurer le rappel a posteriori.

```powershell
# 1. Tests unitaires
docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_anomaly.py
# 2. Entraînement (60 premiers jours) et évaluation sur les jours suivants
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --conf spark.executor.memory=2g --conf spark.driver.memory=2g /opt/freshflow/src/ml/train_anomaly.py
# 3. Évaluation du modèle déjà entraîné sur le flux rejoué (Kafka -> bronze/sensor_readings)
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/ml/train_anomaly.py --eval-only --source s3a://bronze/sensor_readings --truth /opt/freshflow/data/ground_truth/sensor_anomalies.csv
# 4. Scoring en continu (Structured Streaming) -> alertes Gold
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/streaming/score_sensors.py --once
```
Options de `train_anomaly.py` : `--train-days 60`, `--k 8`, `--z 4`, `--persist 10`, `--quantile 0.97`, `--tolerance 30`, `--no-mlflow`. Le scoring en continu relit 150 min de contexte avant chaque micro-lot (`--context-min`) pour calculer les mêmes variables qu'à l'entraînement, et écrit de façon idempotente.
Sorties : `gold/sensor_features`, `gold/models/sensor_kmeans`, `gold/models/sensor_detector_params`, `gold/sensor_anomaly_metrics`, `gold/sensor_alerts_batch`, alertes du flux, expérience MLflow `freshflow-anomaly`.
Vérités terrain : `data/ground_truth/sensor_anomalies_history.csv` (historique 97 jours) et `sensor_anomalies.csv` (flux rejoué), jamais envoyées dans Kafka.

### Résultats obtenus (test)

| Modèle | Retenu | Résultat |
| --- | --- | --- |
| (a) J+1 | GBT, cible rapport à la moyenne 14 j | WAPE 0,297 contre 0,328 (moyenne mobile 7 j) et 0,410 (J-7) |
| (a) J+7 | GBT, cible rapport à la moyenne 14 j | WAPE 0,331 contre 0,359 (moyenne mobile 7 j) |
| (b) | GBT, seuil 0,881 | AUC-ROC 0,931, AUC-PR 0,769, précision 0,742, rappel 0,663 (référence naïve : AUC-PR 0,633) |
| (c) | KMeans k = 8 | rappel d'événements 1,0 (351 anomalies), délai médian 25 min ; z-score : rappel 0,54 |

## Phase 7 : décision et exploitation

### Règle « solder » (modèle (b) -> décision)

Un lot est soldé au premier jour où son score de risque (`gold/lot_risk_predictions`) dépasse un seuil ; un lot n'est jamais soldé deux fois. Le seuil et la remise sont **choisis sur la validation** (gain simulé maximal, « aucune action » faisant partie des choix), puis **figés et mesurés une seule fois sur le test**.

```powershell
# 1. Tests unitaires
docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_decisions.py
# 2. Décisions et comparaison des politiques
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/jobs/build_decisions.py
```
Options : `--naive-delta 0.25` (remise de la politique naïve), `--naive-days 2`, `--no-save`.

**Gain simulé.** Pour un lot de quantité restante q et d'invendus finaux W, mesuré par rapport à « ne rien faire » (le coût d'achat est déjà engagé) :

| Cas | Ventes restantes |
| --- | --- |
| sans action | q - W |
| avec remise d | min(q, (q - W) x m) |

gain = prix x ((1 - d) x ventes avec remise - ventes sans action). Les multiplicateurs m viennent de l'exploration (ventes médianes rapportées au niveau habituel de la série, jours sans rupture) : 1,23 (remise <= 10 %), 1,43 (10-30 %), 1,77 (30-50 %), 2,66 (>= 50 %), testés aux remises de 10, 25, 40 et 50 %. Ce sont des effets observés, non causaux : **le gain est estimé par simulation, pas mesuré** (les lots simulés ne réagissent pas à de vraies remises).

**Politiques comparées** (test, 1 622 lots, 2 954 unités invendues sans action) :

| Politique | Lots soldés | Part de lots utiles | Gain simulé | Invendus après |
| --- | --- | --- | --- | --- |
| aucune action | 0 | - | 0 | 2 954 |
| naïve : tout lot à J-2 ou moins, remise 25 % | 837 | 15 % | -7 775 | 1 804 |
| alerte du modèle (seuil F1 0,881), remise 10 % | 222 | 64 % | +508 | 2 274 |
| **seuil réglé sur le gain (0,968), remise 10 %** | **99** | **86 %** | **+700** | **2 549** |
| référence idéale (lots réellement à risque, non réalisable) | 191 | 90 % | +1 474 | 2 173 |

Lecture : la règle réglée évite 405 unités d'invendus (-13,7 %) et capte environ la moitié du gain de la référence idéale. La politique naïve évite plus d'invendus (1 150 unités) mais solde 837 lots dont 85 % se seraient vendus : la remise accordée (12 979) dépasse largement la valeur sauvée. Le gain de la règle réglée (700 en validation : 615) est stable entre validation et test.

Sorties : `gold/decisions` (lots soldés, avec `sim_gain`, `sim_waste_before`, `sim_waste_after`) et `gold/decision_metrics` (comparaison des politiques, ajout à chaque exécution avec `run_id`).

### Règle « redistribuer » (don ou transfert)

Pour les lots trop proches de la péremption pour solder : jours restants <= `d_max` (1 ou 2) et score >= seuil, avec retrait d'une part du lot (10, 20, 30 ou 50 %). Cette règle est prioritaire sur « solder » et un lot n'est traité qu'une fois. `d_max`, le seuil et la part sont réglés sur la validation, puis figés pour le test. Un réglage qui ne redistribue que quelques lots (moins de 10) est refusé : le gain d'un seuil extrême sur quelques lots ne se généralise pas.

Gain simulé, pour x = part x q unités retirées et W invendus réels :

gain = rho x coût x x - prix x max(0, x - W) - manutention x prix x x

**Hypothèses à justifier** (aucune donnée ne les fournit) : `rho` = valeur récupérée par unité redistribuée, en part du coût d'achat (défaut 0,5) ; manutention = 5 % du prix par unité. Les unités retirées qui se seraient vendues font perdre leur prix de vente. Le script imprime une analyse de sensibilité à `rho`, avec le réglage refait sur la validation pour chaque valeur :

| rho | d_max | seuil | part | gain validation | gain test | lots redistribués (test) | invendus après (test) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | aucune redistribution | - | - | 614,95 | 700,04 | 0 | 2 548,72 |
| 0,25 | 2 | 0,977 | 50 % | 702,14 | 535,35 | 33 | 1 911,70 |
| 0,5 | 2 | 0,974 | 50 % | 1 525,72 | 1 156,41 | 56 | 1 540,99 |
| 0,75 | 2 | 0,974 | 50 % | 2 539,91 | 2 110,35 | 56 | 1 540,99 |
| 1 | 2 | 0,946 | 50 % | 4 063,51 | 3 151,57 | 135 | 1 043,50 |

Comparer la ligne `solder_et_redistribuer` à `seuil_regle` dans la sortie : si le gain n'augmente pas (`d_max` = 0 dans la sensibilité), la redistribution ne rapporte pas à ce `rho`, ce qui est un résultat valide.

| solder + redistribuer (rho 0,5) | 99 (dont 56 redistribués) | 82 % | +1 156 | 1 541 |

**Lecture (test, rho = 0,5).** Parmi les 99 lots signalés par le seuil, 56 sont proches de la péremption (2 jours ou moins) avec un score très élevé : ils sont redistribués (50 % du lot) au lieu d'être soldés, les 43 autres restent soldés. La règle combinée évite **1 413 unités d'invendus sur 2 954 (48 %)**, contre 405 (14 %) pour solder seul, et fait passer le coût des invendus de 8 557 à 4 684 (-45 %). Le gain simulé passe de 700 à 1 156. Il baisse entre la validation (1 526) et le test (1 156) : le réglage est un peu optimiste, mais l'amélioration sur solder seul tient.

**Limites de cette lecture.**
- Le gain de « solder » vient de prix de vente simulés, celui de « redistribuer » d'une valeur **supposée** (rho x coût). Les deux montants ne sont pas de même nature : les **unités d'invendus évitées** sont le résultat robuste, le gain monétaire de la redistribution dépend de rho.
- La redistribution n'est rentable que si rho dépasse environ 0,25 : à 0,25, le gain test (535) est inférieur à solder seul (700), alors que les invendus baissent quand même (1 912 contre 2 549). Le seuil de rentabilité se situe entre 0,25 et 0,5.
- La part retenue est toujours 50 %, soit le maximum de la grille testée (10, 20, 30, 50 %) : une part plus grande n'a pas été essayée.
- La référence « idéale non réalisable » ne concerne que « solder » : elle ne borne pas la règle combinée, qui évite plus d'invendus qu'elle.

### Règle « réapprovisionner » (prévision J+1 contre stock)

Pour chaque série (magasin, produit) et chaque date d'origine d : stock utilisable S = unités des lots encore vendables le jour cible (jours avant péremption >= 1) à la date d,
d'après `gold/lot_risk` ; on commande Q = max(0, k x prévision J+1 - S). Le coefficient de couverture k est **choisi sur la validation** (gain simulé maximal, k = 0 « ne rien commander » faisant partie des choix),
puis **figé et mesuré une seule fois sur le test**. Réglage et mesure sur les jours sans rupture (`sample_weight` = 1), seuls jours où la demande réelle est observée.

```powershell
docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_replenishment.py
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 /opt/freshflow/src/jobs/build_replenishment.py
```
Options : `--carry 0` (hypothèse, voir ci-dessous), `--min-weight 1.0`, `--no-save`.

**Gain simulé** (par rapport à « ne rien commander », le stock S étant déjà acheté), pour une demande réelle y, prix p, coût c :
ventes sans commande min(y, S), avec commande min(y, S + Q), ventes ajoutées e ; gain = p x e - c x Q + carry x c x (Q - e).
**Hypothèse à justifier** : `carry`, part des unités commandées et non vendues le jour cible qui se vendra plus tard (0 par défaut, prudent : une unité en trop coûte son prix d'achat). Avec carry = 0, le problème est celui du vendeur de journaux (couverture optimale = quantile (p - c) / p de la demande).

Politiques comparées : aucune commande | naïves (moyenne mobile 7 j, J-7, k = 1) | modèle (k = 1) | moyenne mobile 7 j **réglée** (même règle, autre prévision : isole l'apport du modèle) | **modèle réglé** | référence idéale (prévision parfaite, non réalisable).
Sorties : `gold/replenishment_decisions` (commandes de la règle réglée), `gold/replenishment_metrics` (ajout à chaque exécution avec `run_id`).

Résultats (test, à renseigner après exécution) : k retenu = …, commandes = … sur … séries-jours, manque … -> …, taux de service … -> …, gain simulé … (moyenne mobile réglée : …).

**Limites.** Le stock vient de lots simulés avec un stock minimum et une couverture supérieure à 1 : la règle se déclenche surtout là où le stock est sous la prévision, et peut très bien ne rien rapporter (résultat valide). Le gain est simulé, pas mesuré.
Les commandes ne tiennent pas compte des unités déjà retirées par « redistribuer » le même jour. Le stock utilise l'instantané du jour d'origine ; vérifier avec la ligne « contrôle du stock » du job qu'il est cohérent avec la demande.

## Orchestration et tableaux de bord

- **Airflow** : `dags/freshflow_pipeline.py` (DAG `freshflow_daily` et `freshflow_weekly_retrain`).
- **Couche de service** : `src/jobs/export_serving.py` copie les tables Gold utiles dans PostgreSQL (`freshflow_serving`, vues dans `docker/serving/init.sql`). Choix : Superset et Grafana lisent PostgreSQL plutôt que Delta par Spark Thrift Server ou Trino, ce qui sert les deux outils avec une seule source SQL.
- **Grafana** : `dashboards/grafana/` (source de données et deux tableaux de bord provisionnés : capteurs, décisions).
- **Superset** : `dashboards/superset/bootstrap_superset.py` (connexion, jeux de données, graphiques, tableau de bord).

## Phase 8 : Gouvernance, sécurité et conformité RGPD 

## 1. Périmètre et nature des données

- Les ventes FreshRetailNet-50K sont agrégées par magasin et produit : aucune information sur les clients.
- Les **seules données à caractère personnel simulées** sont l'identifiant de carte de fidélité et l'identifiant de caissier ajoutés au flux de ventes. Elles sont traitées comme réelles.
- Les lots, stocks, prix et capteurs sont simulés ; ils ne concernent aucune personne.
- Cadre : RGPD comme référence de conception ; en contexte marocain, la loi 09-08 et la CNDP posent des principes comparables (finalité, proportionnalité, sécurité, durée limitée). Le projet est pédagogique et ses données sont simulées : aucune déclaration n'est requise, mais l'architecture est conçue comme si elle l'était.
- **Pseudonymisation n'est pas anonymisation** : le sel permet de rattacher un condensé à une personne ; le RGPD continue de s'appliquer.

## 2. Registre des traitements (simplifié)

| Traitement | Finalité | Données personnelles | Base juridique (hypothèse à valider) | Conservation | Destinataires |
| --- | --- | --- | --- | --- | --- |
| Flux de ventes (Kafka -> Bronze -> Silver) | Mesurer la demande et alimenter les modèles | identifiant de carte et de caissier **pseudonymisés** | intérêt légitime du distributeur | Bronze 90 j, Silver 180 j, quarantaine 30 j (§6) | ingénieur données |
| Tables Gold, modèles, décisions | Prévoir, solder, redistribuer, réapprovisionner | aucune (agrégats, pas d'identifiant) | sans objet | illimitée (non personnel) | analystes, gestionnaires |
| Tableaux de bord (Grafana, Superset) | Restituer les décisions | aucune | sans objet | copie de Gold | gestionnaires de magasin |

Minimisation : seules les colonnes utiles à la décision sont conservées ; aucun nom, adresse, e-mail ni donnée de paiement.

## 3. Mesures par principe : état réel

| Principe | Mesure | Où |
| --- | --- | --- |
| Pseudonymisation | SHA-256 salé avant écriture dans le lac | code d'ingestion existant |
| Confidentialité du sel | `PSEUDO_SALT` dans `.env` hors Git, | `.env`, `.gitignore` |
| Contrôle d'accès (lac) | 3 comptes à droits limités : ingénieur (Bronze à Gold), analyste (Gold en lecture), MLOps (MLflow + Gold en lecture) | `governance/minio/` |
| Contrôle d'accès (service) | Grafana et Superset en lecture seule sur `freshflow_serving` | `docker/serving/roles.sql` |
| Secrets | plus de mot de passe par défaut dans le code Spark ; mots de passe dans `.env` | `src/common/spark_session.py`|
| Chiffrement au repos | SSE-S3 MinIO, clé `MINIO_KMS_SECRET_KEY` | `docker-compose.yml`, `setup_minio.sh` | 
| Chiffrement en transit | non déployé | - |
| Droit à l'effacement | DELETE + VACUUM sur toutes les tables qui ont un identifiant personnel, quarantaine incluse, avec journal d'audit | `src/jobs/erase_subject.py` |
| Limitation de la conservation | suppression par durée et par table | `src/jobs/apply_retention.py` |
| Détection de fuite | contrôle de tout le lac : colonnes d'identité, identifiants non pseudonymisés, e-mails | `src/jobs/check_privacy.py` | 
| Traçabilité, catalogue | catalogue généré (colonnes, classification, lignée déclarée, taille, dernière opération) | `src/jobs/build_catalog.py` |

## 4. Rôles

| Rôle | Compte | Bronze | Silver | Gold | MLflow | Service PostgreSQL |
| --- | --- | --- | --- | --- | --- | --- |
| Ingénieur données | `LAKE_ENGINEER_USER` | écriture | écriture | écriture | - | propriétaire (export) |
| Analyste | `LAKE_ANALYST_USER` | - | - | lecture | - | - |
| MLOps | `LAKE_MLOPS_USER` | - | - | lecture | écriture | - |
| Grafana / Superset | `grafana_ro` / `superset_ro` | - | - | - | - | lecture seule |

Principe : les identifiants pseudonymisés n'existent qu'en Bronze et Silver ; un analyste ou un gestionnaire n'y a donc jamais accès.

## 5. Droit à l'effacement

1. Calculer le condensé de l'identifiant avec la fonction de pseudonymisation de l'ingestion (même sel). L'identifiant en clair n'est jamais passé au job.
2. Simulation : `erase_subject.py --hashed-id <condensé>` liste, table par table, les lignes concernées.
3. Exécution : `--apply` supprime (DELETE), purge physiquement (VACUUM à 0 heure), recompte, et écrit dans `gold/_governance_audit` l'**empreinte SHA-256 du condensé**, les tables touchées et le nombre de lignes supprimées (preuve d'effacement sans conserver l'identifiant).
4. Arrêter les jobs en flux avant `--apply`.

Ce que l'effacement ne couvre pas : les messages Kafka (ils expirent avec la rétention du topic : à régler), les copies hors lac. Gold et PostgreSQL de service ne contiennent pas d'identifiant.

## 6. Rétention (durées proposées, à valider)

| Table | Durée | Raison |
| --- | --- | --- |
| `bronze/sales_stream` | 90 jours | fenêtre de retraitement ; identifiants pseudonymisés |
| `silver/sales_events` | 180 jours | historique nécessaire à la détection de tendances récentes |
| `silver/_quarantine/sales_events` | 30 jours | lignes brutes rejetées : à corriger vite ou à jeter |
| Gold et modèles | non limitée | aucune donnée personnelle |

Les données du projet datent de 2024 : par défaut, la date de référence est la donnée la plus récente de la table (`--as-of max`). En production : `--as-of today`.

## 7. Catalogue

`build_catalog.py` écrit `data/catalog/CATALOGUE_TABLES.md` : une ligne par table (couche, colonnes, présence d'identifiants pseudonymisés, sources) et le détail des colonnes. La lignée est un dictionnaire du script, tiré du README ; une table absente du dictionnaire est signalée « lignée non déclarée ».

## 8. Limites et risques résiduels

- **Chiffrement en transit non déployé** : MinIO, Kafka et PostgreSQL parlent en clair sur le réseau Docker interne. Pour l'activer : certificats dans MinIO (`/root/.minio/certs`), endpoint `https://` (déjà géré par `spark_session.py`), certificat de l'autorité dans le truststore Java de Spark ; `SASL_SSL` pour Kafka. Non fait : l'environnement est une machine locale unique.
- **Sel stocké en clair dans `.env`** : acceptable en développement ; en production, gestionnaire de secrets (Vault, Docker secrets).
- **Pseudonymisation d'identifiants à faible entropie** : un identifiant court et le sel permettent de recalculer tous les condensés possibles (attaque par énumération). Un HMAC-SHA256 avec une clé secrète est plus solide qu'un SHA-256 salé ; à envisager.
- `admin/admin` (Airflow, Superset) subsiste dans le compose de base.
- Les durées de rétention et la base juridique sont des propositions, pas des décisions validées.