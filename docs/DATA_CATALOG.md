# Catalogue des données - Phase 2

## 1. FreshRetailNet-50K (socle du projet)
- Source : https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K (licence CC BY 4.0)
- Fichiers : `data/train.parquet`, `data/eval.parquet` -> `data/raw/freshretailnet/`
- Grain : **une ligne = un couple (magasin, produit) pour un jour**, avec les 24 valeurs horaires dans des colonnes liste.
- Étendue (publication) : 898 magasins, 18 villes, ~863 références, 50 000 séries, 3 mois.

| Colonne | Type | Rôle |
| --- | --- | --- |
| city_id, store_id, management_group_id | id | Hiérarchie géographique |
| first/second/third_category_id, product_id | id | Hiérarchie produit (catégorie = segmentation des erreurs) |
| dt | date | Jour |
| sale_amount | float | Ventes du jour, **normalisées** (pas d'unités réelles) - cible du modèle (a) |
| hours_sale | liste 24 | Ventes horaires normalisées |
| stock_hour6_22_cnt | int | Heures de rupture entre 6h et 22h - variable clé de censure |
| hours_stock_status | liste 24 | Statut de rupture par heure |
| discount | float | 1.0 = aucune remise, 0.9 = -10 % |
| holiday_flag, activity_flag | int | Jour férié, activité promotionnelle |
| precpt, avg_temperature, avg_humidity, avg_wind_level | float | Météo du jour |

## 2. USDA FoodKeeper
- Source : data.gov "FSIS - FoodKeeper Data" (CC0), `foodkeeper.json` -> `data/raw/foodkeeper/`
- `python scripts/parse_foodkeeper.py` produit `foodkeeper_products.csv` (durées min/max en jours : réfrigéré, garde-manger, congelé).
- **Attention** : FoodKeeper donne des durées par produit, pas de température numérique par produit. La température cible des chambres froides du simulateur (Phase 3) sera fixée par convention (réfrigéré ~ 0-4 °C) et documentée comme hypothèse.

## 3. Stocks et lots : simulés (plan B du jeu Kaufland)
- Aucun jeu public vérifiable n'a été retrouvé pour Kaufland Case 2020 : stocks, lots, péremptions et prix sont **simulés** par `scripts/generate_lots.py`.
- **Ce qui est réel** : les ventes journalières, les ruptures observées (`stock_hour6_22_cnt`), les remises, la météo (FreshRetailNet-50K) et les durées de conservation (FoodKeeper).
- **Ce qui est simulé** : les commandes, les lots, les dates de péremption, les pertes (invendus), les coûts et les prix unitaires.
- Hypothèses du générateur :
  - Les catégories FreshRetailNet sont anonymisées : un produit FoodKeeper (réfrigéré, 1 à 14 jours) est tiré par `third_category_id`. Le lien produit réel / durée de vie est donc arbitraire.
  - `unités = round(sale_amount x unit_scale)` (défaut 10) : l'échelle des ventes est normalisée dans le jeu.
  - Commande quotidienne = prévision (moyenne 7 jours) bruitée x couverture, avec stock minimum et arrondi au colis. Bruit, biais par série et stock minimum sont les leviers qui produisent des invendus ; ils sont à **calibrer** et à justifier dans le rapport (contexte FAO).
  - Un jour de rupture réelle, on commande juste de quoi vendre ce qui a été vendu. Le rapport de génération mesure la part de jours de rupture où il reste malgré tout du stock simulé.
  - Écoulement FIFO ; ce qui reste au dernier jour de vente est une perte.
- Architecture : l'historique complet (lots, stocks quotidiens) est un fichier batch ; la dernière semaine est rejouée dans PostgreSQL et captée par Debezium (CDC) pour la partie temps réel.

## 4. Jeux optionnels
- FAO Food Loss and Waste (FAOSTAT) : contexte métier, à télécharger à la main (CSV) dans `data/raw/fao/`.
- M5 (Walmart, Kaggle) : validation hors FreshRetailNet, nécessite un compte Kaggle ; à faire en Phase 6.

## 5. Points à corriger / préciser dans le rapport
- Le grain de FreshRetailNet-50K est **journalier avec détail horaire**, pas ~4,85 M d'observations horaires indépendantes (4,85 M ~ 50 000 séries x ~97 jours).
- Les publications indiquent ~863 références ; la fiche en annonce 865 : à vérifier avec `df.product_id.nunique()` (voir le rapport d'EDA).
- `sale_amount` est normalisé : les RMSE sont relatives à cette échelle, le WAPE reste comparable.
- Vérifier avec l'EDA l'étendue de `eval.parquet` par rapport à `train.parquet` avant de fixer le découpage temporel.

## 6. Couche Gold : variables et étiquettes (Phase 5)

**Modèle (a), demande.** Une ligne = (magasin, produit, date d'origine, horizon 1 ou 7). Cible : ventes à origine + horizon.
- Retards relatifs à l'origine (J, J-1, J-6, J-7, J-13), moyennes et écarts-types mobiles sur 7 et 14 jours, part de jours à ventes nulles, heures de rupture à l'origine et moyenne sur 7 jours.
- Variables de la date cible connues d'avance : remise, jour férié, activité promotionnelle, jour de semaine, météo. En production, la remise viendrait du plan de prix et la météo d'une prévision ; ici la météo observée la remplace (hypothèse optimiste).
- Références pour l'évaluation : `baseline_j7` (même jour de la semaine précédente) et `baseline_ma7` (moyenne mobile 7 jours).
- Censure : `sample_weight` = 0 si 8 h de rupture ou plus à la date cible (17,5 % des lignes du jeu réel) ou remise spéciale (discount = 0) ; 0,5 si 3 à 7 h ; 1 sinon. Les seuils sont des constantes de `transformations/features.py`.
- Découpage par date cible : apprentissage 11 avril - 18 juin, validation 19 - 25 juin, test 26 juin - 2 juillet (fichier eval). Les 14 premiers jours ne servent qu'aux retards.

**Modèle (b), invendus.** Une ligne = (lot, jour) tant que le lot a du stock et n'est pas périmé.
- Étiquette : au moins max(1, 5 % de la quantité initiale) unités invendues à la péremption.
- Variables : jours avant péremption, âge du lot, quantité restante et taux de remplissage, demande récente (7 et 14 jours), demande naïve jusqu'à péremption (moyenne 7 jours x jours restants), couverture en jours, invendu attendu naïf, prix, coût, marge, remise du jour.
- La prévision du modèle (a) remplacera la demande naïve en Phase 6. La température de stockage n'est pas encore incluse (historique des capteurs à générer).
- **Limite connue** : pour éviter qu'une étiquette dépende d'un futur postérieur à la période, on ne garde que les lots dont la péremption tombe dans la période de l'instantané. Sur les périodes courtes (validation, test), les instantanés retenus sont donc surtout proches de la péremption : analyser les résultats par `days_to_expiry`.

**Réconciliation Lambda.** `lot_state_reconciliation` compare la quantité restante de chaque lot vue par le CDC (PostgreSQL, Debezium) et par l'historique batch.
