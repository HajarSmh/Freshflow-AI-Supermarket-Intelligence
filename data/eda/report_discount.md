# Complément EDA : remises

## 1. Lignes avec discount == 0
- 16,039 lignes (0.36%) sur 239 séries et 8 produits
- Ventes moyennes : 14.48 (global : 1.00) | activity_flag moyen : 0.01 | part avec rupture : 77.9%
- Catégories les plus concernées : cat 21: 15,918, cat 5: 119, cat 15: 1, cat 24: 1
- Jours les plus concernés : 2024-05-06: 199, 2024-05-05: 198, 2024-05-04: 193

## 2. Ventes relatives à la référence de la série (jours sans remise ni rupture = 1.00)
- Séries avec référence exploitable : 46,928
| tranche      |       n |   rel_moy |   rel_med |   rel_moy_sans_rupture |   part_rupture |
|:-------------|--------:|----------:|----------:|-----------------------:|---------------:|
| <=0.5        |   20264 |     9.025 |     2.655 |                 12.133 |          0.511 |
| 0.5-0.7      |  243897 |     3.397 |     1.765 |                  4.050 |          0.453 |
| 0.7-0.9      | 1111198 |     1.965 |     1.429 |                  2.044 |          0.465 |
| 0.9-0.999    |  677224 |     1.456 |     1.226 |                  1.464 |          0.432 |
| aucune (1.0) | 2170786 |     0.992 |     0.950 |                  1.000 |          0.428 |
- Lecture : rel_moy_sans_rupture compare des jours sans rupture, donc moins biaisé par la censure ; une valeur > 1 pour une tranche indique une hausse des ventes par rapport au niveau habituel de la même série.

## 3. Jour férié (jours sans remise), ventes relatives : normal 0.926, férié 1.124