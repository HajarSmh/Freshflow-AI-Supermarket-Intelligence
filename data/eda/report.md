# Analyse exploratoire FreshRetailNet-50K

## 1. Structure
- Lignes (magasin x produit x jour) : 4,500,000
- Magasins : 898 | Produits : 865 | Villes : 18
- Séries (magasin, produit) : 50,000
- Période : 2024-03-28 -> 2024-06-25 (90 jours)
- Colonnes avec valeurs manquantes : aucune
- Fichier eval : 350,000 lignes, 2024-06-26 -> 2024-07-02

## 2. Demande (sale_amount, valeurs normalisées)
- Moyenne 0.999 | médiane 0.700 | p95 2.900 | max 44.900
- Part de ventes nulles : 4.5%
- Concentration : les 10 % de produits les plus vendus font 72.3% du volume (longue traîne)

## 3. Ruptures de stock (censure)
- Lignes avec au moins 1 h de rupture (6h-22h) : 44.3%
- Heures de rupture moyennes (6h-22h) : 3.18 | lignes avec >= 8 h de rupture : 17.5%
- Taux de lignes en rupture par catégorie (top 5) : cat 29: 65.1%, cat 16: 51.4%, cat 12: 50.5%, cat 27: 50.2%, cat 0: 49.5%
- Ventes moyennes selon les heures de rupture : 0 h: 0.975, 1-2 h: 1.409, 3-5 h: 1.322, 6-8 h: 1.103, >8 h: 0.573
  -> à interpréter avec prudence : ventes observées != demande. En rupture, une vente nulle ou faible n'est pas une absence de demande (censure).

## 4. Facteurs explicatifs
- Ventes moyennes par jour : lun 0.943, mar 0.962, mer 0.907, jeu 0.866, ven 0.927, sam 1.178, dim 1.201
- Jour férié vs normal : normal 0.914, férié 1.160
- Ventes selon la remise (1.0 = aucune) : 0.0: 14.475 (n=16,039), 0.31: 3.489 (n=252), 0.33: 1.337 (n=220), 0.35: 2.969 (n=115), 0.37: 1.296 (n=227), 0.38: 3.290 (n=458), 0.39: 2.254 (n=942), 0.4: 2.488 (n=896), 0.41: 4.252 (n=512), 0.42: 1.512 (n=474), 0.43: 1.448 (n=816), 0.44: 1.940 (n=1,400), 0.45: 1.727 (n=936), 0.46: 1.614 (n=735), 0.47: 1.017 (n=2,139), 0.48: 3.511 (n=2,487), 0.49: 2.289 (n=1,020), 0.5: 1.349 (n=16,994), 0.51: 2.688 (n=3,030), 0.52: 2.567 (n=2,602), 0.53: 1.915 (n=4,875), 0.54: 1.386 (n=2,335), 0.55: 1.308 (n=8,062), 0.56: 1.468 (n=13,773), 0.57: 1.881 (n=9,241), 0.58: 1.314 (n=4,199), 0.59: 1.918 (n=5,997), 0.6: 1.293 (n=16,631), 0.61: 1.362 (n=17,595), 0.62: 1.022 (n=28,170), 0.63: 0.987 (n=10,360), 0.64: 1.095 (n=18,038), 0.65: 1.222 (n=9,487), 0.66: 1.114 (n=23,193), 0.67: 1.683 (n=32,928), 0.68: 1.547 (n=26,902), 0.69: 1.226 (n=18,109), 0.7: 1.271 (n=25,754), 0.71: 1.469 (n=38,988), 0.72: 0.962 (n=37,464), 0.73: 0.951 (n=28,396), 0.74: 1.145 (n=41,936), 0.75: 1.326 (n=62,275), 0.76: 1.291 (n=40,959), 0.77: 1.054 (n=27,373), 0.78: 1.018 (n=59,865), 0.79: 1.145 (n=33,550), 0.8: 0.866 (n=84,248), 0.81: 0.940 (n=51,057), 0.82: 0.912 (n=63,411), 0.83: 0.953 (n=79,729), 0.84: 0.922 (n=83,744), 0.85: 1.019 (n=89,281), 0.86: 0.882 (n=93,731), 0.87: 0.835 (n=92,949), 0.88: 1.014 (n=138,737), 0.89: 0.862 (n=77,191), 0.9: 0.931 (n=91,174), 0.91: 0.808 (n=104,444), 0.92: 0.849 (n=80,186), 0.93: 0.924 (n=66,146), 0.94: 0.780 (n=81,705), 0.95: 0.870 (n=61,505), 0.96: 0.885 (n=51,831), 0.97: 0.898 (n=56,295), 0.98: 1.152 (n=73,678), 0.99: 1.736 (n=74,564), 1.0: 0.849 (n=2,205,058)
- Corrélation sale_amount ~ avg_temperature : +0.056
- Corrélation sale_amount ~ precpt : +0.037
- Corrélation sale_amount ~ avg_humidity : +0.043
- Corrélation sale_amount ~ avg_wind_level : -0.008

## 5. Profil horaire
- Lignes analysées : 4,500,000
- Heure de pic des ventes : 9 h | heure de pic des ruptures : 22 h
- Contrôle qualité : sum(hours_sale) == sale_amount sur 100.0% des lignes ; sum(status[6:22]==1) == stock_hour6_22_cnt sur 100.0% (si < 100 %, le code 1 n'est peut-être pas 'rupture' : vérifier la doc)

## 6. Découpage temporel proposé
- Apprentissage : 2024-03-28 -> 2024-06-11
- Validation    : 2024-06-12 -> 2024-06-18 (7 jours)
- Test          : 2024-06-19 -> 2024-06-25 (7 jours)
- Les variables à retard (J-14 au plus) imposent d'écarter les 14 premiers jours des cibles d'apprentissage.