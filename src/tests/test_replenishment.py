"""Tests unitaires de la règle « réapprovisionner » : quantité commandée, gain simulé, bilan, réglage du coefficient de couverture.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_replenishment.py
"""
import sys

import numpy as np
import pandas as pd

from ml.replenish_helpers import COVERAGE_GRID, order_quantity, replenish_outcome, summarize, tune_coverage

FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


def frame(stock, y, fc, price=2.0, cost=1.0):
    n = len(stock)
    return pd.DataFrame({"stock_usable": stock, "y": y, "pred": fc, "unit_price": [price] * n, "unit_cost": [cost] * n})


# ---- quantité commandée
check("Q = max(0, k x prévision - stock) = 4 x 1,25 - 2 = 3", close(order_quantity([4.0], [2.0], 1.25)[0], 3.0))
check("stock >= prévision : aucune commande", order_quantity([4.0], [6.0], 1.0)[0] == 0.0)
check("prévision négative traitée comme 0", order_quantity([-3.0], [0.0], 1.0)[0] == 0.0)
check("k = 0 : jamais de commande", (order_quantity([5.0, 9.0], [0.0, 1.0], 0.0) == 0.0).all())

# ---- gain calculé à la main (prix 2, coût 1)
d = frame([2.0], [5.0], [4.0])
o = replenish_outcome(d, "pred", 1.0).iloc[0]            # Q = 2 ; ventes 2 -> 4 ; e = 2
check("commande Q = 2, ventes ajoutées = 2", close(o.order_qty, 2.0) and close(o.extra_sales, 2.0))
check("gain = 2 x 2 - 1 x 2 = 2", close(o.gain, 2.0))
check("manque 3 -> 1", close(o.short_before, 3.0) and close(o.short_after, 1.0))
check("aucun surplus quand la demande dépasse le stock", close(o.surplus_before, 0.0) and close(o.surplus_after, 0.0))

d2 = frame([2.0], [1.0], [4.0])                           # demande plus faible que le stock : la commande est perdue
o2 = replenish_outcome(d2, "pred", 1.0).iloc[0]
check("demande < stock : aucune vente ajoutée, gain = -coût x Q = -2", close(o2.extra_sales, 0.0) and close(o2.gain, -2.0))
check("surplus après = S + Q - y = 3", close(o2.surplus_after, 3.0) and close(o2.surplus_before, 1.0))
check("carry = 1 : les unités commandées se vendent plus tard, gain 0",
      close(replenish_outcome(d2, "pred", 1.0, carry=1.0).iloc[0].gain, 0.0))
check("carry n'a aucun effet quand tout est vendu le jour cible",
      close(replenish_outcome(d, "pred", 1.0, carry=1.0).iloc[0].gain, 2.0))

d3 = frame([2.0], [3.0], [10.0])                          # forte surprévision : on commande 8, la demande n'en réclame qu'1
o3 = replenish_outcome(d3, "pred", 1.0).iloc[0]
check("commande plafonnée par la demande : ventes ajoutées = y - S = 1, gain = 2 - 8 = -6", close(o3.extra_sales, 1.0) and close(o3.gain, -6.0))
check("on ne vend jamais plus que la demande", (o3.sales_after <= 3.0 + 1e-12))

# ---- bilan
df = frame([2.0, 6.0, 0.0], [5.0, 4.0, 3.0], [4.0, 4.0, 3.0])
out = replenish_outcome(df, "pred", 1.0)                  # séries : (S2,y5) commande 2 | (S6,y4) rien | (S0,y3) commande 3
s = summarize(df, out)
check("3 séries-jours, 2 commandes", s["series_jours"] == 3 and s["commandes"] == 2)
check("unités commandées = 5", close(s["unites_commandees"], 5.0))
check("gain = 2 (série 1) + (2 x 3 - 3) (série 3) = 5", close(s["gain"], 5.0))
check("taux de service avant = (2 + 4 + 0) / 12 = 0,5 ; après = (4 + 4 + 3) / 12", close(s["taux_service_avant"], 0.5) and close(s["taux_service_apres"], 11 / 12))
check("séries en manque : 2 avant, 1 après (la série 1 garde 1 unité de manque)", s["series_en_manque_avant"] == 2 and s["series_en_manque_apres"] == 1)
none = summarize(df, replenish_outcome(df, "pred", 0.0))
check("k = 0 : gain nul, aucune commande, taux de service inchangé",
      none["gain"] == 0.0 and none["commandes"] == 0 and close(none["taux_service_avant"], none["taux_service_apres"]) and np.isnan(none["gain_par_commande"]))
check("le manque n'augmente jamais avec une commande", s["manque_apres"] <= s["manque_avant"] + 1e-12)

# ---- réglage de k
rng = np.random.default_rng(1)
n = 4000
truth = rng.gamma(4.0, 0.5, n)                            # demande moyenne 2
fc = truth * rng.lognormal(0.0, 0.25, n)                  # prévision bruitée, sans biais
base = frame(np.zeros(n), truth, fc)
mid = tune_coverage(base, "pred")
check("stock nul, marge symétrique (prix 2, coût 1) : k proche de 1", 0.75 <= mid["k"] <= 1.25 and mid["gain"] > 0)
rich = tune_coverage(base.assign(unit_price=10.0), "pred")
check("marge très forte : on couvre davantage (k plus grand)", rich["k"] > mid["k"])
poor = tune_coverage(base.assign(unit_price=1.05), "pred")
check("marge très faible : on couvre moins (k plus petit)", poor["k"] < mid["k"])
full = tune_coverage(base.assign(stock_usable=np.full(n, 50.0)), "pred")
check("stock toujours très supérieur à la demande : aucune commande (k = 0, gain nul)", full["k"] == 0.0 and full["gain"] == 0.0)
check("k = 0 fait partie de la grille", 0.0 in COVERAGE_GRID)
oracle = replenish_outcome(base.assign(pred=truth), "pred", 1.0)
check("prévision parfaite : aucun manque après commande", close(oracle["short_after"].sum(), 0.0))
bruit = replenish_outcome(base, "pred", mid["k"])
check("prévision bruitée : gain inférieur ou égal à la prévision parfaite", bruit["gain"].sum() <= oracle["gain"].sum() + 1e-9)
check("k réglé : gain >= gain à k = 1 (le réglage ne peut pas faire pire que le point de départ)",
      mid["gain"] >= replenish_outcome(base, "pred", 1.0)["gain"].sum() - 1e-9)

print(f"\n{len(FAILED)} échec(s)")
sys.exit(1 if FAILED else 0)
