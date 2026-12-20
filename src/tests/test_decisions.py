"""Tests unitaires de la règle « solder » : gain simulé, un seul déclenchement par lot, réglage du seuil, bilan.

  docker compose exec spark-master /opt/spark/bin/spark-submit --master local[2] /opt/freshflow/src/tests/test_decisions.py
"""
import sys

import numpy as np
import pandas as pd

from ml.decision_helpers import (DISCOUNT_LEVELS, apply_combined, apply_policy, best_delta, first_trigger, prepare,
                                 redis_or_none, redistribute_outcome, solder_outcome, summarize, threshold_grid,
                                 tune_redistribution, tune_threshold)

FAILED = []


def check(name, cond):
    print(("OK   " if cond else "ECHEC"), name)
    if not cond:
        FAILED.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) < tol


# ---- gain simulé : valeurs calculées à la main (q = 10, prix 2)
one = pd.DataFrame({"remaining_qty": [10.0], "unsold_at_expiry": [4.0], "unit_price": [2.0]})
o = solder_outcome(one, 0.10, 1.23).iloc[0]       # écoulé sans remise 6 ; avec remise min(10, 7,38) = 7,38
check("ventes avec remise = min(q, (q-W) x m) = 7,38", close(o.sold_new, 7.38))
check("gain = 2 x (0,9 x 7,38 - 6) = 1,284", close(o.gain, 1.284))
check("invendus après remise = q - ventes = 2,62", close(o.w_after, 2.62))
none = pd.DataFrame({"remaining_qty": [10.0], "unsold_at_expiry": [0.0], "unit_price": [2.0]})
o0 = solder_outcome(none, 0.10, 1.23).iloc[0]
check("lot sans invendu : la remise coûte (capacité saturée) = -2", close(o0.gain, -2.0))
over = pd.DataFrame({"remaining_qty": [5.0], "unsold_at_expiry": [9.0], "unit_price": [1.0]})
check("W > q plafonné à q (aucune vente sans action)", close(solder_outcome(over, 0.1, 1.23).iloc[0].w, 5.0))
check("avec m > 1 on n'évite jamais moins d'invendus que sans action",
      bool((solder_outcome(pd.DataFrame({"remaining_qty": [10.0] * 3, "unsold_at_expiry": [0.0, 3.0, 9.0],
                                         "unit_price": [1.0] * 3}), 0.25, 1.43).eval("w - w_after") >= 0).all()))

# ---- un seul déclenchement par lot, au premier jour
snap = prepare(pd.DataFrame({
    "lot_id": [2, 1, 1, 1, 3], "date": ["2024-06-27", "2024-06-27", "2024-06-26", "2024-06-28", "2024-06-26"],
    "days_to_expiry": [1, 2, 3, 1, 2], "remaining_qty": [10.0] * 5, "unsold_at_expiry": [4.0, 0.0, 0.0, 0.0, 0.0],
    "unit_price": [2.0] * 5, "unit_cost": [1.0] * 5, "risk_score": [0.9, 0.8, 0.7, 0.95, 0.1], "pred": [1, 1, 1, 1, 0],
    "label": [1, 0, 0, 0, 0]}))
t = first_trigger(snap, snap["risk_score"] >= 0.7)
check("un lot déclenché plusieurs jours n'est retenu qu'une fois", sorted(t["lot_id"]) == [1, 2])
check("le lot 1 est traité à son premier jour (26 juin)", str(t[t.lot_id == 1]["date"].iloc[0].date()) == "2024-06-26")
check("aucun lot sous le seuil", 3 not in set(t["lot_id"]))

# ---- bilan : les lots non traités gardent leurs invendus réels
tr = apply_policy(snap, snap["risk_score"] >= 0.85, 0.10, 1.23)           # lots 2 (W=4) et 1 (jour 28 : W=0)
s = summarize(snap, tr)
check("3 lots au total, 2 traités", s["lots"] == 3 and s["lots_traites"] == 2)
check("invendus avant = 4 (lot 2 seul)", close(s["invendus_avant"], 4.0))
check("invendus évités = 4 - 2,62 = 1,38 ; après = 2,62", close(s["invendus_apres"], 2.62))
check("part utile = 1/2 (le lot sans invendu fait perdre de l'argent)", close(s["part_utile"], 0.5))
empty = summarize(snap, apply_policy(snap, snap["risk_score"] > 5, 0.1, 1.23))
check("aucune action : gain nul et invendus inchangés", empty["gain"] == 0.0 and close(empty["invendus_apres"], 4.0))

# ---- réglage du seuil : un score qui sépare parfaitement les lots à fort invendu
rng = np.random.default_rng(0)
n = 400
bad = rng.random(n) < 0.2
q = np.full(n, 10.0)
tune = prepare(pd.DataFrame({
    "lot_id": np.arange(n), "date": "2024-06-26", "days_to_expiry": 2, "remaining_qty": q,
    "unsold_at_expiry": np.where(bad, 6.0, 0.0), "unit_price": 1.0, "unit_cost": 0.5,
    "risk_score": np.where(bad, rng.uniform(0.7, 1.0, n), rng.uniform(0.0, 0.5, n)), "pred": bad.astype(int),
    "label": bad.astype(int)}))
grid = threshold_grid(tune["risk_score"], extra=[0.5])
best = tune_threshold(tune, grid)
check("réglage : le seuil retenu laisse de côté les lots sans invendu", best["tau"] >= 0.5 and best["gain"] > 0)
all_lots = apply_policy(tune, np.ones(n, bool), best["delta"], best["mult"])
check("traiter tous les lots rapporte moins que le seuil réglé", summarize(tune, all_lots)["gain"] < best["gain"])
check("remise par défaut reconnue parmi les niveaux", (best["delta"], best["mult"]) in DISCOUNT_LEVELS)
# score sans lien avec les invendus : aucune action ne doit être préférée
noise = tune.assign(risk_score=rng.random(n))
check("score informatif nul : le réglage reste prudent (gain >= 0)", tune_threshold(noise, threshold_grid(noise["risk_score"]))["gain"] >= 0.0)
only_good = tune.assign(unsold_at_expiry=0.0)
check("aucun invendu : aucune action (seuil infini, gain nul)", np.isinf(tune_threshold(only_good, grid)["tau"]))
d, m = best_delta(tune, tune["label"] == 1)
check("meilleure remise sur les lots réellement à risque : gain positif", solder_outcome(first_trigger(tune, tune["label"] == 1), d, m)["gain"].sum() > 0)

# ---- redistribuer : valeurs calculées à la main (q = 10, W = 4, prix 2, coût 1, rho 0,5, manutention 5 % du prix)
rd = pd.DataFrame({"remaining_qty": [10.0], "unsold_at_expiry": [4.0], "unit_price": [2.0], "unit_cost": [1.0]})
r1 = redistribute_outcome(rd, 0.3, 0.5, 0.05).iloc[0]          # x = 3 <= W : 0,5 x 1 x 3 - 0 - 0,05 x 2 x 3 = 1,2
check("redistribuer x <= W : gain = 1,5 - 0,3 = 1,2 ; invendus restants = 1", close(r1.gain, 1.2) and close(r1.w_after, 1.0))
r0 = redistribute_outcome(rd.assign(unsold_at_expiry=0.0), 0.3, 0.5, 0.05).iloc[0]   # 1,5 - 2 x 3 - 0,3 = -4,8
check("lot sans invendu : les unités retirées perdent leur prix de vente (-4,8)", close(r0.gain, -4.8))
check("rho = 0 : redistribuer ne rapporte jamais", redistribute_outcome(rd, 0.3, 0.0, 0.05).iloc[0].gain < 0)

# ---- action combinée : redistribuer (trop tard pour solder) prioritaire, sinon solder, un seul traitement par lot
cb = prepare(pd.DataFrame({
    "lot_id": [1, 2, 3, 3], "date": ["2024-06-26", "2024-06-26", "2024-06-26", "2024-06-27"], "days_to_expiry": [1, 3, 3, 1],
    "remaining_qty": [10.0] * 4, "unsold_at_expiry": [4.0, 4.0, 4.0, 4.0], "unit_price": [2.0] * 4, "unit_cost": [1.0] * 4,
    "risk_score": [0.9, 0.9, 0.9, 0.9], "pred": [1] * 4, "label": [1] * 4}))
sol = {"tau": 0.5, "delta": 0.10, "mult": 1.23}
tc = apply_combined(cb, sol, {"d_max": 1, "tau": 0.8, "share": 0.3}, 0.5, 0.05).set_index("lot_id")
check("J-1 : redistribuer ; J-3 : solder", tc.loc[1, "action"] == "redistribuer" and tc.loc[2, "action"] == "solder")
check("lot soldé à J-3 : pas de seconde action à J-1", len(tc) == 3 and tc.loc[3, "action"] == "solder")
check("solder seul (redis = None) : aucune redistribution", (apply_combined(cb, sol, None, 0.5, 0.05)["action"] == "solder").all())
check("bilan : comptage des lots redistribués", summarize(cb, apply_combined(cb, sol, {"d_max": 1, "tau": 0.8, "share": 0.3}, 0.5, 0.05))["lots_redistribues"] == 1)

# ---- réglage de la redistribution : utile quand rho est élevé, abandonnée quand rho = 0
g2 = threshold_grid(tune["risk_score"], extra=[0.5])
sol2 = tune_threshold(tune, g2)
hi = tune_redistribution(tune.assign(days_to_expiry=1.0), sol2, g2, rho=1.0, kappa_rel=0.0)
lo = tune_redistribution(tune.assign(days_to_expiry=1.0), sol2, g2, rho=0.0, kappa_rel=0.05)
check("rho élevé : la redistribution améliore le gain", hi["d_max"] >= 1 and hi["gain"] > hi["gain_solder_seul"])
few = tune_redistribution(tune.assign(days_to_expiry=1.0), sol2, g2, rho=1.0, kappa_rel=0.0, min_lots=10 ** 6)
check("garde-fou : trop peu de lots redistribués -> réglage non retenu", few["d_max"] == 0)
check("rho nul : aucune redistribution retenue", lo["d_max"] == 0 and redis_or_none(lo) is None)

print(f"\n{len(FAILED)} échec(s)")
sys.exit(1 if FAILED else 0)
