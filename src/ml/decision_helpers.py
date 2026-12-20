"""Règle de décision « solder » : simulation du gain, politiques comparées, réglage du seuil sur la validation (numpy/pandas).

Une décision porte sur un LOT : le lot est soldé au premier jour où la règle se déclenche (jamais deux fois). Le gain est
mesuré sur les ventes restantes du lot (le coût d'achat est déjà engagé), par rapport à « ne rien faire » :

    sans action : ventes restantes  = q - W                      (q = quantité restante à la décision, W = invendus finaux)
    avec remise : ventes restantes  = min(q, (q - W) * m)        (m = multiplicateur de ventes de la remise)
    gain        = prix * ((1 - remise) * ventes_avec - ventes_sans)

Redistribuer (don à une association ou transfert vers un autre magasin) : une part `share` des unités quitte le lot. Elle est
valorisée à `rho` x coût d'achat par unité (hypothèse), diminuée d'un coût de manutention `kappa_rel` x prix par unité ; les unités
retirées qui se seraient vendues font perdre leur prix de vente. Retirer x unités quand W sont réellement invendues :

    gain = rho x coût x x  -  prix x max(0, x - W)  -  kappa_rel x prix x x       (x = share x q)

Les multiplicateurs viennent de l'exploration (ventes médianes rapportées au niveau habituel de la série, jours sans
rupture). Ce sont des effets OBSERVÉS, non causaux : le gain est une estimation par simulation, pas une mesure.
"""
import numpy as np
import pandas as pd

# (remise, multiplicateur des ventes) : <= 10 % : 1,23 | 10-30 % : 1,43 | 30-50 % : 1,77 | >= 50 % : 2,66
DISCOUNT_LEVELS = [(0.10, 1.23), (0.25, 1.43), (0.40, 1.77), (0.50, 2.66)]


def prepare(snap: pd.DataFrame) -> pd.DataFrame:
    """Trie par lot puis par date : le premier jour de déclenchement d'un lot est alors la première ligne retenue."""
    d = snap.copy()
    d["date"] = pd.to_datetime(d["date"])
    return d.sort_values(["lot_id", "date"], kind="mergesort").reset_index(drop=True)


def first_trigger(snap: pd.DataFrame, mask) -> pd.DataFrame:
    """Une ligne par lot : le premier instantané où la règle se déclenche (snap doit être trié par prepare)."""
    return snap[np.asarray(mask, dtype=bool)].drop_duplicates("lot_id", keep="first")


def solder_outcome(df: pd.DataFrame, delta: float, mult: float) -> pd.DataFrame:
    q = df["remaining_qty"].to_numpy(float)
    w = np.clip(df["unsold_at_expiry"].to_numpy(float), 0.0, q)
    p = df["unit_price"].to_numpy(float)
    sold_base = q - w
    sold_new = np.minimum(q, sold_base * mult)
    return pd.DataFrame({"w": w, "w_after": q - sold_new, "sold_new": sold_new,
                         "gain": p * ((1.0 - delta) * sold_new - sold_base),
                         "given": delta * p * sold_new}, index=df.index)


def apply_policy(snap: pd.DataFrame, mask, delta: float, mult: float) -> pd.DataFrame:
    t = first_trigger(snap, mask)
    return pd.concat([t, solder_outcome(t, delta, mult)], axis=1).assign(action="solder", discount=delta, transfer_share=0.0)


def redistribute_outcome(df: pd.DataFrame, share: float, rho: float, kappa_rel: float) -> pd.DataFrame:
    q = df["remaining_qty"].to_numpy(float)
    w = np.clip(df["unsold_at_expiry"].to_numpy(float), 0.0, q)
    p, c = df["unit_price"].to_numpy(float), df["unit_cost"].to_numpy(float)
    x = share * q
    return pd.DataFrame({"w": w, "w_after": np.maximum(0.0, w - x), "sold_new": np.nan,
                         "gain": rho * c * x - p * np.maximum(0.0, x - w) - kappa_rel * p * x,
                         "given": 0.0}, index=df.index)


def apply_combined(snap: pd.DataFrame, solder: dict, redis, rho: float, kappa_rel: float) -> pd.DataFrame:
    """Une action par lot, au premier jour où une règle se déclenche. Redistribuer (priorité) : jours avant péremption <= d_max
    et score >= tau_r, c'est-à-dire trop tard pour solder. Sinon solder : score >= seuil de solde. redis = None : solder seul."""
    n = len(snap)
    is_r = np.zeros(n, bool)
    if redis is not None:
        is_r = ((snap["days_to_expiry"] <= redis["d_max"]) & (snap["risk_score"] >= redis["tau"])).to_numpy()
    is_s = ((snap["risk_score"] >= solder["tau"]).to_numpy()) & ~is_r
    t = first_trigger(snap, is_r | is_s)
    r = is_r[t.index.to_numpy()]
    so = solder_outcome(t, solder["delta"], solder["mult"])
    ro = redistribute_outcome(t, redis["share"] if redis else 0.0, rho, kappa_rel)
    out = so.copy()
    out[r] = ro[r]
    return pd.concat([t, out], axis=1).assign(
        action=np.where(r, "redistribuer", "solder"), discount=np.where(r, 0.0, solder["delta"]),
        transfer_share=np.where(r, redis["share"] if redis else 0.0, 0.0))


def summarize(snap: pd.DataFrame, treated: pd.DataFrame) -> dict:
    """Bilan d'une politique sur l'ensemble des lots de snap (les lots non traités comptent avec leurs invendus réels)."""
    lots = snap.groupby("lot_id").agg(w=("unsold_at_expiry", "max"), c=("unit_cost", "first"))
    n, before_u, before_c = len(lots), float(lots["w"].sum()), float((lots["w"] * lots["c"]).sum())
    if len(treated):
        avoided = treated["w"] - treated["w_after"]
        avoided_u, avoided_c = float(avoided.sum()), float((avoided * treated["unit_cost"]).sum())
        gain, given, useful = float(treated["gain"].sum()), float(treated["given"].sum()), float((treated["gain"] > 0).mean())
    else:
        avoided_u = avoided_c = gain = given = 0.0
        useful = float("nan")
    n_r = int((treated["action"] == "redistribuer").sum()) if "action" in treated else 0
    return {"lots": n, "lots_traites": int(len(treated)), "lots_redistribues": n_r, "part_traitee": len(treated) / n if n else float("nan"),
            "part_utile": useful, "gain": gain, "gain_par_lot": gain / n if n else float("nan"),
            "invendus_avant": before_u, "invendus_apres": before_u - avoided_u,
            "cout_perte_avant": before_c, "cout_perte_apres": before_c - avoided_c, "remise_accordee": given}


def best_delta(snap: pd.DataFrame, mask, levels=DISCOUNT_LEVELS):
    """(remise, multiplicateur) au gain maximal pour un déclencheur donné (peut rester négatif)."""
    t = first_trigger(snap, mask)
    if t.empty:
        return levels[0]
    gains = [solder_outcome(t, d, m)["gain"].sum() for d, m in levels]
    return levels[int(np.argmax(gains))]


def threshold_grid(scores, extra=(), n=25, lo=0.5, hi=0.99) -> np.ndarray:
    s = np.asarray(scores, dtype=float)
    return np.unique(np.r_[np.quantile(s, np.linspace(lo, hi, n)), np.asarray(extra, dtype=float)])


def tune_threshold(snap: pd.DataFrame, grid, levels=DISCOUNT_LEVELS, score="risk_score") -> dict:
    """Seuil de score et remise qui maximisent le gain simulé. « Aucune action » (gain nul) fait partie des choix : si
    aucun réglage ne gagne, tau = +inf. À gain égal, on garde le seuil le plus haut (moins d'actions)."""
    best = {"gain": 0.0, "tau": float("inf"), "delta": levels[0][0], "mult": levels[0][1]}
    for delta, mult in levels:
        for tau in sorted(grid, reverse=True):
            t = first_trigger(snap, snap[score] >= tau)
            if t.empty:
                continue
            g = float(solder_outcome(t, delta, mult)["gain"].sum())
            if g > best["gain"] + 1e-9:
                best = {"gain": g, "tau": float(tau), "delta": delta, "mult": mult}
    return best


def tune_redistribution(snap: pd.DataFrame, solder: dict, grid, rho: float, kappa_rel: float,
                        days=(1, 2), shares=(0.1, 0.2, 0.3, 0.5), min_lots=10) -> dict:
    """Réglage de (d_max, seuil, part) maximisant le gain total, le solde étant déjà réglé. Référence : solder seul ; si
    redistribuer n'améliore rien, d_max = 0 (aucune redistribution). Un réglage qui ne redistribue que quelques lots
    (< min_lots) n'est pas retenu : le gain d'un seuil extrême sur quelques lots ne se généralise pas."""
    base = float(apply_combined(snap, solder, None, rho, kappa_rel)["gain"].sum())
    best = {"gain": base, "d_max": 0, "tau": float("inf"), "share": 0.0, "gain_solder_seul": base}
    for d_max in days:
        for tau in sorted(grid, reverse=True):
            for share in shares:
                t = apply_combined(snap, solder, {"d_max": d_max, "tau": tau, "share": share}, rho, kappa_rel)
                g = float(t["gain"].sum())
                if g > best["gain"] + 1e-9 and int((t["action"] == "redistribuer").sum()) >= min_lots:
                    best.update(gain=g, d_max=d_max, tau=float(tau), share=share)
    return best


def redis_or_none(red: dict):
    return None if red["d_max"] == 0 else {"d_max": red["d_max"], "tau": red["tau"], "share": red["share"]}
