"""Règle de décision « réapprovisionner » : prévision de la demande à J+1 contre le stock disponible (numpy/pandas).

Une décision porte sur une SÉRIE (magasin, produit) à une date d'origine d : on commande Q unités pour couvrir le jour d+1.

    stock utilisable S = unités des lots encore vendables le jour cible (jours avant péremption >= 1)
    quantité commandée Q = max(0, k x prévision - S)          (k = coefficient de couverture, réglé sur la validation)

Gain simulé, mesuré par rapport à « ne rien commander » (le stock S est déjà acheté), pour une demande réelle y :

    ventes sans commande : min(y, S)             ventes avec commande : min(y, S + Q)           ventes ajoutées : e = différence
    gain = prix x e  -  coût x Q  +  carry x coût x (Q - e)

(Q - e) = unités commandées et non vendues le jour cible. `carry` (HYPOTHÈSE, 0 par défaut = prudent) est la part de ces unités
qui se vendra plus tard, valorisée au coût d'achat évité. Avec carry = 0 le problème est celui du vendeur de journaux : une unité
manquante coûte (prix - coût), une unité en trop coûte le coût ; la couverture optimale est le quantile (prix - coût) / prix de la demande.

La demande réelle n'est observée que les jours SANS rupture (sinon elle est censurée) : le réglage et la mesure se font sur ces lignes.
Le stock simulé étant déjà généreux (stock minimum, couverture > 1), cette règle se déclenche rarement : c'est un résultat, pas un défaut.
"""
import numpy as np
import pandas as pd

# coefficients de couverture testés ; 0 = « aucune commande » fait partie des choix
COVERAGE_GRID = (0.0, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)


def order_quantity(forecast, stock, k: float) -> np.ndarray:
    """Q = max(0, k x prévision - stock) ; jamais négatif, jamais de prévision négative."""
    f = np.maximum(np.asarray(forecast, dtype=float), 0.0)
    return np.maximum(0.0, k * f - np.asarray(stock, dtype=float))


def replenish_outcome(df: pd.DataFrame, forecast_col: str, k: float, carry: float = 0.0) -> pd.DataFrame:
    """Résultat simulé d'une commande par ligne : Q, ventes ajoutées, gain, manque et surplus avant / après."""
    s = np.maximum(df["stock_usable"].to_numpy(float), 0.0)
    y = df["y"].to_numpy(float)
    p, c = df["unit_price"].to_numpy(float), df["unit_cost"].to_numpy(float)
    q = order_quantity(df[forecast_col].to_numpy(float), s, k)
    sold_base, sold_new = np.minimum(y, s), np.minimum(y, s + q)
    extra = sold_new - sold_base
    return pd.DataFrame({
        "order_qty": q, "extra_sales": extra, "order_cost": c * q,
        "gain": p * extra - c * q + carry * c * (q - extra),
        "short_before": np.maximum(0.0, y - s), "short_after": np.maximum(0.0, y - s - q),
        "surplus_before": np.maximum(0.0, s - y), "surplus_after": np.maximum(0.0, s + q - y),
        "sales_before": sold_base, "sales_after": sold_new}, index=df.index)


def summarize(df: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Bilan d'une politique sur l'ensemble des lignes de df (les lignes sans commande comptent avec leur stock réel)."""
    n = len(df)
    demand = float(df["y"].sum())
    ordered = out["order_qty"] > 1e-9
    n_orders = int(ordered.sum())
    return {"series_jours": n, "commandes": n_orders, "part_commandee": n_orders / n if n else float("nan"),
            "unites_commandees": float(out["order_qty"].sum()), "cout_commandes": float(out["order_cost"].sum()),
            "gain": float(out["gain"].sum()), "gain_par_commande": float(out.loc[ordered, "gain"].mean()) if n_orders else float("nan"),
            "part_utile": float((out.loc[ordered, "gain"] > 0).mean()) if n_orders else float("nan"),
            "manque_avant": float(out["short_before"].sum()), "manque_apres": float(out["short_after"].sum()),
            "surplus_avant": float(out["surplus_before"].sum()), "surplus_apres": float(out["surplus_after"].sum()),
            "taux_service_avant": float(out["sales_before"].sum() / demand) if demand else float("nan"),
            "taux_service_apres": float(out["sales_after"].sum() / demand) if demand else float("nan"),
            "series_en_manque_avant": int((out["short_before"] > 1e-9).sum()), "series_en_manque_apres": int((out["short_after"] > 1e-9).sum())}


def tune_coverage(df: pd.DataFrame, forecast_col: str, carry: float = 0.0, grid=COVERAGE_GRID) -> dict:
    """Coefficient k au gain simulé maximal. k = 0 (aucune commande, gain nul) est un choix ; à gain égal on garde le plus petit k."""
    best = {"k": 0.0, "gain": 0.0}
    for k in sorted(grid):
        g = float(replenish_outcome(df, forecast_col, k, carry)["gain"].sum())
        if g > best["gain"] + 1e-9:
            best = {"k": float(k), "gain": g}
    return best
