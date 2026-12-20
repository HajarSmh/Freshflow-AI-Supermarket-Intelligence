"""Métriques de classification déséquilibrée (numpy/pandas) : AUC, précision, rappel, seuil choisi sur la validation."""
import numpy as np
import pandas as pd

BUCKETS = [(0, 2, "J-1 à J-2"), (2, 4, "J-3 à J-4"), (4, 10 ** 6, "J-5 et plus")]


def roc_auc(y, s):
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _curve(y, s):
    """Précision et rappel à chaque seuil distinct (alerte si score >= seuil)."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp, fp, thr = tp[last], fp[last], s[last]
    return tp / (tp + fp), tp / max(y.sum(), 1), thr


def average_precision(y, s):
    """Aire sous la courbe précision-rappel (précision moyenne)."""
    if np.sum(y) == 0:
        return float("nan")
    prec, rec, _ = _curve(y, s)
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def best_f1_threshold(y, s):
    """Seuil qui maximise le F1 (à choisir sur la VALIDATION, puis à figer pour le test)."""
    prec, rec, thr = _curve(y, s)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return float(thr[int(np.argmax(f1))])


def threshold_metrics(y, s, thr):
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    pred = s >= thr
    tp, fp = float(np.sum(pred & (y == 1))), float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if (tp > 0) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "flag_rate": float(pred.mean())}


def evaluate_scores(df: pd.DataFrame, thr: float, score="score") -> pd.DataFrame:
    """Tableau long (subset, metric, value) : ensemble et tranches de jours avant péremption."""
    rows = []
    subsets = [("ALL", np.ones(len(df), dtype=bool))] + \
              [(name, ((df["days_to_expiry"] > lo) & (df["days_to_expiry"] <= hi)).to_numpy()) for lo, hi, name in BUCKETS]
    for name, mask in subsets:
        d = df[mask]
        if d.empty:
            continue
        y, s = d["label"].to_numpy(), d[score].to_numpy()
        m = {"n": float(len(d)), "n_pos": float(y.sum()), "pos_rate": float(y.mean()), "auc_roc": roc_auc(y, s),
             "auc_pr": average_precision(y, s), **threshold_metrics(y, s, thr)}
        rows += [(name, k, v) for k, v in m.items()]
    return pd.DataFrame(rows, columns=["subset", "metric", "value"])


def class_weight(pos_rate: float, cap: float = 25.0) -> float:
    """Poids de la classe positive = (1 - p) / p, plafonné ; la classe négative garde le poids 1."""
    if pos_rate <= 0:
        return 1.0
    return float(min(max((1.0 - pos_rate) / pos_rate, 1.0), cap))
