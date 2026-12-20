#!/usr/bin/env python3
"""Génère stocks et lots SIMULÉS (plan B du jeu Kaufland) à partir des ventes réelles FreshRetailNet-50K.

Principe : pour chaque série (magasin, produit) et chaque jour, un réapprovisionnement quotidien crée un lot
dont la date de péremption = date de réception + durée de vie du produit (issue de FoodKeeper). Les ventes
OBSERVÉES consomment les lots en FIFO. Ce qui reste à la péremption est un invendu (write-off).

Hypothèses (toutes paramétrables et à documenter dans le rapport) :
  - FreshRetailNet-50K n'a ni stock, ni péremption, ni prix : tout cela est SIMULÉ ici.
  - Les catégories du jeu sont anonymisées : on tire UN produit FoodKeeper (réfrigéré, 1-14 j) par third_category_id.
  - sale_amount est normalisé : unités = round(sale_amount * unit_scale).
  - Commande = prévision (moyenne des 7 derniers jours, bruitée) x couverture, avec un stock minimum, arrondie
    au colis. Bruit, biais propre à chaque série et stock minimum sont les leviers qui produisent des invendus. La couverture est
    d'autant plus faible que la série a eu de ruptures réelles (cover = 1 + (1 - taux_rupture) * cover_extra).
  - Un jour de rupture réelle (stock_hour6_22_cnt > 0), on commande juste de quoi vendre ce qui a été vendu.
  - Coûts et prix unitaires : tirages fictifs (aucune donnée réelle).

  python scripts/generate_lots.py --stores 20
Sorties dans data/generated/ : dim_store.csv, dim_product.csv, lots.parquet, stock_daily.parquet,
write_offs.parquet, lot_daily.parquet (historique complet), lot_daily_window.parquet (rejeu CDC), generation_report.md
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

COLS = ["city_id", "store_id", "first_category_id", "third_category_id", "product_id", "dt",
        "sale_amount", "stock_hour6_22_cnt"]


def load_sales(raw_dir: Path, n_stores: int) -> pd.DataFrame:
    frames, stores = [], None
    for split in ("train", "eval"):
        p = raw_dir / f"{split}.parquet"
        if not p.exists():
            print(f"[warn] {p} absent : ignoré")
            continue
        if stores is None:
            ids = np.sort(pq.read_table(p, columns=["store_id"]).column("store_id").unique().to_numpy())
            stores = ids[:n_stores] if n_stores else ids
        df = pq.read_table(p, columns=COLS, filters=[("store_id", "in", [int(s) for s in stores])]).to_pandas()
        frames.append(df)
    if not frames:
        raise SystemExit(f"Aucun fichier parquet dans {raw_dir}")
    return pd.concat(frames, ignore_index=True)


def shelf_life_by_category(third_ids, fk_csv: Path, rng):
    """Un produit FoodKeeper (réfrigéré, 1 à 14 jours) tiré par third_category_id."""
    cand = None
    if fk_csv.exists():
        fk = pd.read_csv(fk_csv)
        fk["mid"] = fk[["refrigerate_days_min", "refrigerate_days_max"]].mean(axis=1)
        fk = fk[fk["mid"].between(1, 14)].reset_index(drop=True)
        cand = fk if len(fk) else None
    if cand is None:
        print("[warn] FoodKeeper indisponible : durées de vie par défaut (2-14 j)")
    out = {}
    for t in sorted(third_ids):
        if cand is not None:
            row = cand.iloc[int(rng.integers(len(cand)))]
            out[t] = (int(np.clip(round(row["mid"]), 1, 14)), int(row["ID"]) if "ID" in row else -1, str(row["Name"]))
        else:
            out[t] = (int(rng.choice([2, 3, 4, 5, 7, 10, 14])), -1, "default")
    return out


def simulate(u, so, L, pack, cover, snap_days, min_stock=None, noise=0.0, rng=None):
    D, n = u.shape
    rng = rng or np.random.default_rng(0)
    min_stock = np.zeros(n) if min_stock is None else min_stock
    Lmax = int(L.max())
    W = Lmax + 2
    rem, ar = np.zeros((n, W)), np.arange(n)
    recv, sold, waste = (np.zeros((D, n)) for _ in range(3))
    open_s, close_s, sales_done, waste_day = (np.zeros((D, n)) for _ in range(4))
    snaps = {}
    for d in range(D):
        S = rem.sum(axis=1)
        open_s[d] = S
        f = u[max(0, d - 7):d].mean(axis=0) if d > 0 else u[0].astype(float)
        f = f * np.exp(rng.normal(0, noise, n)) if noise > 0 else f       # erreur de prévision du magasin
        need = np.maximum(0, np.maximum(np.ceil(f * cover), min_stock) - S)
        order = np.ceil(need / pack) * pack
        short = np.maximum(0, u[d] - S - order)
        order = order + np.where(so[d], short, np.ceil(short / pack) * pack)
        order = np.where(so[d], np.maximum(0, u[d] - S), order)   # rupture réelle : on commande juste le vendu
        rem[:, d % W] = order
        recv[d] = order
        need_u = u[d].astype(float).copy()
        for a in range(Lmax, -1, -1):                              # FIFO : lot le plus ancien d'abord
            r = d - a
            if r < 0:
                continue
            take = np.minimum(rem[:, r % W], need_u)
            rem[:, r % W] -= take
            need_u -= take
            sold[r] += take
        sales_done[d] = u[d] - need_u
        r_i = d - L                                                # lots dont aujourd'hui est le dernier jour de vente
        ok = r_i >= 0
        idx = np.where(ok, r_i % W, 0)
        w = np.where(ok, rem[ar, idx], 0.0)
        waste[r_i[ok], ar[ok]] = w[ok]
        waste_day[d] = w
        rem[ar[ok], idx[ok]] = 0.0
        close_s[d] = rem.sum(axis=1)
        if d in snap_days:
            snaps[d] = rem.copy()
    assert np.allclose(sales_done, u), "ventes non couvertes par le stock simulé"
    return dict(recv=recv, sold=sold, waste=waste, open=open_s, close=close_s, sales=sales_done,
                waste_day=waste_day, snaps=snaps, W=W, Lmax=Lmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/freshretailnet")
    ap.add_argument("--foodkeeper", default="data/raw/foodkeeper/foodkeeper_products.csv")
    ap.add_argument("--out", default="data/generated")
    ap.add_argument("--stores", type=int, default=20, help="N plus petits store_id ; 0 = tous")
    ap.add_argument("--unit-scale", type=float, default=10.0, help="unités = round(sale_amount * scale)")
    ap.add_argument("--cover-extra", type=float, default=0.6, help="sur-stock max pour les séries sans rupture")
    ap.add_argument("--forecast-noise", type=float, default=0.35, help="bruit log-normal sur la prévision de commande")
    ap.add_argument("--store-bias", type=float, default=0.30, help="écart-type du biais de commande propre à chaque série")
    ap.add_argument("--min-stock", type=int, default=4, help="stock minimum maximal (unités) tiré entre 0 et cette valeur")
    ap.add_argument("--window-days", type=int, default=7, help="derniers jours détaillés pour le rejeu CDC")
    ap.add_argument("--seed", type=int, default=2024)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_sales(Path(a.raw_dir), a.stores)
    days = sorted(df["dt"].unique())
    D = len(days)
    keys = df[["store_id", "product_id"]].drop_duplicates().sort_values(["store_id", "product_id"]).reset_index(drop=True)
    n = len(keys)
    keys["si"] = np.arange(n)
    df = df.merge(keys, on=["store_id", "product_id"])
    df["di"] = df["dt"].map({d: i for i, d in enumerate(days)})
    u = np.zeros((D, n))
    so = np.zeros((D, n), dtype=bool)
    u[df["di"], df["si"]] = np.round(df["sale_amount"].to_numpy() * a.unit_scale)
    so[df["di"], df["si"]] = df["stock_hour6_22_cnt"].to_numpy() > 0
    attr = df.drop_duplicates("si").sort_values("si")[["store_id", "product_id", "city_id", "first_category_id", "third_category_id"]].reset_index(drop=True)
    print(f"{n:,} séries, {D} jours ({days[0]} -> {days[-1]}), {len(attr.store_id.unique())} magasins")

    life = shelf_life_by_category(attr["third_category_id"].unique(), Path(a.foodkeeper), rng)
    L = attr["third_category_id"].map(lambda t: life[t][0]).to_numpy().astype(int)
    avg_u = np.maximum(1.0, u.mean(axis=0))
    pack = np.maximum(1, np.round(avg_u * rng.uniform(0.3, 1.0, n))).astype(float)
    cover = (1.0 + (1.0 - so.mean(axis=0)) * a.cover_extra) * np.exp(rng.normal(0, a.store_bias, n))
    min_stock = rng.integers(0, a.min_stock + 1, n).astype(float)

    snap_days = set(range(D))                                   # restant par lot pour tous les jours (historique complet)
    res = simulate(u, so, L, pack, cover, snap_days, min_stock, a.forecast_noise, rng)
    recv, sold, waste = res["recv"], res["sold"], res["waste"]

    # ---- lots
    di, si = np.nonzero(recv > 0)                                   # ordre : jour puis série
    lot_id = np.zeros((D, n), dtype=np.int64)
    lot_id[di, si] = np.arange(1, len(di) + 1)
    day_ts = pd.to_datetime(pd.Series(days))
    prod_ids = np.sort(attr["product_id"].unique())
    cost = pd.Series(np.round(np.clip(rng.lognormal(1.2, 0.5, len(prod_ids)), 0.5, 15), 2), index=prod_ids)
    price = (cost * rng.uniform(1.25, 1.7, len(prod_ids))).round(2)
    init, sld, wst = recv[di, si], sold[di, si], waste[di, si]
    rem_end = init - sld - wst
    lots = pd.DataFrame({
        "lot_id": lot_id[di, si], "store_id": attr["store_id"].to_numpy()[si], "product_id": attr["product_id"].to_numpy()[si],
        "received_date": day_ts.iloc[di].dt.date.to_numpy(),
        "expiry_date": (day_ts.iloc[di].reset_index(drop=True) + pd.to_timedelta(pd.Series(L[si]), unit="D")).dt.date.to_numpy(),
        "initial_qty": init.astype(int), "sold_qty": sld.astype(int), "written_off_qty": wst.astype(int),
        "remaining_qty_end": rem_end.astype(int)})
    lots["status"] = np.where(lots["written_off_qty"] > 0, "expired_waste", np.where(lots["remaining_qty_end"] > 0, "open", "sold_out"))
    lots["unit_cost"] = lots["product_id"].map(cost)
    lots["unit_price"] = lots["product_id"].map(price)
    lots.to_parquet(out / "lots.parquet", index=False)

    # ---- write-offs
    wo = lots[lots["written_off_qty"] > 0][["lot_id", "expiry_date", "written_off_qty"]].rename(
        columns={"expiry_date": "written_off_date", "written_off_qty": "qty"})
    wo["reason"] = "expired"
    wo.to_parquet(out / "write_offs.parquet", index=False)

    # ---- stock quotidien par série
    dd, ss = np.meshgrid(np.arange(D), np.arange(n), indexing="ij")
    daily = pd.DataFrame({
        "date": day_ts.iloc[dd.ravel()].dt.date.to_numpy(), "store_id": attr["store_id"].to_numpy()[ss.ravel()],
        "product_id": attr["product_id"].to_numpy()[ss.ravel()],
        "open_stock": res["open"].ravel().astype(int), "ordered_qty": recv.ravel().astype(int),
        "sales_units": res["sales"].ravel().astype(int), "waste_units": res["waste_day"].ravel().astype(int),
        "close_stock": res["close"].ravel().astype(int), "real_stockout": so.ravel()})
    daily.to_parquet(out / "stock_daily.parquet", index=False)

    # ---- restant par lot et par jour : historique complet + fenêtre de rejeu CDC
    rows = []
    for d, rem in sorted(res["snaps"].items()):
        for age in range(res["Lmax"] + 1):
            r = d - age
            if r < 0:
                continue
            m = (lot_id[r] > 0) & (age <= L)
            rows.append(pd.DataFrame({"date": days[d], "lot_id": lot_id[r][m], "remaining_qty": rem[:, r % res["W"]][m].astype(int)}))
    lot_daily = pd.concat(rows, ignore_index=True)
    lot_daily.to_parquet(out / "lot_daily.parquet", index=False)
    first_window_day = days[max(0, D - a.window_days - 1)]
    lot_daily[lot_daily["date"] >= first_window_day].to_parquet(out / "lot_daily_window.parquet", index=False)

    # ---- dimensions
    stores_df = attr.drop_duplicates("store_id")[["store_id", "city_id"]].sort_values("store_id")
    stores_df["store_name"] = "Store " + stores_df["store_id"].astype(str)
    stores_df.to_csv(out / "dim_store.csv", index=False)
    prod = attr.drop_duplicates("product_id").sort_values("product_id").copy()
    prod["shelf_life_days"] = prod["third_category_id"].map(lambda t: life[t][0])
    prod["foodkeeper_name"] = prod["third_category_id"].map(lambda t: life[t][2])
    prod["product_name"] = "Product " + prod["product_id"].astype(str)
    prod["category"] = "cat_" + prod["first_category_id"].astype(str)
    prod["storage_temp_c"] = 4.0
    prod[["product_id", "product_name", "category", "shelf_life_days", "storage_temp_c", "foodkeeper_name",
          "third_category_id"]].to_csv(out / "dim_product.csv", index=False)

    # ---- rapport de qualité
    tot_recv, tot_waste = recv.sum(), waste.sum()
    expired = lots[lots["expiry_date"] <= pd.Timestamp(days[-1]).date()]
    exp_rate = expired["written_off_qty"].sum() / max(1, expired["initial_qty"].sum())
    so_days = so & (u > 0)
    incons = ((res["close"] > 0) & so_days).sum() / max(1, so_days.sum())
    cons = abs(recv.sum() - sold.sum() - waste.sum() - res["close"][-1].sum())
    lines = ["# Rapport de génération des lots", "",
             f"- Séries : {n:,} | jours : {D} ({days[0]} -> {days[-1]}) | lots : {len(lots):,}",
             f"- Unités reçues {tot_recv:,.0f} | vendues {sold.sum():,.0f} | périmées {tot_waste:,.0f} | en stock à la fin {res['close'][-1].sum():,.0f}",
             f"- Taux d'invendus sur les lots arrivés à péremption : {exp_rate:.1%} ({len(expired):,} lots)",
             f"- Part des séries-jours avec au moins un invendu : {(res['waste_day'] > 0).mean():.2%}",
             f"- Jours de rupture réelle avec stock simulé > 0 en fin de journée : {incons:.1%} (cohérence rupture)",
             f"- Conservation des unités (écart) : {cons:.6f}",
             f"- Durée de vie : min {L.min()} j, médiane {int(np.median(L))} j, max {L.max()} j",
             f"- Paramètres : unit_scale={a.unit_scale}, cover_extra={a.cover_extra}, forecast_noise={a.forecast_noise}, "
             f"store_bias={a.store_bias}, min_stock={a.min_stock}, seed={a.seed}"]
    (out / "generation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
