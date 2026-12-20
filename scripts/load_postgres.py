#!/usr/bin/env python3
"""Charge les dimensions et rejoue la vie des lots dans PostgreSQL (source du CDC Debezium).

  pip install psycopg2-binary
  python scripts/load_postgres.py --init      # tables, dimensions (à faire AVANT d'enregistrer Debezium)
  python scripts/load_postgres.py --replay    # rejeu accéléré : réceptions, restants, péremptions, snapshots

Chaque jour simulé produit, côté base : INSERT des lots reçus (matin), UPDATE des quantités restantes,
INSERT des pertes (write_off) et des snapshots de stock (soir). Debezium capte tout cela vers Kafka (cdc.retail.*).
Connexion par défaut : localhost:5433 (port exposé par docker-compose).
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values

DDL = """
CREATE SCHEMA IF NOT EXISTS retail;
CREATE TABLE IF NOT EXISTS retail.write_off (
    write_off_id     BIGSERIAL PRIMARY KEY,
    lot_id           BIGINT NOT NULL REFERENCES retail.lot(lot_id),
    written_off_date DATE NOT NULL,
    qty              INT NOT NULL,
    reason           TEXT DEFAULT 'expired'
);
"""


def init(conn, gen: Path) -> None:
    with conn.cursor() as cur:
        cur.execute(DDL)
        cur.execute("TRUNCATE retail.write_off, retail.stock_snapshot, retail.lot, retail.dim_product, "
                    "retail.dim_store RESTART IDENTITY CASCADE")
        st = pd.read_csv(gen / "dim_store.csv")
        execute_values(cur, "INSERT INTO retail.dim_store (store_id, city_id, store_name) VALUES %s",
                       st[["store_id", "city_id", "store_name"]].astype(object).values.tolist())
        pr = pd.read_csv(gen / "dim_product.csv")
        execute_values(cur, "INSERT INTO retail.dim_product (product_id, product_name, category, shelf_life_days, storage_temp_c) VALUES %s",
                       pr[["product_id", "product_name", "category", "shelf_life_days", "storage_temp_c"]].astype(object).values.tolist())
    conn.commit()
    print(f"init OK : {len(st)} magasins, {len(pr)} produits")


def insert_lots(cur, df: pd.DataFrame, remaining) -> None:
    rows = [(int(r.lot_id), int(r.product_id), int(r.store_id), str(r.received_date), str(r.expiry_date),
             int(r.initial_qty), int(rem), float(r.unit_cost), float(r.unit_price))
            for r, rem in zip(df.itertuples(), remaining)]
    execute_values(cur, "INSERT INTO retail.lot (lot_id, product_id, store_id, received_date, expiry_date, "
                        "initial_qty, remaining_qty, unit_cost, unit_price) VALUES %s", rows)


def replay(conn, gen: Path, speedup: float) -> None:
    lots = pd.read_parquet(gen / "lots.parquet")
    for c in ("received_date", "expiry_date"):
        lots[c] = lots[c].astype(str)
    ld = pd.read_parquet(gen / "lot_daily_window.parquet")
    daily = pd.read_parquet(gen / "stock_daily.parquet")
    daily["date"] = daily["date"].astype(str)
    wo = pd.read_parquet(gen / "write_offs.parquet")
    wo["written_off_date"] = wo["written_off_date"].astype(str)

    days = sorted(ld["date"].unique())
    state0 = ld[(ld["date"] == days[0]) & (ld["remaining_qty"] > 0)]
    current = dict(zip(state0["lot_id"], state0["remaining_qty"]))
    carry = lots[lots["lot_id"].isin(current)]
    with conn.cursor() as cur:
        insert_lots(cur, carry, [current[i] for i in carry["lot_id"]])
    conn.commit()
    print(f"état initial ({days[0]}) : {len(carry):,} lots en stock")

    half = 86400 / speedup / 2 if speedup > 0 else 0
    for day in days[1:]:
        with conn.cursor() as cur:
            new = lots[lots["received_date"] == day]
            insert_lots(cur, new, new["initial_qty"])
            current.update(zip(new["lot_id"], new["initial_qty"]))
        conn.commit()
        time.sleep(half)
        with conn.cursor() as cur:
            today = ld[ld["date"] == day]
            changed = [(int(i), int(q)) for i, q in zip(today["lot_id"], today["remaining_qty"])
                       if i in current and current[i] != q]   # lots absents de la base (déjà soldés) ignorés
            if changed:
                execute_values(cur, "UPDATE retail.lot AS l SET remaining_qty = v.q, updated_at = now() "
                                    "FROM (VALUES %s) AS v(id, q) WHERE l.lot_id = v.id", changed,
                               template="(%s::bigint, %s::int)")
                current.update(changed)
            w = wo[wo["written_off_date"] == day]
            if len(w):
                execute_values(cur, "INSERT INTO retail.write_off (lot_id, written_off_date, qty, reason) VALUES %s",
                               [(int(r.lot_id), r.written_off_date, int(r.qty), r.reason) for r in w.itertuples()])
            s = daily[daily["date"] == day]
            execute_values(cur, "INSERT INTO retail.stock_snapshot (snapshot_date, product_id, store_id, stock_qty) VALUES %s",
                           [(r.date, int(r.product_id), int(r.store_id), int(r.close_stock)) for r in s.itertuples()])
        conn.commit()
        print(f"[{day}] lots reçus {len(new):,} | mises à jour {len(changed):,} | pertes {len(w):,} | snapshots {len(s):,}", flush=True)
        time.sleep(half)
    with conn.cursor() as cur:
        cur.execute("SELECT setval(pg_get_serial_sequence('retail.lot','lot_id'), (SELECT max(lot_id) FROM retail.lot))")
    conn.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--speedup", type=float, default=3600, help="3600 = 1 jour en 24 s ; 0 = sans pause")
    ap.add_argument("--gen-dir", default="data/generated")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=5433)
    ap.add_argument("--db", default="freshflow")
    ap.add_argument("--user", default="freshflow")
    ap.add_argument("--password", default="freshflow")
    a = ap.parse_args()
    if not (a.init or a.replay):
        ap.error("choisir --init et/ou --replay")
    conn = psycopg2.connect(host=a.host, port=a.port, dbname=a.db, user=a.user, password=a.password)
    gen = Path(a.gen_dir)
    if a.init:
        init(conn, gen)
    if a.replay:
        replay(conn, gen, a.speedup)
    with conn.cursor() as cur:
        for t in ("dim_store", "dim_product", "lot", "write_off", "stock_snapshot"):
            cur.execute(f"SELECT count(*) FROM retail.{t}")
            print(f"  retail.{t:15s}: {cur.fetchone()[0]:,}")
    conn.close()


if __name__ == "__main__":
    main()
