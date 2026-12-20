"""Rejeu accéléré des ventes (FreshRetailNet-50K) et des capteurs vers Kafka.

Une seule boucle, une seule horloge simulée (1 tick = 1 minute) : ventes et capteurs restent alignés.
  - topic sales.raw   : une ligne par (magasin, produit, HEURE) avec ventes > 0 ; émise à l'heure pile.
  - topic sensors.raw : une mesure par minute et par capteur.
Les identifiants carte fidélité / caissier sont SYNTHÉTIQUES (absents du jeu d'origine) : ils servent à
démontrer la pseudonymisation, qui a lieu dans kafka_to_bronze.py avant toute écriture dans le lac.

Exemples (dans le conteneur Spark) :
  python3 /opt/freshflow/src/ingestion/stream_replay.py --days 1 --stores 20 --speedup 3600
  python3 /opt/freshflow/src/ingestion/stream_replay.py --dry-run --days 1          # sans Kafka
speedup 3600 = 1 heure simulée par seconde réelle ; --speedup 0 = le plus vite possible.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ingestion.sensor_sim import simulate

BASE = Path("/opt/freshflow") if Path("/opt/freshflow").exists() else Path(".")
FIRST_DAY = {"train": "2024-03-28", "eval": "2024-06-26"}
TOPIC_SALES, TOPIC_SENSORS = "sales.raw", "sensors.raw"


class DryRunProducer:
    def __init__(self):
        self.counts, self.sample = {}, {}

    def send(self, topic, key, value):
        self.counts[topic] = self.counts.get(topic, 0) + 1
        self.sample.setdefault(topic, (key, value))

    def flush(self):
        pass


class SalesReplay:
    """Transforme les listes horaires d'une journée en événements de vente d'une heure donnée."""

    def __init__(self, df, seed=11):
        self.rng = np.random.default_rng(seed)
        self.days = {}
        for day, sub in df.groupby("dt"):
            self.days[day] = (sub["store_id"].to_numpy(), sub["product_id"].to_numpy(),
                              sub["discount"].to_numpy(), np.stack(sub["hours_sale"].to_numpy()))

    def events(self, ts):
        day = ts.strftime("%Y-%m-%d")
        if day not in self.days:
            return
        stores, prods, disc, arr = self.days[day]
        idx = np.nonzero(arr[:, ts.hour] > 0)[0]
        n = len(idx)
        cards = self.rng.integers(0, 200_000, n)
        has_card = self.rng.random(n) < 0.6
        cashier = self.rng.integers(0, 8, n)
        for j, i in enumerate(idx):
            yield {
                "event_id": f"{day}T{ts.hour:02d}-{stores[i]}-{prods[i]}",
                "store_id": int(stores[i]), "product_id": int(prods[i]),
                "event_ts": ts.isoformat(), "quantity": round(float(arr[i, ts.hour]), 3),
                "discount": float(disc[i]),
                "loyalty_card_id": f"C{cards[j]:06d}" if has_card[j] else None,
                "cashier_id": f"K{int(stores[i]) % 1000:03d}{cashier[j]}",
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(BASE / "data/raw/freshretailnet"))
    ap.add_argument("--split", choices=["train", "eval"], default="eval")
    ap.add_argument("--start-day", help="YYYY-MM-DD (défaut : premier jour du split)")
    ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--stores", type=int, default=20, help="N plus petits store_id ; 0 = tous")
    ap.add_argument("--sensors-per-store", type=int, default=2)
    ap.add_argument("--speedup", type=float, default=3600)
    ap.add_argument("--bootstrap", default=os.getenv("KAFKA_BOOTSTRAP", "kafka:9092"))
    ap.add_argument("--truth-out", default=str(BASE / "data/ground_truth/sensor_anomalies.csv"))
    ap.add_argument("--no-sales", action="store_true")
    ap.add_argument("--no-sensors", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="n'envoie rien, compte les événements")
    a = ap.parse_args()

    start = pd.Timestamp(a.start_day or FIRST_DAY[a.split])
    end = start + pd.Timedelta(days=a.days)
    filters = [("dt", ">=", start.strftime("%Y-%m-%d")), ("dt", "<", end.strftime("%Y-%m-%d"))]
    df = pq.read_table(Path(a.data_dir) / f"{a.split}.parquet",
                       columns=["store_id", "product_id", "dt", "hours_sale", "discount"], filters=filters).to_pandas()
    if df.empty:
        raise SystemExit(f"Aucune donnée {a.split} entre {start.date()} et {end.date()}")
    stores = sorted(df["store_id"].unique())
    if a.stores:
        stores = stores[: a.stores]
        df = df[df["store_id"].isin(stores)]
    print(f"Rejeu {start.date()} -> {end.date()} | {len(stores)} magasins | {len(df):,} lignes magasin-produit-jour")

    sales = SalesReplay(df)
    sensors, temps, truth = simulate(stores, start, a.days, a.sensors_per_store)
    Path(a.truth_out).parent.mkdir(parents=True, exist_ok=True)
    truth.to_csv(a.truth_out, index=False)
    print(f"{len(sensors)} capteurs | {len(truth)} anomalies injectées -> {a.truth_out}")

    if a.dry_run:
        producer = DryRunProducer()
    else:
        from kafka import KafkaProducer
        producer = KafkaProducer(bootstrap_servers=a.bootstrap, linger_ms=50, batch_size=65536,
                                 compression_type="gzip",
                                 key_serializer=lambda k: k.encode(), value_serializer=lambda v: json.dumps(v).encode())

    tick = 60.0 / a.speedup if a.speedup > 0 else 0.0
    t0, n_sales, n_sens, total = time.monotonic(), 0, 0, a.days * 1440
    for m in range(total):
        ts = start + pd.Timedelta(minutes=m)
        if not a.no_sales and ts.minute == 0:
            for ev in sales.events(ts):
                producer.send(TOPIC_SALES, key=f"{ev['store_id']}-{ev['product_id']}", value=ev)
                n_sales += 1
        if not a.no_sensors:
            iso = ts.isoformat()
            for k, (sid, store) in enumerate(sensors):
                producer.send(TOPIC_SENSORS, key=sid, value={"sensor_id": sid, "store_id": store,
                                                             "event_ts": iso, "temperature_c": round(float(temps[k, m]), 2)})
                n_sens += 1
        if ts.minute == 59:
            print(f"[{ts:%Y-%m-%d %H}h] ventes envoyées {n_sales:,} | mesures {n_sens:,}", flush=True)
        if tick:
            delay = t0 + (m + 1) * tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    producer.flush()
    print(f"Terminé : {n_sales:,} événements de vente, {n_sens:,} mesures en {time.monotonic() - t0:.0f}s")
    if a.dry_run:
        for topic, (k, v) in producer.sample.items():
            print(f"  exemple {topic}: key={k} value={json.dumps(v)}")


if __name__ == "__main__":
    main()
