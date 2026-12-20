"""Simulateur de capteurs de température de chambres froides, avec anomalies injectées.

Un capteur = une mesure par minute. Le signal normal est : consigne ~3 °C + cycle journalier
+ bruit + ouvertures de porte (pics qui retombent en quelques minutes). Trois types d'anomalies
sont injectés et enregistrés comme VÉRITÉ TERRAIN (jamais envoyée avec les mesures) :
  - drift   : dérive progressive (compresseur qui s'use), +4 à +7 °C en 1h30-3h
  - failure : panne franche, +6 à +10 °C en quelques minutes pendant 45-120 min
  - stuck   : capteur bloqué sur une valeur constante pendant 1-3 h (difficile pour un z-score)
"""
import numpy as np
import pandas as pd


def simulate(store_ids, start, days, sensors_per_store=2, seed=7, anomalies_per_sensor_day=0.25):
    """Retourne (sensors, temps, truth).

    sensors : liste de (sensor_id, store_id)
    temps   : ndarray (n_capteurs, days*1440) des températures (°C), 1 colonne = 1 minute depuis `start`
    truth   : DataFrame [sensor_id, store_id, start_ts, end_ts, kind]
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start)
    minutes = int(days * 1440)
    t = np.arange(minutes)
    in_hours = ((t % 1440) >= 480) & ((t % 1440) < 1200)   # ouverture 8h-20h
    kernel = np.exp(-np.arange(20) / 5)

    sensors, series, truth = [], [], []
    for store in store_ids:
        for j in range(sensors_per_store):
            sid = f"S{int(store):04d}-F{j + 1}"
            x = (3.0 + rng.normal(0, 0.3)
                 + 0.4 * np.sin(2 * np.pi * t / 1440 + rng.uniform(0, 2 * np.pi))
                 + rng.normal(0, 0.25, minutes))
            for m in np.nonzero(in_hours & (rng.random(minutes) < 0.01))[0]:   # ~0,6 ouverture/heure
                end = min(minutes, m + 20)
                x[m:end] += rng.uniform(1.0, 2.5) * kernel[: end - m]

            busy = []   # (début, fin) déjà occupés, avec marge de 60 min
            for _ in range(rng.poisson(anomalies_per_sensor_day * days)):
                kind = str(rng.choice(["drift", "failure", "stuck"], p=[0.4, 0.4, 0.2]))
                dur = int({"drift": rng.integers(90, 181), "failure": rng.integers(45, 121),
                           "stuck": rng.integers(60, 181)}[kind])
                if minutes - dur - 61 <= 60:
                    continue
                s = int(rng.integers(60, minutes - dur - 1))
                if any(s < e + 60 and s + dur > b - 60 for b, e in busy):
                    continue
                busy.append((s, s + dur))
                if kind == "drift":
                    x[s:s + dur] += np.linspace(0, rng.uniform(4, 7), dur)
                elif kind == "failure":
                    x[s:s + dur] += np.minimum(1, np.arange(dur) / 5) * rng.uniform(6, 10)
                else:
                    x[s:s + dur] = x[s]
                truth.append({"sensor_id": sid, "store_id": int(store),
                              "start_ts": start + pd.Timedelta(minutes=s),
                              "end_ts": start + pd.Timedelta(minutes=s + dur), "kind": kind})
            sensors.append((sid, int(store)))
            series.append(x)

    truth_df = pd.DataFrame(truth, columns=["sensor_id", "store_id", "start_ts", "end_ts", "kind"])
    return sensors, np.vstack(series), truth_df.sort_values("start_ts").reset_index(drop=True)
