"""Couche Gold : cube analytique, variables d'apprentissage et étiquettes.

Règle d'or anti-fuite : toute variable d'une ligne n'utilise que l'information disponible à la date d'ORIGINE
(date de la prédiction). Seules les variables "connues d'avance" de la date cible (remise, jour férié, activité
promotionnelle, calendrier, météo) sont lues à la date cible : en production la remise vient du plan de prix et
la météo d'une prévision (ici la valeur observée la remplace : hypothèse optimiste, à signaler).
"""
from pyspark.sql import DataFrame, Window, functions as F

from transformations.splits import split_end, split_of

SERIES = ["store_id", "product_id"]
HORIZONS = [1, 7]
LAGS = [0, 1, 6, 7, 13]                  # relatifs à l'ORIGINE : J, J-1, J-6, J-7, J-13

# Censure : une vente observée un jour de rupture longue n'est pas la demande (cf. EDA : >= 8 h de rupture).
HEAVY_STOCKOUT_HOURS = 8                  # poids 0 (exclu de l'apprentissage)
MEDIUM_STOCKOUT_HOURS = 3                 # poids réduit
MEDIUM_WEIGHT = 0.5

WASTE_RATIO = 0.05                        # un lot est "à risque" s'il reste >= max(1, 5 % de sa quantité) à péremption


def _epoch_day(col):
    return F.datediff(col, F.lit("1970-01-01").cast("date"))


# ----------------------------------------------------------------------------------------- cube
def build_sales_cube(sales: DataFrame) -> DataFrame:
    """Grain (magasin, produit, jour) enrichi des attributs de calendrier ; base de tous les agrégats."""
    return (sales.select("store_id", "product_id", "city_id", "first_category_id", "second_category_id",
                         "third_category_id", "dt", "sale_amount", "stock_hour6_22_cnt", "has_stockout", "discount",
                         "is_discount_special", "holiday_flag", "activity_flag", "precpt", "avg_temperature",
                         "avg_humidity", "avg_wind_level")
            .withColumn("dow", F.dayofweek("dt"))                       # 1 = dimanche ... 7 = samedi
            .withColumn("is_weekend", F.dayofweek("dt").isin(1, 7))
            .withColumn("month", F.month("dt"))
            .withColumn("week", F.weekofyear("dt")))


def build_cube_agg(cube: DataFrame) -> DataFrame:
    """Cube OLAP (magasin x catégorie x jour) : toutes les combinaisons d'agrégation (grouping_id 0 à 7).
    Une dimension NULL avec grouping_id > 0 signifie « toutes les valeurs »."""
    return (cube.cube("store_id", "first_category_id", "dt")
            .agg(F.sum("sale_amount").alias("sales"),
                 F.count(F.lit(1)).alias("n_series"),
                 F.avg(F.col("has_stockout").cast("double")).alias("stockout_rate"),
                 F.avg("stock_hour6_22_cnt").alias("avg_stockout_hours"),
                 F.avg(F.when(~F.col("is_discount_special"), F.col("discount"))).alias("avg_discount"),
                 F.grouping_id().alias("grouping_id")))


# ----------------------------------------------------------------------------- demande (modèle a)
def build_demand_features(sales: DataFrame) -> DataFrame:
    """Une ligne = (série, date d'origine, horizon). Cible y = ventes à origine + horizon.

    Retards et fenêtres : fonctions de fenêtre sur le numéro de jour (exactes même s'il manque des jours).
    Sont conservées uniquement les lignes avec 14 jours d'historique complet et une cible observée.
    """
    base = (sales.select(*SERIES, "dt", "city_id", "first_category_id", "second_category_id", "third_category_id",
                         "sale_amount", "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag", "precpt",
                         "avg_temperature", "avg_humidity", "is_discount_special")
            .withColumn("day_num", _epoch_day("dt")))
    w = Window.partitionBy(*SERIES).orderBy("day_num")

    def at(col, k):                       # valeur exacte du jour décalé de k (NULL si absent)
        return F.sum(col).over(w.rangeBetween(k, k))

    f = base
    for k in LAGS:
        f = f.withColumn(f"lag_{k}", at("sale_amount", -k))
    for n in (7, 14):
        r = w.rangeBetween(-(n - 1), 0)
        f = (f.withColumn(f"roll_mean_{n}", F.avg("sale_amount").over(r))
              .withColumn(f"roll_std_{n}", F.stddev_samp("sale_amount").over(r))
              .withColumn(f"roll_cnt_{n}", F.count("sale_amount").over(r)))
    f = (f.withColumn("stockout_mean_7", F.avg("stock_hour6_22_cnt").over(w.rangeBetween(-6, 0)))
          .withColumn("zero_share_14", F.avg((F.col("sale_amount") == 0).cast("double")).over(w.rangeBetween(-13, 0))))
    for h in HORIZONS:                    # toutes les valeurs "à la date cible" en une seule passe de fenêtre
        f = (f.withColumn(f"y_h{h}", at("sale_amount", h))
              .withColumn(f"so_h{h}", at("stock_hour6_22_cnt", h))
              .withColumn(f"disc_h{h}", at("discount", h))
              .withColumn(f"hol_h{h}", at("holiday_flag", h))
              .withColumn(f"act_h{h}", at("activity_flag", h))
              .withColumn(f"prec_h{h}", at("precpt", h))
              .withColumn(f"temp_h{h}", at("avg_temperature", h))
              .withColumn(f"hum_h{h}", at("avg_humidity", h))
              .withColumn(f"spec_h{h}", at(F.col("is_discount_special").cast("int"), h)))

    parts = []
    for h in HORIZONS:
        so = F.col(f"so_h{h}")
        weight = (F.when(F.col(f"spec_h{h}") == 1, 0.0)                      # code spécial discount = 0
                   .when(so >= HEAVY_STOCKOUT_HOURS, 0.0)
                   .when(so >= MEDIUM_STOCKOUT_HOURS, MEDIUM_WEIGHT).otherwise(1.0))
        d = (f.where(F.col(f"y_h{h}").isNotNull() & (F.col("roll_cnt_14") == 14))
              .select(*SERIES, "city_id", "first_category_id", "second_category_id", "third_category_id",
                      F.col("dt").alias("origin_dt"), F.date_add("dt", h).alias("target_dt"),
                      F.lit(h).alias("horizon"), F.col(f"y_h{h}").alias("y"),
                      *[f"lag_{k}" for k in LAGS], "roll_mean_7", "roll_std_7", "roll_mean_14", "roll_std_14",
                      "zero_share_14", F.col("stock_hour6_22_cnt").alias("stockout_hours_origin"), "stockout_mean_7",
                      F.col("discount").alias("discount_origin"),
                      F.col(f"disc_h{h}").alias("discount_target"),
                      F.col(f"hol_h{h}").cast("int").alias("holiday_target"),
                      F.col(f"act_h{h}").cast("int").alias("activity_target"),
                      F.col(f"prec_h{h}").alias("precpt_target"), F.col(f"temp_h{h}").alias("temp_target"),
                      F.col(f"hum_h{h}").alias("humidity_target"),
                      F.dayofweek(F.date_add("dt", h)).alias("dow_target"),
                      F.dayofweek(F.date_add("dt", h)).isin(1, 7).alias("is_weekend_target"),
                      (F.col("lag_6") if h == 1 else F.col("lag_0")).alias("baseline_j7"),
                      F.col("roll_mean_7").alias("baseline_ma7"),
                      so.cast("int").alias("target_stockout_hours"),
                      (so >= HEAVY_STOCKOUT_HOURS).alias("is_censored_heavy"),
                      weight.alias("sample_weight"))
              .withColumn("split", split_of(F.col("target_dt"))))
        parts.append(d)
    out = parts[0]
    for p in parts[1:]:
        out = out.unionByName(p)
    return out.where(F.col("split").isNotNull())


# ------------------------------------------------------------------------ invendus (modèle b)
def build_lot_risk(lot_ledger: DataFrame, lot_daily: DataFrame, stock_daily: DataFrame, sales_daily: DataFrame) -> DataFrame:
    """Une ligne = (lot, jour) tant que le lot a du stock et n'est pas périmé : instantané de fin de journée.

    Étiquette : le lot aura-t-il au moins max(1, WASTE_RATIO x quantité initiale) unités invendues à péremption ?
    Variables : uniquement l'état à la date de l'instantané. Pour éviter qu'une étiquette dépende d'un avenir
    postérieur à la période (fuite), on ne garde que les lots dont la péremption tombe DANS la période de
    l'instantané (étiquette résolue dans la période).
    Demande prévue : ici une prévision naïve (moyenne 7 jours x jours restants) ; la prévision du modèle (a) la
    remplacera en Phase 6.
    """
    w = Window.partitionBy(*SERIES).orderBy("day_num")
    sd = (stock_daily.withColumn("day_num", _epoch_day("date"))
          .withColumn("units_roll7", F.avg("sales_units").over(w.rangeBetween(-6, 0)))
          .withColumn("units_roll14", F.avg("sales_units").over(w.rangeBetween(-13, 0)))
          .withColumn("real_stockout_rate_7", F.avg(F.col("real_stockout").cast("double")).over(w.rangeBetween(-6, 0)))
          .select(*SERIES, "date", "units_roll7", "units_roll14", "real_stockout_rate_7"))
    disc = sales_daily.select(*SERIES, F.col("dt").alias("date"), F.col("discount").alias("discount_a"),
                              "first_category_id", "third_category_id")
    lots = lot_ledger.select("lot_id", *SERIES, "received_date", "expiry_date", "initial_qty", "written_off_qty",
                             "unit_cost", "unit_price")

    s = (lot_daily.where(F.col("remaining_qty") > 0).join(lots, "lot_id")
         .where(F.col("date") < F.col("expiry_date"))
         .join(sd, [*SERIES, "date"], "left").join(disc, [*SERIES, "date"], "left"))

    days_left = F.datediff("expiry_date", "date")
    demand = F.coalesce(F.col("units_roll7"), F.lit(0.0)) * days_left
    threshold = F.greatest(F.lit(1), F.ceil(F.lit(WASTE_RATIO) * F.col("initial_qty")))
    s = (s.withColumn("days_to_expiry", days_left)
          .withColumn("lot_age", F.datediff("date", "received_date"))
          .withColumn("shelf_life_days", F.datediff("expiry_date", "received_date"))
          .withColumn("fill_ratio", F.col("remaining_qty") / F.col("initial_qty"))
          .withColumn("naive_demand_to_expiry", demand)
          .withColumn("coverage_days", F.col("remaining_qty") / F.greatest(F.col("units_roll7"), F.lit(0.1)))
          .withColumn("expected_unsold_naive", F.greatest(F.col("remaining_qty") - demand, F.lit(0.0)))
          .withColumn("margin_pct", (F.col("unit_price") - F.col("unit_cost")) / F.col("unit_price"))
          .withColumn("unsold_at_expiry", F.col("written_off_qty"))
          .withColumn("waste_threshold", threshold)
          .withColumn("label", (F.col("written_off_qty") >= threshold).cast("int"))
          .withColumn("split", split_of(F.col("date"))))
    s = s.where(F.col("split").isNotNull() & (F.col("expiry_date") <= split_end(F.col("split"))))
    return s.select("lot_id", *SERIES, "first_category_id", "third_category_id", "date", "received_date", "expiry_date",
                    "days_to_expiry", "lot_age", "shelf_life_days", "initial_qty", "remaining_qty", "fill_ratio",
                    "units_roll7", "units_roll14", "real_stockout_rate_7", "naive_demand_to_expiry", "coverage_days",
                    "expected_unsold_naive", "unit_cost", "unit_price", "margin_pct", "discount_a",
                    "unsold_at_expiry", "waste_threshold", "label", "split")


# ------------------------------------------------------------ réconciliation batch / CDC (Lambda)
def reconcile_lot_state(lot_current: DataFrame, lot_daily: DataFrame) -> DataFrame:
    """Compare l'état des lots vu par le chemin CDC (Debezium) et par l'historique batch.

    Pour chaque lot du CDC, on compare sa quantité restante à la date min(dernier jour, péremption)
    avec celle de l'historique batch à la même date."""
    last = lot_daily.agg(F.max("date").alias("m")).collect()[0]["m"]
    cdc = (lot_current.select("lot_id", "expiry_date", F.col("remaining_qty").alias("remaining_cdc"))
           .withColumn("check_date", F.least(F.lit(last).cast("date"), F.col("expiry_date"))))
    batch = lot_daily.select("lot_id", F.col("date").alias("check_date"), F.col("remaining_qty").alias("remaining_batch"))
    return (cdc.join(batch, ["lot_id", "check_date"], "left")
            .withColumn("match", F.coalesce(F.col("remaining_cdc") == F.col("remaining_batch"), F.lit(False)))
            .select("lot_id", "check_date", "remaining_cdc", "remaining_batch", "match"))
