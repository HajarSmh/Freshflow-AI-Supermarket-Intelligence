"""Découpage temporel du projet (jamais aléatoire). Les bornes portent sur la date CIBLE (ou la date de l'instantané).

  historique pour les retards : 2024-03-28 -> 2024-04-10 (14 jours)
  apprentissage               : 2024-04-11 -> 2024-06-18
  validation                  : 2024-06-19 -> 2024-06-25
  test final (fichier eval)   : 2024-06-26 -> 2024-07-02
"""
from pyspark.sql import Column, functions as F

TRAIN_START, TRAIN_END = "2024-04-11", "2024-06-18"
VAL_START, VAL_END = "2024-06-19", "2024-06-25"
TEST_START, TEST_END = "2024-06-26", "2024-07-02"

_D = lambda s: F.lit(s).cast("date")


def split_of(col: Column) -> Column:
    """'train' | 'val' | 'test' | NULL (hors des périodes retenues)."""
    return (F.when(col.between(_D(TRAIN_START), _D(TRAIN_END)), "train")
             .when(col.between(_D(VAL_START), _D(VAL_END)), "val")
             .when(col.between(_D(TEST_START), _D(TEST_END)), "test"))


def split_end(split_col: Column) -> Column:
    """Dernière date de la période : sert à ne garder que des étiquettes RÉSOLUES dans la période."""
    return (F.when(split_col == "train", _D(TRAIN_END)).when(split_col == "val", _D(VAL_END))
             .when(split_col == "test", _D(TEST_END)))
