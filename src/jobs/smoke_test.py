"""Test de fumee : Spark -> Delta Lake -> MinIO (ecriture puis relecture)."""
from common.spark_session import get_spark
from common.config import BRONZE

spark = get_spark("smoke_test")
path = f"{BRONZE}/_smoke_test"

df = spark.createDataFrame([(1, "lait"), (2, "yaourt"), (3, "fraises")], ["id", "produit"])
df.write.format("delta").mode("overwrite").save(path)

back = spark.read.format("delta").load(path)
back.show()
assert back.count() == 3, "Relecture Delta incorrecte"
print("SMOKE TEST OK : Spark + Delta + MinIO fonctionnent.")
spark.stop()
