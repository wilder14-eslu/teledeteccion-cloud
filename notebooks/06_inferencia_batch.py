# Databricks notebook source
# MAGIC %md
# MAGIC # 06 · Inferencia batch distribuida y mapa de predicción
# MAGIC
# MAGIC Carga el modelo registrado en MLflow, lo convierte en una UDF de Spark y predice la
# MAGIC anomalía térmica de todas las celdas del último verano. Guarda predicciones y residuos en
# MAGIC Delta y exporta el mapa a PNG.
# MAGIC
# MAGIC Salida: tabla Delta `workspace.lima_lst.gold_predicciones` y `mapa_prediccion.png`.

# COMMAND ----------

# MAGIC %pip install -q "xgboost>=2.0" "scikit-learn>=1.3" "pyproj>=3.6" "mlflow>=2.12" matplotlib

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys

import matplotlib.pyplot as plt
import mlflow
from pyspark.sql import functions as SF

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from lima_lst import config as C
from lima_lst import features as F

FEATURES_TABLE = f"{C.CATALOG}.{C.SCHEMA}.gold_features"
PRED_TABLE = f"{C.CATALOG}.{C.SCHEMA}.gold_predicciones"
mlflow.set_registry_uri("databricks-uc")

try:
    model_uri = dbutils.jobs.taskValues.get(taskKey="modelos", key="modelo_uri", debugValue=None)
except Exception:
    model_uri = None
if not model_uri:
    with open(f"{C.VOLUME_PATH}/resultados_modelos.json") as fh:
        model_uri = json.load(fh)["modelo_uri"]
print("Modelo:", model_uri)

predict_udf = mlflow.pyfunc.spark_udf(spark, model_uri, result_type="double")

# COMMAND ----------

feat = spark.table(FEATURES_TABLE).dropna(subset=F.FEATURES + [F.TARGET])
last_year = feat.agg(SF.max("anio")).first()[0]
pred = (feat.filter(SF.col("anio") == last_year)
        .withColumn("lst_pred", predict_udf(*[SF.col(c) for c in F.FEATURES]))
        .withColumn("residuo", SF.col(F.TARGET) - SF.col("lst_pred"))
        .select("celda_id", "anio", "x_km", "y_km", F.TARGET, "lst_pred", "residuo"))
pred.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(PRED_TABLE)
display(spark.table(PRED_TABLE).select(
    SF.round(SF.sqrt(SF.avg(SF.col("residuo") ** 2)), 3).alias("rmse"),
    SF.round(SF.avg(SF.abs("residuo")), 3).alias("mae"),
    SF.count("*").alias("celdas")))

# COMMAND ----------

p = spark.table(PRED_TABLE).toPandas()
p.attrs = {}
fig, ax = plt.subplots(1, 3, figsize=(16, 7), sharey=True)
lims = (p[F.TARGET].quantile(0.02), p[F.TARGET].quantile(0.98))
for a, col, title, cmap, vl in [
        (ax[0], F.TARGET, f"Anomalía observada {last_year} (°C)", "inferno", lims),
        (ax[1], "lst_pred", "Anomalía predicha (°C)", "inferno", lims),
        (ax[2], "residuo", "Residuo (°C)", "RdBu_r", (-3, 3))]:
    sc = a.scatter(p.x_km, p.y_km, c=p[col], s=1.2, cmap=cmap, vmin=vl[0], vmax=vl[1])
    a.set_title(title); a.set_aspect("equal"); a.set_xlabel("Este (km)")
    fig.colorbar(sc, ax=a, shrink=0.6)
ax[0].set_ylabel("Norte (km)")
fig.suptitle("Anomalía térmica superficial de verano en Lima: inferencia batch con Spark")
fig.tight_layout()
fig.savefig("/tmp/mapa_prediccion.png", dpi=150)
import shutil
shutil.copyfile("/tmp/mapa_prediccion.png", f"{C.VOLUME_PATH}/mapa_prediccion.png")
display(fig)
