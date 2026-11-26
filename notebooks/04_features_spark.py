# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Feature engineering geoespacial con Spark SQL
# MAGIC
# MAGIC A partir de la tabla Gold (una fila por celda de 270 m y año) se construyen:
# MAGIC - **índices de la celda:** NDVI (vegetación), NDBI (área construida), MNDWI (agua);
# MAGIC - **contexto espacial:** promedio de cada índice en las celdas vecinas, sin la celda
# MAGIC   misma, en ventanas de 3 x 3 (radio 1) y 5 x 5 (radio 2);
# MAGIC - **posición:** coordenadas UTM en km;
# MAGIC - **objetivo:** `lst_anom`, temperatura de la celda menos la mediana de Lima en ese verano.
# MAGIC
# MAGIC El promedio de vecinos se calcula con joins de igualdad sobre claves desplazadas,
# MAGIC una operación que Spark distribuye entre los ejecutores.
# MAGIC
# MAGIC Salida: tabla Delta `workspace.lima_lst.gold_features`.

# COMMAND ----------

# MAGIC %pip install -q "pyproj>=3.6" "scipy>=1.11"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from lima_lst import config as C
from lima_lst import features as F

FEATURES_TABLE = f"{C.CATALOG}.{C.SCHEMA}.gold_features"

t0 = time.time()
spark.sql(f"CREATE OR REPLACE TABLE {FEATURES_TABLE} AS {F.sql_features(C.GOLD_TABLE)}")
print(f"Features en {time.time() - t0:.1f} s")

feat = spark.table(FEATURES_TABLE)
print(f"Filas: {feat.count():,} · Columnas: {len(feat.columns)}")
display(feat.select(F.FEATURES + [F.TARGET]).summary("count", "mean", "stddev", "min", "max"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Correlación de cada variable con la temperatura

# COMMAND ----------

corr = [(c, feat.stat.corr(c, F.TARGET)) for c in F.FEATURES]
display(spark.createDataFrame(corr, "variable string, correlacion_con_lst double")
        .orderBy("correlacion_con_lst"))
