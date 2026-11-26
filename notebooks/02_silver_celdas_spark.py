# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Silver: lectura distribuida de escenas y celdas de 90 m
# MAGIC
# MAGIC Spark reparte las escenas entre los ejecutores (una escena por tarea). Cada tarea:
# MAGIC 1. firma los enlaces de Planetary Computer;
# MAGIC 2. lee por HTTP solo la ventana de Lima de cada COG (sin descargar la escena);
# MAGIC 3. reproyecta a la grilla común de 30 m en UTM 18S;
# MAGIC 4. aplica la máscara QA_PIXEL (relleno, nubes, cirros, sombras y agua);
# MAGIC 5. calcula temperatura superficial (°C), NDVI, NDBI y MNDWI;
# MAGIC 6. promedia bloques de 3 x 3 píxeles (celdas de 90 m) y cuenta los píxeles de agua
# MAGIC    (para la máscara de agua permanente de la capa Gold).
# MAGIC
# MAGIC Salida: tabla Delta `workspace.lima_lst.silver_celdas_90m`, particionada por año.

# COMMAND ----------

# MAGIC %pip install -q "pystac-client>=0.8" "planetary-computer>=1.0" "rasterio>=1.3" "pyproj>=3.6"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from lima_lst import config as C
from lima_lst import raster

# El módulo raster viaja serializado por valor a los ejecutores
# (no necesitan acceso a la carpeta src del workspace)
from pyspark import cloudpickle
cloudpickle.register_pickle_by_value(raster)
PARAMS = C.grid_params()

bronze = spark.table(C.BRONZE_TABLE)
n_scenes = bronze.count()
print(f"Escenas en Bronze: {n_scenes}")

# COMMAND ----------

SILVER_SCHEMA = ("item_id string, anio int, fecha timestamp, row90 int, col90 int, "
                  "lst_c float, ndvi float, ndbi float, mndwi float, n_px smallint, n_agua smallint")
ASSETS = list(C.ASSETS)


def process_batch(batches):
    """Procesa cada escena del lote; reintenta una vez si falla la lectura remota."""
    import pandas as pd
    process = raster.process_scene

    for pdf in batches:
        for _, row in pdf.iterrows():
            hrefs = {a: row[f"href_{a}"] for a in ASSETS}
            for attempt in range(2):
                try:
                    cells = process(hrefs, PARAMS)
                    break
                except Exception:
                    if attempt == 1:
                        cells = pd.DataFrame(columns=raster.SILVER_COLUMNS)
                    else:
                        time.sleep(5)
            cells.insert(0, "fecha", pd.Timestamp(row["fecha"]))
            cells.insert(0, "anio", int(row["anio"]))
            cells.insert(0, "item_id", row["item_id"])
            yield cells


t0 = time.time()
silver = (bronze.select("item_id", "anio", "fecha", *[f"href_{a}" for a in ASSETS])
          .repartition(n_scenes, "item_id")
          .mapInPandas(process_batch, schema=SILVER_SCHEMA))
(silver.write.mode("overwrite").option("overwriteSchema", "true")
 .partitionBy("anio").saveAsTable(C.SILVER_TABLE))
t_silver = time.time() - t0
print(f"Silver escrito en {t_silver / 60:.1f} min")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Control de calidad

# COMMAND ----------

from pyspark.sql import functions as F

s = spark.table(C.SILVER_TABLE)
summary = (s.filter("n_px > 0").groupBy("anio")
           .agg(F.countDistinct("item_id").alias("escenas_con_datos"),
                F.count("*").alias("celdas_90m"),
                F.round(F.avg("lst_c"), 2).alias("lst_media"),
                F.round(F.min("lst_c"), 2).alias("lst_min"),
                F.round(F.max("lst_c"), 2).alias("lst_max"),
                F.round(F.avg("ndvi"), 3).alias("ndvi_media"))
           .orderBy("anio"))
display(summary)

scenes_ok = s.filter("n_px > 0").select("item_id").distinct().count()
print(f"Escenas con celdas válidas: {scenes_ok} de {n_scenes}")
print(f"Filas Silver: {s.count():,}")
out_of_range = s.filter((F.abs("ndvi") > 1) | (F.abs("ndbi") > 1) | (F.col("lst_c") < -5) | (F.col("lst_c") > 75)).count()
assert out_of_range == 0, f"{out_of_range} celdas fuera de rango"

# Escenas sin ninguna celda válida (cubiertas de nubes o lectura fallida)
display(bronze.join(s.filter("n_px > 0").select("item_id").distinct(), "item_id", "left_anti")
        .select("item_id", "fecha", "nubosidad"))

import json
with open(f"{C.VOLUME_PATH}/tiempo_silver.json", "w") as fh:
    json.dump({"segundos_silver": round(t_silver, 1), "escenas": n_scenes}, fh)
try:
    dbutils.jobs.taskValues.set(key="segundos_silver", value=round(t_silver, 1))
except Exception:
    pass  # ejecución interactiva, fuera de un Job
