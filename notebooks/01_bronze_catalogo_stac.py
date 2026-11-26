# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Bronze: catálogo STAC de escenas Landsat
# MAGIC
# MAGIC **Grupo 6 · Estadística Espacial · UNMSM**
# MAGIC
# MAGIC Busca en el catálogo STAC de Microsoft Planetary Computer todas las escenas
# MAGIC Landsat 8 y 9 (Collection 2, Level-2) que cubren Lima Metropolitana y Callao
# MAGIC durante los veranos (enero a marzo) de 2014 a 2026. No descarga imágenes:
# MAGIC guarda solo los metadatos y los enlaces a los archivos COG en la nube.
# MAGIC
# MAGIC Salida: tabla Delta `workspace.lima_lst.bronze_escenas`.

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
from lima_lst import stac

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {C.CATALOG}.{C.SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {C.CATALOG}.{C.SCHEMA}.{C.VOLUME}")
print("Grilla base de 30 m:", C.grid())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Búsqueda en el catálogo
# MAGIC Filtros: colección `landsat-c2-l2`, plataformas Landsat 8 y 9, área de Lima,
# MAGIC meses de enero a marzo y nubosidad de escena menor a 70 %. La máscara fina de
# MAGIC nubes se aplica después, píxel a píxel, con la banda QA_PIXEL.

# COMMAND ----------

t0 = time.time()
scenes = stac.search_scenes()
print(f"{len(scenes)} escenas encontradas en {time.time() - t0:.1f} s")
assert len(scenes) > 0, "El catálogo no devolvió escenas: revisar la salida a internet del workspace"
display(scenes.groupby(["anio", "plataforma"]).size().unstack(fill_value=0))

# COMMAND ----------

(spark.createDataFrame(scenes)
 .write.mode("overwrite").option("overwriteSchema", "true")
 .saveAsTable(C.BRONZE_TABLE))

g = C.grid()
print(f"Tabla {C.BRONZE_TABLE}: {spark.table(C.BRONZE_TABLE).count()} escenas")
print(f"Píxeles por escena y banda en la grilla de 30 m: {g.ncol * g.nrow:,}")
print(f"Valores a leer (escenas x 6 bandas x píxeles): {len(scenes) * 6 * g.ncol * g.nrow:,}")
