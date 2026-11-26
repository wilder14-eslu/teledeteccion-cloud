# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Gold: compuesto de verano en grilla de 270 m y exportación
# MAGIC
# MAGIC 1. Por escena, promedia las celdas de 90 m dentro de cada celda de 270 m
# MAGIC    (ponderado por píxeles válidos).
# MAGIC 2. Por año, toma la mediana entre escenas: compuesto de verano robusto a nubes residuales.
# MAGIC 3. Conserva celdas con al menos 3 escenas válidas en el año.
# MAGIC 4. Excluye el agua permanente: celdas marcadas como agua por QA_PIXEL en más de la mitad de sus
# MAGIC    observaciones despejadas (el mar, aun cuando la neblina marina no fue detectada como nube).
# MAGIC
# MAGIC Salidas:
# MAGIC - tabla Delta `workspace.lima_lst.gold_grilla_anual`;
# MAGIC - `lima_lst_grilla.parquet`: **la base de datos del trabajo**, para el cuaderno de la demostración;
# MAGIC - `respaldo_escena_lima.npz`: una escena a 90 m para la demo si no hay internet;
# MAGIC - `resumen_pipeline.json`: cifras del procesamiento para el informe.

# COMMAND ----------

# MAGIC %pip install -q "rasterio>=1.3" "pyproj>=3.6"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from lima_lst import config as C
from lima_lst import gold

t0 = time.time()
spark.sql(f"CREATE OR REPLACE TABLE {C.GOLD_TABLE} AS {gold.sql_gold(C.SILVER_TABLE)}")
t_gold = time.time() - t0
g = spark.table(C.GOLD_TABLE)
print(f"Gold creado en {t_gold:.1f} s con {g.count():,} filas")
display(spark.sql(f"""
  SELECT anio, COUNT(*) AS cells, ROUND(AVG(lst_c), 2) AS lst_media,
         ROUND(AVG(ndvi), 3) AS ndvi_media, ROUND(AVG(n_escenas), 1) AS escenas_media
  FROM {C.GOLD_TABLE} GROUP BY anio ORDER BY anio"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exportación de la base única

# COMMAND ----------

pdf = g.orderBy("anio", "row270", "col270").toPandas()
pdf.attrs = {}  # Spark Connect adjunta métricas del plan que no se pueden guardar
for col in ("lst_c", "ndvi", "ndbi", "mndwi"):
    pdf[col] = pdf[col].astype("float32")
base_path = f"{C.VOLUME_PATH}/lima_lst_grilla.parquet"
pdf.to_parquet("/tmp/lima_lst_grilla.parquet", index=False)
import shutil
shutil.copyfile("/tmp/lima_lst_grilla.parquet", base_path)
print(base_path, pdf.shape)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Escena de respaldo para la demostración
# MAGIC La escena del último verano con más celdas válidas, como matriz de 90 m.

# COMMAND ----------

from pyspark.sql import functions as F

s = spark.table(C.SILVER_TABLE).filter("n_px > 0")
s_all = spark.table(C.SILVER_TABLE)
last_year = s.agg(F.max("anio")).first()[0]
best = (s.filter(F.col("anio") == last_year).groupBy("item_id", "fecha").count()
         .orderBy(F.desc("count")).first())
cells = (s.filter(F.col("item_id") == best["item_id"])
          .select("row90", "col90", "lst_c", "ndvi").toPandas())
grid = C.grid()
f = C.RES_SILVER // C.RES_BASE
lst = np.full((grid.nrow // f, grid.ncol // f), np.nan, dtype="float32")
ndvi = lst.copy()
lst[cells.row90, cells.col90] = cells.lst_c
ndvi[cells.row90, cells.col90] = cells.ndvi
# Los Volumes no admiten seek: se escribe en disco local y luego se copia
import shutil
tmp = "/tmp/respaldo_escena_lima.npz"
np.savez_compressed(tmp, lst_c=lst, ndvi=ndvi, item_id=best["item_id"], fecha=str(best["fecha"]),
                    xmin=grid.xmin, ymax=grid.ymax, res=C.RES_SILVER, crs=C.CRS)
shutil.copyfile(tmp, f"{C.VOLUME_PATH}/respaldo_escena_lima.npz")
print("Escena de respaldo:", best["item_id"], best["fecha"], best["count"], "celdas")

# COMMAND ----------

b = spark.table(C.BRONZE_TABLE)
water_cells = spark.sql(f"""
  SELECT COUNT(*) FROM (
    SELECT SUM(n_agua) / (SUM(n_agua) + SUM(n_px)) AS fa FROM {C.SILVER_TABLE}
    GROUP BY FLOOR(row90 / 3), FLOOR(col90 / 3)) WHERE fa > {C.MAX_FREC_AGUA}""").first()[0]
try:
    t_silver = dbutils.jobs.taskValues.get(taskKey="silver", key="segundos_silver", debugValue=None)
except Exception:
    t_silver = None
if not t_silver:
    try:
        with open(f"{C.VOLUME_PATH}/tiempo_silver.json") as fh:
            t_silver = json.load(fh)["segundos_silver"]
    except Exception:
        t_silver = None
summary = {
    "escenas_catalogo": b.count(),
    "escenas_por_anio": {str(r["anio"]): r["count"] for r in b.groupBy("anio").count().collect()},
    "escenas_con_datos": s.select("item_id").distinct().count(),
    "pixeles_por_escena_30m": grid.ncol * grid.nrow,
    "valores_leidos": b.count() * len(C.ASSETS) * grid.ncol * grid.nrow,
    "filas_silver": s_all.count(),
    "filas_silver_tierra": s.count(),
    "filas_gold": len(pdf),
    "celdas_agua_permanente": water_cells,
    "celdas_gold_por_anio": pdf.groupby("anio").size().astype(int).to_dict(),
    "segundos_silver": t_silver,
    "segundos_gold": round(t_gold, 1),
    "grilla": {"xmin": grid.xmin, "ymax": grid.ymax, "ncol30": grid.ncol, "nrow30": grid.nrow,
               "crs": C.CRS, "res_silver": C.RES_SILVER, "res_gold": C.RES_GOLD},
    "escena_respaldo": {"item_id": best["item_id"], "fecha": str(best["fecha"])},
}
summary["celdas_gold_por_anio"] = {str(k): v for k, v in summary["celdas_gold_por_anio"].items()}
with open(f"{C.VOLUME_PATH}/resumen_pipeline.json", "w") as fh:
    json.dump(summary, fh, indent=2, ensure_ascii=False)
print(json.dumps(summary, indent=2, ensure_ascii=False))
