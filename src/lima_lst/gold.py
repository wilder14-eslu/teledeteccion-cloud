"""Agregación de celdas Silver (90 m, por escena) a la grilla Gold (270 m, por año).

Paso 0: máscara de agua permanente. Para cada celda de 270 m se calcula la frecuencia de
agua (píxeles marcados como agua por QA_PIXEL sobre el total de observaciones despejadas,
en todas las escenas de los 13 veranos). Se excluyen las celdas con frecuencia > 0,5: el mar,
incluidas las fechas en que la neblina marina no fue detectada como nube.
Paso 1: por escena y celda de 270 m, promedio de las celdas de 90 m ponderado por
píxeles válidos. Paso 2: por año y celda, mediana entre escenas (compuesto de verano).
La versión SQL corre en Databricks; la versión pandas sirve para el respaldo local.
"""
from __future__ import annotations

import pandas as pd

from . import config as C

VARIABLES = ["lst_c", "ndvi", "ndbi", "mndwi"]
GOLD_COLUMNS = ["celda_id", "anio", "row270", "col270", "x_km", "y_km",
                 "lst_c", "ndvi", "ndbi", "mndwi", "n_escenas", "n_px", "frec_agua"]


def sql_gold(silver_table: str = C.SILVER_TABLE) -> str:
    g = C.grid()
    f = C.RES_GOLD // C.RES_SILVER
    weighted = ",\n      ".join(f"SUM({v} * n_px) / SUM(n_px) AS {v}" for v in VARIABLES)
    medians = ",\n    ".join(f"CAST(median({v}) AS DOUBLE) AS {v}" for v in VARIABLES)
    return f"""
WITH agua AS (
  SELECT CAST(FLOOR(row90 / {f}) AS INT) AS row270, CAST(FLOOR(col90 / {f}) AS INT) AS col270,
         SUM(n_agua) / (SUM(n_agua) + SUM(n_px)) AS frec_agua
  FROM {silver_table}
  GROUP BY FLOOR(row90 / {f}), FLOOR(col90 / {f})
),
escena_celda AS (
  SELECT item_id, anio,
         CAST(FLOOR(row90 / {f}) AS INT) AS row270,
         CAST(FLOOR(col90 / {f}) AS INT) AS col270,
      {weighted},
         SUM(n_px) AS n_px
  FROM {silver_table}
  WHERE n_px >= {C.MIN_PIX_SILVER}
  GROUP BY item_id, anio, FLOOR(row90 / {f}), FLOOR(col90 / {f})
)
SELECT concat('r', e.row270, '_c', e.col270) AS celda_id, e.anio, e.row270, e.col270,
       CAST(ROUND(({g.xmin} + (e.col270 + 0.5) * {C.RES_GOLD}) / 1000, 3) AS DOUBLE) AS x_km,
       CAST(ROUND(({g.ymax} - (e.row270 + 0.5) * {C.RES_GOLD}) / 1000, 3) AS DOUBLE) AS y_km,
    {medians},
       CAST(COUNT(*) AS INT) AS n_escenas,
       SUM(e.n_px) AS n_px,
       CAST(FIRST(a.frec_agua) AS DOUBLE) AS frec_agua
FROM escena_celda e
JOIN agua a ON a.row270 = e.row270 AND a.col270 = e.col270
WHERE a.frec_agua <= {C.MAX_FREC_AGUA}
GROUP BY e.anio, e.row270, e.col270
HAVING COUNT(*) >= {C.MIN_SCENES_GOLD}
"""


def gold_pandas(silver: pd.DataFrame) -> pd.DataFrame:
    """Misma lógica que sql_gold, para pruebas locales."""
    g = C.grid()
    f = C.RES_GOLD // C.RES_SILVER
    s = silver.assign(row270=silver.row90 // f, col270=silver.col90 // f)
    water = s.groupby(["row270", "col270"], as_index=False).agg(n_agua=("n_agua", "sum"), n_px=("n_px", "sum"))
    water["frec_agua"] = water.n_agua / (water.n_agua + water.n_px)
    s = s[s.n_px >= C.MIN_PIX_SILVER].copy()
    for v in VARIABLES:
        s[f"{v}_w"] = s[v] * s["n_px"]
    agg = s.groupby(["item_id", "anio", "row270", "col270"], as_index=False).agg(
        **{f"{v}_w": (f"{v}_w", "sum") for v in VARIABLES}, n_px=("n_px", "sum"))
    for v in VARIABLES:
        agg[v] = agg[f"{v}_w"] / agg["n_px"]
    out = agg.groupby(["anio", "row270", "col270"], as_index=False).agg(
        **{v: (v, "median") for v in VARIABLES},
        n_escenas=("item_id", "nunique"), n_px=("n_px", "sum"))
    out = out.merge(water[["row270", "col270", "frec_agua"]], on=["row270", "col270"])
    out = out[(out.n_escenas >= C.MIN_SCENES_GOLD) & (out.frec_agua <= C.MAX_FREC_AGUA)].copy()
    out["x_km"] = ((g.xmin + (out.col270 + 0.5) * C.RES_GOLD) / 1000).round(3)
    out["y_km"] = ((g.ymax - (out.row270 + 0.5) * C.RES_GOLD) / 1000).round(3)
    out["celda_id"] = "r" + out.row270.astype(str) + "_c" + out.col270.astype(str)
    return out[GOLD_COLUMNS].sort_values(["anio", "row270", "col270"]).reset_index(drop=True)
