"""Feature engineering geoespacial sobre la grilla Gold (fase 7).

Todas las variables salen de la misma tabla Gold, sin otras fuentes:
- índices espectrales de la celda (NDVI, NDBI, MNDWI);
- contexto espacial: promedio de los índices en las celdas vecinas (sin la celda
  misma), en ventanas de 3 x 3 (radio 1, unos 800 m) y 5 x 5 (radio 2, unos 1,35 km);
- posición (x_km, y_km).

Objetivo: anomalía térmica superficial (lst_anom), la temperatura de la celda menos la
mediana de toda el área en ese verano. Elimina el nivel propio de cada año (fecha de las
escenas, condiciones del verano) y deja la intensidad relativa de la isla de calor.
La versión SQL corre en Databricks y la versión pandas en el cuaderno de la demo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

INDICES = ["ndvi", "ndbi", "mndwi"]
RADII = (1, 2)
FEATURES = INDICES + [f"{v}_v{r}" for r in RADII for v in INDICES] + ["x_km", "y_km"]
TARGET = "lst_anom"


def sql_features(gold_table: str = C.GOLD_TABLE) -> str:
    """Promedio de vecinos con joins de igualdad sobre claves desplazadas.

    Primero se generan las claves de las celdas vecinas (celda x desplazamiento) y
    luego se unen por igualdad exacta (anio, fila, columna), lo que Spark resuelve
    con un join distribuido eficiente.
    """
    blocks = []
    for r in RADII:
        cols = ", ".join(f"AVG(b.{v}) AS {v}_v{r}" for v in INDICES)
        blocks.append(f"""
pairs{r} AS (
  SELECT a.celda_id, a.anio, a.row270 + o.dr AS vr, a.col270 + o.dc AS vc
  FROM {gold_table} a
  CROSS JOIN (SELECT dr, dc FROM (SELECT explode(sequence(-{r}, {r})) AS dr)
              CROSS JOIN (SELECT explode(sequence(-{r}, {r})) AS dc)
              WHERE NOT (dr = 0 AND dc = 0)) o
),
v{r} AS (
  SELECT p.celda_id, p.anio, {cols}
  FROM pairs{r} p
  JOIN {gold_table} b ON b.anio = p.anio AND b.row270 = p.vr AND b.col270 = p.vc
  GROUP BY p.celda_id, p.anio
)""")
    sel = ", ".join(f"CAST(v{r}.{v}_v{r} AS DOUBLE) AS {v}_v{r}" for r in RADII for v in INDICES)
    joins = " ".join(f"LEFT JOIN v{r} USING (celda_id, anio)" for r in RADII)
    blocks.append(f"""
med AS (SELECT anio, median(lst_c) AS lst_med_anio FROM {gold_table} GROUP BY anio)""")
    return (f"WITH {','.join(blocks)}\nSELECT g.*, {sel}, "
            f"CAST(med.lst_med_anio AS DOUBLE) AS lst_med_anio, "
            f"CAST(g.lst_c - med.lst_med_anio AS DOUBLE) AS lst_anom\n"
            f"FROM {gold_table} g {joins} LEFT JOIN med USING (anio)")


def _neighbor_mean(arr: np.ndarray, r: int) -> np.ndarray:
    """Promedio de los vecinos con dato en una ventana cuadrada, sin la celda central."""
    from scipy.ndimage import uniform_filter

    k = 2 * r + 1
    val = np.where(np.isfinite(arr), arr, 0.0)
    cnt = np.isfinite(arr).astype(float)
    total = uniform_filter(val, size=k, mode="constant") * k * k - val
    n = uniform_filter(cnt, size=k, mode="constant") * k * k - cnt
    n = np.rint(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, total / n, np.nan)


def features_pandas(gold: pd.DataFrame) -> pd.DataFrame:
    """Misma lógica que sql_features, sobre un DataFrame Gold."""
    out = []
    nr, nc = int(gold.row270.max()) + 1, int(gold.col270.max()) + 1
    for _, g in gold.groupby("anio"):
        g = g.copy()
        rr, cc = g.row270.to_numpy(), g.col270.to_numpy()
        for v in INDICES:
            arr = np.full((nr, nc), np.nan)
            arr[rr, cc] = g[v].to_numpy()
            for r in RADII:
                g[f"{v}_v{r}"] = _neighbor_mean(arr, r)[rr, cc]
        out.append(g)
    res = pd.concat(out)
    res["lst_med_anio"] = res.groupby("anio")["lst_c"].transform("median").astype(float)
    res["lst_anom"] = res["lst_c"].astype(float) - res["lst_med_anio"]
    return res.sort_values(["anio", "row270", "col270"]).reset_index(drop=True)
