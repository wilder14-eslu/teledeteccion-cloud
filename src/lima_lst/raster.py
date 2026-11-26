"""Lectura de una escena Landsat desde la nube y paso a celdas de 90 m (capa Silver).

Cada escena se lee por HTTP solo en la ventana de Lima (COG), se reproyecta a la
grilla común, se enmascara con QA_PIXEL y se agrega en bloques de 3 x 3 píxeles.

El módulo no depende de otros archivos del proyecto: Spark lo serializa completo y
lo envía a los ejecutores. Los parámetros de la grilla llegan como un diccionario.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

# Factores de escala Landsat Collection 2 Level-2 (USGS)
SR_SCALE, SR_OFFSET = 0.0000275, -0.2
ST_SCALE, ST_OFFSET = 0.00341802, 149.0  # kelvin

# Bits de QA_PIXEL (Landsat Collection 2): 0 relleno, 1 nube dilatada, 2 cirro,
# 3 nube, 4 sombra de nube, 7 agua.
BAD_BITS = 0b11111
WATER_BIT = 7

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_MAX_RETRY": "5",
    "GDAL_HTTP_RETRY_DELAY": "2",
    "VSI_CACHE": "TRUE",
}

SILVER_COLUMNS = ["row90", "col90", "lst_c", "ndvi", "ndbi", "mndwi", "n_px", "n_agua"]


def sign_href(href: str) -> str:
    """Firma el enlace de Planetary Computer (token SAS); deja intactas rutas locales."""
    if href.startswith("http"):
        import planetary_computer

        return planetary_computer.sign(href)
    return href


def read_bands(hrefs: dict, p: dict, out_res: int | None = None) -> dict:
    """Lee las bandas de una escena reproyectadas a la grilla del proyecto.

    p: diccionario con crs, xmin, ymax, ncol, nrow y res (grilla base de 30 m).
    out_res: resolución de lectura; un valor mayor usa las vistas reducidas del
    COG (útil para la demostración en vivo).
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    res = out_res or p["res"]
    scale = res / p["res"]
    width, height = int(round(p["ncol"] / scale)), int(round(p["nrow"] / scale))
    transform = from_origin(p["xmin"], p["ymax"], res, res)
    out = {}
    with rasterio.Env(**GDAL_ENV):
        for band, href in hrefs.items():
            with rasterio.open(sign_href(href)) as src:
                with WarpedVRT(src, crs=p["crs"], transform=transform, width=width,
                               height=height, resampling=Resampling.nearest,
                               src_nodata=0, nodata=0) as vrt:
                    out[band] = vrt.read(1)
    return out


def compute_variables(b: dict) -> dict:
    """Aplica máscara de calidad, escala y calcula temperatura e índices."""
    qa = b["qa_pixel"].astype(np.uint16)
    valid = (qa != 0) & ((qa & BAD_BITS) == 0) & (((qa >> WATER_BIT) & 1) == 0)
    for k in ("green", "red", "nir08", "swir16", "lwir11"):
        valid &= b[k] > 0

    def sr(k):
        return b[k].astype(np.float32) * SR_SCALE + SR_OFFSET

    g, r, n, s = sr("green"), sr("red"), sr("nir08"), sr("swir16")
    lst = b["lwir11"].astype(np.float32) * ST_SCALE + ST_OFFSET - 273.15
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (n - r) / (n + r)
        ndbi = (s - n) / (s + n)
        mndwi = (g - s) / (g + s)
    valid &= (lst > -5) & (lst < 75)
    for arr in (ndvi, ndbi, mndwi):
        valid &= np.isfinite(arr) & (np.abs(arr) <= 1)
    out = {"lst_c": lst, "ndvi": ndvi, "ndbi": ndbi, "mndwi": mndwi}
    for k in out:
        out[k] = np.where(valid, out[k], np.nan).astype(np.float32)
    out["valid"] = valid
    # Agua según QA_PIXEL (sin relleno ni nubes): sirve para construir la máscara de agua permanente
    out["water"] = (qa != 0) & ((qa & BAD_BITS) == 0) & (((qa >> WATER_BIT) & 1) == 1)
    return out


def to_cells(v: dict, factor: int = 3, min_pix: int = 5) -> pd.DataFrame:
    """Promedia bloques de factor x factor píxeles.

    Guarda las celdas con suficientes píxeles válidos de tierra (con sus variables) y
    también las celdas con píxeles de agua (solo el conteo n_agua), para la máscara de
    agua permanente de la capa Gold.
    """
    nr, nc = v["valid"].shape
    shape = (nr // factor, factor, nc // factor, factor)
    crop = (slice(0, shape[0] * factor), slice(0, shape[2] * factor))
    n_px = v["valid"][crop].reshape(shape).sum(axis=(1, 3))
    n_water = v["water"][crop].reshape(shape).sum(axis=(1, 3))
    land_ok = n_px >= min_pix
    keep = land_ok | (n_water > 0)
    rr, cc = np.nonzero(keep)
    data = {"row90": rr.astype(np.int32), "col90": cc.astype(np.int32)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for k in ("lst_c", "ndvi", "ndbi", "mndwi"):
            m = np.nanmean(v[k][crop].reshape(shape), axis=(1, 3))
            data[k] = np.where(land_ok, m, np.nan)[keep].astype(np.float32)
    data["n_px"] = np.where(land_ok, n_px, 0)[keep].astype(np.int16)
    data["n_agua"] = n_water[keep].astype(np.int16)
    return pd.DataFrame(data, columns=SILVER_COLUMNS)


def process_scene(hrefs: dict, p: dict) -> pd.DataFrame:
    """Escena completa: lectura en la nube, variables a 30 m y celdas de 90 m."""
    return to_cells(compute_variables(read_bands(hrefs, p)), p["factor"], p["min_pix"])
