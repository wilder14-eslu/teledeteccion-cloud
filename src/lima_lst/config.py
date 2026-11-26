"""Configuración única del proyecto: área, grilla, periodo y fuente.

Todo el proyecto usa una sola fuente de datos: Landsat 8-9 Collection 2 Level-2
(USGS), servida como COG con catálogo STAC por Microsoft Planetary Computer.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

# Fuente (STAC)
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"
PLATFORMS = ["landsat-8", "landsat-9"]

# Bandas usadas (claves de assets en Planetary Computer)
ASSETS = ["green", "red", "nir08", "swir16", "lwir11", "qa_pixel"]

# Área: Lima Metropolitana y Callao (lon_min, lat_min, lon_max, lat_max)
AOI_LONLAT = (-77.20, -12.40, -76.75, -11.75)

# Periodo: veranos (enero a marzo), temporada con menos nubosidad en Lima
YEARS = list(range(2014, 2027))
MONTHS = (1, 3)
MAX_SCENE_CLOUD = 70  # % de nubes de la escena completa (filtro grueso)

# Grilla común en UTM 18S
CRS = "EPSG:32718"
RES_BASE = 30      # lectura de cada escena (m)
RES_SILVER = 90    # celda Silver: bloque de 3 x 3 píxeles
RES_GOLD = 270     # celda Gold: bloque de 3 x 3 celdas Silver
MIN_PIX_SILVER = 5   # píxeles válidos mínimos (de 9) para aceptar una celda Silver
MIN_SCENES_GOLD = 3  # escenas mínimas por año para aceptar una celda Gold
MAX_FREC_AGUA = 0.5  # celdas marcadas como agua en más de la mitad de sus observaciones despejadas

# Factores de escala Landsat Collection 2 Level-2 (definidos en raster.py)
from .raster import SR_SCALE, SR_OFFSET, ST_SCALE, ST_OFFSET  # noqa: E402,F401

# Unity Catalog
CATALOG = "workspace"
SCHEMA = "lima_lst"
VOLUME = "archivos"
BRONZE_TABLE = f"{CATALOG}.{SCHEMA}.bronze_escenas"
SILVER_TABLE = f"{CATALOG}.{SCHEMA}.silver_celdas_90m"
GOLD_TABLE = f"{CATALOG}.{SCHEMA}.gold_grilla_anual"
VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"


@dataclass(frozen=True)
class Grid:
    """Grilla base de 30 m alineada a múltiplos de RES_GOLD."""

    xmin: float
    ymax: float
    ncol: int
    nrow: int
    res: int = RES_BASE

    @property
    def transform(self):
        from rasterio.transform import from_origin

        return from_origin(self.xmin, self.ymax, self.res, self.res)


def grid_params() -> dict:
    """Parámetros simples de la grilla para enviar a los ejecutores de Spark."""
    g = grid()
    return {"crs": CRS, "xmin": g.xmin, "ymax": g.ymax, "ncol": g.ncol, "nrow": g.nrow,
            "res": RES_BASE, "factor": RES_SILVER // RES_BASE, "min_pix": MIN_PIX_SILVER}


@lru_cache(maxsize=1)
def grid() -> Grid:
    """Proyecta el AOI a UTM 18S y lo ajusta hacia afuera a múltiplos de 270 m."""
    import math

    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    lon0, lat0, lon1, lat1 = AOI_LONLAT
    xs, ys = zip(*[tr.transform(x, y) for x in (lon0, lon1) for y in (lat0, lat1)])
    xmin = math.floor(min(xs) / RES_GOLD) * RES_GOLD
    xmax = math.ceil(max(xs) / RES_GOLD) * RES_GOLD
    ymin = math.floor(min(ys) / RES_GOLD) * RES_GOLD
    ymax = math.ceil(max(ys) / RES_GOLD) * RES_GOLD
    return Grid(xmin=xmin, ymax=ymax,
                  ncol=int((xmax - xmin) / RES_BASE), nrow=int((ymax - ymin) / RES_BASE))
