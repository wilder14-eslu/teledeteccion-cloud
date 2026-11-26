"""Búsqueda de escenas en el catálogo STAC (capa Bronze)."""
from __future__ import annotations

import pandas as pd

from . import config as C


def search_scenes(years=None) -> pd.DataFrame:
    """Devuelve una fila por escena Landsat con sus metadatos y enlaces (sin firmar)."""
    import pystac_client

    client = pystac_client.Client.open(C.STAC_URL)
    rows = []
    for anio in years or C.YEARS:
        search = client.search(
            collections=[C.COLLECTION],
            bbox=C.AOI_LONLAT,
            datetime=f"{anio}-{C.MONTHS[0]:02d}-01/{anio}-{C.MONTHS[1]:02d}-31",
            query={"platform": {"in": C.PLATFORMS},
                   "eo:cloud_cover": {"lt": C.MAX_SCENE_CLOUD}},
        )
        for it in search.items():
            keys = {k.lower(): k for k in it.assets}
            if not all(a in keys for a in C.ASSETS):
                continue  # p. ej., productos sin banda térmica (L2SR)
            p = it.properties
            row = {
                "item_id": it.id,
                "fecha": pd.Timestamp(it.datetime).tz_localize(None),
                "anio": anio,
                "plataforma": p.get("platform"),
                "wrs_path": p.get("landsat:wrs_path"),
                "wrs_row": p.get("landsat:wrs_row"),
                "nubosidad": float(p.get("eo:cloud_cover", float("nan"))),
                "epsg": p.get("proj:epsg") or p.get("proj:code"),
            }
            for a in C.ASSETS:
                row[f"href_{a}"] = it.assets[keys[a]].href
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["epsg"] = df["epsg"].astype(str)
    return df.drop_duplicates("item_id").sort_values("fecha").reset_index(drop=True)
