"""Aplicación pública: isla de calor superficial de Lima con Landsat procesado en Databricks.

Lee la base única (Gold) y el modelo exportado por el notebook 07. No se conecta a Databricks.
Ejecución local:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lima_lst import config as C  # noqa: E402
from lima_lst import features as F  # noqa: E402
from lima_lst import models as M  # noqa: E402

DATA = ROOT / "datos"
st.set_page_config(page_title="Isla de calor en Lima · Landsat en la nube", layout="wide")

VARIABLES = {
    "lst_c": ("Temperatura superficial (°C)", "inferno"),
    "lst_anom": ("Anomalía térmica (°C)", "RdBu_r"),
    "ndvi": ("NDVI (vegetación)", "YlGn"),
    "ndbi": ("NDBI (área construida)", "Greys"),
    "mndwi": ("MNDWI (agua y humedad)", "Blues"),
}


@st.cache_data(show_spinner="Cargando la base Gold...")
def load_data() -> pd.DataFrame:
    from pyproj import Transformer

    gold = pd.read_parquet(DATA / "lima_lst_grilla.parquet")
    feat = F.features_pandas(gold)
    tr = Transformer.from_crs(C.CRS, "EPSG:4326", always_xy=True)
    lon, lat = tr.transform(feat.x_km.to_numpy() * 1000, feat.y_km.to_numpy() * 1000)
    return feat.assign(lon=lon, lat=lat)


@st.cache_data
def load_json(name: str) -> dict:
    path = DATA / name
    return json.loads(path.read_text()) if path.exists() else {}


@st.cache_resource(show_spinner="Cargando el modelo...")
def load_model():
    meta = load_json("modelo_meta.json")
    if not meta:
        return None, {}
    path = DATA / meta.get("archivo", "")
    if not path.is_file():
        return None, meta
    if path.suffix == ".json":
        from xgboost import XGBRegressor

        model = XGBRegressor()
        model.load_model(path)
    else:
        import joblib

        model = joblib.load(path)
    return model, meta


def colorize(values: np.ndarray, cmap: str, lo: float, hi: float) -> np.ndarray:
    norm = np.clip((values - lo) / (hi - lo + 1e-12), 0, 1)
    rgba = matplotlib.colormaps[cmap](norm)
    return (rgba[:, :3] * 255).astype(int)


def grid_map(df: pd.DataFrame, col: str, cmap: str, symmetric: bool = False, colors=None) -> pdk.Deck:
    d = df[["lon", "lat", col]].copy()
    if colors is None:
        lo, hi = d[col].quantile([0.02, 0.98])
        if symmetric:
            lim = max(abs(lo), abs(hi)); lo, hi = -lim, lim
        rgb = colorize(d[col].to_numpy(), cmap, lo, hi)
    else:
        rgb = colors
    d["r"], d["g"], d["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    d["valor"] = d[col].round(2) if pd.api.types.is_numeric_dtype(d[col]) else d[col].astype(str)
    layer = pdk.Layer("ScatterplotLayer", d, get_position=["lon", "lat"], get_radius=135,
                      get_fill_color=["r", "g", "b", 200], pickable=True, radius_units="meters")
    view = pdk.ViewState(latitude=float(d.lat.mean()), longitude=float(d.lon.mean()), zoom=9.3)
    return pdk.Deck(layers=[layer], initial_view_state=view, map_style="light",
                    tooltip={"text": "{valor}"})


data = load_data()
summary = load_json("resumen_pipeline.json")
years = sorted(data.anio.unique())

st.title("Isla de calor superficial en Lima Metropolitana y Callao")
st.caption("Grupo 6 · Estadística Espacial · UNMSM · Landsat 8-9 Collection 2 Level-2 procesado con Spark en Databricks")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Escenas Landsat procesadas", f"{summary.get('escenas_catalogo', 0):,}")
c2.metric("Valores leídos desde la nube", f"{summary.get('valores_leidos', 0) / 1e9:,.2f} mil millones")
c3.metric("Filas Silver (celdas de 90 m)", f"{summary.get('filas_silver', 0):,}")
c4.metric("Celdas Gold (270 m x año)", f"{len(data):,}")

tab_map, tab_trend, tab_hot, tab_model, tab_arch = st.tabs(
    ["Mapa por verano", "Evolución 2014-2026", "Puntos calientes", "Modelo en vivo", "Arquitectura"])

with tab_map:
    a, b = st.columns([1, 3])
    year = a.select_slider("Verano", options=years, value=years[-1])
    var = a.radio("Variable", list(VARIABLES), format_func=lambda k: VARIABLES[k][0])
    sub = data[data.anio == year]
    a.metric("Celdas con dato", f"{len(sub):,}")
    a.metric("Mediana de temperatura", f"{sub.lst_c.median():.1f} °C")
    a.caption("La anomalía es la temperatura de la celda menos la mediana de Lima en ese verano.")
    b.pydeck_chart(grid_map(sub, var, VARIABLES[var][1], symmetric=(var == "lst_anom")))

with tab_trend:
    counts = data.groupby("celda_id").anio.nunique()
    stable = data[data.celda_id.isin(counts[counts >= 10].index)]
    q75 = stable.groupby("celda_id").ndbi.median().quantile(0.75)
    urban = stable.groupby("celda_id").ndbi.median()
    urban = stable[stable.celda_id.isin(urban[urban >= q75].index)]
    trend = pd.DataFrame({"Mediana de temperatura (°C)": stable.groupby("anio").lst_c.median(),
                          "Anomalía media de celdas urbanas (°C)": urban.groupby("anio").lst_anom.mean()})
    st.line_chart(trend)
    st.caption(f"Celdas con datos en al menos 10 de 13 veranos: {stable.celda_id.nunique():,}. "
               "Las diferencias entre años reflejan también la fecha y las condiciones de cada escena.")
    st.dataframe(trend.round(2).T, width="stretch")

with tab_hot:
    year_h = st.select_slider("Verano ", options=years, value=years[-1])

    @st.cache_data(show_spinner="Calculando LISA y Gi*...")
    def hotspots(y: int) -> pd.DataFrame:
        from esda.getisord import G_Local
        from esda.moran import Moran, Moran_Local
        from libpysal.weights import KNN

        sub = data[data.anio == y].reset_index(drop=True)
        w = KNN.from_array(sub[["x_km", "y_km"]].to_numpy(), k=8); w.transform = "r"
        z = sub.lst_c.to_numpy()
        lisa = Moran_Local(z, w, permutations=199, seed=42)
        p = lisa.p_sim; order = np.argsort(p); n = len(p)
        ok = p[order] <= 0.05 * np.arange(1, n + 1) / n
        k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
        sig = np.zeros(n, bool); sig[order[:k]] = True
        labels = np.array(["No significativo", "Alto-Alto", "Bajo-Alto", "Bajo-Bajo", "Alto-Bajo"])
        sub["lisa"] = labels[np.where(sig, lisa.q, 0)]
        return sub, float(Moran(z, w, permutations=99).I)

    hs, moran_i = hotspots(year_h)
    palette = {"Alto-Alto": (215, 25, 28), "Bajo-Bajo": (44, 123, 182), "Alto-Bajo": (253, 174, 97),
               "Bajo-Alto": (171, 217, 233), "No significativo": (220, 220, 220)}
    cols = np.array([palette[v] for v in hs.lisa])
    x, y = st.columns([3, 1])
    x.pydeck_chart(grid_map(hs, "lisa", "", colors=cols))
    y.metric("I de Moran global", f"{moran_i:.3f}")
    y.dataframe(hs.lisa.value_counts().rename("celdas"))
    y.caption("LISA con 8 vecinos, 199 permutaciones y control FDR al 5 %.")

with tab_model:
    model, meta = load_model()
    if model is None:
        st.info("El modelo todavía no fue exportado desde Databricks (notebook 07).")
    else:
        st.write(f"**Modelo:** {meta['modelo']} · registrado en MLflow como `{meta['modelo_uri']}` · "
                 f"objetivo: anomalía térmica")
        year_m = st.select_slider("Verano a predecir", options=years, value=years[-1])
        sub = data[data.anio == year_m].dropna(subset=meta["features"]).copy()
        sub["prediccion"] = model.predict(sub[meta["features"]])
        sub["residuo"] = sub[F.TARGET] - sub["prediccion"]
        m = M.metrics(sub[F.TARGET], sub["prediccion"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("RMSE (°C)", f"{m['rmse']:.2f}"); k2.metric("MAE (°C)", f"{m['mae']:.2f}")
        k3.metric("R²", f"{m['r2']:.3f}")
        k4.metric("Uso", "prueba" if year_m > M.CUTOFF_YEAR else "entrenamiento")
        l, r = st.columns(2)
        l.caption("Anomalía predicha (°C)")
        l.pydeck_chart(grid_map(sub, "prediccion", "RdBu_r", symmetric=True))
        r.caption("Residuo: observada menos predicha (°C)")
        r.pydeck_chart(grid_map(sub, "residuo", "RdBu_r", symmetric=True))
        st.subheader("Comparación de modelos en Databricks")
        st.dataframe(pd.DataFrame(meta["resultados"]).set_index("modelo").round(3), width="stretch")
        if (DATA / "mapa_prediccion.png").exists():
            st.image(str(DATA / "mapa_prediccion.png"), caption="Inferencia batch con Spark (notebook 06)")

with tab_arch:
    st.graphviz_chart("""
digraph G {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f2f2f2", fontname="Helvetica"];
  stac [label="Catálogo STAC\\nPlanetary Computer"]; cog [label="Landsat C2 L2\\nCOG en la nube"];
  bronze [label="Bronze\\nmetadatos y enlaces", fillcolor="#e8d3b9"];
  silver [label="Silver\\nceldas de 90 m por escena\\n(Spark mapInPandas)", fillcolor="#d9d9d9"];
  gold [label="Gold\\ncompuesto de verano 270 m", fillcolor="#f6e58d"];
  feat [label="Features\\nSpark SQL"]; ml [label="Modelos\\nOptuna + MLflow"];
  inf [label="Inferencia batch\\nUDF de Spark"]; app [label="Esta aplicación\\nStreamlit", fillcolor="#c7ecee"];
  stac -> bronze; cog -> silver; bronze -> silver -> gold -> feat -> ml -> inf; gold -> app; ml -> app;
}""")
    st.markdown("""
- **Una sola fuente:** Landsat 8 y 9 Collection 2 Level-2 (USGS), leída como COG sin descargar escenas completas.
- **Databricks:** Spark reparte una escena por tarea; Delta Lake guarda Bronze, Silver y Gold en Unity Catalog.
- **Job como código:** `databricks.yml` orquesta las siete tareas.
- **Código:** [github.com/wilder14-eslu/teledeteccion-cloud](https://github.com/wilder14-eslu/teledeteccion-cloud)
""")
