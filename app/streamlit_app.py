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
import plotly.graph_objects as go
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


# --- Capa de visualización -------------------------------------------------------------

ENGINE_PYDECK = "Pydeck (WebGL)"
ENGINE_PLOTLY = "Plotly (compatible)"
MAX_WEBGL_POINTS = 30_000  # por encima, el mapa WebGL se muestrea (solo el dibujo, no las métricas)

LISA_ORDER = ["Alto-Alto", "Bajo-Bajo", "Alto-Bajo", "Bajo-Alto", "No significativo"]
LISA_COLORS = {"Alto-Alto": (215, 25, 28), "Bajo-Bajo": (44, 123, 182), "Alto-Bajo": (253, 174, 97),
               "Bajo-Alto": (171, 217, 233), "No significativo": (220, 220, 220)}


def color_limits(values: pd.Series, symmetric: bool) -> tuple[float, float]:
    # Escala robusta (percentiles 2 y 98); simétrica alrededor de 0 para anomalías y residuos
    lo, hi = values.quantile([0.02, 0.98])
    if symmetric:
        lim = max(abs(lo), abs(hi))
        lo, hi = -lim, lim
    return float(lo), float(hi)


def pydeck_map(df: pd.DataFrame, col: str, cmap: str, label: str, symmetric: bool = False,
               categorical: bool = False) -> pdk.Deck:
    d = df[["lon", "lat", col]].copy()
    if len(d) > MAX_WEBGL_POINTS:
        d = d.sample(MAX_WEBGL_POINTS, random_state=0)  # solo para dibujar más rápido
    if categorical:
        rgb = np.array([LISA_COLORS[v] for v in d[col]])
        d["valor"] = d[col].astype(str)
    else:
        lo, hi = color_limits(d[col], symmetric)
        rgb = colorize(d[col].to_numpy(), cmap, lo, hi)
        d["valor"] = d[col].round(2)
    d["r"], d["g"], d["b"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    layer = pdk.Layer("ScatterplotLayer", d, get_position=["lon", "lat"], get_radius=135,
                      get_fill_color=["r", "g", "b", 200], pickable=True, radius_units="meters")
    view = pdk.ViewState(latitude=float(d.lat.mean()), longitude=float(d.lon.mean()), zoom=9.3)
    return pdk.Deck(layers=[layer], initial_view_state=view, map_style="light",
                    tooltip={"text": f"{label}: {{valor}}"})


def mpl_colorscale(cmap: str, n: int = 11) -> list:
    # Convierte un mapa de colores de matplotlib en una escala de Plotly (mismos colores en ambos motores)
    cm = matplotlib.colormaps[cmap]
    return [[i / (n - 1), matplotlib.colors.to_hex(cm(i / (n - 1)))] for i in range(n)]


def plotly_map(df: pd.DataFrame, col: str, cmap: str, label: str, symmetric: bool = False,
               categorical: bool = False, height: int = 620) -> go.Figure:
    """Mapa sin WebGL: la grilla regular de 270 m se dibuja como un heatmap en coordenadas UTM.

    Plotly dibuja los heatmaps como imagen (canvas 2D), no con WebGL, y la grilla completa
    (unas 50 000 posiciones) se dibuja de una vez, así que no hace falta muestrear.
    """
    rows = np.arange(df.row270.min(), df.row270.max() + 1)
    cols = np.arange(df.col270.min(), df.col270.max() + 1)
    # Coordenadas del centro de cada fila y columna (km), a partir de las celdas observadas
    step = 0.27
    x0 = float((df.x_km - df.col270 * step).median())
    y0 = float((df.y_km + df.row270 * step).median())
    xs, ys = x0 + cols * step, y0 - rows * step
    ri = (df.row270 - rows[0]).to_numpy()
    ci = (df.col270 - cols[0]).to_numpy()
    z = np.full((len(rows), len(cols)), np.nan)
    if categorical:
        codes = {lab: i for i, lab in enumerate(LISA_ORDER)}
        z[ri, ci] = df[col].map(codes).to_numpy()
        text = np.full(z.shape, "", dtype=object)
        text[ri, ci] = df[col].to_numpy()
        n = len(LISA_ORDER)
        scale = []
        for i, lab in enumerate(LISA_ORDER):  # escala discreta: un color por categoría
            c = "rgb({},{},{})".format(*LISA_COLORS[lab])
            scale += [[i / n, c], [(i + 1) / n, c]]
        trace = go.Heatmap(x=xs, y=ys, z=z, text=text, zmin=-0.5, zmax=n - 0.5, colorscale=scale,
                           hovertemplate="%{text}<br>Este %{x:.1f} km · Norte %{y:.1f} km<extra></extra>",
                           colorbar=dict(title="LISA", tickvals=list(range(n)), ticktext=LISA_ORDER))
    else:
        z[ri, ci] = df[col].to_numpy()
        lo, hi = color_limits(df[col], symmetric)
        trace = go.Heatmap(x=xs, y=ys, z=z, zmin=lo, zmax=hi, colorscale=mpl_colorscale(cmap),
                           hovertemplate=label + ": %{z:.2f}<br>Este %{x:.1f} km · Norte %{y:.1f} km<extra></extra>",
                           colorbar=dict(title=label))
    fig = go.Figure(trace)
    fig.update_layout(height=height, margin=dict(l=60, r=10, t=10, b=50), plot_bgcolor="white",
                      xaxis=dict(title="Este (km, UTM 18 S)", showgrid=False, zeroline=False),
                      yaxis=dict(title="Norte (km)", showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1))
    return fig


def show_map(container, df: pd.DataFrame, col: str, cmap: str, label: str, symmetric: bool = False,
             categorical: bool = False, key: str = "") -> None:
    # Dibuja el mapa con el motor elegido en la barra lateral
    if st.session_state.get("engine", ENGINE_PLOTLY) == ENGINE_PYDECK:
        container.pydeck_chart(pydeck_map(df, col, cmap, label, symmetric, categorical))
    else:
        container.plotly_chart(plotly_map(df, col, cmap, label, symmetric, categorical),
                               width="stretch", key=key, config={"displaylogo": False})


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

SECTIONS = ["Mapa por verano", "Evolución 2014-2026", "Puntos calientes", "Modelo en vivo", "Arquitectura"]

with st.sidebar:
    st.radio("Motor de mapas", [ENGINE_PLOTLY, ENGINE_PYDECK], key="engine",
             help="Plotly funciona en cualquier navegador porque no usa WebGL. "
                  "Pydeck usa WebGL: es más fluido, pero falla si el navegador no tiene aceleración gráfica.")
    st.caption("Si los mapas aparecen en blanco, usa «Plotly (compatible)».")

# Navegación: a diferencia de st.tabs, solo se dibuja la sección activa,
# así nunca hay más de dos mapas en pantalla a la vez
section = st.radio("Sección", SECTIONS, horizontal=True, label_visibility="collapsed", key="section")
st.divider()

if section == "Mapa por verano":
    a, b = st.columns([1, 3])
    year = a.select_slider("Verano", options=years, value=years[-1])
    var = a.radio("Variable", list(VARIABLES), format_func=lambda k: VARIABLES[k][0])
    sub = data[data.anio == year]
    a.metric("Celdas con dato", f"{len(sub):,}")
    a.metric("Mediana de temperatura", f"{sub.lst_c.median():.1f} °C")
    a.caption("La anomalía es la temperatura de la celda menos la mediana de Lima en ese verano.")
    show_map(b, sub, var, VARIABLES[var][1], VARIABLES[var][0], symmetric=(var == "lst_anom"), key="map_year")

elif section == "Evolución 2014-2026":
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

elif section == "Puntos calientes":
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
    x, y = st.columns([3, 1])
    show_map(x, hs, "lisa", "", "Conglomerado LISA", categorical=True, key="map_lisa")
    y.metric("I de Moran global", f"{moran_i:.3f}")
    y.dataframe(hs.lisa.value_counts().rename("celdas"))
    y.caption("LISA con 8 vecinos, 199 permutaciones y control FDR al 5 %.")

elif section == "Modelo en vivo":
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
        show_map(l, sub, "prediccion", "RdBu_r", "Anomalía predicha (°C)", symmetric=True, key="map_pred")
        r.caption("Residuo: observada menos predicha (°C)")
        show_map(r, sub, "residuo", "RdBu_r", "Residuo (°C)", symmetric=True, key="map_resid")
        st.subheader("Comparación de modelos en Databricks")
        st.dataframe(pd.DataFrame(meta["resultados"]).set_index("modelo").round(3), width="stretch")
        if (DATA / "mapa_prediccion.png").exists():
            st.image(str(DATA / "mapa_prediccion.png"), caption="Inferencia batch con Spark (notebook 06)")

else:  # Arquitectura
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
