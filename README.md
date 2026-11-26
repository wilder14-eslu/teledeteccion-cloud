# Isla de calor superficial en Lima con Landsat procesado en la nube

**Grupo 6 · Estadística Espacial · Escuela Profesional de Estadística · UNMSM**
Tema 7: Integración de plataformas Cloud Computing para el análisis de Big Data en teledetección a gran escala.

Pipeline Big Data en **Databricks** (Apache Spark, Delta Lake, Unity Catalog y MLflow) que lee desde la nube las
escenas **Landsat 8-9 Collection 2 Level-2** de los veranos 2014-2026 sobre Lima Metropolitana y Callao, sin descargar
escenas completas, y las analiza con estadística espacial, geoestadística, econometría espacial y aprendizaje
automático validado espacialmente.

**Una sola fuente de datos:** todas las variables (temperatura superficial, NDVI, NDBI, MNDWI) salen de las mismas
escenas Landsat, leídas como COG desde el catálogo STAC de Microsoft Planetary Computer.

## Pregunta

¿Dónde se concentra el calor superficial de verano en Lima, cómo varió entre 2014 y 2026 y cuánto lo explican la
vegetación, el área construida y la humedad superficial?

## Arquitectura

```
Catálogo STAC (Planetary Computer) ──► 01 Bronze   metadatos y enlaces a los COG
Landsat C2 L2 en Azure (COG) ───────► 02 Silver   Spark mapInPandas: una escena por tarea,
                                                   máscara QA_PIXEL, temperatura e índices, celdas de 90 m
                                      03 Gold     mediana del verano en celdas de 270 m + máscara de agua
                                                   ──► datos/lima_lst_grilla.parquet (base única)
                                      04 Features promedios de vecinos con Spark SQL
                                      05 Modelos  lineal, Random Forest, XGBoost + Optuna, MLflow
                                      06 Inferencia UDF de Spark sobre el último verano
                                      07 App      exporta el modelo para Streamlit
```

El Job `pipeline_lima_lst` está definido como código en `databricks.yml`.

## Contenido

| Ruta | Qué es |
|---|---|
| `cuaderno_demo_lima_lst.ipynb` | Cuaderno único de la clase: ETL en vivo, exploración, geoestadística, regresión espacial, modelos y evaluación, cada método con su prueba de justificación |
| `datos/lima_lst_grilla.parquet` | Base de datos única del trabajo (celdas de 270 m por verano) |
| `datos/` | Escena de respaldo, cifras del pipeline, métricas y modelo exportado |
| `notebooks/` | Notebooks de Databricks 01 a 07 |
| `src/lima_lst/` | Paquete del proyecto: configuración, STAC, lectura raster, Gold, features y modelos |
| `app/streamlit_app.py` | Aplicación pública en Streamlit |
| `databricks.yml` | Job de siete tareas (Databricks Asset Bundle) |

## Reproducir

### Cuaderno de la clase

```powershell
python -m pip install -r requirements.txt
jupyter notebook cuaderno_demo_lima_lst.ipynb
```

Corre completo en unos 90 segundos. Con internet busca y lee una escena en vivo desde Planetary Computer; sin
internet usa la escena de respaldo de `datos/`.

### Pipeline en Databricks

Requiere la CLI de Databricks autenticada (la edición gratuita es suficiente):

```powershell
databricks bundle deploy -p DEFAULT
databricks bundle run pipeline_lima_lst -p DEFAULT
```

### Aplicación de Streamlit

Local: `streamlit run app/streamlit_app.py`. En Streamlit Community Cloud: *Create app*, repositorio
`wilder14-eslu/teledeteccion-cloud`, rama `main`, archivo `app/streamlit_app.py`.

## Base de datos

| Variable | Descripción |
|---|---|
| `celda_id`, `anio` | Clave espacial y temporal (única) |
| `row270`, `col270`, `x_km`, `y_km` | Posición en la grilla y en UTM 18 S (km) |
| `lst_c` | Temperatura superficial, mediana del verano (°C) |
| `ndvi`, `ndbi`, `mndwi` | Índices de vegetación, área construida y agua (medianas) |
| `n_escenas`, `n_px` | Escenas y píxeles de 30 m válidos |
| `frec_agua` | Frecuencia de agua según QA_PIXEL en 2014-2026 |

## Fuente

U.S. Geological Survey, Landsat 8-9 Collection 2 Level-2 (dominio público), servido por Microsoft Planetary Computer.
