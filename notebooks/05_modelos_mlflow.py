# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Entrenamiento, evaluación y registro de modelos (MLflow)
# MAGIC
# MAGIC **Problema:** predecir la anomalía térmica superficial de verano de cada celda (°C sobre o bajo
# MAGIC la mediana de Lima en ese verano, es decir, la intensidad relativa de la isla de calor) a partir
# MAGIC de sus índices espectrales, su contexto espacial y su posición. La anomalía elimina el nivel
# MAGIC propio de cada año, que depende de la fecha de las escenas y no de la ciudad.
# MAGIC
# MAGIC **Validación:**
# MAGIC - *temporal:* entrenamiento con los veranos 2014 a 2023 y prueba con 2024 a 2026;
# MAGIC - *espacial:* dentro del entrenamiento, validación cruzada por bloques de 5,4 km.
# MAGIC
# MAGIC **Modelos:** regresión lineal (referencia), Random Forest y XGBoost ajustado con Optuna.
# MAGIC Cada corrida queda registrada en MLflow y el mejor modelo se registra en Unity Catalog.

# COMMAND ----------

# MAGIC %pip install -q "xgboost>=2.0" "optuna>=3.5" "scikit-learn>=1.3" "pyproj>=3.6" "mlflow>=2.12"

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import sys
import time

import mlflow
import pandas as pd
from mlflow.models import infer_signature

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from lima_lst import config as C
from lima_lst import features as F
from lima_lst import models as M

FEATURES_TABLE = f"{C.CATALOG}.{C.SCHEMA}.gold_features"
UC_MODEL = f"{C.CATALOG}.{C.SCHEMA}.modelo_lst"
CV_SAMPLE = 60_000   # filas para validación cruzada y Optuna
N_TRIALS = 25

user = spark.sql("SELECT current_user()").first()[0]
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment(f"/Users/{user}/lima_lst_modelos")

data = spark.table(FEATURES_TABLE).toPandas().dropna(subset=F.FEATURES + [F.TARGET])
data.attrs = {}  # quita métricas del plan de Spark Connect
train_df, test_df = M.temporal_split(data)
print(f"Entrenamiento: {len(train_df):,} filas ({train_df.anio.min()}-{train_df.anio.max()})")
print(f"Prueba: {len(test_df):,} filas ({test_df.anio.min()}-{test_df.anio.max()})")

sample = train_df.sample(min(CV_SAMPLE, len(train_df)), random_state=M.SEED)
Xm, ym, gm = sample[F.FEATURES], sample[F.TARGET], M.spatial_blocks(sample)
Xtr, ytr = train_df[F.FEATURES], train_df[F.TARGET]
Xte, yte = test_df[F.FEATURES], test_df[F.TARGET]

# COMMAND ----------

# MAGIC %md
# MAGIC ## Modelos base

# COMMAND ----------

results, fitted = [], {}
for name, model in M.base_models().items():
    with mlflow.start_run(run_name=name):
        t0 = time.time()
        cv = M.spatial_cv(model, Xm, ym, gm)
        model.fit(Xtr, ytr)
        test_m = M.metrics(yte, model.predict(Xte))
        mlflow.log_params({"modelo": name, "anio_corte": M.CUTOFF_YEAR, "bloque_km": M.BLOCK_KM})
        mlflow.log_metrics({**{f"cv_{k}": v for k, v in cv.items()},
                            **{f"test_{k}": v for k, v in test_m.items()},
                            "segundos": time.time() - t0})
        fitted[name] = model
        results.append({"modelo": name, **{f"cv_{k}": v for k, v in cv.items()},
                           **{f"test_{k}": v for k, v in test_m.items()}})
display(pd.DataFrame(results))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optimización de XGBoost con Optuna

# COMMAND ----------

from xgboost import XGBRegressor

with mlflow.start_run(run_name="XGBoost Optuna") as run:
    t0 = time.time()
    study = M.optuna_xgb(Xm, ym, gm, n_trials=N_TRIALS)
    best = XGBRegressor(**study.best_params, n_jobs=-1, random_state=M.SEED)
    cv = M.spatial_cv(best, Xm, ym, gm)
    best.fit(Xtr, ytr)
    test_m = M.metrics(yte, best.predict(Xte))
    mlflow.log_params({**study.best_params, "modelo": "XGBoost Optuna", "n_trials": N_TRIALS})
    mlflow.log_metrics({**{f"cv_{k}": v for k, v in cv.items()},
                        **{f"test_{k}": v for k, v in test_m.items()},
                        "segundos": time.time() - t0})
    fitted["XGBoost Optuna"] = best
    results.append({"modelo": "XGBoost Optuna", **{f"cv_{k}": v for k, v in cv.items()},
                       **{f"test_{k}": v for k, v in test_m.items()}})
    optuna_run_id = run.info.run_id

# El modelo final se elige con la validación espacial del entrenamiento (cv_rmse);
# la prueba 2024-2026 solo se reporta, para que siga siendo una evaluación independiente.
table = pd.DataFrame(results).sort_values("cv_rmse")
display(table)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Registro del mejor modelo en Unity Catalog
# MAGIC Criterio de selección: menor RMSE en la validación cruzada por bloques espaciales (2014-2023).

# COMMAND ----------

best_name = table.iloc[0]["modelo"]
final = fitted[best_name]
signature = infer_signature(Xte.head(100), final.predict(Xte.head(100)))
with mlflow.start_run(run_name=f"Registro: {best_name}"):
    mlflow.log_params({"modelo": best_name})
    mlflow.log_metrics({k: float(v) for k, v in table.iloc[0].items() if k != "modelo"})
    info = mlflow.sklearn.log_model(final, artifact_path="modelo", signature=signature,
                                    input_example=Xte.head(5))
try:
    version = mlflow.register_model(info.model_uri, UC_MODEL)
    print(f"Registrado {UC_MODEL} versión {version.version} ({best_name})")
    model_uri = f"models:/{UC_MODEL}/{version.version}"
except Exception as e:  # p. ej., permisos de Unity Catalog
    print("No se pudo registrar en Unity Catalog:", e)
    model_uri = info.model_uri

# Importancia de variables del modelo final (si es de árboles)
if hasattr(final, "feature_importances_"):
    imp = pd.Series(final.feature_importances_, index=F.FEATURES).sort_values(ascending=False)
    display(imp.rename("importancia").reset_index())

out = {"modelo_final": best_name, "modelo_uri": model_uri,
          "filas_entrenamiento": len(train_df), "filas_prueba": len(test_df),
          "resultados": table.to_dict(orient="records"),
          "optuna_mejores_parametros": study.best_params}
with open(f"{C.VOLUME_PATH}/resultados_modelos.json", "w") as fh:
    json.dump(out, fh, indent=2, ensure_ascii=False, default=float)
try:
    dbutils.jobs.taskValues.set(key="modelo_uri", value=model_uri)
except Exception:
    pass
print(json.dumps(out, indent=2, ensure_ascii=False, default=float))
