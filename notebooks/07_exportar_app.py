# Databricks notebook source
# MAGIC %md
# MAGIC # 07 · Exportación para la aplicación pública (Streamlit)
# MAGIC
# MAGIC Toma el modelo registrado en MLflow / Unity Catalog y lo guarda como archivo
# MAGIC (`modelo_lst.json`, formato nativo de XGBoost, o `modelo_lst.joblib` si es otro
# MAGIC modelo de scikit-learn) junto con sus metadatos. La aplicación de Streamlit
# MAGIC Community Cloud carga ese archivo y la base Gold, sin conectarse a Databricks.

# COMMAND ----------

# MAGIC %pip install -q "xgboost>=2.0" "scikit-learn>=1.3" "pyproj>=3.6" "mlflow>=2.12" joblib

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import os
import shutil
import sys

import joblib
import mlflow
import sklearn
import xgboost

sys.path.insert(0, os.path.abspath(os.path.join(os.getcwd(), "..", "src")))
from lima_lst import config as C
from lima_lst import features as F

mlflow.set_registry_uri("databricks-uc")
with open(f"{C.VOLUME_PATH}/resultados_modelos.json") as fh:
    results = json.load(fh)
model_uri = results["modelo_uri"]
print("Modelo:", model_uri)
model = mlflow.sklearn.load_model(model_uri)

meta = {"modelo": results["modelo_final"], "modelo_uri": model_uri, "features": F.FEATURES,
        "objetivo": F.TARGET, "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
        "resultados": results["resultados"]}
if isinstance(model, xgboost.XGBRegressor):
    model.save_model("/tmp/modelo_lst.json")
    shutil.copyfile("/tmp/modelo_lst.json", f"{C.VOLUME_PATH}/modelo_lst.json")
    meta["archivo"] = "modelo_lst.json"
else:
    joblib.dump(model, "/tmp/modelo_lst.joblib")
    shutil.copyfile("/tmp/modelo_lst.joblib", f"{C.VOLUME_PATH}/modelo_lst.joblib")
    meta["archivo"] = "modelo_lst.joblib"
with open(f"{C.VOLUME_PATH}/modelo_meta.json", "w") as fh:
    json.dump(meta, fh, indent=2, ensure_ascii=False, default=float)
print(json.dumps({k: v for k, v in meta.items() if k != "resultados"}, indent=2))
