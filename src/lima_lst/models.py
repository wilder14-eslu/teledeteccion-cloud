"""Entrenamiento y evaluación de modelos de temperatura superficial (fases 8 y 9).

Problema: predecir la temperatura superficial de verano (lst_c, °C) de cada celda a
partir de sus índices espectrales, su contexto espacial y su posición.

Validación:
- temporal: se entrena con los veranos hasta ANIO_CORTE y se prueba con los siguientes;
- espacial: dentro del entrenamiento, validación cruzada por bloques de BLOCK_KM,
  para que celdas vecinas no queden a la vez en entrenamiento y validación.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CUTOFF_YEAR = 2023
BLOCK_KM = 5.4   # 20 celdas de 270 m
SEED = 42


def temporal_split(df: pd.DataFrame, cutoff: int = CUTOFF_YEAR):
    return df[df.anio <= cutoff], df[df.anio > cutoff]


def spatial_blocks(df: pd.DataFrame, km: float = BLOCK_KM) -> np.ndarray:
    bx = np.floor(df.x_km.to_numpy() / km).astype(int)
    by = np.floor(df.y_km.to_numpy() / km).astype(int)
    return bx * 100000 + by


def metrics(y, p) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))),
            "mae": float(mean_absolute_error(y, p)),
            "r2": float(r2_score(y, p))}


def base_models(n_jobs: int = -1) -> dict:
    from xgboost import XGBRegressor

    return {
        "Regresión lineal": make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                               max_features=0.5, n_jobs=n_jobs,
                                               random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                                subsample=0.8, colsample_bytree=0.8, n_jobs=n_jobs,
                                random_state=SEED),
    }


def spatial_cv(model, X, y, groups, k: int = 5) -> dict:
    """Promedio de métricas en k pliegues por bloques espaciales."""
    from sklearn.base import clone

    res = []
    for tr, va in GroupKFold(n_splits=k).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        res.append(metrics(y.iloc[va], m.predict(X.iloc[va])))
    return {k_: float(np.mean([r[k_] for r in res])) for k_ in res[0]}


def optuna_xgb(X, y, groups, n_trials: int = 20, k: int = 3, n_jobs: int = -1):
    """Busca hiperparámetros de XGBoost minimizando el RMSE de la validación espacial."""
    import optuna
    from xgboost import XGBRegressor

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 20, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10, log=True),
        }
        m = XGBRegressor(**params, n_jobs=n_jobs, random_state=SEED)
        return spatial_cv(m, X, y, groups, k)["rmse"]

    study = optuna.create_study(direction="minimize",
                                  sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials)
    return study
