"""Model pipelines, evaluation and persistence.

Preprocessing lives inside the scikit-learn pipeline, so the saved file is
everything needed to predict: no separate scaler or list of dummy columns.
"""

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    OCEAN_PROXIMITY,
    RATIO_FEATURES,
    ROOT,
    add_ratio_features,
)

MODELS_DIR = ROOT / 'models'
MODEL_PATH = MODELS_DIR / 'model.joblib'
METRICS_PATH = MODELS_DIR / 'metrics.json'

RANDOM_STATE = 42


def candidates():
    """Models compared during training, from the simplest baseline up."""
    return {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(
            n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE,
        ),
        'Gradient Boosting': HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.1, random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(estimator):
    preprocess = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()),
         NUMERIC_FEATURES + RATIO_FEATURES),
        ('cat', OneHotEncoder(categories=[OCEAN_PROXIMITY], handle_unknown='ignore'),
         CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ('ratios', FunctionTransformer(add_ratio_features)),
        ('preprocess', preprocess),
        ('model', estimator),
    ])


def evaluate(pipeline, X, y):
    predicted = pipeline.predict(X)
    return {
        'r2': round(float(r2_score(y, predicted)), 4),
        'rmse': round(float(root_mean_squared_error(y, predicted))),
        'mae': round(float(mean_absolute_error(y, predicted))),
    }


def cross_validated_rmse(pipeline, X, y, folds=3):
    scores = cross_val_score(
        pipeline, X, y, cv=folds, scoring='neg_root_mean_squared_error', n_jobs=1,
    )
    return round(float(-np.mean(scores)))


def save(pipeline, metrics, model_path=MODEL_PATH, metrics_path=METRICS_PATH):
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path, compress=3)
    Path(metrics_path).write_text(json.dumps(metrics, indent=2), encoding='utf-8')


def load(model_path=MODEL_PATH):
    return joblib.load(model_path)


def load_metrics(metrics_path=METRICS_PATH):
    path = Path(metrics_path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding='utf-8'))
