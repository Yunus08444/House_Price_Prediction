"""Loading the California Housing dataset and feature engineering.

Every row of the dataset is a district (a census block group), not a single
house: the target is the median house value in that district.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / 'house.csv'

TARGET = 'median_house_value'
NUMERIC_FEATURES = [
    'longitude',
    'latitude',
    'housing_median_age',
    'total_rooms',
    'total_bedrooms',
    'population',
    'households',
    'median_income',
]
CATEGORICAL_FEATURES = ['ocean_proximity']
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
OCEAN_PROXIMITY = ['<1H OCEAN', 'INLAND', 'NEAR OCEAN', 'NEAR BAY', 'ISLAND']

# Ratios say more about a district than raw totals, which mostly reflect its size
RATIO_FEATURES = ['rooms_per_household', 'bedrooms_per_room', 'people_per_household']


def load_dataset(path=DATA_PATH):
    """Return features and target as (X, y)."""
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f'Columns missing in {path}: {sorted(missing)}')
    return df[FEATURES], df[TARGET]


def add_ratio_features(X):
    """Add per-household ratios; used as the first step of the model pipeline."""
    X = X.copy()
    households = X['households'].replace(0, np.nan)
    X['rooms_per_household'] = X['total_rooms'] / households
    X['bedrooms_per_room'] = X['total_bedrooms'] / X['total_rooms'].replace(0, np.nan)
    X['people_per_household'] = X['population'] / households
    return X
