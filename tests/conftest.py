import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

from app import create_app
from house_price.train import train


@pytest.fixture(scope='session')
def trained(tmp_path_factory):
    """A real model trained once per test run (two fast candidates)."""
    folder = tmp_path_factory.mktemp('model')
    paths = {
        'model_path': folder / 'model.joblib',
        'metrics_path': folder / 'metrics.json',
        'plot_path': folder / 'predictions.png',
    }
    pipeline, metrics = train(
        **paths,
        models={
            'Linear Regression': LinearRegression(),
            'Gradient Boosting': HistGradientBoostingRegressor(max_iter=200, random_state=42),
        },
        log=lambda *args: None,
    )
    return {'pipeline': pipeline, 'metrics': metrics, **paths}


@pytest.fixture
def client(trained):
    app = create_app(trained['model_path'], trained['metrics_path'])
    app.testing = True
    return app.test_client()


@pytest.fixture
def district_data():
    return {
        'latitude': 37.77,
        'longitude': -122.42,
        'ocean_proximity': 'NEAR BAY',
        'median_income': 4,
        'housing_median_age': 30,
        'rooms_per_household': 5,
        'bedrooms_per_household': 1.1,
        'people_per_household': 3,
        'households': 400,
    }
