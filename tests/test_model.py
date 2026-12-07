import json

import pandas as pd

from house_price import model as model_io
from house_price.schema import District


def test_best_model_is_chosen_by_cross_validation(trained):
    metrics = trained['metrics']
    rows = {row['model']: row for row in metrics['models']}

    assert metrics['best_model'] == min(rows, key=lambda name: rows[name]['cv_rmse'])
    assert metrics['best_model'] == 'Gradient Boosting'
    assert metrics['train_rows'] + metrics['test_rows'] == 20640


def test_model_quality(trained):
    # Guards against regressions in preprocessing; linear regression gets about 0.63
    assert trained['metrics']['test']['r2'] > 0.8
    assert trained['metrics']['test']['rmse'] < 50_000


def test_saved_files_round_trip(trained, district_data):
    saved = model_io.load(trained['model_path'])
    frame = District.parse(district_data).to_frame()

    assert saved.predict(frame)[0] == trained['pipeline'].predict(frame)[0]
    assert json.loads(trained['metrics_path'].read_text()) == trained['metrics']


def test_missing_bedrooms_are_imputed(trained, district_data):
    frame = District.parse(district_data).to_frame()
    frame.loc[0, 'total_bedrooms'] = None

    assert pd.notna(trained['pipeline'].predict(frame)[0])


def test_higher_income_means_higher_price(trained, district_data):
    def price(income):
        frame = District.parse({**district_data, 'median_income': income}).to_frame()
        return trained['pipeline'].predict(frame)[0]

    assert price(2) < price(5) < price(9)


def test_load_metrics_without_file(tmp_path):
    assert model_io.load_metrics(tmp_path / 'missing.json') is None


def test_prediction_plot_is_saved(trained):
    assert trained['plot_path'].read_bytes()[:4] == b'\x89PNG'
