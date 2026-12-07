import pandas as pd
import pytest

from house_price.data import FEATURES, OCEAN_PROXIMITY, TARGET, add_ratio_features, load_dataset


def test_dataset_shape_and_columns():
    X, y = load_dataset()

    assert list(X.columns) == FEATURES
    assert y.name == TARGET
    assert len(X) == len(y) == 20640
    assert set(X['ocean_proximity']) == set(OCEAN_PROXIMITY)


def test_missing_column_is_reported(tmp_path):
    path = tmp_path / 'broken.csv'
    pd.DataFrame({'median_income': [1.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match='Columns missing'):
        load_dataset(path)


def test_ratio_features():
    X = pd.DataFrame({
        'total_rooms': [10.0, 6.0],
        'total_bedrooms': [2.0, 3.0],
        'population': [8.0, 0.0],
        'households': [4.0, 0.0],
    })

    result = add_ratio_features(X)

    assert result['rooms_per_household'].tolist()[0] == 2.5
    assert result['bedrooms_per_room'].tolist() == [0.2, 0.5]
    assert result['people_per_household'].tolist()[0] == 2.0
    # No households: the ratio is unknown instead of infinite, the imputer fills it
    assert result['rooms_per_household'].isna().tolist() == [False, True]
    assert 'rooms_per_household' not in X.columns  # input is not modified
