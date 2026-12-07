import pytest

from house_price.data import FEATURES
from house_price.schema import District, ValidationError


def test_parse_and_convert_to_totals(district_data):
    district = District.parse({**district_data, 'ocean_proximity': 'near bay'})
    frame = district.to_frame()

    assert list(frame.columns) == FEATURES
    row = frame.iloc[0]
    assert row['total_rooms'] == 2000
    assert row['total_bedrooms'] == pytest.approx(440)
    assert row['population'] == 1200
    assert row['ocean_proximity'] == 'NEAR BAY'


def test_form_strings_and_decimal_comma(district_data):
    form = {key: str(value) for key, value in district_data.items()}
    form['median_income'] = '4,5'

    assert District.parse(form).median_income == 4.5


@pytest.mark.parametrize(('field', 'value', 'message'), [
    ('median_income', '', 'required'),
    ('median_income', 'abc', 'must be a number'),
    ('latitude', 55.75, 'must be between'),
    ('households', 0, 'must be between'),
    ('ocean_proximity', 'MARS', 'must be one of'),
])
def test_invalid_values(district_data, field, value, message):
    with pytest.raises(ValidationError) as error:
        District.parse({**district_data, field: value})

    assert message in error.value.errors[field]


def test_bedrooms_cannot_exceed_rooms(district_data):
    with pytest.raises(ValidationError) as error:
        District.parse({**district_data, 'rooms_per_household': 2, 'bedrooms_per_household': 3})

    assert 'bedrooms_per_household' in error.value.errors


def test_all_errors_are_reported_at_once():
    with pytest.raises(ValidationError) as error:
        District.parse({})

    assert len(error.value.errors) == 9
