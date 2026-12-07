"""User input for one district, validated and converted to model features.

People think in averages ("3 bedrooms per home"), while the dataset stores
district totals, so the form asks for averages and multiplies them by the
number of households.
"""

from dataclasses import asdict, dataclass

import pandas as pd

from .data import FEATURES, OCEAN_PROXIMITY

# name: (label, min, max); limits follow the ranges seen in the dataset
FIELDS = {
    'longitude': ('Longitude', -124.5, -114.0),
    'latitude': ('Latitude', 32.5, 42.0),
    'housing_median_age': ('Median age of homes, years', 1, 52),
    'median_income': ('Median income, $10k per year', 0.5, 15),
    'rooms_per_household': ('Rooms per home', 1, 15),
    'bedrooms_per_household': ('Bedrooms per home', 0.5, 6),
    'people_per_household': ('People per home', 1, 10),
    'households': ('Homes in the district', 1, 6000),
}

# Presets for the form: (latitude, longitude, ocean proximity)
CITIES = {
    'San Francisco': (37.77, -122.42, 'NEAR BAY'),
    'San Jose': (37.34, -121.89, '<1H OCEAN'),
    'Los Angeles': (34.05, -118.24, '<1H OCEAN'),
    'San Diego': (32.72, -117.16, 'NEAR OCEAN'),
    'Sacramento': (38.58, -121.49, 'INLAND'),
    'Fresno': (36.74, -119.79, 'INLAND'),
}

DEFAULTS = {
    'longitude': -118.24,
    'latitude': 34.05,
    'housing_median_age': 30,
    'median_income': 4.0,
    'rooms_per_household': 5.0,
    'bedrooms_per_household': 1.1,
    'people_per_household': 3.0,
    'households': 400,
    'ocean_proximity': '<1H OCEAN',
}


class ValidationError(ValueError):
    def __init__(self, errors):
        super().__init__('; '.join(f'{field}: {message}' for field, message in errors.items()))
        self.errors = errors


@dataclass(frozen=True)
class District:
    longitude: float
    latitude: float
    housing_median_age: float
    median_income: float
    rooms_per_household: float
    bedrooms_per_household: float
    people_per_household: float
    households: float
    ocean_proximity: str

    @classmethod
    def parse(cls, data):
        """Build from a form or JSON mapping; raise ValidationError listing every problem."""
        values, errors = {}, {}
        for name, (_label, low, high) in FIELDS.items():
            raw = data.get(name)
            if raw is None or str(raw).strip() == '':
                errors[name] = 'required'
                continue
            try:
                value = float(str(raw).replace(',', '.'))
            except ValueError:
                errors[name] = 'must be a number'
                continue
            if not low <= value <= high:
                errors[name] = f'must be between {low:g} and {high:g}'
                continue
            values[name] = value

        ocean = str(data.get('ocean_proximity', '')).strip().upper()
        if ocean not in OCEAN_PROXIMITY:
            errors['ocean_proximity'] = f'must be one of: {", ".join(OCEAN_PROXIMITY)}'
        values['ocean_proximity'] = ocean

        if 'bedrooms_per_household' in values and 'rooms_per_household' in values \
                and values['bedrooms_per_household'] > values['rooms_per_household']:
            errors['bedrooms_per_household'] = 'cannot be more than rooms per home'

        if errors:
            raise ValidationError(errors)
        return cls(**values)

    def to_frame(self):
        """One-row DataFrame with the columns the model was trained on."""
        households = self.households
        row = {
            'longitude': self.longitude,
            'latitude': self.latitude,
            'housing_median_age': self.housing_median_age,
            'total_rooms': self.rooms_per_household * households,
            'total_bedrooms': self.bedrooms_per_household * households,
            'population': self.people_per_household * households,
            'households': households,
            'median_income': self.median_income,
            'ocean_proximity': self.ocean_proximity,
        }
        return pd.DataFrame([row], columns=FEATURES)

    def as_dict(self):
        return asdict(self)
