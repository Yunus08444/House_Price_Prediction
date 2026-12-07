# California House Price Prediction

[![CI](https://github.com/Yunus08444/House_Price_Prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/Yunus08444/House_Price_Prediction/actions/workflows/ci.yml)

Machine learning project that predicts the median home value of a California district.
Three regression models are compared with cross-validation, the best one is served by a
Flask web app with a form and a JSON API.

**Live demo:** https://house-price-prediction-plbp.onrender.com (free instance: the first
request after a pause can take up to a minute).

![Web app](docs/screenshot.png)

## Results

California Housing dataset (`house.csv`): 20 640 districts from the 1990 census.
80/20 train/test split (`random_state=42`); models are compared by 3-fold cross-validated
RMSE on the training part, the test part is used only for the final numbers.

| Model | CV RMSE | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| Linear Regression (baseline) | $67,940 | $69,127 | $49,645 | 0.635 |
| Random Forest | $50,969 | $49,746 | $31,943 | 0.811 |
| **Gradient Boosting** (used) | **$46,384** | **$46,260** | **$30,579** | **0.837** |

What helped:

- **All features, including location.** Latitude and longitude carry a lot of signal
  (coast vs. inland); tree models use them well, a linear model cannot.
- **Ratio features** — rooms per household, bedrooms per room, people per household.
  Raw totals mostly describe how big a district is, not how expensive.
- **One pipeline.** Imputation of missing `total_bedrooms`, scaling, one-hot encoding and
  the model are a single scikit-learn `Pipeline`, saved as one file. The web app cannot
  drift from the training code.

Limitations: values in the dataset are capped at $500,000 (the vertical line on the right
of the plot), so the model underestimates the most expensive districts; prices are in
1990 dollars.

## How it works

```
house.csv ──► data.py ──► model.py: Pipeline ──► train.py ──► models/model.joblib
              load,       ratio features,       compare by CV,   models/metrics.json
              validate    impute, scale,        evaluate on      static/predictions.png
                          one-hot, regressor    test set
                                                                      │
web form / JSON ──► schema.py: validate input ──► app.py ◄────────────┘
```

The form asks for per-home averages (rooms per home, people per home), which are easier
to reason about than district totals; `schema.py` converts them to the columns the model
was trained on and validates ranges.

## Running locally

```bash
git clone https://github.com/Yunus08444/House_Price_Prediction.git
cd House_Price_Prediction
python -m venv .venv
.venv\Scripts\activate          # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

python -m house_price.train     # ~15 seconds, prints the comparison table
flask --app app run             # http://127.0.0.1:5000
```

## JSON API

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude": 37.77, "longitude": -122.42, "ocean_proximity": "NEAR BAY",
       "median_income": 6, "housing_median_age": 30, "rooms_per_household": 5,
       "bedrooms_per_household": 1.1, "people_per_household": 3, "households": 400}'
```

```json
{"predicted_median_value": 304600, "model": "Gradient Boosting", "input": {...}}
```

Invalid input returns `400` with an error for every field, e.g.
`{"errors": {"median_income": "must be between 0.5 and 15"}}`. `GET /health` reports
whether the model is loaded.

## Tests

```bash
pytest --cov=house_price --cov=app
ruff check .
```

27 tests (96% coverage): data loading, feature engineering, input validation, model
quality threshold (R² > 0.8), saving and loading, the web form and the API.
GitHub Actions runs the linter, the tests and a full training run on every push.

## Deployment

`render.yaml` deploys the app to Render for free (**New → Blueprint** in the Render
dashboard): the model is trained during the build, gunicorn serves it.

## Project structure

```
house_price/
  data.py       dataset loading, feature lists, ratio features
  model.py      candidate models, pipeline, metrics, save/load
  train.py      training CLI: python -m house_price.train
  schema.py     validation of user input, conversion to model features
app.py          Flask app: form, /api/predict, /health
templates/      page templates
static/         styles and the actual-vs-predicted plot
tests/          pytest suite
```

## Tech stack

Python 3.13, pandas, scikit-learn, matplotlib, Flask, gunicorn, pytest, ruff, GitHub Actions.
