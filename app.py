from flask import Flask, render_template, request
import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # draw plots without a GUI (needed inside a web server)
import matplotlib.pyplot as plt
import io
import base64
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

app = Flask(__name__)


model = joblib.load('house_model.pkl')
scaler = joblib.load('scaler.pkl')

feature_columns = [
    'housing_median_age',
    'total_rooms',
    'total_bedrooms',
    'median_income',
    'ocean_proximity_INLAND',
    'ocean_proximity_ISLAND',
    'ocean_proximity_NEAR BAY',
    'ocean_proximity_NEAR OCEAN'
]

df_sample = pd.read_csv('house.csv').head(10)


def create_plot():
    """Actual vs predicted prices on the same test split that train.py uses."""
    df = pd.read_csv('house.csv')
    df = df.drop(['longitude', 'latitude', 'population', 'households'], axis=1)
    X = df.drop('median_house_value', axis=1)
    y = df['median_house_value']
    X = X.fillna(X.mean(numeric_only=True))
    X = pd.get_dummies(X, drop_first=True)[feature_columns]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(scaler.transform(X_test))

    plt.figure(figsize=(7, 4.5))
    plt.scatter(y_test, y_pred, alpha=0.3, s=10)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual price, $')
    plt.ylabel('Predicted price, $')
    plt.title(f'Test set: actual vs predicted (R² = {r2_score(y_test, y_pred):.2f})')
    plt.tight_layout()

    img = io.BytesIO()
    plt.savefig(img, format='png')
    plt.close()
    return base64.b64encode(img.getvalue()).decode()


# The plot does not depend on user input, so build it once at startup
GRAPH = create_plot()


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    graph = GRAPH

    if request.method == 'POST':
        try:
            data = dict.fromkeys(feature_columns, 0)

            data['housing_median_age'] = float(request.form['age'])
            data['total_rooms'] = float(request.form['rooms'])
            data['total_bedrooms'] = float(request.form['bedrooms'])
            data['median_income'] = float(request.form['income'])

            ocean = request.form['ocean']
            col = f"ocean_proximity_{ocean}"

            if col in data:
                data[col] = 1

            df = pd.DataFrame([data])
            df_scaled = scaler.transform(df)

            prediction = f"{model.predict(df_scaled)[0]:,.0f}"

        except (KeyError, ValueError):
            prediction = "Ошибка ввода"

    return render_template(
        'index.html',
        prediction=prediction,
        tables=[df_sample.to_html(classes='table table-striped', index=False)],
        graph=graph
    )


if __name__ == '__main__':
    app.run(debug=True)