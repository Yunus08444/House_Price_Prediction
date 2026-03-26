from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64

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
    x = np.random.randint(20000, 100000, 100)
    y = x + np.random.randint(-10000, 10000, 100)

    plt.figure()
    plt.scatter(x, y, alpha=0.4)
    plt.plot([x.min(), x.max()], [x.min(), x.max()])

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)

    graph_url = base64.b64encode(img.getvalue()).decode()
    plt.close()

    return graph_url


@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    graph = create_plot()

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

            prediction = model.predict(df_scaled)[0]

        except:
            prediction = "Ошибка ввода"

    return render_template(
        'index.html',
        prediction=prediction,
        tables=[df_sample.to_html(classes='table table-striped', index=False)],
        graph=graph
    )


if __name__ == '__main__':
    app.run(debug=True)