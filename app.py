"""Web interface and JSON API for the house price model.

    python -m house_price.train   # once, creates models/model.joblib
    flask --app app run
"""

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from house_price import model as model_io
from house_price.data import OCEAN_PROXIMITY
from house_price.schema import CITIES, DEFAULTS, FIELDS, District, ValidationError


def create_app(model_path=model_io.MODEL_PATH, metrics_path=model_io.METRICS_PATH):
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    pipeline = model_io.load(model_path) if Path(model_path).exists() else None
    metrics = model_io.load_metrics(metrics_path)

    def predict(district):
        return int(round(float(pipeline.predict(district.to_frame())[0]), -2))

    @app.route('/', methods=['GET', 'POST'])
    def index():
        values, errors, price = dict(DEFAULTS), {}, None
        if request.method == 'POST':
            values.update(request.form.to_dict())
            try:
                district = District.parse(request.form)
            except ValidationError as error:
                errors = error.errors
            else:
                price = predict(district) if pipeline else None
        return render_template(
            'index.html',
            fields=FIELDS, values=values, errors=errors, price=price,
            cities=CITIES, ocean_options=OCEAN_PROXIMITY,
            metrics=metrics, model_ready=pipeline is not None,
        )

    @app.post('/api/predict')
    def api_predict():
        if pipeline is None:
            return jsonify(error='Model is not trained yet'), 503
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='Send a JSON object'), 400
        try:
            district = District.parse(data)
        except ValidationError as error:
            return jsonify(errors=error.errors), 400
        return jsonify(
            predicted_median_value=predict(district),
            model=metrics['best_model'] if metrics else None,
            input=district.as_dict(),
        )

    @app.get('/health')
    def health():
        if pipeline is None:
            return jsonify(status='model missing'), 503
        return jsonify(status='ok')

    return app


app = create_app()

if __name__ == '__main__':
    app.run(debug=True)
