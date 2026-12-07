from app import create_app


def test_home_page(client):
    response = client.get('/')

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'Describe a district' in html
    assert 'Gradient Boosting' in html


def test_form_prediction(client, district_data):
    response = client.post('/', data=district_data)

    html = response.get_data(as_text=True)
    assert 'Predicted median home value' in html


def test_form_shows_errors_and_keeps_values(client, district_data):
    response = client.post('/', data={**district_data, 'median_income': '99'})

    html = response.get_data(as_text=True)
    assert 'must be between 0.5 and 15' in html
    assert 'value="99"' in html
    assert 'Predicted median home value' not in html


def test_api_predict(client, district_data, trained):
    response = client.post('/api/predict', json=district_data)

    assert response.status_code == 200
    body = response.get_json()
    assert isinstance(body['predicted_median_value'], int)
    assert 15_000 < body['predicted_median_value'] < 600_000
    assert body['model'] == trained['metrics']['best_model']


def test_api_validation_error(client, district_data):
    response = client.post('/api/predict', json={**district_data, 'ocean_proximity': 'MARS'})

    assert response.status_code == 400
    assert 'ocean_proximity' in response.get_json()['errors']


def test_api_requires_json_object(client):
    response = client.post('/api/predict', data='not json', content_type='text/plain')

    assert response.status_code == 400


def test_health(client):
    assert client.get('/health').get_json() == {'status': 'ok'}


def test_app_without_trained_model(tmp_path, district_data):
    app = create_app(tmp_path / 'missing.joblib', tmp_path / 'missing.json')
    client = app.test_client()

    assert 'The model is not trained yet' in client.get('/').get_data(as_text=True)
    assert client.post('/api/predict', json=district_data).status_code == 503
    assert client.get('/health').status_code == 503
