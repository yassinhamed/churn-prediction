from fastapi.testclient import TestClient
from api import ALLOWED_ORIGINS, app

client = TestClient(app)


def example_from_schema():
    fields = client.get('/schema').json()['fields']
    return {f['name']: f['default'] for f in fields}


def test_schema_not_empty():
    assert len(client.get('/schema').json()['fields']) > 0


def test_predict_accepts_schema_defaults():
    r = client.post('/predict', json=example_from_schema())
    assert r.status_code == 200
    body = r.json()
    assert body['churn'] in (0, 1)
    assert 0.0 <= body['probabilite'] <= 1.0


def test_predict_rejects_missing_fields():
    assert client.post('/predict', json={}).status_code == 422


def test_health_has_version_and_model():
    body = client.get('/health').json()
    assert body['status'] == 'ok'
    assert body['version'] and body['modele']


def test_cors_allows_github_pages():
    origin = ALLOWED_ORIGINS[0]
    r = client.get('/health', headers={'Origin': origin})
    assert r.headers.get('access-control-allow-origin') == origin


def test_model_quality_floor():
    # le F1 enregistré ne doit jamais tomber sous 0.40
    assert client.get('/health').json()['f1'] >= 0.40
