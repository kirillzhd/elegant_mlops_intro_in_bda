import pickle
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from api.app import app
from train import build_pipeline, prepare_data, read_listings, save_pipeline

# Попросил Astra 6.2 составить синтетический датасет для запуска локальных тестов без подключения к s3 на основе датасета listings.csv
@pytest.fixture
def listings():
    return pd.DataFrame({
        'listing_id': ['101', '101', '202', '303', '404', '505'],
        'latitude': [51.43, 51.43, 51.51, 51.48, 51.55, 51.40],
        'longitude': [-0.16, -0.16, -0.1, 0.1, 0.05, 0.1],
        'accommodates': [2, 2, 3, 1, 4, 2],
        'bathrooms': [1, 1, 1, 1, 2, 1],
        'bedrooms': [1, 1, 1, 0, 2, 1],
        'beds': [1, 1, 2, 1, 3, None],
        'minimum_nights': [1, 2, 2, 1, 5, 3],
        'room_type': ['Entire home/apt', 'Entire home/apt', 'Private room',
                      'Private room', 'Entire home/apt', 'Private room'],
        'price': [130, 140, 110, 75, 250, 90]
    })


@pytest.fixture
def fitted_model(listings):
    X, y, _ = prepare_data(listings)
    model = build_pipeline(LinearRegression())
    model.fit(X, y)
    return model, X


def test_read_and_prepare(listings, monkeypatch):

    monkeypatch.setenv('S3_BUCKET', 'test-bucket')
    monkeypatch.setenv('S3_KEY', 'prepared/listings.csv')
    csv = listings.to_csv(index=False).encode()

    with patch('train.boto3.client') as client:
        s3 = client.return_value
        s3.get_object.return_value = {'Body': BytesIO(csv)}
        df = read_listings()


    s3.get_object.assert_called_once_with(Bucket='test-bucket', Key='prepared/listings.csv')
    X, y, groups = prepare_data(df)

    # проверяем корректную размерность датасета
    assert X.shape == (5, 8)

    # смотрим, есть ли таргет и listinng_id для группировки
    assert 'listing_id' not in X and 'price' not in X

    # проверяем, что целевая переменная не содержит цен для прогноза вне синтетического датасета
    assert y.tolist() == [130, 140, 110, 75, 250]

    # eq listing_id
    assert groups.tolist() == ['101', '101', '202', '303', '404']


def test_transformations_and_predictions(fitted_model):

    model, X = fitted_model
    prepared = model['preprocessor'].transform(X)

    np.testing.assert_allclose(prepared[:, 0], np.log1p(X['minimum_nights']))

    np.testing.assert_array_equal(prepared[:, 1], [0, 0, 1, 1, 0])

    assert len(model.predict(X)) == len(X)


def test_save_and_load(fitted_model, tmp_path):

    model, X = fitted_model
    path = tmp_path / 'model.pkl'
    save_pipeline(model, path)

    with path.open('rb') as file:
        loaded = pickle.load(file)

    # после загрузки прогнозы на тех же данных должны совпасть с исходными в пределах погрешности.
    np.testing.assert_allclose(loaded.predict(X), model.predict(X))


def test_predict(fitted_model, tmp_path, monkeypatch):
    model, X = fitted_model
    path = tmp_path / 'model.pkl'
    save_pipeline(model, path)
    monkeypatch.setenv('MODEL_PATH', str(path))

    with TestClient(app) as client:
        response = client.post('/predict', json=X.iloc[0].to_dict())

        # ожидаем успешный запрос http = 200 
        assert response.status_code == 200

        assert response.json()['prediction'] == pytest.approx(model.predict(X.head(1))[0])
