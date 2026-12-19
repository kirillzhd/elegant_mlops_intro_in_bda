import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder


def read_listings():
    s3 = boto3.client(
        's3',
        endpoint_url=os.getenv('S3_ENDPOINT_URL', 'https://storage.yandexcloud.net'),
        region_name=os.getenv('AWS_DEFAULT_REGION', 'ru-central1')
    )
    bucket = os.getenv('S3_BUCKET', 'mlops26-course-bucket')
    key = os.getenv('S3_KEY', 'prepared/listings.csv')

    response = s3.get_object(Bucket=bucket, Key=key)
    with response['Body'] as body:
        df_airbnb = pd.read_csv(body, dtype={'listing_id': 'string'})

    return df_airbnb


def prepare_data(df_airbnb):
    columns = [
        'latitude', 'longitude', 'accommodates', 'bathrooms',
        'bedrooms', 'beds', 'minimum_nights', 'room_type', 'price'
    ]
    df_model = df_airbnb[['listing_id'] + columns].dropna().copy()
    X = df_model.drop(columns=['listing_id', 'price'])
    y = df_model['price']

    groups = df_model['listing_id']
    return X, y, groups


def split_data(X, y, groups):
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    return X_train, X_test, y_train, y_test


def build_pipeline(model):
    nights_log = FunctionTransformer(np.log1p)
    room_encoder = OneHotEncoder(
        drop='first', handle_unknown='ignore', sparse_output=False
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ('nights_log', nights_log, ['minimum_nights']),
            ('room_ohe', room_encoder, ['room_type'])
        ],
        remainder='passthrough'
    )
    model_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    return model_pipeline


def save_pipeline(model_pipeline, model_path):
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=model_path.parent, delete=False) as file:
        temp_path = Path(file.name)
    try:
        with temp_path.open('wb') as file:
            pickle.dump(model_pipeline, file)
        temp_path.replace(model_path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    df_airbnb = read_listings()
    X, y, groups = prepare_data(df_airbnb)
    X_train, X_test, y_train, y_test = split_data(X, y, groups)

    model_pipeline = build_pipeline(LinearRegression())
    model_pipeline.fit(X_train, y_train)
    y_pred = model_pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f'MAE: {mae:.2f}')
    print(f'R²: {r2:.3f}')

    model_path = Path(os.getenv('MODEL_PATH', 'models/model.pkl'))
    save_pipeline(model_pipeline, model_path)
    print(f'Модель сохранена: {model_path}')


if __name__ == '__main__':
    main()
