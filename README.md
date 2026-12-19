# Прогноз цены за ночь в Airbnb

В `train.ipynb` обучаем линейную регрессию на данных из `s3://mlops26-course-bucket/prepared/listings.csv`. В тестовую выборку выделяем 20% уникальных объявлений, чтобы снимки одного жилья за разные даты оставались в одной выборке. На тесте MAE = 118,60 и R² = 0,142. В `pipeline.ipynb` объединяем обработку признаков и модель в один пайплайн.

## Запуск

Для доступа к S3 задайте переменные окружения `AWS_ACCESS_KEY_ID` (идентификатор ключа) и `AWS_SECRET_ACCESS_KEY` (секретный ключ). Запустите Docker Desktop и из папки с `compose.yaml` выполните:

```sh
docker compose up --build
```

Сервис `train` запустит `docker/train.py` и сохранит обученную модель в `/models/model.pkl` в общем томе. Затем сервис `api` запустит приложение `api/app.py`, которое загрузит модель и начнёт принимать запросы.

## Проверка прогноза

В [Swagger UI](http://127.0.0.1:8000/docs) выберите **POST /predict → Try it out**, вставьте JSON и нажмите **Execute**.

```json
{
  "latitude": 51.43,
  "longitude": -0.16,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 1,
  "room_type": "Entire home/apt"
}
```

Ответ API:

```json
{"prediction":202.19956235555128}
```

## Остановка

```sh
docker compose down
```

## Локальный запуск

Для локального запуска используйте Python 3.12. Из корня проекта установите зависимости в выбранное окружение:

```sh
python -m pip install -r mlflow/requirements.txt -r tests/requirements.txt -r streamlit/requirements.txt
```

### MLflow

В `mlflow/mlflow.ipynb` сравниваем LinearRegression и Ridge на одном разбиении, сохраняем параметры, метрики MAE, R² и обученный пайплайн для каждого запуска.

### Тесты

```sh
pytest
```

Тесты используют небольшую таблицу, синтетический датасет (имитацию S3) и FastAPI TestClient.

### Запуск streamlit приложения

```sh
streamlit run streamlit/app.py
```