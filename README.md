# Прогноз цены за ночь в Airbnb

В `train.ipynb` обучаем линейную регрессию на данных из `s3://mlops26-course-bucket/prepared/train.csv`. На тестовой выборке MAE = 113,10 и R² = 0,192. В `pipeline.ipynb` объединяем обработку признаков и модель в один пайплайн.

## Запуск

Для доступа к S3 задайте переменные окружения `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`. Запустите Docker Desktop и из папки с `compose.yaml` выполните:

```sh
docker compose up --build
```

Сервис `train` запустит `docker/train.py` и сохранит обученную модель в `/models/model.pkl` в общем томе. Затем сервис `api` запустит приложение `api/app.py`, которое загрузит модель и начнёт принимать запросы.

## Проверка прогноза

В [Swagger UI](http://127.0.0.1:8000/docs), выберите **POST /predict → Try it out**, вставьте JSON и нажмите **Execute**.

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
{"prediction": 185.15505141021504}
```

## Остановка

```sh
docker compose down
```
