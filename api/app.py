import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field


class Listing(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra='forbid')

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float = Field(ge=0)
    bedrooms: int = Field(ge=0)
    beds: int = Field(ge=0)
    minimum_nights: int = Field(ge=0)
    room_type: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv('MODEL_PATH', '/models/model.pkl'))
    with model_path.open('rb') as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title='Airbnb Price API', lifespan=lifespan)


@app.post('/predict')
def predict(listing: Listing, request: Request) -> dict[str, float]:
    features = pd.DataFrame([listing.model_dump()])
    price = request.app.state.model.predict(features)[0]
    return {'prediction': float(price)}
