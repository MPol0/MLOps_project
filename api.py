import os
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from model import FEATURES, load_model


class Listing(BaseModel):
    latitude: float | None
    longitude: float | None
    accommodates: float | None
    bathrooms: float | None
    bedrooms: float | None
    beds: float | None
    minimum_nights: float | None
    neighbourhood_cleansed: str | None
    property_type: str | None
    room_type: str | None


def create_app(model_path="model.pkl"):
    # При запуске API загружаем уже обученный Pipeline один раз.
    @asynccontextmanager
    async def lifespan(app):
        app.state.pipeline = load_model(model_path)
        yield

    app = FastAPI(lifespan=lifespan)

    @app.post("/predict")
    def predict(listing: Listing):
        values = {key: np.nan if value is None else value
                  for key, value in listing.model_dump().items()}
        X = pd.DataFrame([values], columns=FEATURES)
        prediction = app.state.pipeline.predict(X)[0]
        return {"prediction": float(prediction)}

    return app


app = create_app(os.getenv("MODEL_PATH", "model.pkl"))
