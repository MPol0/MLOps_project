import numpy as np
import pandas as pd
import pytest

from model import FEATURES, TARGET, build_pipeline


@pytest.fixture
def sample_data():
    # Искусственные данные: 4 объявления, без обращения к S3.
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4],
        "snapshot_date": ["2026-03-21"] * 4,
        "latitude": [51.50, 51.51, 51.52, 51.53],
        "longitude": [-0.12, -0.13, -0.14, -0.15],
        "accommodates": [2, 4, 1, 3],
        "bathrooms": [1.0, 2.0, 1.0, 1.5],
        "bedrooms": [1.0, 2.0, np.nan, 2.0],
        "beds": [1.0, 3.0, 1.0, 2.0],
        "minimum_nights": [2, 3, 1, 2],
        "neighbourhood_cleansed": ["Camden", "Westminster", "Camden", np.nan],
        "property_type": ["Apartment"] * 4,
        "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Private room"],
        "price": [100.0, 200.0, 60.0, 150.0],
    })


@pytest.fixture
def trained_pipeline(sample_data):
    # Для тестов достаточно 5 деревьев вместо 150.
    pipeline = build_pipeline(n_estimators=5, min_samples_leaf=1)
    pipeline.fit(sample_data[FEATURES], sample_data[TARGET])
    return pipeline
