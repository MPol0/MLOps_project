import pickle

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL_FEATURES = [
    "neighbourhood_cleansed", "property_type", "room_type",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "price"


def build_pipeline(n_estimators=150, min_samples_leaf=3):
    numeric_preprocessor = SimpleImputer(strategy="median")
    categorical_preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_preprocessor, NUMERIC_FEATURES),
        ("categorical", categorical_preprocessor, CATEGORICAL_FEATURES),
    ])
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def save_model(pipeline, path):
    with open(path, "wb") as file:
        pickle.dump(pipeline, file)


def load_model(path):
    with open(path, "rb") as file:
        return pickle.load(file)
