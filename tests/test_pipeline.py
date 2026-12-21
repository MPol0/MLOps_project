import numpy as np

from model import FEATURES, save_model, load_model


def test_transform_and_predict(sample_data, trained_pipeline):
    X = sample_data[FEATURES].iloc[[0, 2]].copy()
    # Новая категория в данных инференса, отсутствующая при обучении.
    X.loc[X.index[0], "neighbourhood_cleansed"] = "New district"

    transformed = trained_pipeline.named_steps["preprocessor"].transform(X)
    predictions = trained_pipeline.predict(X)

    assert transformed.shape[0] == len(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    assert np.isfinite(transformed).all()
    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()


def test_save_load(sample_data, trained_pipeline, tmp_path):
    X = sample_data[FEATURES]
    path = tmp_path / "model.pkl"
    before = trained_pipeline.predict(X)

    save_model(trained_pipeline, path)
    loaded = load_model(path)
    after = loaded.predict(X)

    assert path.is_file()
    np.testing.assert_array_equal(before, after)
