from io import BytesIO
from unittest.mock import Mock

import pandas as pd
import pytest
from botocore.exceptions import ClientError

import data_utils


def test_read_s3(sample_data, monkeypatch):
    # Подменяем S3-клиент, чтобы не использовать сеть и ключи.
    s3 = Mock()
    s3.get_object.return_value = {
        "Body": BytesIO(sample_data.to_csv(index=False).encode())
    }
    monkeypatch.setattr(data_utils.boto3, "client", Mock(return_value=s3))

    result = data_utils.read_data("test-bucket", "listings.csv")

    pd.testing.assert_frame_equal(result, sample_data)
    s3.get_object.assert_called_once_with(Bucket="test-bucket", Key="listings.csv")


def test_local_fallback(sample_data, monkeypatch, tmp_path, capsys):
    path = tmp_path / "listings.csv"
    sample_data.to_csv(path, index=False)
    error = ClientError({"Error": {"Code": "AccessDenied", "Message": "Denied"}}, "GetObject")
    monkeypatch.setattr(data_utils, "read_s3_csv", Mock(side_effect=error))

    result = data_utils.read_data("test-bucket", "listings.csv", path)

    pd.testing.assert_frame_equal(result, sample_data)
    assert "Переход к локальному файлу" in capsys.readouterr().out
    with pytest.raises(ClientError):
        data_utils.read_data("test-bucket", "listings.csv")


def test_prepare_data(sample_data):
    df = pd.concat([sample_data, sample_data.iloc[[0]]], ignore_index=True)
    result = data_utils.prepare_data(df)

    assert len(result) == len(sample_data)
    assert not result.duplicated().any()
    assert pd.api.types.is_datetime64_any_dtype(result["snapshot_date"])


def test_invalid_price(sample_data):
    sample_data.loc[0, "price"] = -1
    with pytest.raises(ValueError):
        data_utils.prepare_data(sample_data)
