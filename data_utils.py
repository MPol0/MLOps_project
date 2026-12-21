import os

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError


def read_s3_csv(bucket, key):
    # boto3 читает AWS_ACCESS_KEY_ID и AWS_SECRET_ACCESS_KEY из окружения.
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "ru-central1"),
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def read_data(bucket, key, local_path=None):
    try:
        return read_s3_csv(bucket, key)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None:
            raise
        print(f"{type(error).__name__}: {error}")
        print(f"Переход к локальному файлу: {local_path}")
        return pd.read_csv(local_path)


def prepare_data(df):
    data = df.drop_duplicates().copy().reset_index(drop=True)
    data["snapshot_date"] = pd.to_datetime(data["snapshot_date"])

    if data.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("Повторяется listing_id в рамках одной даты")
    if data["price"].isna().any() or (data["price"] <= 0).any():
        raise ValueError("Цена должна быть положительной и без пропусков")

    return data
