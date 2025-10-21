from typing import Any
import boto3


def get_s3_client(endpoint_url: str, access_key: str, secret_key: str):
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
    )


def upload_bytes(client: Any, bucket: str, key: str, data: bytes) -> None:
    import io
    client.upload_fileobj(io.BytesIO(data), bucket, key)


