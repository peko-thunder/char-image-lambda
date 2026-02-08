import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import base64
import dataclasses
import json
import logging
import os
import re
import boto3
import numpy as np
from typing import Literal
from pydantic import BaseModel, Field, ValidationError
from src.inference import load_model, load_labels, get_input_size, predict
from src.preprocessing import load_image
from src.response import error, success


class PredictRequest(BaseModel):
    """推論リクエストのスキーマ。"""

    type: Literal["local", "byte", "s3"] = Field(
        description="画像の取得元。local: ローカルファイルパス, byte: base64エンコード文字列, s3: S3 URI (s3://bucket/key)",
    )
    data: list[str] = Field(
        min_length=1,
        description="画像データのリスト。type に応じたフォーマットの文字列",
    )


logger = logging.getLogger()
logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))

_model = None
_labels = None


def _init():
    """
    ローカルのデータの初期化する

    Tensorflowモデルの読み込みには時間がかかるので、グローバルに保存して、2回目以降の読み込みをスキップ。
    """
    global _model, _labels
    if _model is None:
        model_dir = os.environ.get("MODEL_DIR", "model")
        _model = load_model(os.path.join(model_dir, "model.keras"))
        _labels = load_labels(os.path.join(model_dir, "labels.json"))
    return _model, _labels


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    """s3://bucket/key 形式のURIをパースする。"""
    match = re.match(r"^s3://([^/]+)/(.+)$", uri)
    if not match:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return match.group(1), match.group(2)


def _download_from_s3(s3_uri: str) -> bytes:
    """S3から画像をダウンロードする。"""
    bucket, key = _parse_s3_uri(s3_uri)
    s3 = boto3.client("s3")
    response = s3.get_object(Bucket=bucket, Key=key)
    return response["Body"].read()


def _parse_event(event: dict) -> PredictRequest:
    """イベントをパースしバリデーションする。"""
    body = event.get("body")
    if isinstance(body, str):
        body = json.loads(body)
    elif body is None:
        body = event
    return PredictRequest.model_validate(body)


def _extract_image_bytes_list(request: PredictRequest) -> list[bytes]:
    """検証済みリクエストから画像バイト列のリストを取得する。"""
    if request.type == "local":
        results: list[bytes] = []
        for path in request.data:
            with open(path, "rb") as f:
                results.append(f.read())
        return results

    if request.type == "byte":
        return [base64.b64decode(b) for b in request.data]

    # request.type == "s3"
    return [_download_from_s3(uri) for uri in request.data]


def lambda_handler(event: dict, context) -> dict:
    """Lambda エントリポイント。"""
    try:
        request = _parse_event(event)
    except ValidationError as e:
        return error(e.errors(), status_code=400)
    except Exception as e:
        logger.exception("Failed to parse event")
        return error(f"Invalid request: {e}", status_code=400)

    try:
        image_bytes_list = _extract_image_bytes_list(request)
    except boto3.client("s3").exceptions.NoSuchKey:
        return error("S3 object not found.", status_code=404)
    except Exception as e:
        logger.exception("Failed to extract image")
        return error(f"Failed to read image: {e}", status_code=400)

    try:
        model, labels = _init()
        input_size = get_input_size(model)
    except Exception as e:
        logger.exception("Failed to initialize model")
        return error(f"Model initialization error: {e}", status_code=500)

    try:
        arrays = [
            load_image(image_bytes, target_size=input_size)
            for image_bytes in image_bytes_list
        ]
        batch = np.concatenate(arrays, axis=0)
    except Exception as e:
        logger.exception("Failed to preprocess image")
        return error(f"Invalid image: {e}", status_code=400)

    try:
        batch_predictions = predict(model, labels, batch)
    except Exception as e:
        logger.exception("Inference failed")
        return error(f"Inference error: {e}", status_code=500)

    results = []
    for idx, d in enumerate(request.data):
        results.append(
            {
                "type": request.type,
                "data": d,
                "predictions": [dataclasses.asdict(p) for p in batch_predictions[idx]],
            }
        )

    return success(results)
