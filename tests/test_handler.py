import base64
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import src.app as app_module
from src.app import lambda_handler


@pytest.fixture(autouse=True)
def reset_globals():
    """各テスト前にグローバル変数をリセット。"""
    app_module._model = None
    app_module._labels = None
    yield
    app_module._model = None
    app_module._labels = None


@pytest.fixture
def mock_model():
    model = MagicMock()
    model.input_shape = (None, 224, 224, 3)
    # バッチサイズに応じた出力を返す
    def _predict(input_array, **kwargs):
        n = input_array.shape[0]
        return np.tile(np.array([[0.95, 0.05]], dtype=np.float32), (n, 1))
    model.predict.side_effect = _predict
    return model


@pytest.fixture
def mock_labels():
    return ["4E00", "4E8C"]


@pytest.fixture
def patch_init(mock_model, mock_labels):
    with patch.object(app_module, "_init", return_value=(mock_model, mock_labels)):
        yield mock_model


class TestHandlerByte:
    def test_single_byte(self, sample_image_base64, patch_init):
        event = {"type": "byte", "data": [sample_image_base64]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert len(body) == 1
        assert body[0]["type"] == "byte"
        assert body[0]["data"] == sample_image_base64
        assert "predictions" in body[0]

    def test_multiple_bytes(self, sample_image_base64, patch_init):
        event = {"type": "byte", "data": [sample_image_base64, sample_image_base64]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert len(body) == 2
        assert all(r["type"] == "byte" for r in body)

    def test_json_string_body(self, sample_image_base64, patch_init):
        event = {
            "body": json.dumps({"type": "byte", "data": [sample_image_base64]}),
        }
        response = lambda_handler(event, None)
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert len(body) == 1


class TestHandlerLocal:
    def test_single_local(self, sample_image_path, patch_init):
        event = {"type": "local", "data": [sample_image_path]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert len(body) == 1
        assert body[0]["type"] == "local"
        assert body[0]["data"] == sample_image_path
        assert "predictions" in body[0]

    def test_multiple_local(self, sample_image_path, patch_init):
        event = {"type": "local", "data": [sample_image_path, sample_image_path]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 200
        body = json.loads(response["body"])
        assert len(body) == 2
        assert all(r["type"] == "local" for r in body)


class TestHandlerS3:
    def test_single_s3(self, sample_image_bytes, patch_init):
        with patch.object(app_module, "_download_from_s3", return_value=sample_image_bytes):
            event = {"type": "s3", "data": ["s3://my-bucket/images/test.png"]}
            response = lambda_handler(event, None)
            assert response["statusCode"] == 200
            body = json.loads(response["body"])
            assert len(body) == 1
            assert body[0]["type"] == "s3"
            assert body[0]["data"] == "s3://my-bucket/images/test.png"

    def test_multiple_s3(self, sample_image_bytes, patch_init):
        with patch.object(app_module, "_download_from_s3", return_value=sample_image_bytes) as mock_dl:
            event = {"type": "s3", "data": ["s3://b/1.png", "s3://b/2.png", "s3://b/3.png"]}
            response = lambda_handler(event, None)
            assert response["statusCode"] == 200
            body = json.loads(response["body"])
            assert len(body) == 3
            assert mock_dl.call_count == 3


class TestHandlerErrors:
    def test_missing_type(self, patch_init):
        event = {"data": ["something"]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 400

    def test_missing_data(self, patch_init):
        event = {"type": "byte"}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 400

    def test_empty_data(self, patch_init):
        event = {"type": "byte", "data": []}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 400

    def test_unknown_type(self, patch_init):
        event = {"type": "unknown", "data": ["foo"]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 400

    def test_invalid_base64(self, patch_init):
        event = {"type": "byte", "data": ["not-valid-base64!!!"]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 400

    def test_invalid_image_data(self, patch_init):
        event = {"type": "byte", "data": [base64.b64encode(b"not-an-image").decode()]}
        response = lambda_handler(event, None)
        assert response["statusCode"] == 400

    def test_inference_failure(self, sample_image_base64):
        failing_model = MagicMock()
        failing_model.input_shape = (None, 224, 224, 3)
        failing_model.predict.side_effect = RuntimeError("model error")
        with patch.object(app_module, "_init", return_value=(failing_model, ["4E00", "4E8C"])):
            event = {"type": "byte", "data": [sample_image_base64]}
            response = lambda_handler(event, None)
            assert response["statusCode"] == 500


class TestParseS3Uri:
    def test_valid_uri(self):
        from src.app import _parse_s3_uri
        bucket, key = _parse_s3_uri("s3://my-bucket/path/to/image.png")
        assert bucket == "my-bucket"
        assert key == "path/to/image.png"

    def test_invalid_uri(self):
        from src.app import _parse_s3_uri
        with pytest.raises(ValueError):
            _parse_s3_uri("https://example.com/image.png")
