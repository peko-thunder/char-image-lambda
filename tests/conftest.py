import base64
import os

import pytest

FIXTURES_DIR = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture
def sample_image_path():
    return os.path.join(FIXTURES_DIR, "FA11/NotoSansJP-Medium.jpg")


@pytest.fixture
def sample_image_bytes(sample_image_path):
    with open(sample_image_path, "rb") as f:
        return f.read()


@pytest.fixture
def sample_image_base64(sample_image_bytes):
    return base64.b64encode(sample_image_bytes).decode("utf-8")
