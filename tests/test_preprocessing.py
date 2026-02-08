import io

import numpy as np
from PIL import Image

from src.preprocessing import load_image


def _image_to_bytes(image: Image.Image, fmt: str = "PNG") -> bytes:
    """テスト用: Pillow Image をバイト列に変換する。"""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


class TestLoadImage:
    def test_output_shape(self, sample_image_bytes):
        result = load_image(sample_image_bytes, target_size=(224, 224))
        assert result.shape == (1, 224, 224, 3)

    def test_output_dtype(self, sample_image_bytes):
        result = load_image(sample_image_bytes, target_size=(224, 224))
        assert result.dtype == np.float32

    def test_output_range(self, sample_image_bytes):
        result = load_image(sample_image_bytes, target_size=(224, 224))
        assert result.min() >= 0.0
        assert result.max() <= 255.0

    def test_resize_non_square(self):
        img = Image.new("RGB", (640, 480), color=(255, 0, 0))
        result = load_image(_image_to_bytes(img), target_size=(224, 224))
        assert result.shape == (1, 224, 224, 3)

    def test_rgba_conversion(self):
        img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        result = load_image(_image_to_bytes(img), target_size=(224, 224))
        assert result.shape == (1, 224, 224, 3)

    def test_grayscale_conversion(self):
        img = Image.new("L", (100, 100), color=128)
        result = load_image(_image_to_bytes(img), target_size=(224, 224))
        assert result.shape == (1, 224, 224, 3)

    def test_custom_target_size(self, sample_image_bytes):
        result = load_image(sample_image_bytes, target_size=(128, 128))
        assert result.shape == (1, 128, 128, 3)

    def test_jpeg_format(self):
        img = Image.new("RGB", (50, 50), color=(0, 255, 0))
        result = load_image(_image_to_bytes(img, fmt="JPEG"), target_size=(224, 224))
        assert result.shape == (1, 224, 224, 3)
