import json
from unittest.mock import MagicMock

import numpy as np
import pytest

from src.inference import load_labels, predict


@pytest.fixture
def labels_file(tmp_path):
    labels = ["4E00", "4E8C", "4E09"]
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels))
    return tmp_path


@pytest.fixture
def labels(labels_file):
    with open(labels_file / "labels.json") as f:
        return json.load(f)


@pytest.fixture
def mock_model():
    model = MagicMock()
    probs = np.array([[0.7, 0.2, 0.1]], dtype=np.float32)
    model.predict.return_value = probs
    return model


class TestLoadLabels:
    def test_loads_correctly(self, labels_file):
        result = load_labels(str(labels_file / "labels.json"))
        assert result == ["4E00", "4E8C", "4E09"]


class TestPredict:
    def test_returns_top_k(self, mock_model, labels):
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        batch_results = predict(mock_model, labels, dummy_input, top_k=2)
        assert len(batch_results) == 1
        results = batch_results[0]
        assert len(results) == 2
        assert results[0].label == "4E00"
        assert results[0].char == "一"
        assert results[0].class_index == 0
        assert results[0].confidence == pytest.approx(0.7, abs=0.01)

    def test_sorted_by_confidence(self, mock_model, labels):
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        results = predict(mock_model, labels, dummy_input, top_k=3)[0]
        confidences = [r.confidence for r in results]
        assert confidences == sorted(confidences, reverse=True)

    def test_top_k_exceeds_classes(self, mock_model, labels):
        dummy_input = np.zeros((1, 224, 224, 3), dtype=np.float32)
        results = predict(mock_model, labels, dummy_input, top_k=10)[0]
        assert len(results) == 3

    def test_uses_model_output_directly(self, labels):
        """softmax自動適用を削除したので、モデル出力をそのまま使う。"""
        model = MagicMock()
        logits = np.array([[2.0, 1.0, -1.0]], dtype=np.float32)
        model.predict.return_value = logits

        results = predict(model, labels, np.zeros((1, 224, 224, 3), dtype=np.float32))[0]
        assert results[0].confidence == pytest.approx(2.0, abs=0.01)
        assert results[0].label == "4E00"

    def test_batch_predict(self, labels):
        """複数画像のバッチ推論。"""
        model = MagicMock()
        model.predict.return_value = np.array(
            [[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]], dtype=np.float32
        )
        dummy_input = np.zeros((2, 224, 224, 3), dtype=np.float32)
        batch_results = predict(model, labels, dummy_input, top_k=1)
        assert len(batch_results) == 2
        assert batch_results[0][0].label == "4E00"
        assert batch_results[1][0].label == "4E8C"
