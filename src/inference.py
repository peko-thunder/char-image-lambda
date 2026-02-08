import json
from dataclasses import dataclass
import numpy as np
import keras


@dataclass(frozen=True, slots=True)
class Prediction:
    """推論結果の1エントリ。"""

    label: str
    char: str
    class_index: int
    confidence: float


def load_model(model_path: str) -> keras.Model:
    """Kerasモデルを読み込む。"""
    # TODO: エラーハンドリング追加
    return keras.models.load_model(model_path)


def load_labels(labels_path: str) -> list[str]:
    """ラベルファイルを読み込む。"""
    # TODO: エラーハンドリング追加
    with open(labels_path) as f:
        return json.load(f)


def get_input_size(model: keras.Model) -> tuple[int, int]:
    """モデルが期待する入力画像サイズ (H, W) を返す。"""
    shape = model.input_shape  # (None, H, W, 3)
    return (shape[1], shape[2])


def _unicode_hex_to_char(hex_str: str) -> str:
    """Unicode16進数文字列を対応する文字に変換する。"""
    return chr(int(hex_str, 16))


def predict(
    model: keras.Model,
    labels: list[str],
    input_array: np.ndarray,
    top_k: int = 5,
) -> list[list[Prediction]]:
    """バッチ推論を実行し画像ごとのtop-k結果を返す。

    Args:
        input_array: (N, H, W, 3) のバッチ入力

    Returns:
        画像ごとの結果リスト。各要素は [Prediction(label="cat", class_index=0, confidence=0.95), ...]
    """
    predictions = model.predict(input_array, verbose=0)

    results = []
    for confidences in predictions:
        k = min(len(confidences), top_k)
        # 予測値を昇順にしたリストのインデックス配列
        top_indexes = np.argsort(confidences)
        # リスト順序を反転し、トップにフィルタリング
        top_indexes = top_indexes[::-1][:k]

        image_results = []
        for idx in top_indexes:
            label = labels[int(idx)] if int(idx) < len(labels) else f"class_{idx}"
            image_results.append(
                Prediction(
                    label=label,
                    char=_unicode_hex_to_char(label),
                    class_index=int(idx),
                    confidence=float(confidences[idx]),
                )
            )
        results.append(image_results)

    return results
