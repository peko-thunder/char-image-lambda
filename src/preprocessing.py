import io

import numpy as np
import keras


def load_image(image_bytes: bytes, target_size: tuple[int, int]) -> np.ndarray:
    """画像バイト列を推論用numpy配列に変換する。

    - keras.utils.load_img でデコード・リサイズ・RGB変換
    - keras.utils.img_to_array で float32 配列化
    - (1, H, W, 3) の [0, 255] 配列を返す
    """
    image = keras.utils.load_img(io.BytesIO(image_bytes), target_size=target_size)
    image_array = keras.utils.img_to_array(image)
    return np.expand_dims(image_array, axis=0)
