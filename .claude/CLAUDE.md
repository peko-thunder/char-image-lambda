# TensorFlow EfficientNetB0 推論 AWS Lambda

TensorFlow カスタム EfficientNetB0 モデル (.keras) による画像推論を行う AWS Lambda 関数。
コンテナイメージベースの Lambda を AWS SAM でデプロイする。

## プロジェクト構成

```
tensor-flow-lambda/
├── Dockerfile                  # マルチステージビルド (public.ecr.aws/lambda/python:3.12)
├── template.yaml               # AWS SAM テンプレート
├── requirements.txt            # 本番用
├── requirements-dev.txt        # 開発用
├── model/
│   ├── model.keras             # カスタムモデル (gitignore済み、ビルド時に配置)
│   └── labels.json             # クラスラベル
├── src/
│   ├── __init__.py
│   ├── app.py                  # Lambda ハンドラ (エントリポイント)
│   ├── inference.py            # モデル読み込み・推論 (関数ベース)
│   ├── preprocessing.py        # 画像デコード・前処理 (keras.utils ベース)
│   └── response.py             # API Gateway Lambda proxy レスポンス生成
├── tests/
│   ├── __init__.py
│   ├── conftest.py             # 共通フィクスチャ (sample_image_bytes 等)
│   ├── test_preprocessing.py   # 8テスト
│   ├── test_inference.py       # 6テスト
│   ├── test_handler.py         # 16テスト
│   └── fixtures/
│       └── FA11/NotoSansJP-Medium.jpg  # テスト用画像
└── .gitignore
```

## 技術スタック

- Python 3.12
- TensorFlow 2.20.0 / Keras
- Pillow (keras.utils 内部で使用)
- pydantic (リクエストバリデーション)
- boto3 (S3アクセス)
- AWS SAM (デプロイ)
- pytest (テスト)

## アーキテクチャ

### src/preprocessing.py
- `load_image(image_bytes, target_size)` — バイト列 → `keras.utils.load_img` + `keras.utils.img_to_array` で float32 [0,255] numpy配列 (1,H,W,3)
- EfficientNetB0 は内部に Rescaling 層を持つため [0,255] で入力

### src/inference.py — 関数ベース
- `load_model(model_path)` — `keras.models.load_model()` でモデル読み込み
- `load_labels(labels_path)` — labels.json 読み込み
- `get_input_size(model)` — モデルの `input_shape` から (H, W) を取得
- `predict(model, labels, input_array, top_k=5)` — バッチ推論実行、画像ごとのtop-k結果返却
- `Prediction` dataclass: `label` (Unicode hex), `char` (対応文字), `class_index`, `confidence`
- 返却形式: `list[list[Prediction]]` — 画像ごとの Prediction リスト

### src/app.py — Lambda ハンドラ
- `PredictRequest` — Pydantic モデル。`type` (Literal["local", "byte", "s3"]) と `data` (list[str], 1件以上) を検証
- `_init()` — モデル・ラベルを遅延初期化 (グローバル `_model`, `_labels`)
- `_parse_event(event)` — イベントをパースし `PredictRequest` に変換・バリデーション
- `_extract_image_bytes_list(request)` — 3タイプ対応:
  1. `local`: ローカルファイルパスから読み込み
  2. `byte`: base64エンコード文字列をデコード
  3. `s3`: S3 URI (`s3://bucket/key`) からダウンロード
- `_parse_s3_uri(uri)` — `s3://bucket/key` パース
- `_download_from_s3(s3_uri)` — boto3 で S3 オブジェクト取得
- `lambda_handler(event, context)` — エントリポイント、バッチ推論、エラーハンドリング (400/404/500)
- レスポンス形式: `[{"type": "byte", "data": "...", "predictions": [{"label": "4E00", "char": "一", "class_index": 0, "confidence": 0.95}, ...]}, ...]`

### src/response.py
- `success(body, status_code=200)` — 成功レスポンス
- `error(message, status_code=500)` — エラーレスポンス
- API Gateway Lambda proxy 形式 (`statusCode`, `headers`, `body`)

### Dockerfile
- マルチステージビルド: Stage 1 で pip install、Stage 2 にコピー
- レイヤー順序: 依存 → モデル → コード (キャッシュ効率化)
- CMD: `src.app.lambda_handler`

### template.yaml (SAM)
- メモリ: 3072MB / タイムアウト: 120秒 / アーキテクチャ: x86_64
- API Gateway: POST `/predict`、BinaryMediaTypes 設定済み
- パラメータ `ImageBucketName` で S3ReadPolicy 付与
- 出力: API URL, Lambda ARN

## Lambda 入出力仕様

### エンドポイント

`POST /predict`

### リクエストボディ

| フィールド | 型 | 必須 | 説明 |
|---|---|---|---|
| `type` | `"local"` \| `"byte"` \| `"s3"` | Yes | 画像の取得元 |
| `data` | `string[]` | Yes (1件以上) | 画像データのリスト。`type` に応じたフォーマット |

`type` ごとの `data` フォーマット:

| `type` | `data` の内容 | 例 |
|---|---|---|
| `local` | ローカルファイルパス | `["/path/to/image.jpg"]` |
| `byte` | base64エンコード文字列 | `["iVBORw0KGgo..."]` |
| `s3` | S3 URI | `["s3://bucket/key.jpg"]` |

> API Gateway 経由の場合、`body` フィールド (JSON 文字列) にリクエストボディを格納可能。

### レスポンス (Lambda Proxy 形式)

| フィールド | 型 | 説明 |
|---|---|---|
| `statusCode` | `integer` | HTTP ステータスコード |
| `headers` | `object` | `{"Content-Type": "application/json"}` |
| `body` | `string` | JSON 文字列 (以下の成功/エラー形式) |

### 成功レスポンス `body` (200)

JSON 配列。各要素は画像ごとの推論結果:

| フィールド | 型 | 説明 |
|---|---|---|
| `type` | `string` | リクエストの `type` をそのまま返却 |
| `data` | `string` | リクエストの `data` の各要素をそのまま返却 |
| `predictions` | `Prediction[]` | 推論結果 (top-k、信頼度降順) |

#### Prediction

| フィールド | 型 | 説明 |
|---|---|---|
| `label` | `string` | Unicode 16進数ラベル (例: `"4E00"`) |
| `char` | `string` | 対応する Unicode 文字 (例: `"一"`) |
| `class_index` | `integer` | モデルのクラスインデックス |
| `confidence` | `number` | 信頼度スコア (モデル出力値そのまま) |

### エラーレスポンス `body` (4xx/5xx)

| フィールド | 型 | 説明 |
|---|---|---|
| `error` | `string \| array` | エラーメッセージ。バリデーションエラー時は Pydantic エラー配列 |

### ステータスコード一覧

| コード | 条件 |
|---|---|
| `200` | 推論成功 |
| `400` | リクエスト不正 / バリデーションエラー / 画像読み込み失敗 / 不正な画像データ |
| `404` | S3 オブジェクトが存在しない |
| `500` | モデル初期化エラー / 推論エラー |

## テスト

```bash
# 全テスト実行 (30テスト)
uv run pytest tests/ -v
```

- test_preprocessing.py (8テスト): load_image によるデコード、リサイズ、型変換、RGBA/グレースケール変換
- test_inference.py (6テスト): load_labels、predict の top-k結果、ソート順、出力値検証、バッチ推論
- test_handler.py (16テスト): 3タイプ (local/byte/s3) の単数・複数、JSON body、エラーケース、S3 URIパース
- テストではモデルを MagicMock で差し替え (実モデル不要)

## デプロイ

```bash
# イメージビルド
docker build -t tf-lambda .

# ローカル起動
docker run -p 9000:8080 tf-lambda

# SAM ビルド & デプロイ
sam build && sam deploy --guided
```

## 注意事項

- `model/model.keras` は .gitignore 済み。ビルド前に配置が必要
