# Stage 1: 依存インストール
FROM public.ecr.aws/lambda/python:3.12 AS builder

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt -t /opt/deps

# Stage 2: ランタイムイメージ
FROM public.ecr.aws/lambda/python:3.12

# 依存をコピー
COPY --from=builder /opt/deps ${LAMBDA_TASK_ROOT}/

# モデルをコピー
COPY model/ ${LAMBDA_TASK_ROOT}/model/

# アプリケーションコードをコピー
COPY src/ ${LAMBDA_TASK_ROOT}/src/

ENV MODEL_DIR=${LAMBDA_TASK_ROOT}/model

CMD ["src.app.lambda_handler"]
