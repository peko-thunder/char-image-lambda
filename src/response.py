import json
from typing import Any


def success(body: dict[str, Any], status_code: int = 200) -> dict[str, Any]:
    """成功レスポンスを構築する。"""
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }


def error(message: str, status_code: int = 500) -> dict[str, Any]:
    """エラーレスポンスを構築する。"""
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps({"error": message}, ensure_ascii=False),
    }
