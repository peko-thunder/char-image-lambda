import json
from src.app import lambda_handler


results = lambda_handler(
    {
        "body": {
            "type": "local",
            "data": [
                "tests/fixtures/FA11/NotoSansJP-Medium.jpg",
                "tests/fixtures/FA11/bigsize.jpg",
            ],
        },
    },
    None,
)

results["body"] = json.loads(results["body"])
print(json.dumps(results, indent=2, ensure_ascii=False))
