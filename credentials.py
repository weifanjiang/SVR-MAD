import json
import os
from pathlib import Path

_KEYS_PATH = Path(__file__).resolve().parent / "api-keys.json"


def get_api_key():
    env = os.environ.get("AWS_BEDROCK_API")
    if env:
        return env
    if _KEYS_PATH.exists():
        with open(_KEYS_PATH) as f:
            data = json.load(f)
        if data.get("AWS_BEDROCK_API"):
            return data["AWS_BEDROCK_API"]
    raise RuntimeError(
        "No Bedrock API key. Set $AWS_BEDROCK_API in api-keys.json."
    )
