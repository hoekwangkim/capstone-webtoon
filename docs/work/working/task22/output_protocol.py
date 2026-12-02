"""정답을 참조하지 않고 JSON 형식과 출력 종료를 검증합니다."""
import json
import os
from pathlib import Path

MODEL_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
LMFE_REVISION = "817f944fcc8851917c40300a47f62d1defc3ffc3"
PROTOCOL_ID = "v4-json1"
MAX_NEW_TOKENS = 1024
SCHEMA_PATH = Path(__file__).with_name("answer_schema.json")


def schema():
    return json.loads(SCHEMA_PATH.read_text())


def prefix_function(tokenizer_data):
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn

    # TokenEnforcer가 parser config를 다시 생성하므로 명시적인 환경값으로 고정합니다.
    os.environ["LMFE_MAX_CONSECUTIVE_WHITESPACES"] = "1"
    os.environ["LMFE_STRICT_JSON_FIELD_ORDER"] = "true"
    return build_transformers_prefix_allowed_tokens_fn(tokenizer_data, JsonSchemaParser(schema()))


def validate_output(text, token_ids, eos_ids, budget=MAX_NEW_TOKENS):
    from jsonschema import Draft202012Validator

    ended = bool(token_ids and token_ids[-1] in eos_ids)
    status = "ok"
    try:
        value = json.loads(text)
        if not Draft202012Validator(schema()).is_valid(value):
            status = "invalid_schema"
    except (ValueError, TypeError):
        status = "invalid_json"
    if not ended:
        status = "token_limit" if len(token_ids) >= budget else "missing_eos"
    return {"status": status, "ended_with_eos": ended,
            "hit_token_limit": len(token_ids) >= budget and not ended}
