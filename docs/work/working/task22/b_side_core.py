"""B(인물 기준 쪽 칸) 학습용: 정답 JSON에 「앞 컷 쪽」「검사 컷 쪽」을 넣고, 판단 항목 가중(×5)에 두 칸을 포함합니다.

decision_weighted_loss.token_weights는 정답 칸이 6개라고 가정하므로(diagnose_lora_bias.field_groups의 assert),
같은 방식으로 칸을 나누되 8칸을 받는 함수를 따로 둡니다. 가중 방식(정규화 포함)은 그대로입니다.
결정: docs/adr/2026-11-30-b-side-fields-format.md
"""
import re

SIDE_FIELDS = ("앞 컷 쪽", "검사 컷 쪽")
SIDE_VALUES = ("왼쪽", "오른쪽", "해당 없음")
FIELD_ORDER = ("같은인물", "앞 컷 쪽", "검사 컷 쪽", "차이", "종류", "부위", "소품", "근거")
DECISION_FIELDS_B = frozenset(["같은인물", "차이", "종류", "부위", "소품", *SIDE_FIELDS])
DECISION_WEIGHT = 5.0


def with_sides(target, sides):
    """기존 정답(6칸)에 쪽 두 칸을 같은인물 바로 뒤에 넣습니다. 다른 칸 값은 바꾸지 않습니다."""
    if set(target) != set(FIELD_ORDER) - set(SIDE_FIELDS):
        raise ValueError("기존 6칸 정답이 아닙니다")
    if any(sides[k] not in SIDE_VALUES for k in SIDE_FIELDS):
        raise ValueError("쪽 값이 허용 범위가 아닙니다")
    if target["같은인물"] == "아니오" and any(sides[k] != "해당 없음" for k in SIDE_FIELDS):
        raise ValueError("다른 인물 쌍의 쪽은 「해당 없음」이어야 합니다")
    merged = {**target, **{k: sides[k] for k in SIDE_FIELDS}}
    return {k: merged[k] for k in FIELD_ORDER}


def field_groups_b(processor, row, batch):
    """Tokenizer offset으로 정답 8칸의 값 token과 나머지 token을 나눕니다(diagnose_lora_bias.field_groups와 같은 방식)."""
    text = row["messages"][1]["content"][0]["text"]
    enc = processor.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    actual = batch["labels"][batch["labels"] != -100].tolist()
    assert actual[:len(enc["input_ids"])] == enc["input_ids"], row["id"]
    spans = [(m.group(1), *m.span(2)) for m in re.finditer(r'"([^"\\]+)"\s*:\s*"((?:[^"\\]|\\.)*)"', text)]
    assert [k for k, _, _ in spans] == list(FIELD_ORDER), (row["id"], [k for k, _, _ in spans])
    categories = []
    for start, end in enc["offset_mapping"]:
        overlap = [k for k, a, b in spans if start < b and end > a]
        assert len(overlap) <= 1
        categories.append(overlap[0] if overlap else "format_or_eos")
    categories += ["format_or_eos"] * (len(actual) - len(categories))
    assert len(categories) == len(actual)
    return categories


def token_weights_b(processor, row, batch, multiplier=DECISION_WEIGHT):
    import torch
    categories = field_groups_b(processor, row, batch)
    mask = batch["labels"] != -100
    weights = torch.zeros_like(batch["labels"], dtype=torch.float32)
    weights[mask] = torch.tensor([multiplier if c in DECISION_FIELDS_B else 1.0 for c in categories])
    if torch.any((weights > 0) != mask):
        raise ValueError("가중치와 assistant mask가 다릅니다")
    return weights, categories
