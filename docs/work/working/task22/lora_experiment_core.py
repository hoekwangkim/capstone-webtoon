"""작은 LoRA 실험의 입력·loss mask·평가를 검증합니다."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from jsonschema import validate
from PIL import Image

from evaluate import prediction, summarize


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_bundle(root, expected_counts=(70, 16)):
    """expected_counts 기본값은 고정 SFT v1(70/16)입니다. 신규 합성 train을 더한 bundle은 실제 수를 넘깁니다."""
    root = Path(root).resolve()
    checks = json.loads((root / "checksums.json").read_text())
    for name, expected in checks.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or sha(path) != expected:
            raise ValueError(f"bundle checksum 불일치: {name}")
    prompt = (root / "judge_v4.txt").read_text().strip()
    schema = json.loads((root / "answer_schema.json").read_text())
    metadata = read_jsonl(root / "examples.metadata.jsonl")
    meta = {r["id"]: r for r in metadata}
    if len(meta) != len(metadata):
        raise ValueError("metadata ID 중복입니다")
    groups, leakage, image_hashes, ids, result = {}, {}, {}, set(), {}
    for split in ["train", "validation"]:
        result[split] = []
        rows = read_jsonl(root / f"{split}.jsonl")
        inference = read_jsonl(root / f"{split}.inference.jsonl")
        if len(rows) != len(inference):
            raise ValueError("inference 입력 수가 다릅니다")
        for r, inf in zip(rows, inference, strict=True):
            if r["id"] in ids or r["id"] not in meta:
                raise ValueError("입력 ID가 중복되거나 metadata가 없습니다")
            ids.add(r["id"])
            m = meta[r["id"]]
            if m["split"] != split or not m["sft_input_ready"]:
                raise ValueError("split 또는 준비 상태가 다릅니다")
            if set(m.get("sheet_rows", [])) & {23, 24, 43}:
                raise ValueError("보류 annotation이 포함됐습니다")
            for mapping, keys in [(groups,[m["group_id"]]), (leakage,m["leakage_keys"]), (image_hashes,m["rendered_pixel_sha256"])]:
                for key in keys:
                    if key in mapping and mapping[key] != split:
                        raise ValueError("train/validation 누수가 있습니다")
                    mapping[key] = split
            if inf != {**r, "messages": r["messages"][:1]}:
                raise ValueError("inference에 정답이 섞였거나 입력이 다릅니다")
            expected_user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
            if r["messages"][0] != expected_user or len(r["messages"]) != 2 or r["messages"][1]["role"] != "assistant":
                raise ValueError("고정 prompt/대화 구조가 아닙니다")
            answer = json.loads(r["messages"][1]["content"][0]["text"])
            if answer != m["assistant_target"]:
                raise ValueError("학습 target과 metadata가 다릅니다")
            validate(answer, schema)
            images = []
            if r["images"] != m["images"] or len(r["images"]) != 2:
                raise ValueError("이미지 연결이 다릅니다")
            for name in r["images"]:
                path = (root / name).resolve()
                if not path.is_relative_to(root) or name not in checks:
                    raise ValueError("검증되지 않은 image 경로입니다")
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            result[split].append({**r, "pil_images": images, "metadata": m})
    if ids != meta.keys() or (len(result["train"]), len(result["validation"])) != tuple(expected_counts):
        raise ValueError("고정한 SFT v1의 70/16 입력과 다릅니다")
    return result


def assistant_labels(input_ids, prefix_ids):
    """실제 확장된 image token을 포함한 prefix 전부를 loss에서 제외합니다."""
    import torch
    n = prefix_ids.shape[1]
    if input_ids.shape[0] != 1 or prefix_ids.shape[0] != 1 or n >= input_ids.shape[1]:
        raise ValueError("단일 example과 비어 있지 않은 assistant target이 필요합니다")
    if not torch.equal(input_ids[:, :n], prefix_ids):
        raise ValueError("full/prompt token prefix가 달라 loss mask를 만들 수 없습니다")
    labels = input_ids.clone()
    labels[:, :n] = -100
    return labels


def encode_training(processor, row):
    import torch
    messages = row["messages"]
    full = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, add_vision_id=True)
    prefix = processor.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True, add_vision_id=True)
    inputs = processor(text=[full], images=row["pil_images"], return_tensors="pt")
    prompt_inputs = processor(text=[prefix], images=row["pil_images"], return_tensors="pt")
    labels = assistant_labels(inputs["input_ids"], prompt_inputs["input_ids"])
    if inputs["image_grid_thw"].shape[0] != 2 or not torch.equal(inputs["image_grid_thw"], prompt_inputs["image_grid_thw"]):
        raise ValueError("두 image grid가 일치하지 않습니다")
    if torch.any((labels != -100) & (inputs["input_ids"] == processor.image_token_id)):
        raise ValueError("image token에 loss가 적용됩니다")
    target_text = processor.tokenizer.decode(labels[labels != -100], skip_special_tokens=True).strip()
    if target_text != messages[1]["content"][0]["text"]:
        raise ValueError("assistant 이외 token이 loss에 포함됐거나 정답이 잘렸습니다")
    inputs["labels"] = labels
    return dict(inputs)


def score_predictions(rows, answers):
    expected = {r["id"]: r for r in rows}
    actual = {r["key"]: r for r in answers}
    if len(expected) != len(rows) or len(actual) != len(answers) or expected.keys() != actual.keys():
        raise ValueError("평가 입력과 출력 ID가 누락·중복됐습니다")
    gold, pred, details, diagnostics = [], [], [], Counter()
    for key, r in expected.items():
        m = r["metadata"]
        g = m["assistant_target"]["종류"]
        p, status, parsed = prediction(actual[key])
        diagnostics[status] += 1
        gold.append(g)
        pred.append(p)
        fields = ["같은인물", "차이", "종류", "부위", "소품"]
        correct = bool(parsed and status == "ok" and any(all(parsed[k] == alt[k] for k in fields) for alt in m["acceptable_targets"]))
        details.append({"key": key, "gold": g, "prediction": p, "status": status,
                        "structured_target_correct": correct,
                        "identity_correct": bool(parsed and status == "ok" and parsed["같은인물"] == m["assistant_target"]["같은인물"])})
    return {"pairs": len(rows), "gold_counts": dict(Counter(gold)), "diagnostics": dict(diagnostics),
            "valid_for_reporting": all(d["status"] == "ok" for d in details), **summarize(gold, pred),
            "structured_target_hits": sum(d["structured_target_correct"] for d in details),
            "identity_hits": sum(d["identity_correct"] for d in details), "details": details}


def accumulation_windows(order, accumulation):
    if accumulation < 1:
        raise ValueError("accumulation은 양수여야 합니다")
    return [order[i:i+accumulation] for i in range(0, len(order), accumulation)]
