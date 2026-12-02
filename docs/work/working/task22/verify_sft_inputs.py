"""model weight를 불러오지 않고 모든 SFT image/token 입력을 검사합니다."""
import argparse
import importlib.metadata
import json
from pathlib import Path

from jsonschema import validate

from build_training_manifest import file_hash
from sft_dataset import load_records

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"


def verify(root, processor):
    root = Path(root)
    checksums = json.loads((root / "checksums.json").read_text())
    for name, expected in checksums.items():
        p = (root / name).resolve()
        if not p.is_relative_to(root.resolve()) or file_hash(p) != expected:
            raise ValueError(f"bundle hash 불일치: {name}")
    schema = json.loads((root / "answer_schema.json").read_text())
    prompt = (root / "judge_v4.txt").read_text().strip()
    details = []
    for split in ["train", "validation"]:
        metadata = [json.loads(line) for line in (root / f"{split}.jsonl").read_text().splitlines()]
        inference = [json.loads(line) for line in (root / f"{split}.inference.jsonl").read_text().splitlines()]
        records = list(load_records(root, split))
        if len(records) != len(metadata) or len(records) != len(inference):
            raise ValueError("SFT/inference record 수가 다릅니다")
        for row, raw, inf in zip(records, metadata, inference, strict=True):
            if inf != {**raw, "messages": raw["messages"][:1]}:
                raise ValueError("inference 입력에 target이 섞였거나 순서가 다릅니다")
            if row["messages"][0]["content"] != [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]:
                raise ValueError("고정 user prompt/이미지 순서가 다릅니다")
            answer = row["messages"][1]["content"][0]["text"]
            validate(json.loads(answer), schema)
            text = processor.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False, add_vision_id=True)
            prefix = processor.apply_chat_template(row["messages"][:1], tokenize=False, add_generation_prompt=True, add_vision_id=True)
            if not text.startswith(prefix) or not text[len(prefix):].startswith(answer):
                raise ValueError("assistant 정답이 prompt 뒤에 연결되지 않았습니다")
            encoded = processor(text=[text], images=row["images"], return_tensors="pt")
            if encoded["image_grid_thw"].shape[0] != 2:
                raise ValueError("두 이미지가 tensor로 전달되지 않았습니다")
            expected_tokens = int(encoded["image_grid_thw"].prod(dim=-1).sum()) // processor.image_processor.merge_size**2
            image_tokens = int((encoded["input_ids"] == processor.image_token_id).sum())
            if image_tokens != expected_tokens:
                raise ValueError("image placeholder token과 patch 수가 다릅니다")
            decoded = processor.tokenizer.decode(encoded["input_ids"][0], skip_special_tokens=False)
            if answer not in decoded:
                raise ValueError("assistant target이 tokenization 중 유실됐습니다")
            details.append({"id": raw["id"], "split": split, "sequence_tokens": encoded["input_ids"].shape[1],
                            "image_tokens": image_tokens, "target_tokens": len(processor.tokenizer.encode(answer, add_special_tokens=False))})
        print(f"{split}: {len(records)}건 processor 검사 통과", flush=True)
    return {"model": MODEL, "revision": REVISION, "backend": type(processor.image_processor).__name__,
            "environment": {k: importlib.metadata.version(k) for k in ["transformers", "torch", "torchvision", "pillow"]},
            "records_checked": len(details), "images_checked": 2*len(details),
            "sequence_tokens_min": min(r["sequence_tokens"] for r in details),
            "sequence_tokens_max": max(r["sequence_tokens"] for r in details),
            "truncation": False, "parameter_updates": 0, "records": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    args = parser.parse_args()
    if args.result.exists():
        raise FileExistsError("기존 검사 결과를 덮어쓰지 않습니다")
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    result = verify(args.bundle, processor)
    args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
