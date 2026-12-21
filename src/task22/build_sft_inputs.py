"""검수 label과 대상 box를 연결하고 기존 split을 유지한 SFT 입력을 생성합니다."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

from PIL import Image, ImageDraw
from jsonschema import validate

from apply_normal_confirmation import read_jsonl, verify_snapshot
from build_training_manifest import HERE, file_hash, pixel_hash, resolve, validate_split, write_json, write_jsonl

MAX_PIXELS = 800000


def rect(values, size, normalized=False):
    if len(values) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("유효한 xyxy 좌표가 아닙니다")
    w, h = size
    x0, y0, x1, y1 = values
    limit_x, limit_y = (1000, 1000) if normalized else (w, h)
    if not 0 <= x0 < x1 <= limit_x or not 0 <= y0 < y1 <= limit_y:
        raise ValueError("box/view 좌표가 이미지 범위를 벗어났습니다")
    result = [round(x0*w/1000), round(y0*h/1000), round(x1*w/1000), round(y1*h/1000)] if normalized else list(values)
    if result[0] >= result[2] or result[1] >= result[3]:
        raise ValueError("pixel 변환 후 빈 영역입니다")
    return result


def geometry(im, assignment, role):
    view = rect(assignment.get(role + "_view", [0, 0, 1000, 1000]), im["size"], True)
    box = rect(assignment[role], im["size"], True)
    if not (view[0] <= box[0] < box[2] <= view[2] and view[1] <= box[1] < box[3] <= view[3]):
        raise ValueError("target box가 선택한 view를 벗어났습니다")
    return view, [box[0]-view[0], box[1]-view[1], box[2]-view[0], box[3]-view[1]]


def render(piece, box):
    """baseline과 동일하게 resize 후 4px red box를 표시합니다."""
    piece = piece.convert("RGB")
    rect(box, piece.size)
    scale = min(1.0, math.sqrt(MAX_PIXELS / (piece.width * piece.height)))
    if scale < 1:
        piece = piece.resize((max(1, int(piece.width*scale)), max(1, int(piece.height*scale))), Image.Resampling.LANCZOS)
    ImageDraw.Draw(piece).rectangle([v*scale for v in box], outline=(255, 40, 30), width=4)
    return piece


def target(annotation):
    return {"같은인물": "예", "차이": "있음", "종류": annotation["type"],
            "부위": annotation["part"], "소품": annotation["prop"], "근거": annotation["rationale"]}


def assemble(records, assignments, schema):
    """사람 label을 변경하지 않고 모든 원본 annotation을 입력 또는 보류에 연결합니다."""
    positives = {r["id"]: r for r in records if r["source"] == "human_train_check"}
    entries = assignments["pairs"]
    if len(entries) != len(positives) or {p["source_pair_id"] for p in entries} != set(positives):
        raise ValueError("대상 지정 목록과 원본 오류 pair 목록이 다릅니다")
    examples, held = [], []
    for entry in entries:
        r = positives[entry["source_pair_id"]]
        if entry["source_image_sha256"] != [im["sha256"] for im in r["images"]]:
            raise ValueError("box 지정 이후 원본 이미지가 바뀌었습니다")
        annotations = {a["sheet_row"]: a for a in r["annotations"]}
        seen = []
        for choice in entry["assignments"]:
            rows = sorted(choice["rows"])
            if not rows or not set(rows) <= set(annotations):
                raise ValueError("알 수 없는 annotation row입니다")
            seen.extend(rows)
            selected = [annotations[n] for n in rows]
            base = {"id": r["id"] + "_r" + "_".join(map(str, rows)), "source_pair_id": r["id"],
                    "split": r["split"], "group_id": r["group_id"], "work": r["work"],
                    "sheet_rows": rows, "annotations": selected, "leakage_keys": r["leakage_keys"]}
            if choice.get("hold"):
                held.append({**base, "reason": choice["hold"], "source_images": r["images"], "sft_input_ready": False})
                continue
            if len({a["character"] for a in selected}) != 1:
                raise ValueError("서로 다른 인물을 하나의 target으로 합칠 수 없습니다")
            alternatives = []
            for a in selected:
                answer = target(a)
                validate(answer, schema)
                if answer not in alternatives:
                    alternatives.append(answer)
            sides = []
            for im, role in zip(r["images"], ["ref", "query"], strict=True):
                view, box = geometry(im, choice, role)
                sides.append({**deepcopy(im), "view_xyxy": view, "box_in_view_xyxy": box})
            examples.append({**base, "class_label": "error", "source_images": sides,
                "assistant_target": alternatives[0], "acceptable_targets": alternatives,
                "label_provenance": "existing_human_annotation", "box_provenance": "assistant_visual_localization",
                "human_box_reviewed": False, "localization_note": choice.get("note", ""),
                "target_selection": "가장 작은 sheet_row의 기존 정답을 canonical target으로 사용하며 같은 장면의 나머지 정답을 보존합니다.",
                "ready_for_training": True, "sft_input_ready": True})
        if sorted(seen) != sorted(annotations):
            raise ValueError("annotation row가 누락되거나 중복 연결됐습니다")
    for r in records:
        if r["source"] != "fp_check_sample":
            continue
        if r["label_status"] != "full_scope_human_confirmed" or not r["label_and_box_ready"]:
            raise ValueError("전체 범위 확인이 없는 정상 후보입니다")
        validate(r["assistant_target"], schema)
        sides = []
        for im in r["images"]:
            rect(im["crop"]["box"], im["size"])
            sides.append({**deepcopy(im), "view_xyxy": [0, 0, *im["size"]], "box_in_view_xyxy": im["crop"]["box"]})
        examples.append({"id": r["id"], "source_pair_id": r["id"], "split": r["split"],
            "group_id": r["group_id"], "work": r["work"], "sheet_rows": [], "leakage_keys": r["leakage_keys"],
            "class_label": r["class_label"], "source_images": sides, "assistant_target": r["assistant_target"],
            "acceptable_targets": [r["assistant_target"]], "label_provenance": r["provenance"],
            "box_provenance": "existing_fp_check_sample", "ready_for_training": True, "sft_input_ready": True})
    return examples, held


def validate_inheritance(examples, records):
    parents = {r["id"]: r for r in records}
    groups, pixels, inputs = {}, {}, {}
    for e in examples:
        p = parents[e["source_pair_id"]]
        if any(e[k] != p[k] for k in ["split", "group_id", "leakage_keys"]):
            raise ValueError("원본 split/group이 변경됐습니다")
        if e["split"] not in {"train", "validation"}:
            raise ValueError("알 수 없는 split입니다")
        for key in [e["group_id"], *e["leakage_keys"]]:
            if key in groups and groups[key] != e["split"]:
                raise ValueError("원본 또는 group이 split을 넘었습니다")
            groups[key] = e["split"]
        for key in e.get("rendered_pixel_sha256", []):
            if key in pixels and pixels[key] != e["split"]:
                raise ValueError("동일한 렌더링 이미지가 split을 넘었습니다")
            pixels[key] = e["split"]
        pair = tuple(e.get("rendered_pixel_sha256", []))
        if pair:
            if pair in inputs:
                raise ValueError("동일한 입력 pair를 여러 target으로 중복 생성했습니다")
            inputs[pair] = e["id"]
    if len({e["id"] for e in examples}) != len(examples):
        raise ValueError("SFT example ID가 중복됐습니다")


def message_record(example, prompt, include_answer=True):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}]
    if include_answer:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": json.dumps(example["assistant_target"], ensure_ascii=False)}]})
    return {"id": example["id"], "images": example["images"], "messages": messages}


def build(prior, assignment_path, data, out, metadata):
    prior, assignment_path, out, metadata = map(Path, [prior, assignment_path, out, metadata])
    if out.exists() or metadata.exists():
        raise FileExistsError("기존 결과는 덮어쓰지 않습니다")
    prior_hashes = verify_snapshot(prior)
    assignment = json.loads(assignment_path.read_text())
    if assignment["parent_checksums_sha256"] != file_hash(prior / "checksums.json"):
        raise ValueError("대상 box의 parent snapshot이 다릅니다")
    snapshot = json.loads((prior / "source_snapshot.json").read_text())
    for name, key in [("judge_v4.txt", "prompt"), ("answer_schema.json", "answer_schema")]:
        if file_hash(HERE / name) != snapshot["source_files"][key]["sha256"]:
            raise ValueError("고정 prompt/schema가 바뀌었습니다")
    records = read_jsonl(prior / "pair_inventory.jsonl")
    validate_split(records, snapshot["aihub_work_exclusions"])
    schema = json.loads((HERE / "answer_schema.json").read_text())
    examples, held = assemble(records, assignment, schema)
    validate_inheritance(examples, records)
    sources = {}
    for r in records:
        for im in r["images"]:
            if im["path"] in sources and sources[im["path"]] != im["sha256"]:
                raise ValueError("동일 source 경로의 hash가 충돌합니다")
            sources[im["path"]] = im["sha256"]
    for path, expected in sources.items():
        if file_hash(resolve(data, path)) != expected:
            raise ValueError(f"source hash 불일치: {path}")
    out.mkdir(parents=True)
    (out / "images").mkdir()
    metadata.mkdir(parents=True)
    Image.MAX_IMAGE_PIXELS = None
    cache = {}
    for e in examples:
        e["images"], e["rendered_pixel_sha256"], e["rendered_sizes"] = [], [], []
        for index, side in enumerate(e["source_images"]):
            path = resolve(data, side["path"])
            if path not in cache:
                cache.clear()
                with Image.open(path) as im:
                    cache[path] = im.convert("RGB")
            piece = cache[path]
            if "crop" in side:
                c = side["crop"]
                piece = piece.crop((0, c["y0"], piece.width, c["y1"]))
            if list(piece.size) != side["size"] or pixel_hash(piece) != side["pixel_sha256"]:
                raise ValueError("원본 piece의 크기/pixel hash가 다릅니다")
            piece = piece.crop(side["view_xyxy"])
            rendered = render(piece, side["box_in_view_xyxy"])
            name = f"images/{e['id']}_{index}.png"
            rendered.save(out / name)
            e["images"].append(name)
            e["rendered_pixel_sha256"].append(pixel_hash(rendered))
            e["rendered_sizes"].append(list(rendered.size))
    validate_inheritance(examples, records)
    prompt = (HERE / "judge_v4.txt").read_text().strip()
    for split in ["train", "validation"]:
        selected = [e for e in examples if e["split"] == split]
        write_jsonl(out / f"{split}.jsonl", [message_record(e, prompt) for e in selected])
        write_jsonl(out / f"{split}.inference.jsonl", [message_record(e, prompt, False) for e in selected])
    write_jsonl(out / "examples.metadata.jsonl", examples)
    write_jsonl(out / "held_targets.jsonl", held)
    def counts(es):
        return {"examples": len(es), "source_pairs": len({e["source_pair_id"] for e in es}),
                "classes": dict(Counter(e["class_label"] for e in es)),
                "types": dict(Counter(e["assistant_target"]["종류"] for e in es)),
                "groups": len({e["group_id"] for e in es})}
    summary = {"created_on": "2026-11-27", "dataset_version": "sft_v1", "source_pairs": len(records),
        "parent_checksums_sha256": file_hash(prior / "checksums.json"),
        "assignments_sha256": file_hash(assignment_path), "source_images_rehashed": len(sources),
        "all": counts(examples), "train": counts([e for e in examples if e["split"] == "train"]),
        "validation": counts([e for e in examples if e["split"] == "validation"]),
        "held_target_count": len(held), "held_sheet_rows": [n for e in held for n in e["sheet_rows"]],
        "covered_positive_annotation_rows": sum(len(e["sheet_rows"]) for e in examples),
        "multiple_acceptable_target_examples": sum(len(e["acceptable_targets"]) > 1 for e in examples),
        "changed_parent_splits": 0, "cross_split_source_or_rendered_duplicates": 0,
        "rendering": {"max_pixels": MAX_PIXELS, "outline_rgb": [255, 40, 30], "outline_width_after_resize": 4,
                      "negative_v2_width6_metadata_superseded": True, "positive_view_selection": "assistant_visual_localization"},
        "validation_is_end_to_end": False, "model_training_executed": False,
        "positive_boxes_human_reviewed": False,
        "readiness": "SFT 입력 생성·구조 검증 완료를 뜻합니다. 새 오류 box의 사람 검수와 GPU 학습은 실행하지 않았습니다."}
    write_json(out / "summary.json", summary)
    for name in ["judge_v4.txt", "answer_schema.json", "sft_dataset.py"]:
        shutil.copy2(HERE / name, out / name)
    shutil.copy2(assignment_path, out / assignment_path.name)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*")) if p.is_file()})
    for p in out.iterdir():
        if p.is_file() and p.name != "sft_dataset.py":
            shutil.copy2(p, metadata / p.name)
    if verify_snapshot(prior) != prior_hashes:
        raise RuntimeError("처리 중 기존 snapshot이 바뀌었습니다")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["prior", "assignments", "data", "out", "metadata"]:
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.prior, args.assignments, args.data, args.out, args.metadata), ensure_ascii=False, indent=2))
