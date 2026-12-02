"""고정된 split에 기존 정상 검수와 사용자의 전체 범위 확인을 반영합니다.

원본 검수와 v1은 변경하지 않습니다. 이 단계는 label 반영이며 SFT 입력
렌더링이나 model 학습을 실행하지 않습니다.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from jsonschema import validate

from build_training_manifest import (
    HERE, file_hash, resolve, validate_split, write_json, write_jsonl,
)


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verify_snapshot(path):
    path = Path(path)
    checksums = json.loads((path / "checksums.json").read_text())
    for name, expected in checksums.items():
        if Path(name).name != name or file_hash(path / name) != expected:
            raise ValueError(f"기존 snapshot 무결성 불일치: {name}")
    return checksums


def accept_review(records, review, confirmation, review_hash, sample_hash, schema):
    """기존 ID·판정·scope·hash가 모두 맞을 때만 label을 확정합니다."""
    if confirmation.get("scope") != ["좌우", "생성소멸"] or confirmation.get("decision") != "accept_existing_full_scope_review":
        raise ValueError("전체 범위 검수 완료 확인이 없습니다")
    if confirmation.get("human_review_sha256") != review_hash or confirmation.get("sample_sha256") != sample_hash:
        raise ValueError("확인 대상 검수 파일 또는 sample이 바뀌었습니다")
    result = deepcopy(records)
    negatives = [r for r in result if r["source"] == "fp_check_sample"]
    ids = [r["review_id"] for r in negatives]
    confirmed_ids = confirmation.get("review_ids", [])
    if len(set(ids)) != len(ids) or len(set(confirmed_ids)) != len(confirmed_ids) or set(ids) != set(confirmed_ids):
        raise ValueError("검수 완료 ID와 manifest 후보가 일치하지 않습니다")
    answers = review.get("ans", {})
    if set(answers) != {key for i in ids for key in [i, i + "_t"]}:
        raise ValueError("기존 검수의 ID가 누락됐거나 추가됐습니다")
    for r in negatives:
        rid = r["review_id"]
        identity = answers[rid]
        if identity not in {"same", "diff"} or answers[rid + "_t"] != "no":
            raise ValueError(f"확인 내용과 충돌하는 기존 판정: {rid}")
        if r["label_status"] != "pending_full_scope_human_review":
            raise ValueError(f"이미 처리됐거나 예상하지 못한 상태: {rid}")
        if len(r["images"]) != 2:
            raise ValueError(f"2-image pair가 아닙니다: {rid}")
        boxes = []
        for im in r["images"]:
            crop = im.get("crop", {})
            x0, y0, x1, y1 = crop.get("box", [0, 0, 0, 0])
            width, height = im["size"]
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height and crop.get("y1", 0) - crop.get("y0", 0) == height):
                raise ValueError(f"기존 crop/box 좌표가 잘못됐습니다: {rid}")
            boxes.append(crop["box"])
        same = identity == "same"
        r["label_status"] = "full_scope_human_confirmed"
        r["class_label"] = "no_error_same_person" if same else "different_person"
        r["label_and_box_ready"] = True
        r["assistant_target"] = {
            "같은인물": "예" if same else "아니오", "차이": "없음", "종류": "없음",
            "부위": "없음", "소품": "없음",
            "근거": "좌우·생성소멸 범위에서 확인된 오류가 없습니다." if same else "두 그림의 대상 인물이 서로 다릅니다.",
        }
        validate(r["assistant_target"], schema)
        r["target_boxes"] = {"reference": boxes[0], "query": boxes[1], "coordinate_space": "crop_xyxy"}
        r["input_rendering"] = {"image_order": ["reference", "query"],
            "operation": "episode_y_crop_then_red_box", "outline_rgb": [255, 40, 30], "outline_width": 6}
        r["ready_for_training"] = False
        r["blockers"] = ["sft_input_packaging_pending"]
        r["provenance"] = {
            "original_review_accepted": True, "human_review_sha256": review_hash,
            "reviewer_as_recorded": review["who"], "review_date_as_recorded": review["date"],
            "raw_identity_answer": identity, "raw_error_answer": answers[rid + "_t"],
            "scope_confirmation": confirmation,
            "target_rationale_source": "사람 판정을 고정 문장으로 변환했으며 모델 생성 답을 사용하지 않았습니다",
        }
    return result


def promote(prior, out, confirmation_path, data, review_path=None, sample_path=None):
    prior, out = Path(prior), Path(out)
    if out.exists():
        raise FileExistsError("기존 출력은 덮어쓰지 않습니다")
    checksums = verify_snapshot(prior)
    snapshot = json.loads((prior / "source_snapshot.json").read_text())
    records = read_jsonl(prior / "pair_inventory.jsonl")
    review_path = Path(review_path or HERE.parent / "end2end/human_fp_check.json")
    sample_path = Path(sample_path or HERE.parent / "end2end/fp_check_sample.json")
    review_hash, sample_hash = file_hash(review_path), file_hash(sample_path)
    if review_hash != snapshot["source_files"]["old_fp_review"]["sha256"] or sample_hash != snapshot["source_files"]["fp_candidates"]["sha256"]:
        raise ValueError("v1에 고정된 검수 또는 sample과 현재 파일이 다릅니다")
    # 파일 bytes가 그대로이면 v1의 decode·crop·pixel 검증 근거를 재사용합니다.
    images = {}
    for r in records:
        for im in r["images"]:
            if im["path"] in images and images[im["path"]] != im["sha256"]:
                raise ValueError("동일 경로에 서로 다른 source hash가 있습니다")
            images[im["path"]] = im["sha256"]
    for path, expected in images.items():
        if file_hash(resolve(data, path)) != expected:
            raise ValueError(f"원본 이미지가 v1 이후 변경됐습니다: {path}")
    confirmation = json.loads(Path(confirmation_path).read_text())
    review = json.loads(review_path.read_text())
    schema = json.loads((HERE / "answer_schema.json").read_text())
    if file_hash(HERE / "answer_schema.json") != snapshot["source_files"]["answer_schema"]["sha256"] or file_hash(HERE / "judge_v4.txt") != snapshot["source_files"]["prompt"]["sha256"]:
        raise ValueError("v1의 prompt/schema가 변경됐습니다")
    updated = accept_review(records, review, confirmation, review_hash, sample_hash, schema)
    validate_split(updated, snapshot["aihub_work_exclusions"])
    for before, after in zip(records, updated, strict=True):
        for key in ["id", "group_id", "split", "images", "leakage_keys"]:
            if before[key] != after[key]:
                raise ValueError(f"split 또는 입력 변경: {before['id']} {key}")
        if before["source"] != "fp_check_sample" and before != after:
            raise ValueError("정상 검수 반영 중 기존 오류 record가 바뀌었습니다")
    summary = json.loads((prior / "summary.json").read_text())
    negatives = [r for r in updated if r["source"] == "fp_check_sample"]
    def counts(rs):
        classes = Counter(r.get("class_label", "error") for r in rs)
        return {"pairs": len(rs), "error_pairs": classes["error"],
            "same_person_normal_pairs": classes["no_error_same_person"],
            "different_person_negative_pairs": classes["different_person"],
            "works": dict(Counter(r["work"] for r in rs))}
    summary.update({
        "created_at": datetime.now(timezone.utc).isoformat(), "manifest_version": 2,
        "parent_snapshot": prior.name, "parent_checksums_sha256": file_hash(prior / "checksums.json"),
        "human_confirmed_negative_pairs": len(negatives),
        "verified_normal_pairs": sum(r["class_label"] == "no_error_same_person" for r in negatives),
        "different_person_negative_pairs": sum(r["class_label"] == "different_person" for r in negatives),
        "pending_normal_candidates": 0, "rereview_required": False,
        "label_and_box_ready_pairs": len(negatives), "total_pairs": len(updated),
        "train": counts([r for r in updated if r["split"] == "train"]),
        "validation": counts([r for r in updated if r["split"] == "validation"]),
        "blockers": ["positive_pair_target_boxes_and_final_targets_pending", "sft_input_packaging_pending"],
        "source_images_rehashed": len(images), "changed_split_assignments": 0,
        "readiness_definition": "label_and_box_ready는 정답·좌표 준비 여부이며, ready_for_training은 SFT 입력까지 생성됐는지 구분합니다.",
    })
    snapshot["human_decision"] = "2026-11-27 사용자 확인으로 기존 30쌍의 전체 범위 검수를 인정합니다. 재검수하지 않습니다."
    snapshot["normal_scope_confirmation"] = confirmation
    snapshot["accepted_original_fp_review"] = review
    snapshot["source_files"]["scope_confirmation"] = {"name": Path(confirmation_path).name, "sha256": file_hash(confirmation_path)}
    # 모든 검증 뒤 새 버전에만 결과를 기록합니다.
    out.mkdir(parents=True)
    for name in ["deferred_sheet_rows.jsonl", "excluded.jsonl", "split_groups.json"]:
        shutil.copy2(prior / name, out / name)
    write_json(out / "summary.json", summary)
    write_json(out / "source_snapshot.json", snapshot)
    write_json(out / "normal_scope_confirmation.json", confirmation)
    write_jsonl(out / "pair_inventory.jsonl", updated)
    write_jsonl(out / "confirmed_negative_pairs.jsonl", negatives)
    write_jsonl(out / "normal_review_queue.jsonl", [])
    for split in ["train", "validation"]:
        write_jsonl(out / f"{split}.provisional.jsonl", [r for r in updated if r["split"] == split])
        write_jsonl(out / f"{split}.labeled.jsonl", [r for r in negatives if r["split"] == split])
        write_jsonl(out / f"{split}.ready.jsonl", [])
    write_json(out / "checksums.json", {p.name: file_hash(p) for p in sorted(out.iterdir()) if p.is_file()})
    if verify_snapshot(prior) != checksums:
        raise RuntimeError("반영 중 기존 snapshot이 바뀌었습니다")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--confirmation", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(promote(args.prior, args.out, args.confirmation, args.data), ensure_ascii=False, indent=2))
