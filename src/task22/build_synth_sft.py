"""기존 SFT base(train 70·validation 16)에 신규 합성 학습 가능 pair를 train으로 더한 새 bundle을 만듭니다.

- 기존 bundle과 Drive 원본은 읽기만 합니다. 기존 validation 16건은 그대로 둡니다.
- 신규 pair는 모두 train입니다(신규 원본 group은 기존 SFT·예약 시험셋과 겹치지 않음: synth_audit_v1).
- box는 assistant 시각 지정(0..1000 정규화)이며 사람 검수가 아닙니다. 렌더링은 기존 build_sft_inputs.render와 같습니다.
사용: python build_synth_sft.py --base <sft_sheet_v1/base> --manifest <synth_audit_v2/manifest_ready.jsonl>
       --boxes <synth_box_assignments_v1.json> --drive <webtoon_data> --out <새 bundle>
"""
import argparse
import json
import math
import shutil
from collections import Counter
from copy import deepcopy
from pathlib import Path

from PIL import Image
from jsonschema import validate

from build_sft_inputs import message_record, rect, render
from build_training_manifest import HERE, file_hash, pixel_hash, write_json, write_jsonl

Image.MAX_IMAGE_PIXELS = None
NORMAL_GOLD = {"같은인물": "예", "차이": "없음", "종류": "없음", "부위": "없음", "소품": "없음",
               "근거": "좌우·생성소멸 범위에서 확인된 오류가 없습니다."}


def verify_bundle(root):
    checks = json.loads((root / "checksums.json").read_text())
    for name, h in checks.items():
        p = (root / name).resolve()
        if not p.is_relative_to(root.resolve()) or file_hash(p) != h:
            raise ValueError(f"기존 bundle hash 불일치: {name}")
    return checks


def contains(outer, inner):
    return outer[0] <= inner[0] and outer[1] <= inner[1] and outer[2] >= inner[2] and outer[3] >= inner[3]


def error_target(row, prop_override):
    t = row["target"]
    prop = prop_override.get(row["case_id"], t["소품"]) if t["부위"] == "소품" else "없음"
    return {"같은인물": "예", "차이": "있음", "종류": t["종류"], "부위": t["부위"], "소품": prop, "근거": t["change"]}


def main(base, manifest, boxes, drive, out):
    base_checks = verify_bundle(base)
    schema = json.loads((base / "answer_schema.json").read_text())
    prompt = (base / "judge_v4.txt").read_text().strip()
    if (HERE / "judge_v4.txt").read_text().strip() != prompt:
        raise ValueError("고정 prompt가 기존 bundle과 다릅니다")
    rows = [json.loads(x) for x in manifest.read_text().splitlines()]
    assign = json.loads(boxes.read_text())
    box = assign["cases"]
    prop_override = assign.get("prop_short_names", {})
    old_meta = [json.loads(x) for x in (base / "examples.metadata.jsonl").read_text().splitlines()]
    old_groups = {m["group_id"] for m in old_meta}
    old_split = {m["id"]: m["split"] for m in old_meta}

    out.mkdir(exist_ok=False)
    (out / "images").mkdir()
    for name in base_checks:
        if name.startswith("images/"):
            shutil.copy2(base / name, out / name)

    new_examples, held = [], []
    cache = {}
    for r in rows:
        if r["tier"] != "학습 입력 생성 가능":
            raise ValueError("학습 가능 manifest만 입력으로 받습니다")
        b = box.get(r["case_id"])
        reason = None
        if b is None:
            reason = "box 지정 없음"
        elif b.get("ref") is None:
            reason = "기준컷에서 대상 인물을 찾지 못함(assistant)"
        elif b.get("ref_identity") != "clear":
            reason = "기준컷 인물 동일성 불확실(assistant)"
        base_rec = {"id": r["pair_id"], "source_pair_id": r["case_id"], "split": "train", "group_id": r["group_id"],
                    "work": r["work"], "episode": r["episode"], "xlsx_row": r["xlsx_row"], "pair_kind": r["pair_kind"],
                    "sheet_rows": [],
                    "leakage_keys": [f"episode:{r['work']}/{r['episode_dir'].split('/')[1]}", f"pixel:{r['reference_cut']['pixel_sha256']}",
                                     f"pixel:{r['check_cut']['pixel_sha256']}", f"file:{r['check_cut']['file_sha256']}"]}
        if r["group_id"] in old_groups:
            raise ValueError("신규 group이 기존 SFT group과 겹칩니다")
        if reason:
            held.append({**base_rec, "reason": reason, "sft_input_ready": False})
            continue
        ref_src = drive / r["reference_cut"]["source"]
        if ref_src not in cache:
            cache.clear()
            with Image.open(ref_src) as im:
                cache[ref_src] = im.convert("RGB")
        ref_piece = cache[ref_src].crop(tuple(r["reference_cut"]["box_in_episode_xyxy"]))
        if pixel_hash(ref_piece) != r["reference_cut"]["pixel_sha256"]:
            raise ValueError(f"기준컷 pixel hash 불일치: {r['case_id']}")
        with Image.open(drive / r["check_cut"]["path"]) as im:
            q_piece = im.convert("RGB")
        if pixel_hash(q_piece) != r["check_cut"]["pixel_sha256"]:
            raise ValueError(f"검사 컷 pixel hash 불일치: {r['pair_id']}")
        notes = []
        qbox_n = list(b["query"])
        cb = r["box"]["change_bbox_in_check_cut"]
        w, h = q_piece.size
        edit_n = [cb[0] * 1000 / w, cb[1] * 1000 / h, cb[2] * 1000 / w, cb[3] * 1000 / h]
        if not contains(qbox_n, edit_n):
            qbox_n = [min(qbox_n[0], math.floor(edit_n[0])), min(qbox_n[1], math.floor(edit_n[1])),
                      max(qbox_n[2], math.ceil(edit_n[2])), max(qbox_n[3], math.ceil(edit_n[3]))]
            qbox_n = [max(0, qbox_n[0]), max(0, qbox_n[1]), min(1000, qbox_n[2]), min(1000, qbox_n[3])]
            notes.append("검사 box가 변경 영역을 모두 포함하도록 확장")
        ref_box = rect(b["ref"], ref_piece.size, True)
        q_box = rect(qbox_n, q_piece.size, True)
        target = error_target(r, prop_override) if r["pair_kind"] == "합성 오류" else dict(NORMAL_GOLD)
        validate(target, schema)
        images, rendered_hash, sizes = [], [], []
        for idx, (piece, bx) in enumerate([(ref_piece, ref_box), (q_piece, q_box)]):
            rendered = render(piece, bx)
            name = f"images/{r['pair_id']}_{idx}.png"
            rendered.save(out / name)
            images.append(name)
            rendered_hash.append(pixel_hash(rendered))
            sizes.append(list(rendered.size))
        new_examples.append({**base_rec, "class_label": "error" if r["pair_kind"] == "합성 오류" else "normal",
            "source_images": [
                {"path": r["reference_cut"]["source"], "crop_xyxy": r["reference_cut"]["box_in_episode_xyxy"],
                 "pixel_sha256": r["reference_cut"]["pixel_sha256"], "size": list(ref_piece.size),
                 "view_xyxy": [0, 0, *ref_piece.size], "box_in_view_xyxy": ref_box},
                {"path": r["check_cut"]["path"], "sha256": r["check_cut"]["file_sha256"],
                 "pixel_sha256": r["check_cut"]["pixel_sha256"], "size": [w, h],
                 "view_xyxy": [0, 0, w, h], "box_in_view_xyxy": q_box}],
            "assistant_target": target, "acceptable_targets": [target],
            "label_provenance": r["label_evidence"], "box_provenance": "assistant_visual_localization",
            "human_box_reviewed": False,
            "box_assistant_flags": {"ref_identity": b.get("ref_identity"),
                                    "attribute_visible_in_ref": b.get("attribute_visible_in_ref"),
                                    "note": b.get("note", "")},
            "localization_note": "; ".join(notes), "images": images, "rendered_pixel_sha256": rendered_hash,
            "rendered_sizes": sizes, "ready_for_training": True, "sft_input_ready": True})

    # split 누수 검사: 기존 validation과 신규 train의 group·원본·렌더링 pixel이 겹치지 않아야 합니다.
    val_keys = set()
    for m in old_meta:
        if m["split"] == "validation":
            val_keys.update([m["group_id"], *m["leakage_keys"], *m["rendered_pixel_sha256"]])
    for e in new_examples:
        hit = val_keys & {e["group_id"], *e["leakage_keys"], *e["rendered_pixel_sha256"]}
        if hit:
            raise ValueError(f"validation 누수: {e['id']} {hit}")
    pairs = [tuple(e["rendered_pixel_sha256"]) for e in new_examples]
    if len(pairs) != len(set(pairs)):
        raise ValueError("동일 입력 pair가 중복 생성됐습니다")

    old_train = (base / "train.jsonl").read_text().splitlines()
    old_train_inf = (base / "train.inference.jsonl").read_text().splitlines()
    new_train = [json.dumps(message_record(e, prompt), ensure_ascii=False) for e in new_examples]
    new_train_inf = [json.dumps(message_record(e, prompt, False), ensure_ascii=False) for e in new_examples]
    (out / "train.jsonl").write_text("\n".join(old_train + new_train) + "\n")
    (out / "train.inference.jsonl").write_text("\n".join(old_train_inf + new_train_inf) + "\n")
    for name in ["validation.jsonl", "validation.inference.jsonl", "answer_schema.json", "judge_v4.txt", "sft_dataset.py"]:
        shutil.copy2(base / name, out / name)
    write_jsonl(out / "examples.metadata.jsonl", old_meta + new_examples)
    old_held = [json.loads(x) for x in (base / "held_targets.jsonl").read_text().splitlines()]
    write_jsonl(out / "held_targets.jsonl", old_held + held)
    shutil.copy2(boxes, out / boxes.name)

    def counts(es, key):
        return dict(Counter(key(e) for e in es))
    summary = {
        "dataset_version": "sft_synth_v1", "created_on": "2026-11-28",
        "base_bundle": str(base), "base_checksums_sha256": file_hash(base / "checksums.json"),
        "manifest": str(manifest), "manifest_sha256": file_hash(manifest),
        "boxes_sha256": file_hash(boxes),
        "train": {"old": len(old_train), "new": len(new_examples), "total": len(old_train) + len(new_examples)},
        "validation": {"total": sum(1 for v in old_split.values() if v == "validation"), "changed": 0},
        "new_by_work_kind": counts(new_examples, lambda e: f"{e['work']}|{e['assistant_target']['종류']}"),
        "new_groups": len({e["group_id"] for e in new_examples}),
        "new_held": [{"id": x["id"], "reason": x["reason"]} for x in held],
        "query_box_expanded_to_edit_area": sum(bool(e["localization_note"]) for e in new_examples),
        "assistant_flag_attribute_not_visible_in_ref": sorted(
            e["id"] for e in new_examples if e["box_assistant_flags"]["attribute_visible_in_ref"] is False),
        "rendering": {"same_as": "build_sft_inputs.render", "max_pixels": 800000, "outline_rgb": [255, 40, 30], "width": 4},
        "sheet_inputs": "신규 작품에는 캐릭터 시트가 없어 두 이미지 입력입니다. sheet arm bundle은 만들지 않았습니다.",
        "boxes_human_reviewed": False, "model_training_executed": False,
    }
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p)
                                        for p in sorted(out.rglob("*")) if p.is_file()})
    if verify_bundle(base) != base_checks:
        raise RuntimeError("처리 중 기존 bundle이 바뀌었습니다")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ["base", "manifest", "boxes", "drive", "out"]:
        p.add_argument("--" + a, type=Path, required=True)
    main(**vars(p.parse_args()))
