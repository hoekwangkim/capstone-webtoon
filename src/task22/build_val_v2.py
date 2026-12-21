"""검증셋 v2 추가분(합성 16사례 32쌍)을 만듭니다. 기존 개발 validation 16쌍은 그대로 두고, 이 추가분만 따로 추론·채점합니다.

- 사례: 회신 대기였던 17사례 중 S036을 뺀 16사례(S036은 목록 y 구간 밖 변경·normal_cut 불일치로 제외).
  담당자 확인(2026-11-30): 모두 팀원 검토 완료, xlsx에 승인 표시만 없음. 결정: docs/adr/2026-11-30-pending-synth-cases-to-validation.md
- 렌더링·정답은 학습 bundle(build_synth_sft.py)과 같은 규칙입니다(기준 컷 crop, 검사 box가 변경 영역을 포함하도록 확장, 80만 화소·빨간 4px box).
- box는 assistant(서브에이전트) 시각 지정이며 사람 검수가 아닙니다.
- 출력 형식은 44교시 bundle과 같습니다(run_t44_eval_v2.py --stage t44로 추론). 파일 이름 t44.*는 실행기 호환용입니다.
  variant: v4_nosheet(control·sheet 모델), b_nosheet(base_B·A_B 모델). 이 작품들은 캐릭터 시트가 없어 모두 2장입니다.
- 누수 검사: train422·기존 validation과 group·원본 pixel·그린 그림 pixel이 겹치면 중단합니다.
사용: python build_val_v2.py <val_v2 폴더> <boxes json> <sft_sheet_synth_v2 폴더>
"""
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from jsonschema import validate

from build_sft_inputs import rect, render
from build_training_manifest import file_hash, pixel_hash, write_json
from build_synth_sft import NORMAL_GOLD, contains, error_target
from sheet_sft_core import ROLE_NOTE, make_messages

HERE = Path(__file__).resolve().parent
DRIVE = Path("/Users/a/Google Drive/My Drive/캡디_웹툰 테스트/webtoon_data")
Image.MAX_IMAGE_PIXELS = None
CASES = "S099 S121 S148 S159 S161 S171 S188 S023 S025 S044 S051 S054 S076 S085 S109 S127".split()


def main(root, boxes_path, train_bundle):
    root, train_bundle = Path(root), Path(train_bundle)
    out = root / "bundle"
    if out.exists():
        raise FileExistsError(out)
    rows = [json.loads(x) for x in (root / "manifest_val_v2.jsonl").read_text().splitlines() if x.strip()]
    assert sorted({r["case_id"] for r in rows}) == sorted(CASES) and len(rows) == 32
    box = json.loads(Path(boxes_path).read_text())
    prop_override = json.loads((HERE / "synth_box_assignments_v2.json").read_text()).get("prop_short_names", {})
    # 소품명 24자 제한(schema)을 넘는 2건은 schema를 바꾸지 않고 이름만 줄입니다(assistant 축약, 학습 bundle의 S042·S059와 같은 방식).
    VAL_PROP_SHORT = {"S023": "케이프 어깨 은회색 꺾은선 장식", "S076": "흰 꽃 머리장식"}
    assert all(len(v) <= 24 for v in VAL_PROP_SHORT.values())
    prop_override = {**prop_override, **VAL_PROP_SHORT}
    schema = json.loads((HERE / "answer_schema.json").read_text())
    train_meta = [json.loads(x) for x in (train_bundle / "base/examples.metadata.jsonl").read_text().splitlines()]
    seen = {"group": set(), "pixel": set()}
    for m in train_meta:
        seen["group"].add(m["group_id"])
        seen["pixel"].update(m["rendered_pixel_sha256"])
        seen["pixel"].update(s.get("pixel_sha256") for s in m["source_images"] if s.get("pixel_sha256"))
    (out / "images").mkdir(parents=True)
    meta, problems, cache = [], [], {}
    for r in sorted(rows, key=lambda r: (r["case_id"], r["pair_kind"] != "합성 오류")):
        b = box[r["case_id"]]
        if b.get("ref") is None:
            problems.append((r["case_id"], "기준 컷 box 없음"))
            continue
        if r["group_id"] in seen["group"]:
            raise SystemExit(f"train422와 회차가 겹침: {r['case_id']} {r['group_id']}")
        ref_src = DRIVE / r["reference_cut"]["source"]
        if ref_src not in cache:
            cache.clear()
            with Image.open(ref_src) as im:
                cache[ref_src] = im.convert("RGB")
        ref_piece = cache[ref_src].crop(tuple(r["reference_cut"]["box_in_episode_xyxy"]))
        assert pixel_hash(ref_piece) == r["reference_cut"]["pixel_sha256"], r["case_id"]
        with Image.open(DRIVE / r["check_cut"]["path"]) as im:
            q_piece = im.convert("RGB")
        assert pixel_hash(q_piece) == r["check_cut"]["pixel_sha256"], r["pair_id"]
        if {r["reference_cut"]["pixel_sha256"], r["check_cut"]["pixel_sha256"]} & seen["pixel"]:
            raise SystemExit(f"train422와 원본 그림이 겹침: {r['pair_id']}")
        qbox_n = list(b["query"])
        cb = r["box"]["change_bbox_in_check_cut"]
        w, h = q_piece.size
        edit_n = [cb[0] * 1000 / w, cb[1] * 1000 / h, cb[2] * 1000 / w, cb[3] * 1000 / h]
        note = ""
        if not contains(qbox_n, edit_n):
            qbox_n = [max(0, min(qbox_n[0], math.floor(edit_n[0]))), max(0, min(qbox_n[1], math.floor(edit_n[1]))),
                      min(1000, max(qbox_n[2], math.ceil(edit_n[2]))), min(1000, max(qbox_n[3], math.ceil(edit_n[3])))]
            note = "검사 box가 변경 영역을 모두 포함하도록 확장"
        ref_box, q_box = rect(b["ref"], ref_piece.size, True), rect(qbox_n, q_piece.size, True)
        target = error_target(r, prop_override) if r["pair_kind"] == "합성 오류" else dict(NORMAL_GOLD)
        validate(target, schema)
        names, phash, rawh = [], [], []
        for i, (piece, bx) in enumerate([(ref_piece, ref_box), (q_piece, q_box)]):
            rendered = render(piece, bx)
            name = f"images/{r['pair_id']}_{i}.png"
            rendered.save(out / name)
            names.append(name)
            phash.append(pixel_hash(rendered))
            rawh.append(hashlib.sha256(rendered.tobytes()).hexdigest())
        if set(phash) & seen["pixel"]:
            raise SystemExit(f"train422와 그린 그림이 겹침: {r['pair_id']}")
        meta.append({"id": r["pair_id"], "case_id": r["case_id"], "group": "error" if r["pair_kind"] == "합성 오류" else "nodiff",
                     "work": r["work"], "group_id": r["group_id"], "images": names, "rendered_pixel_sha256": phash,
                     "rendered_raw_sha256": rawh, "assistant_target": target, "acceptable_targets": [target],
                     "box_provenance": "assistant_visual_localization(서브에이전트)", "human_box_reviewed": False,
                     "box_flags": {k: b.get(k) for k in ("ref_identity", "attribute_visible_in_ref", "note")},
                     "localization_note": note, "label_note": "팀원 검토 완료(담당자 확인 2026-11-30, xlsx 승인 표시 없음)",
                     "sheet_person": None, "sheet_file": None, "sheet_pixel_sha256": None})
    if problems:
        raise SystemExit(f"box 문제: {problems}")
    prompts = {"v4": (HERE / "judge_v4.txt").read_text().strip(), "b": (HERE / "judge_v4_b.txt").read_text().strip()}
    for pv, prompt in prompts.items():
        user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
        msgs = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], False)[:1]
        assert msgs[0]["content"][-1]["text"] == prompt + ROLE_NOTE
        (out / f"{pv}_nosheet").mkdir()
        (out / f"{pv}_nosheet/t44.inference.jsonl").write_text("".join(
            json.dumps({"id": m["id"], "group": m["group"], "images": m["images"], "messages": msgs}, ensure_ascii=False) + "\n" for m in meta))
    (out / "t44.metadata.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta))
    summary = {"version": "val_v2_addition", "pairs": len(meta), "cases": len({m["case_id"] for m in meta}),
               "groups": dict(Counter(m["group"] for m in meta)),
               "kinds": dict(Counter(m["assistant_target"]["종류"] for m in meta)),
               "works": dict(Counter(m["work"] for m in meta)),
               "box_flags": dict(Counter(m["box_flags"]["ref_identity"] for m in meta)),
               "prop_short_names": {"S023": "케이프 어깨 은회색 꺾은선 장식", "S076": "흰 꽃 머리장식"}, "excluded": {"S036": "목록 y 구간 밖 변경 208행, normal_cut이 원본 회차 crop과 불일치(감사 run3)"},
               "leak_check": "train422·기존 validation과 group·원본 pixel·그린 그림 pixel 겹침 0건",
               "audit": ["synth_audit_run3", "girl_audit_run3"], "boxes": str(boxes_path), "boxes_sha256": file_hash(boxes_path)}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*"))
                                        if p.is_file() and p != out / "checksums.json"})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
