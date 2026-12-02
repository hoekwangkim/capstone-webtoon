"""시트 비교용 bundle(sft_sheet_v1 구조)에 신규 합성 train pair를 붙인 새 root를 만듭니다.

- base/ 는 sft_synth_v{K}(train 70+신규, validation 16)를 그대로 씁니다.
- control/·sheet/ arm 입력은 기존 줄을 그대로 두고, 신규 pair를 두 이미지 입력으로 추가합니다.
  신규 합성 작품에는 캐릭터 시트가 없어 sheet arm에서도 Picture 3이 없습니다(기존 미연결 사례와 같은 처리).
- 기존 줄을 같은 함수로 다시 만들어 원본과 같은지 먼저 확인합니다(생성 규칙 자체 검증).
사용: python build_sheet_synth_bundle.py --sheet-root <sft_sheet_v1> --base <sft_synth_vK> --out <sft_sheet_synth_vK>
"""
import argparse
import json
import shutil
from pathlib import Path

from build_training_manifest import file_hash, write_json
from sheet_sft_core import load_sheet_bundle, make_messages


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def arm_row(base_row, arm, link):
    has = arm == "sheet" and link["sheet_id"] is not None
    images = ["base/" + n for n in base_row["images"]] + ([f"sheets/{link['sheet_id']}.png"] if has else [])
    return {"id": base_row["id"], "images": images, "messages": make_messages(base_row["messages"], has)}


def main(sheet_root, base, out):
    old_conn = json.loads((sheet_root / "connections.json").read_text())
    conn = {c["id"]: c for c in old_conn}
    meta = {m["id"]: m for m in read_jsonl(base / "examples.metadata.jsonl")}
    out.mkdir(exist_ok=False)
    shutil.copytree(base, out / "base")
    for name in ["sheets", "sheet_provenance.json", "protocol.json"]:
        src = sheet_root / name
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, out / name)
    new_conn = list(old_conn)
    for split in ["train", "validation"]:
        base_rows = read_jsonl(base / f"{split}.jsonl")
        for r in base_rows:
            if r["id"] not in conn:
                m = meta[r["id"]]
                c = {"id": r["id"], "split": split, "class_label": m["class_label"],
                     "kind": m["assistant_target"]["종류"], "reference_character": None, "sheet_id": None,
                     "mapping_provenance": "synthetic_work_no_sheet", "mapping_human_reviewed": False,
                     "mapping_basis": "신규 합성 작품(공작님·하렘·신의 탑 2부)은 캐릭터 시트가 없음",
                     "reference_image_sha256": None, "original_label_unchanged": True}
                conn[r["id"]] = c
                new_conn.append(c)
        for arm in ["control", "sheet"]:
            old_rows = read_jsonl(sheet_root / arm / f"{split}.jsonl")
            old_inf = read_jsonl(sheet_root / arm / f"{split}.inference.jsonl")
            rows, inf = [], []
            for i, r in enumerate(base_rows):
                row = arm_row(r, arm, conn[r["id"]])
                irow = {**row, "messages": row["messages"][:1]}
                if i < len(old_rows):
                    if row != old_rows[i] or irow != old_inf[i]:
                        raise ValueError(f"기존 {arm}/{split} 입력 재생성 불일치: {r['id']}")
                rows.append(row)
                inf.append(irow)
            if len(rows) < len(old_rows):
                raise ValueError("기존 입력보다 줄이 적습니다")
            (out / arm).mkdir(exist_ok=True)
            for name, data in [(f"{split}.jsonl", rows), (f"{split}.inference.jsonl", inf)]:
                (out / arm / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in data))
    write_json(out / "connections.json", new_conn)
    write_json(out / "summary.json", {"dataset_version": out.name, "parent_sheet_root": str(sheet_root),
                                      "parent_sheet_checksums_sha256": file_hash(sheet_root / "checksums.json"),
                                      "base": str(base), "base_checksums_sha256": file_hash(base / "checksums.json"),
                                      "new_connections_without_sheet": len(new_conn) - len(old_conn)})
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p)
                                        for p in sorted(out.rglob("*")) if p.is_file() and p != out / "checksums.json"})
    n = (len(read_jsonl(base / "train.jsonl")), len(read_jsonl(base / "validation.jsonl")))
    counts = {arm: {s: len(v) for s, v in load_sheet_bundle(out, arm, n).items()} for arm in ["control", "sheet"]}
    print(json.dumps({"counts": counts, "new_connections": len(new_conn) - len(old_conn)}, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ["sheet-root", "base", "out"]:
        p.add_argument("--" + a, type=Path, required=True)
    g = p.parse_args()
    main(g.sheet_root, g.base, g.out)
