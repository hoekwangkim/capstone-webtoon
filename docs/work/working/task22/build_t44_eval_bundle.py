"""44교시 시험셋 63쌍(testset/t44_judge_only.jsonl)을 LoRA 두 arm(control, sheet)이 읽는 추론 bundle로 만듭니다.

- 그림은 run_baseline.py의 render와 같은 규칙으로 그립니다(그림당 80만 화소 상한, LANCZOS, 축소 뒤 빨간 4px box).
  이것은 build_sft_inputs.render(학습 입력)와 같은 규칙입니다. 학습 오류 쌍에 쓴 view 잘라내기는 하지 않습니다(시험셋에 새 위치 지정을 넣지 않기 위해).
- 질문은 학습 때와 같이 judge_v4 + sheet_sft_core.ROLE_NOTE입니다(두 arm 모두).
- 44교시 인물의 캐릭터 시트는 없으므로 sheet arm도 63쌍 전부 두 장 입력입니다(학습 bundle의 시트 미연결 쌍과 같은 처리).
- 검사: 쌍 수·묶음별 수, box가 그림 안인지, 기준선 실행의 그림 hash와 같은지, 학습 bundle·시트에 44교시가 섞이지 않았는지.
사용: python build_t44_eval_bundle.py --data <webtoon_data> --train-bundle <sft_sheet_synth_v2> --baseline-answers <answers.jsonl> --out <t44_lora_eval_v1/bundle>
"""
import argparse
import hashlib
import json
import math
import shutil
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

from build_training_manifest import file_hash, pixel_hash, resolve, write_json
from sheet_sft_core import ROLE_NOTE, make_messages

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parent / "testset" / "t44_judge_only.jsonl"
INPUTS_SHA256 = "eb27e3ba297234d3d6ac7675e0f54f47ad99f3ffdc455a5fa307d07a99343543"  # 기준선 실행(run.json input_sha256)과 같은 파일
MAX_PIXELS = 800000
WORK = "44교시 생존 수업"
EXPECTED_GROUPS = {"error": 13, "nodiff": 39, "parting": 11}
EXPECTED_CODES = {"좌우": 6, "생성소멸": 7}


def nfc(text):
    return unicodedata.normalize("NFC", text)


def source_rel(side):
    return side["path"] if side["kind"] == "cut" else side["episode"] + "/episode.png"


def render(piece, box):
    """run_baseline.render와 같은 순서: 축소 → 축소한 좌표로 4px 빨간 box."""
    scale = min(1.0, math.sqrt(MAX_PIXELS / (piece.width * piece.height)))
    if scale < 1:
        piece = piece.resize((max(1, int(piece.width * scale)), max(1, int(piece.height * scale))), Image.Resampling.LANCZOS)
    else:
        piece = piece.copy()
    ImageDraw.Draw(piece).rectangle([v * scale for v in box], outline=(255, 40, 30), width=4)
    return piece, scale


def main(data, train_bundle, baseline_answers, out):
    if out.exists():
        raise FileExistsError("기존 결과는 덮어쓰지 않습니다")
    if file_hash(INPUTS) != INPUTS_SHA256:
        raise ValueError("t44_judge_only.jsonl이 기준선 때 입력과 다릅니다")
    rows = [json.loads(x) for x in INPUTS.read_text().splitlines() if x.strip()]
    keys = [r["key"] for r in rows]
    assert len(rows) == 63 and len(set(keys)) == 63
    assert dict(Counter(r["group"] for r in rows)) == EXPECTED_GROUPS
    assert dict(Counter(r["code"] for r in rows if r["group"] == "error")) == EXPECTED_CODES
    assert all(nfc(source_rel(r[s])).startswith(WORK + "/") for r in rows for s in ("prev", "query"))
    baseline = {}
    for line in Path(baseline_answers).read_text().splitlines():
        if line.strip():
            a = json.loads(line)
            baseline[a["key"]] = a
    assert set(baseline) == set(keys)
    prompt = (HERE / "judge_v4.txt").read_text().strip()
    out.mkdir(parents=True)
    (out / "images").mkdir()
    Image.MAX_IMAGE_PIXELS = None
    cache, records, inference, box_problems, source_hashes = {}, [], [], [], {}
    baseline_match = Counter()
    for r in rows:
        name = r["key"].replace("|", "_")
        images, meta_sides = [], []
        for index, role in enumerate(("prev", "query")):
            side = r[role]
            rel = source_rel(side)
            path = resolve(data, rel)
            if rel not in source_hashes:
                source_hashes[rel] = file_hash(path)
            if side["kind"] == "piece":
                if path not in cache:
                    cache.clear()
                    with Image.open(path) as im:
                        cache[path] = im.convert("RGB")
                im = cache[path]
                if not 0 <= side["y0"] < side["y1"] <= im.height:
                    box_problems.append({"key": r["key"], "role": role, "problem": "조각 y 범위가 회차 그림 밖"})
                piece = im.crop((0, side["y0"], im.width, side["y1"]))
            else:
                with Image.open(path) as im:
                    piece = im.convert("RGB")
            box = [0, 0, piece.width - 1, piece.height - 1] if side["box"] == "full" else side["box"]
            x0, y0, x1, y1 = box
            if not (0 <= x0 < x1 <= piece.width and 0 <= y0 < y1 <= piece.height):
                box_problems.append({"key": r["key"], "role": role, "box": box, "size": list(piece.size), "problem": "box가 그림 밖"})
            source_pixel = pixel_hash(piece)
            rendered, scale = render(piece, box)
            file_name = f"images/{name}_{index}.png"
            rendered.save(out / file_name)
            with Image.open(out / file_name) as saved:
                assert saved.convert("RGB").tobytes() == rendered.tobytes(), "PNG 저장 뒤 pixel이 달라졌습니다"
            raw_hash = hashlib.sha256(rendered.tobytes()).hexdigest()  # run_baseline answers.jsonl image_sha256과 같은 계산
            same = raw_hash == baseline[r["key"]]["image_sha256"][index] and list(rendered.size) == list(baseline[r["key"]]["sizes"][index])
            baseline_match[same] += 1
            images.append(file_name)
            meta_sides.append({"role": role, "source": rel, "source_file_sha256": source_hashes[rel], "kind": side["kind"],
                               **({"y0": side["y0"], "y1": side["y1"]} if side["kind"] == "piece" else {}),
                               "box": side["box"], "box_src": side.get("box_src", "pipeline"), "source_size": list(piece.size),
                               "source_pixel_sha256": source_pixel, "scale": scale, "rendered_size": list(rendered.size),
                               "rendered_raw_sha256": raw_hash, "rendered_pixel_sha256": pixel_hash(rendered),
                               "same_as_baseline_render": same})
        user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
        dummy = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
        messages = make_messages([user, dummy], False)[:1]  # 학습 control·시트 미연결 쌍과 같은 함수
        assert messages[0]["content"][-1]["text"] == prompt + ROLE_NOTE and len(messages[0]["content"]) == 3
        inference.append({"id": r["key"], "group": r["group"], "images": images, "messages": messages})
        records.append({"id": r["key"], "group": r["group"], **({"row": r["row"]} if r["group"] == "error" else {"pair_id": r["id"]}),
                        "images": images, "rendered_pixel_sha256": [s["rendered_pixel_sha256"] for s in meta_sides],
                        "rendered_raw_sha256": [s["rendered_raw_sha256"] for s in meta_sides], "sides": meta_sides,
                        "sheet_id": None})
    # 학습 bundle·시트와 겹치는지 검사
    train_meta = [json.loads(x) for x in (train_bundle / "base/examples.metadata.jsonl").read_text().splitlines() if x.strip()]
    train_works = Counter(m["work"] for m in train_meta)
    train_sources = {nfc(s["path"]) for m in train_meta for s in m["source_images"]}
    train_rendered = {h for m in train_meta for h in m["rendered_pixel_sha256"]}
    train_source_pixels = {s["pixel_sha256"] for m in train_meta for s in m["source_images"] if "pixel_sha256" in s}
    train_file_hashes = {s["sha256"] for m in train_meta for s in m["source_images"] if "sha256" in s}
    sheets = json.loads((train_bundle / "sheet_provenance.json").read_text())
    sheet_folders = Counter(x["folder"] for a in sheets for x in a["retained"] + a.get("excluded", []))
    leak = {
        "train_examples": len(train_meta), "train_works": dict(train_works),
        "train_work_names_with_44": [w for w in train_works if "44교시" in nfc(w)],
        "train_source_paths_under_44": sorted(p for p in train_sources if nfc(p).split("/")[0].startswith("44교시") or "/44교시" in nfc(p)),
        "rendered_pixel_overlap": sorted({h for rec in records for h in rec["rendered_pixel_sha256"]} & train_rendered),
        "source_pixel_overlap": sorted({s["source_pixel_sha256"] for rec in records for s in rec["sides"]} & train_source_pixels),
        "source_file_overlap": sorted(set(source_hashes.values()) & train_file_hashes),
        "sheet_count": len(sheets), "sheet_source_folders": dict(sheet_folders),
        "sheet_folders_with_44": [f for f in sheet_folders if "44교시" in nfc(f)],
    }
    leak["clean"] = not any(leak[k] for k in ("train_work_names_with_44", "train_source_paths_under_44", "rendered_pixel_overlap",
                                               "source_pixel_overlap", "source_file_overlap", "sheet_folders_with_44"))
    connections = [{"id": rec["id"], "group": rec["group"], "sheet_id": None, "mapping_provenance": "no_sheet_for_work",
                    "mapping_human_reviewed": False,
                    "mapping_basis": "44교시 인물의 캐릭터 시트가 없음(Drive sheet/에는 복학왕·사신소년 15명뿐, 학습 bundle 시트 13장도 같은 두 작품)"}
                   for rec in records]
    for arm in ("control", "sheet"):
        (out / arm).mkdir()
        (out / arm / "t44.inference.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inference))
    (out / "t44.metadata.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records))
    write_json(out / "sheet_connections.json", connections)
    shutil.copy2(HERE / "judge_v4.txt", out / "judge_v4.txt")
    shutil.copy2(INPUTS, out / "t44_judge_only.jsonl")
    summary = {"dataset_version": "t44_lora_eval_v1", "pairs": len(rows), "groups": dict(Counter(r["group"] for r in rows)),
               "error_codes": dict(Counter(r["code"] for r in rows if r["group"] == "error")),
               "inputs_sha256": INPUTS_SHA256, "prompt_sha256": file_hash(HERE / "judge_v4.txt"),
               "role_note_sha256": hashlib.sha256(ROLE_NOTE.encode()).hexdigest(),
               "source_files": len(source_hashes), "rendering": {"max_pixels": MAX_PIXELS, "resample": "LANCZOS",
                                                                  "outline_rgb": [255, 40, 30], "outline_width_after_resize": 4,
                                                                  "view_crop": False, "pillow": Image.__version__},
               "box_problems": box_problems,
               "baseline_render_match": {"same": baseline_match[True], "different": baseline_match[False], "images": 2 * len(rows),
                                         "baseline_answers": str(baseline_answers)},
               "sheet_connected_pairs": 0, "images_per_pair": 2, "arms_identical_inputs": True,
               "leak_check": leak}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*"))
                                        if p.is_file() and p != out / "checksums.json"})
    print(json.dumps({k: v for k, v in summary.items()}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-bundle", type=Path, required=True)
    parser.add_argument("--baseline-answers", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.data, args.train_bundle, args.baseline_answers, args.out)
