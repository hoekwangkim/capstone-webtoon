"""원인 1(오류 부위가 너무 작다) 확인용 확대 쌍 bundle을 만든다. 시험 전용이며 학습에 쓰지 않는다.
대상: 얼굴이 보이는 44교시 오류 중 판정까지 가도 못 잡던 81·84·95.
확대 단계
  z0 = 기존 판정만 그림 그대로(bundle_v2에서 복사). 저장된 답과 같은지 보는 재현 확인용.
  z1 = 대상 인물 box에 여백 10%를 두고 잘라 약 60만 화소로 키움. box는 인물 box 그대로.
  z2 = 오류 부위만 잘라 약 60만 화소로 키움(PART). box는 그림 전체.
대조(차이 없음)
  z2f = 같은 세 줄에서 오류와 무관한 얼굴 부위만 잘라 키움(FACE). 사람이 「차이 없음」으로 확인한 쌍은 아니다.
  z0·z1 = 44교시 차이 없음 쌍 4개(n19, n20, n21, n28). 81·84·95와 같은 회차이고 인물이 작은 쌍으로 골랐다.
출력 형식은 히어로킬러 bundle과 같다(run_t44_eval_v2.py --stage t44 --variant v4_nosheet).
쓰는 법: python build_zoom_bundle.py <출력 폴더>   (그림이 들어가므로 레포 밖에 만든다)
"""
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
T22 = HERE.parent / "task22"
sys.path.insert(0, str(T22))
from build_sft_inputs import render  # noqa: E402
from build_training_manifest import file_hash, pixel_hash, write_json  # noqa: E402
from sheet_sft_core import ROLE_NOTE, make_messages  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DRIVE = Path("/Users/a/Google Drive/My Drive/캡디_웹툰 테스트/webtoon_data")
SRC = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/t44_lora_eval_v1/bundle_v2")
TARGET_PIXELS = 600000
MARGIN = 0.10
ERROR_ROWS = (81, 84, 95)
CONTROLS = ("n19", "n20", "n21", "n28")
# 원본 컷 좌표 [x0, y0, x1, y1]. (기준 컷, 검사 컷) 순서. 눈으로 보고 정했다(2026-12-03).
PART = {81: ([745, 520, 950, 740], [345, 228, 450, 335]),      # 어깨 위에 올린 손(기준 컷은 컷 테두리 밖 여백을 빼려고 x를 950까지만)
        84: ([167, 46, 212, 78], [340, 84, 436, 143]),          # 증명사진의 옷깃·셔츠
        95: ([205, 395, 395, 550], [172, 243, 265, 328])}       # 셔츠 앞섶(단추)
FACE = {81: ([280, 150, 560, 470], [125, 65, 250, 215]),        # 대상 인물 얼굴
        84: ([167, 21, 212, 50], [340, 32, 436, 92]),
        95: ([120, 185, 400, 420], [185, 180, 262, 262])}


def load_side(s):
    with Image.open(DRIVE / s["source"]) as im:
        im = im.convert("RGB")
        return im.crop((0, s["y0"], im.width, s["y1"])) if s["kind"] == "piece" else im.copy()


def zoom(im, region, box=None):
    """region을 잘라 약 60만 화소로 키운다. box(원본 좌표)를 주면 잘린 그림 좌표로 옮기고, 없으면 그림 전체를 box로 한다."""
    x0, y0, x1, y1 = [int(v) for v in region]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(im.width, x1), min(im.height, y1)
    c = im.crop((x0, y0, x1, y1))
    k = math.sqrt(TARGET_PIXELS / (c.width * c.height))
    c = c.resize((round(c.width * k), round(c.height * k)), Image.Resampling.LANCZOS)
    if box is None:
        b = [3, 3, c.width - 3, c.height - 3]
    else:
        b = [max(2, round((box[0] - x0) * k)), max(2, round((box[1] - y0) * k)),
             min(c.width - 2, round((box[2] - x0) * k)), min(c.height - 2, round((box[3] - y0) * k))]
    return render(c, b), round(k, 3)


def person_region(box):
    w, h = box[2] - box[0], box[3] - box[1]
    return [box[0] - w * MARGIN, box[1] - h * MARGIN, box[2] + w * MARGIN, box[3] + h * MARGIN]


def main(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    (out / "images").mkdir(parents=True)
    src = {m["id"]: m for m in map(json.loads, (SRC / "t44.metadata.jsonl").read_text().splitlines())}
    meta = []

    def emit(pid, group, ims, extra):
        names, ph, rh = [], [], []
        for i, im in enumerate(ims):
            name = f"images/{pid.replace('|', '_')}_{i}.png"
            im.save(out / name)
            names.append(name)
            ph.append(pixel_hash(im))
            rh.append(hashlib.sha256(im.tobytes()).hexdigest())
        meta.append({"id": pid, "group": group, "images": names, "rendered_pixel_sha256": ph, "rendered_raw_sha256": rh, **extra})

    def original(m):
        ims = [Image.open(SRC / n).convert("RGB") for n in m["images"]]
        assert [pixel_hash(im) for im in ims] == m["rendered_pixel_sha256"]
        return ims

    for row in ERROR_ROWS:
        m = src[f"error|{row}"]
        sides = [load_side(s) for s in m["sides"]]
        boxes = [s["box"] for s in m["sides"]]
        emit(f"z0|{row}", "error", original(m), {"source_id": m["id"], "zoom": "z0 기존 그림"})
        z1 = [zoom(im, person_region(b), b) for im, b in zip(sides, boxes)]
        emit(f"z1|{row}", "error", [z[0] for z in z1], {"source_id": m["id"], "zoom": "z1 인물 확대", "scale": [z[1] for z in z1]})
        z2 = [zoom(im, r) for im, r in zip(sides, PART[row])]
        emit(f"z2|{row}", "error", [z[0] for z in z2], {"source_id": m["id"], "zoom": "z2 오류 부위 확대", "region": PART[row], "scale": [z[1] for z in z2]})
        zf = [zoom(im, r) for im, r in zip(sides, FACE[row])]
        emit(f"z2f|{row}", "nodiff", [z[0] for z in zf], {"source_id": m["id"], "zoom": "z2f 얼굴 부위 확대(대조, 사람 확인 아님)", "region": FACE[row], "scale": [z[1] for z in zf]})
    for n in CONTROLS:
        m = src[f"nodiff|{n}"]
        sides = [load_side(s) for s in m["sides"]]
        boxes = [s["box"] for s in m["sides"]]
        emit(f"z0|{n}", "nodiff", original(m), {"source_id": m["id"], "zoom": "z0 기존 그림"})
        z1 = [zoom(im, person_region(b), b) for im, b in zip(sides, boxes)]
        emit(f"z1|{n}", "nodiff", [z[0] for z in z1], {"source_id": m["id"], "zoom": "z1 인물 확대", "scale": [z[1] for z in z1]})

    prompt = (T22 / "judge_v4.txt").read_text().strip()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
    msgs = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], False)[:1]
    assert msgs[0]["content"][-1]["text"] == prompt + ROLE_NOTE
    (out / "v4_nosheet").mkdir()
    (out / "v4_nosheet/t44.inference.jsonl").write_text("".join(
        json.dumps({"id": m["id"], "group": m["group"], "images": m["images"], "messages": msgs}, ensure_ascii=False) + "\n" for m in meta))
    (out / "t44.metadata.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta))
    summary = {"version": "zoom_check_v1", "pairs": len(meta), "groups": dict(Counter(m["group"] for m in meta)),
               "target_pixels": TARGET_PIXELS, "margin": MARGIN, "source_bundle_checksums_sha256": file_hash(SRC / "checksums.json"),
               "builder_sha256": file_hash(Path(__file__))}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*"))
                                        if p.is_file() and p != out / "checksums.json"})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
