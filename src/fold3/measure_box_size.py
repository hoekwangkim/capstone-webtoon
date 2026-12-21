"""3-fold 391쌍에서 인물 box가 원본 그림에서 몇 픽셀인지 잰다(2026-12-03, 확대·초해상도 필요성 판단용).
- 원본 box: train422는 examples.metadata의 box_in_view_xyxy, 44교시는 bundle_v2 sides[].box(둘 다 원본 픽셀).
  히어로킬러는 box 좌표가 메타데이터에 없어, 렌더 그림의 빨간 box(255,40,30)를 찾아 렌더 배율로 나눴다.
  렌더 배율 = 렌더 가로 / 원본 가로(원본 = 회차 조각이면 episode.png 가로, 합성 검사 컷이면 error_cut.png 가로).
- 지금 모델이 보는 box: 모든 쌍에서 렌더 그림의 빨간 box를 찾아 잰다.
- 확대 배율 = sqrt(60만 / 원본 box 넓이). 2배를 넘으면 확대해도 흐려 보이기 시작하는 쪽으로 본다(기준은 추론).
그림은 저장하지 않고 숫자만 box_size.json에 쓴다.
쓰는 법: python measure_box_size.py <fold3_v1 폴더>
"""
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

O = Path(sys.argv[1])
OUT = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs")
T44 = OUT / "t44_lora_eval_v1/bundle_v2/t44.metadata.jsonl"
DRIVE = Path("/Users/a/Google Drive/My Drive/캡디_웹툰 테스트/webtoon_data")
ZOOM_PX = 600_000
Image.MAX_IMAGE_PIXELS = None


def red_box(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    m = (a[:, :, 0] == 255) & (a[:, :, 1] == 40) & (a[:, :, 2] == 30)
    rows, cols = np.where(m.sum(1) >= 20)[0], np.where(m.sum(0) >= 20)[0]   # box 선이 지나는 줄만
    if len(rows) == 0 or len(cols) == 0:
        return None, a.shape[1]
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1], a.shape[1]


meta = {m["id"]: m for m in map(json.loads, (O / "train_bundle/base/examples.metadata.jsonl").read_text().splitlines())}
t44 = {"t44_" + m["id"].replace("|", "_"): m for m in map(json.loads, T44.read_text().splitlines())}
ep_w = {}


def width_of(p):
    if p not in ep_w:
        with Image.open(p) as im:
            ep_w[p] = im.width
    return ep_w[p]


rows = []
for F in "ABC":
    for m in map(json.loads, (O / f"eval_{F}/t44.metadata.jsonl").read_text().splitlines()):
        sides = []
        for k, img in enumerate(m["images"]):
            rb, rw = red_box(O / f"eval_{F}" / img)
            now = None if rb is None else [rb[2] - rb[0], rb[3] - rb[1]]
            if m["src"] == "train422":
                b = meta[m["id"]]["source_images"][k]["box_in_view_xyxy"]
                orig = [b[2] - b[0], b[3] - b[1]]
            elif m["src"] == "t44":
                b = t44[m["id"]]["sides"][k]["box"]
                orig = [b[2] - b[0], b[3] - b[1]]
            else:
                ep = m["id"].split("_")[1]
                src = DRIVE / "히어로킬러_합성오류" / ep / "error_cut.png" if (m["group"] == "error" and k == 1) else DRIVE / "히어로킬러" / ep / "episode.png"
                s = rw / width_of(src)
                orig = None if now is None else [round(now[0] / s), round(now[1] / s)]
            sides.append({"orig": orig, "now": now})
        rows.append({"fold": F, "id": m["id"], "work": m["work"], "group": m["group"], "src": m["src"], "sides": sides})

ok = [r for r in rows if all(s["orig"] and s["now"] for s in r["sides"])]
side = [s for r in ok for s in r["sides"]]
w_orig = [s["orig"][0] for s in side]
w_now = [s["now"][0] for s in side]
zoom = [math.sqrt(ZOOM_PX / (s["orig"][0] * s["orig"][1])) for s in side]
pair_min_w = [min(s["orig"][0] for s in r["sides"]) for r in ok]
pair_zoom = [max(math.sqrt(ZOOM_PX / (s["orig"][0] * s["orig"][1])) for s in r["sides"]) for r in ok]
pct = lambda xs, f: f"{sum(map(f, xs))}/{len(xs)} ({100 * sum(map(f, xs)) / len(xs):.0f}%)"
res = {
    "pairs": len(rows), "measured_pairs": len(ok), "missing": [r["id"] for r in rows if r not in ok],
    "그림 한 장 기준": {
        "원본 box 가로 중앙값": statistics.median(w_orig), "지금 모델이 보는 box 가로 중앙값": statistics.median(w_now),
        "원본 가로 <100": pct(w_orig, lambda x: x < 100), "원본 가로 <150": pct(w_orig, lambda x: x < 150), "원본 가로 <200": pct(w_orig, lambda x: x < 200),
        "지금 가로 <200": pct(w_now, lambda x: x < 200),
        "60만 화소로 확대할 때 배율 중앙값": round(statistics.median(zoom), 2),
        "확대 배율 >2": pct(zoom, lambda z: z > 2), "확대 배율 >3": pct(zoom, lambda z: z > 3),
    },
    "쌍 기준(두 장 중 작은 쪽)": {
        "원본 가로 <200": pct(pair_min_w, lambda x: x < 200), "확대 배율 >2": pct(pair_zoom, lambda z: z > 2), "확대 배율 >3": pct(pair_zoom, lambda z: z > 3),
    },
}
by = defaultdict(list)
for r, w, z in zip(ok, pair_min_w, pair_zoom):
    by[r["work"]].append((w, z))
res["작품별(쌍 기준)"] = {k: {"쌍": len(v), "원본 가로 중앙값": statistics.median(w for w, _ in v), "가로 <200": pct([w for w, _ in v], lambda x: x < 200),
                         "확대 배율 >2": pct([z for _, z in v], lambda z: z > 2)} for k, v in sorted(by.items())}
grp = defaultdict(list)
for r, w in zip(ok, pair_min_w):
    grp[(r["group"], "실제" if r["src"] != "hk" and (r["src"] == "t44" or meta[r["id"]].get("label_provenance") == "existing_human_annotation") else "합성·정상")].append(w)
res["rows"] = rows
Path(__file__).with_name("box_size.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))
