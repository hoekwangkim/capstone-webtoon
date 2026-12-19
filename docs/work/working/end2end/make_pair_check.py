# end-to-end 기준선 단계 2 검증: 비교 쌍 표본을 사람이 보고 "같은 인물인가"를 고르는 단독 HTML(그림 내장)을 만든다.
# 쓰는 법: python make_pair_check.py <표본 수> <만들 html>   (pairs_*.jsonl 전부에서 seed 20261122로 무작위로 뽑는다)
# 그림: 앞 등장 조각과 검사 등장 조각에 대상 상자를 빨간 테두리로 그린다. 표본 목록은 pair_check_sample.json에 남긴다.
import base64
import glob
import io
import json
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "episode_size"))
from measure_cut_distance import find_root, resolve  # noqa: E402

SEED = 20261122


def render(bgr, side, pad=None):
    im = Image.fromarray(cv2.cvtColor(bgr[side["y0"]:side["y1"]], cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(im).rectangle(side["box"], outline=(255, 40, 30), width=6)
    if pad is not None:   # 조각이 길면 인물이 작게 보이므로, 상자 둘레로 상자 크기의 pad배만큼 더 넣고 잘라 보여 준다
        x0, y0, x1, y1 = side["box"]
        dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
        im = im.crop((max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(im.width, int(x1 + dx)), min(im.height, int(y1 + dy))))
    sc = min(1.0, 560 / im.width, 900 / im.height)
    if sc < 1:
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def write_page(out, items, title, lskey, intro=""):
    """intro: 페이지 머리에 접어 두는 안내(이 스크립트들이 쓰는 고정 HTML만 넣는다)."""
    page = open(os.path.join(HERE, "pair_check_page.html"), encoding="utf-8").read()
    page = page.replace("__TITLE__", title).replace("__LSKEY__", lskey).replace("__INTRO__", intro)
    # <script> 안에 넣으므로 모델 답 글에 "</script>"가 있어도 script가 끝나지 않게 "</"를 바꾼다(JSON 값은 그대로).
    data = json.dumps(items, ensure_ascii=False).replace("</", "<\\/")
    open(out, "w", encoding="utf-8").write(page.replace("__ITEMS__", data))


def main(n, out):
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "pairs_*.jsonl"))):
        rows += [r for r in map(json.loads, open(p, encoding="utf-8")) if r["prev"]]
    rng = random.Random(SEED)
    pick = rng.sample(rows, n)
    data = resolve(find_root(), "webtoon_data")
    cache, items = {}, []
    for k, r in enumerate(pick, 1):
        ep = r["episode"]
        if ep not in cache:
            cache.clear()
            cache[ep] = cv2.imdecode(np.fromfile(resolve(data, ep + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        items.append({"id": f"p{k:02d}", "prev": render(cache[ep], r["prev"]), "cur": render(cache[ep], r["query"])})
    json.dump({"seed": SEED, "n": n, "pairs": [{"id": f"p{k:02d}", **r} for k, r in enumerate(pick, 1)]},
              open(os.path.join(HERE, "pair_check_sample.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_page(out, items, "비교 쌍 확인", "paircheck-stage2")
    print(out, n, "쌍", round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
