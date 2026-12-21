"""얼굴이 보이는 44교시 오류 5줄(81·84·93·94·95)이 회차 전체 pipeline의 어느 단계에서 빠지는지 다시 확인한다.
1) 자동 쌍 파일(end2end/pairs_*.jsonl)에서 정답 y 범위와 겹치는 등장과 그 짝을 출력한다.
2) 등장이 하나도 없는 줄(93·94)은 그 조각에 인물(detect_person)·머리(detect_heads)·얼굴(detect_faces) 탐지기를 직접 돌린다.
쓰는 법: ~/Downloads/ccip_eval/venv/bin/python trace_remaining5.py   (그림은 저장하지 않는다)
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(HERE, "..", "end2end")
sys.path.insert(0, os.path.join(HERE, "..", "episode_size"))
from measure_cut_distance import find_root, pieces, resolve  # noqa: E402
from imgutils.detect import detect_faces, detect_heads, detect_person  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
WORK = "44교시 생존 수업"
LINES = {r["row"]: r for r in json.load(open(os.path.join(HERE, "..", "testset", "real_44_testset.json"), encoding="utf-8"))["lines"]
         if r["row"] in (81, 84, 93, 94, 95)}


def fmt(dets):
    return [(b, round(s, 3)) for b, _, s in dets]


def main():
    data = resolve(find_root(), "webtoon_data")
    for row, r in LINES.items():
        ep = r["episode"].split("/")[1]
        y0, y1 = r["y"]
        rows = [json.loads(l) for l in open(os.path.join(E2E, f"pairs_{WORK}_{ep}.jsonl"), encoding="utf-8")]
        hit = [x for x in rows if x["query"]["y1"] > y0 and x["query"]["y0"] < y1]
        print(f"== {row} {r['code']}·{r['part']} | {r['what']} | 겹치는 등장 {len(hit)}")
        for x in hit:
            q, p = x["query"], x["prev"]
            print("   등장", q["piece"], q["i"], q["box"], q["score"], "| 짝", (p["piece"], p["i"]) if p else None, x["dist"])
        if hit:
            continue
        im = Image.open(os.path.join(data, WORK, ep, "episode.png")).convert("RGB")
        gray = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2GRAY)
        for n, (s, e) in enumerate(pieces(gray)):
            if e > y0 and s < y1:
                c = im.crop((0, s, im.width, e))
                print("   조각", n, s, e)
                print("     person 기본(0.3)", fmt(detect_person(c)))
                print("     person 0.1      ", fmt(detect_person(c, conf_threshold=0.1)))
                print("     heads 0.2       ", fmt(detect_heads(c, conf_threshold=0.2)))
                print("     faces 0.2       ", fmt(detect_faces(c, conf_threshold=0.2)))


if __name__ == "__main__":
    main()
