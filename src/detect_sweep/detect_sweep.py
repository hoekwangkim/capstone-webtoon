"""방법 B 1단계: 회차 조각마다 탐지기 4개를 낮은 기준값(conf 0.05)으로 한 번 돌려 box와 점수를 모두 남깁니다.
계획: docs/work/plans/task_미정_탐지확대_plan.md
- 조각 나누기·반복 제거·좌표는 make_pairs.py와 같습니다(그 함수를 그대로 불러 씁니다). make_pairs.py는 고치지 않습니다.
- 조건별 기준값은 이 결과를 잘라서 봅니다(조건마다 다시 돌리지 않음).
쓰는 법: ~/Downloads/ccip_eval/venv/bin/python detect_sweep.py <tune|t44|작품/epNNN ...>
출력: detect_<태그>.jsonl (조각마다 한 줄). 그림은 저장하지 않습니다. 이미 있는 회차는 건너뜁니다.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(HERE, "..", "end2end")
sys.path.insert(0, E2E)
sys.path.insert(0, os.path.join(HERE, "..", "episode_size"))
from make_pairs import dedupe  # noqa: E402
from measure_cut_distance import find_root, pieces, resolve  # noqa: E402
from imgutils.detect import detect_halfbody, detect_hands, detect_heads, detect_person  # noqa: E402

CONF = 0.05
DETECTORS = {"person": detect_person, "halfbody": detect_halfbody, "heads": detect_heads, "hands": detect_hands}
DEV = ["복학왕/ep003", "복학왕/ep049", "사신소년_2부/ep034", "사신소년_2부/ep035", "사신소년_2부/ep036", "사신소년_1부/ep045"]


def episodes(args):
    if args == ["tune"]:
        return DEV + json.load(open(os.path.join(E2E, "report_episodes.json"), encoding="utf-8"))["episodes"]
    if args == ["t44"]:
        return json.load(open(os.path.join(HERE, "..", "testset", "real_44_testset.json"), encoding="utf-8"))["episodes"]
    return args


def main(args):
    data = resolve(find_root(), "webtoon_data")
    for rel in episodes(args):
        tag = rel.replace("/", "_")
        out = os.path.join(HERE, f"detect_{tag}.jsonl")
        if os.path.exists(out):
            print(tag, "이미 있음", flush=True)
            continue
        t0 = time.time()
        bgr = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        segs = pieces(gray)
        if len(segs) < max(10, H // 4000):   # make_pairs.py와 같은 규칙
            segs = pieces(gray[:, 40:W - 40])
        segs, _ = dedupe(gray, segs)
        rows = []
        for k, (y0, y1) in enumerate(segs, 1):
            im = Image.fromarray(cv2.cvtColor(bgr[y0:y1], cv2.COLOR_BGR2RGB))
            dets = {n: [[[int(v) for v in box], round(float(s), 4)] for box, _, s in f(im, conf_threshold=CONF)] for n, f in DETECTORS.items()}
            rows.append({"episode": rel, "piece": k, "y0": int(y0), "y1": int(y1), "dets": dets})
        tmp = out + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out)
        print(tag, len(rows), "조각", {n: sum(len(r["dets"][n]) for r in rows) for n in DETECTORS}, round(time.time() - t0), "초", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
