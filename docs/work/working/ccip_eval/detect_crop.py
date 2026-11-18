# CCIP 측정 계획서 단계 1: 회차 그림을 조각으로 나누고 조각마다 인물을 탐지해 오린다.
# 쓰는 법: python detect_crop.py <작품/회차> <그림 출력 폴더(레포 밖)> <좌표 출력 jsonl(레포 안)> [좌우에서 뺄 px]
# 좌우에서 뺄 px: 화면 캡처본처럼 가장자리에 줄이 있어 빈 줄을 못 찾는 회차에서만 준다(조각을 나눌 때만 빼고, 오릴 때는 전체 폭을 쓴다).
# 조건: dghs-imgutils 0.19.0, detect_person 기본값(level m, version v1.1, conf 0.3). 상자는 고치지 않는다.
# 조각 기준은 ../episode_size/measure_cut_distance.py의 pieces()와 같다(12/30px/80px).
# 레포에는 좌표와 점수만 남긴다. 오린 그림과 상자 그림은 레포 밖 폴더에 둔다.
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "episode_size"))
from measure_cut_distance import find_root, pieces, resolve  # noqa: E402
from imgutils.detect import detect_person  # noqa: E402


def main(rel, out_dir, jsonl, margin=0):
    data = resolve(find_root(), "webtoon_data")
    bgr = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    segs = pieces(gray[:, margin:W - margin] if margin else gray)
    tag = rel.replace("/", "_")
    for d in ("crops", "boxes"):
        os.makedirs(os.path.join(out_dir, d, tag), exist_ok=True)
    n_crops, t_all = 0, time.time()
    with open(jsonl, "w") as out:
        for k, (y0, y1) in enumerate(segs, 1):
            im = Image.fromarray(cv2.cvtColor(bgr[y0:y1], cv2.COLOR_BGR2RGB))
            t = time.time()
            dets = detect_person(im)
            sec = time.time() - t
            persons = []
            draw = im.copy()
            d = ImageDraw.Draw(draw)
            for i, (box, _, score) in enumerate(dets):
                box = [int(v) for v in box]
                name = f"p{k:03d}_{i}.jpg"
                im.crop(box).save(os.path.join(out_dir, "crops", tag, name), quality=92)
                d.rectangle(box, outline="red", width=5)
                d.text((box[0] + 6, box[1] + 6), f"{i} {score:.2f}", fill="red")
                persons.append({"i": i, "box": box, "score": round(float(score), 3), "crop": name})
            n_crops += len(persons)
            sc = min(1.0, 900 / max(draw.size))
            draw.resize((max(1, int(draw.width * sc)), max(1, int(draw.height * sc)))).save(
                os.path.join(out_dir, "boxes", tag, f"p{k:03d}.jpg"), quality=80)
            out.write(json.dumps({"episode": rel, "piece": k, "y0": int(y0), "y1": int(y1), "w": W,
                                  "persons": persons, "sec": round(sec, 2)}, ensure_ascii=False) + "\n")
            out.flush()
    print(f"{rel} {W}x{H} | 조각 {len(segs)} | 오린 그림 {n_crops} | {time.time() - t_all:.0f}초")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 0)
