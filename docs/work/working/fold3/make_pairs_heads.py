"""회차 쌍 생성에 머리 탐지기를 더한 판(2026-12-03, 남은_오류_5건_원인분석.md 원인 3).
end2end/make_pairs.py는 팀 수정본이 있어 고치지 않고, 그 함수를 가져와 등장 찾기만 바꿨다.
- 기존: 조각마다 detect_person(기본값)으로 인물 box를 찾는다.
- 추가: detect_heads(conf HEAD_CONF)로 머리를 찾고, 머리 중심이 어떤 인물 box 안에도 없으면 새 등장으로 넣는다.
  등장 box는 머리 box를 넓힌 상반신 범위(가로 2배, 위 0.2배·아래 2.5배 머리 높이)이며 조각 밖은 자른다.
- 짝짓기(CCIP 거리, 작품별 기준값 × 0.75, 가장 가까운 앞 등장)는 make_pairs.py와 같다.
출력: e2e_heads/pairs_<태그>.jsonl(등장마다 src = person|head), e2e_heads/pairs_summary.json
쓰는 법: ~/Downloads/ccip_eval/venv/bin/python make_pairs_heads.py <작품/epNNN> [...]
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
import make_pairs as mp  # noqa: E402
from imgutils.detect import detect_heads, detect_person  # noqa: E402
from imgutils.metrics import ccip_batch_differences, ccip_extract_feature  # noqa: E402

HEAD_CONF = 0.5
OUT = os.path.join(HERE, "e2e_heads")


def head_to_body(hb, w, h):
    x0, y0, x1, y1 = hb
    hw, hh = x1 - x0, y1 - y0
    cx = (x0 + x1) / 2
    return [int(max(0, cx - hw)), int(max(0, y0 - 0.2 * hh)), int(min(w, cx + hw)), int(min(h, y1 + 2.5 * hh))]


def inside(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def main(rels):
    os.makedirs(OUT, exist_ok=True)
    data = mp.resolve(mp.find_root(), "webtoon_data")
    summary_path = os.path.join(OUT, "pairs_summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}
    for rel in rels:
        work = rel.split("/")[0]
        tag = rel.replace("/", "_")
        t0 = time.time()
        bgr = cv2.imdecode(np.fromfile(mp.resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        segs, margin = mp.pieces(gray), 0
        if len(segs) < max(10, H // 4000):
            segs, margin = mp.pieces(gray[:, 40:W - 40]), 40
        segs, dup_at = mp.dedupe(gray, segs)
        apps, n_head = [], 0
        for k, (y0, y1) in enumerate(segs, 1):
            im = Image.fromarray(cv2.cvtColor(bgr[y0:y1], cv2.COLOR_BGR2RGB))
            persons = [([int(v) for v in b], s) for b, _, s in detect_person(im)]
            found = [(b, s, "person") for b, s in persons]
            for hb, _, s in detect_heads(im, conf_threshold=HEAD_CONF):
                c = ((hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2)
                if not any(inside(c, b) for b, _ in persons):
                    found.append((head_to_body(hb, im.width, im.height), s, "head"))
                    n_head += 1
            for i, (box, score, src) in enumerate(found):
                apps.append({"piece": k, "y0": int(y0), "y1": int(y1), "i": i, "box": box, "score": round(float(score), 3), "src": src,
                             "feat": ccip_extract_feature(im.crop(box).convert("RGB"))})
        D = np.asarray(ccip_batch_differences([a["feat"] for a in apps]), dtype=np.float32) if len(apps) > 1 else np.zeros((len(apps), len(apps)))
        th = round(mp.WORK_TH[work] * mp.TH_FACTOR, 4)
        rows, n_first = [], 0
        for q, a in enumerate(apps):
            cand = [c for c, b in enumerate(apps) if b["piece"] < a["piece"] and D[q, c] <= th]
            if not cand:
                n_first += 1
                prev = None
            else:
                c = min(cand, key=lambda c: (D[q, c], -apps[c]["piece"]))
                prev = {k2: apps[c][k2] for k2 in ("piece", "y0", "y1", "i", "box", "src")}
            rows.append({"episode": rel, "query": {k2: a[k2] for k2 in ("piece", "y0", "y1", "i", "box", "score", "src")},
                         "prev": prev, "dist": None if prev is None else round(float(D[q, c]), 4)})
        with open(os.path.join(OUT, f"pairs_{tag}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary[tag] = {"size": [W, H], "margin": margin, "pieces_used": len(segs), "appearances": len(apps), "head_only_appearances": n_head,
                        "pairs": len(rows) - n_first, "first_appearances": n_first, "ccip_threshold": th, "head_conf": HEAD_CONF,
                        "sec": round(time.time() - t0)}
        json.dump(summary, open(summary_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(tag, summary[tag], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
