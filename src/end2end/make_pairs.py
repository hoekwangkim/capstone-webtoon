# end-to-end 기준선 단계 2: 회차 그림에서 비교 쌍(앞 등장, 검사 등장)을 만든다.
# 쓰는 법: python make_pairs.py <작품/epNNN> [<작품/epNNN> ...]   (dghs-imgutils가 있는 venv로 돌린다)
# 순서: 조각 나누기(measure_cut_distance.pieces) → 조각마다 인물 탐지(detect_person 기본값) → 인물 그림마다 CCIP 특징값
#   → 같은 회차의 앞 조각 등장 가운데 CCIP 거리가 작품별 기준값(ccip_eval/thresholds.json의 조건 A tA)의 0.75배 이하인 것을 같은 인물로 보고,
#     그중 CCIP 거리가 가장 작은 등장(같으면 더 가까운 조각)을 비교 상대로 고른다. 같은 조각 안의 등장끼리는 짝짓지 않는다.
#     (2026-11-22: 처음 규칙 "기준값 tA 이하 중 가장 가까운 앞 조각"은 CCIP 라벨이 있는 회차에서 짝의 61~66%만 같은 인물이라 바꿈.
#      가장 작은 거리 + 0.75배는 사신소년_2부 58화 85%(92쌍), 복학왕 111화 84%(49쌍). 단계 2 보고서 참고)
#   → 비교 상대가 없는 등장(그 인물이 처음 나온 것으로 본 등장)은 판정하지 않고 수만 센다.
# 같은 내용이 두 번 이어 붙은 episode.png는 조각 썸네일이 처음부터 반복되는 지점을 찾아 앞쪽만 쓴다.
# 출력: 좌표와 거리만(pairs_<태그>.jsonl, pairs_summary.json). 그림은 저장하지 않고, 쓸 때 좌표로 episode.png에서 다시 그린다(make_pair_check.py).
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "episode_size"))
from measure_cut_distance import find_root, pieces, resolve  # noqa: E402
from imgutils.detect import detect_person  # noqa: E402
from imgutils.metrics import ccip_batch_differences, ccip_extract_feature  # noqa: E402

TH = json.load(open(os.path.join(HERE, "..", "ccip_eval", "thresholds.json"), encoding="utf-8"))
WORK_TH = {"복학왕": TH["복학왕"]["tA"], "사신소년_2부": TH["사신소년_2부"]["tA"],
           "사신소년_1부": TH["사신소년_2부"]["tA"],   # 1부는 기준값을 잰 적이 없어 2부 값을 쓴다(같은 작가)
           # 실제 오류 시험셋(ADR_데이터_분할 결정 6). 시험 회차로 기준값을 재면 오염이므로, 잰 두 작품 중 더 엄격한 복학왕 값을 쓴다(2026-11-24 담당자 결정)
           "44교시 생존 수업": TH["복학왕"]["tA"],
           # 합성 오류 시험셋(결정 6). 44교시와 같은 이유로 복학왕 값을 쓴다(2026-11-26)
           "히어로킬러": TH["복학왕"]["tA"]}
TH_FACTOR = 0.75


def thumb(gray, s, e):
    t = cv2.resize(gray[s:e], (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    return t


def dedupe(gray, segs):
    """조각 썸네일이 처음부터 반복되는 지점 p를 찾으면 segs[:p]만 쓴다. 반복이 전체의 40% 이상일 때만 인정한다."""
    th = [thumb(gray, s, e) for s, e in segs]
    hs = [e - s for s, e in segs]
    n = len(segs)
    for p in range(max(1, n // 3), n):
        k = n - p
        if k < 0.4 * n:
            break
        m = min(k, 20)   # 복학왕 49화는 반복 구간의 한 조각이 미세하게 달라 "전부 같음"으로는 못 잡았다. 75% 이상 같으면 반복으로 본다
        same = sum(abs(hs[i] - hs[p + i]) <= 4 and np.abs(th[i] - th[p + i]).mean() < 3 for i in range(m)) >= 0.75 * m
        if same:
            return segs[:p], p
    return segs, None


def main(rels):
    data = resolve(find_root(), "webtoon_data")
    summary_path = os.path.join(HERE, "pairs_summary.json")
    summary = json.load(open(summary_path, encoding="utf-8")) if os.path.exists(summary_path) else {}
    for rel in rels:
        work = rel.split("/")[0]
        tag = rel.replace("/", "_")
        t0 = time.time()
        bgr = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        H, W = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        segs, margin = pieces(gray), 0
        if len(segs) < max(10, H // 4000):   # 화면 캡처본처럼 가장자리 줄 때문에 조각이 거의 안 나뉘면 좌우 40px를 빼고 다시 나눈다
            segs, margin = pieces(gray[:, 40:W - 40]), 40
        n_all = len(segs)
        pieces_all_segs = segs
        segs, dup_at = dedupe(gray, segs)
        apps = []   # 등장: 조각 번호, 조각 y, 상자, 점수, 특징값
        for k, (y0, y1) in enumerate(segs, 1):
            im = Image.fromarray(cv2.cvtColor(bgr[y0:y1], cv2.COLOR_BGR2RGB))
            for i, (box, _, score) in enumerate(detect_person(im)):
                box = [int(v) for v in box]
                crop = im.crop(box)
                apps.append({"piece": k, "y0": int(y0), "y1": int(y1), "i": i, "box": box, "score": round(float(score), 3),
                             "feat": ccip_extract_feature(crop.convert("RGB"))})
        D = np.asarray(ccip_batch_differences([a["feat"] for a in apps]), dtype=np.float32) if len(apps) > 1 else np.zeros((len(apps), len(apps)))
        th = round(WORK_TH[work] * TH_FACTOR, 4)
        rows, n_first = [], 0
        for q, a in enumerate(apps):
            cand = [c for c, b in enumerate(apps) if b["piece"] < a["piece"] and D[q, c] <= th]
            if not cand:
                n_first += 1
                prev = None
            else:
                c = min(cand, key=lambda c: (D[q, c], -apps[c]["piece"]))
                prev = {k2: apps[c][k2] for k2 in ("piece", "y0", "y1", "i", "box")}
            rows.append({"episode": rel, "query": {k2: a[k2] for k2 in ("piece", "y0", "y1", "i", "box", "score")},
                         "prev": prev, "dist": None if prev is None else round(float(D[q, c]), 4)})
        with open(os.path.join(HERE, f"pairs_{tag}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        # 반복된 회차에서 정답지 y가 뒤쪽 사본에 적혀 있을 수 있다(복학왕 49화 5번 줄). 채점 때 y에서 이 값을 빼 앞쪽으로 옮긴다.
        shift = None if dup_at is None else int(pieces_all_segs[dup_at][0] - pieces_all_segs[0][0])
        summary[tag] = {"size": [W, H], "margin": margin, "pieces_all": n_all, "pieces_used": len(segs), "repeat_from_piece": dup_at,
                        "repeat_y_shift": shift,
                        "appearances": len(apps), "pairs": len(rows) - n_first, "first_appearances": n_first, "ccip_threshold": th,
                        "sec": round(time.time() - t0)}
        json.dump(summary, open(summary_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(tag, summary[tag], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
