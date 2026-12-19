"""회차를 넘어 짝짓기(2026-12-03 담당자 결정: recall 우선, 모든 회차와 비교).
등장 목록은 make_pairs_heads.py 출력(e2e_heads/)을 그대로 쓴다(인물 + 머리 탐지, 탐지는 다시 돌리지 않음).
바뀐 점(make_pairs_heads.py 대비):
  1. 비교 상대: 같은 회차 앞 조각 → 같은 작품의 시험 회차 전체(앞·뒤 모두). 같은 조각 안 등장끼리는 짝짓지 않는다.
  2. 기준값: 작품 기준값 × 0.75 → 작품 기준값 그대로(× 1.0). 44교시는 복학왕 tA(2026-11-24 결정)를 그대로 쓴다.
     × 1.0은 2026-11-22 이전 규칙이고, 그때 다른 작품에서 짝의 61~66%가 같은 인물이었다(44교시를 보고 고른 값이 아님).
  3. 픽셀이 사실상 같은 그림(같은 컷을 다시 쓴 것, 64×64 회색조 평균 차 < 2)은 짝에서 뺀다. 차이가 없어 판정할 수 없기 때문.
     CCIP 거리로 자르지 않는 것은, 복사한 컷에 작은 오류가 생긴 경우 CCIP 거리가 매우 작아도 짝이 되어야 하기 때문.
고르는 법: 위 조건을 만족하는 후보 중 CCIP 거리가 가장 작은 것.
출력: e2e_cross/pairs_<태그>.jsonl(prev에 episode 추가), e2e_cross/pairs_summary.json
쓰는 법: ~/Downloads/ccip_eval/venv/bin/python make_pairs_cross.py
"""
import glob
import json
import os
import sys
import time
import unicodedata

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "end2end"))
sys.path.insert(0, os.path.join(HERE, "..", "episode_size"))
import make_pairs as mp  # noqa: E402
from imgutils.metrics import ccip_batch_differences, ccip_extract_feature  # noqa: E402

SRC = os.path.join(HERE, "e2e_heads")
OUT = os.path.join(HERE, "e2e_cross")
TH_FACTOR = 1.0
DUP_MAD = 2.0
Image.MAX_IMAGE_PIXELS = None
nfc = lambda s: unicodedata.normalize("NFC", s)


def main():
    os.makedirs(OUT, exist_ok=True)
    data = mp.resolve(mp.find_root(), "webtoon_data")
    eps = [nfc(e) for e in json.load(open(os.path.join(HERE, "..", "testset", "real_44_testset.json"), encoding="utf-8"))["episodes"]]
    work = eps[0].split("/")[0]
    th = round(mp.WORK_TH[work] * TH_FACTOR, 4)
    t0 = time.time()
    apps = []
    for rel in eps:
        tag = rel.replace("/", "_")
        f = [p for p in glob.glob(os.path.join(SRC, "pairs_*.jsonl")) if nfc(os.path.basename(p)) == f"pairs_{tag}.jsonl"]
        assert len(f) == 1, tag
        im = Image.open(mp.resolve(data, rel + "/episode.png")).convert("RGB")
        for r in map(json.loads, open(f[0], encoding="utf-8")):
            q = r["query"]
            crop = im.crop((0, q["y0"], im.width, q["y1"])).crop(q["box"])
            apps.append({"episode": rel, **q, "feat": ccip_extract_feature(crop),
                         "thumb": np.asarray(crop.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)})
        print(rel, len(apps), round(time.time() - t0), flush=True)
    D = np.asarray(ccip_batch_differences([a["feat"] for a in apps]), dtype=np.float32)
    summary, by_ep = {}, {}
    for q, a in enumerate(apps):
        cand = [c for c, b in enumerate(apps) if c != q and D[q, c] <= th and not (b["episode"] == a["episode"] and b["piece"] == a["piece"])]
        dup = [c for c in cand if np.abs(apps[c]["thumb"] - a["thumb"]).mean() < DUP_MAD]
        cand = [c for c in cand if c not in dup]
        prev = None
        if cand:
            c = min(cand, key=lambda c: D[q, c])
            prev = {"episode": apps[c]["episode"], **{k: apps[c][k] for k in ("piece", "y0", "y1", "i", "box", "src")}}
        row = {"episode": a["episode"], "query": {k: a[k] for k in ("piece", "y0", "y1", "i", "box", "score", "src")}, "prev": prev,
               "dist": None if prev is None else round(float(D[q, c]), 4), "dup_skipped": len(dup)}
        by_ep.setdefault(a["episode"], []).append(row)
    for rel, rows in by_ep.items():
        tag = rel.replace("/", "_")
        with open(os.path.join(OUT, f"pairs_{tag}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n = sum(r["prev"] is not None for r in rows)
        summary[tag] = {"appearances": len(rows), "pairs": n, "first_appearances": len(rows) - n,
                        "prev_other_episode": sum(r["prev"] is not None and r["prev"]["episode"] != rel for r in rows),
                        "prev_later_same_episode": sum(r["prev"] is not None and r["prev"]["episode"] == rel and r["prev"]["piece"] > r["query"]["piece"] for r in rows),
                        "dup_skipped_rows": sum(r["dup_skipped"] > 0 for r in rows), "ccip_threshold": th}
    summary["_all"] = {"appearances": len(apps), "pairs": sum(v["pairs"] for v in summary.values()), "ccip_threshold": th, "th_factor": TH_FACTOR,
                       "dup_mad": DUP_MAD, "sec": round(time.time() - t0)}
    json.dump(summary, open(os.path.join(OUT, "pairs_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(summary["_all"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
