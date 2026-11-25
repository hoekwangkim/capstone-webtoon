# 실제 오류 시험셋(ADR_데이터_분할 결정 6)의 「판정만」 채점에 넣을 차이 없음 쌍을 뽑고, 사람이 확인하는 단독 HTML을 만든다.
# 쓰는 법: python make_44_nodiff.py <만들 html>   (end2end/make_pairs.py로 44교시 13회차의 pairs_*.jsonl을 먼저 만든다)
# 규칙(결과를 보기 전에 정함, 2026-11-24 담당자):
#   - 수: 오류 줄 13개의 3배 = 39쌍.
#   - 후보: 44교시 시험 회차의 비교 쌍 가운데 앞 컷·검사 컷 어느 쪽도 정답지 44교시 15줄(뺀 줄 포함)의 y 범위와 겹치지 않는 것.
#   - seed 20261124로 후보를 섞어 앞에서 60개를 사람에게 보여 준다. 섞은 순서대로 「오류 없음」이고 「같은 인물」인 첫 39개를 차이 없음 쌍으로 쓴다.
#     60개 안에서 39개가 안 차면 다음 후보를 더 보여 준다(같은 순서).
import json
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(HERE, "..", "end2end")
sys.path.insert(0, E2E)
from make_pair_check import find_root, render, resolve, write_page  # noqa: E402

SEED = 20261124
N_NEED, N_SHOW = 39, 60
WORK = "44교시 생존 수업"


def main(out):
    ts = json.load(open(os.path.join(HERE, "real_44_testset.json"), encoding="utf-8"))
    gt = [(f"{WORK}/{a['ep']}", *a["y"]) for a in json.load(open(os.path.join(HERE, "human_44_check.json"), encoding="utf-8"))["answers"]]
    hit = lambda ep, s: any(ep == g and s["y0"] < y1 and s["y1"] > y0 for g, y0, y1 in gt)
    cands = []
    for ep in ts["episodes"]:
        for line in open(os.path.join(E2E, f"pairs_{ep.replace('/', '_')}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r["prev"] and not hit(ep, r["query"]) and not hit(ep, r["prev"]):
                cands.append(r)
    cands.sort(key=lambda r: (r["episode"], r["query"]["piece"], r["query"]["i"]))
    order = cands[:]
    random.Random(SEED).shuffle(order)
    show = order[:N_SHOW]
    data, cache, items, picks = resolve(find_root(), "webtoon_data"), {}, [], []
    for k, r in enumerate(show, 1):
        ep = r["episode"]
        if ep not in cache:
            cache.clear()
            cache[ep] = cv2.imdecode(np.fromfile(resolve(data, ep + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        pid = f"n{k:02d}"
        items.append({"id": pid, "desc": f"{ep.split('/')[-1]} {r['query']['piece']}조각 (앞 컷 {r['prev']['piece']}조각)",
                      "q2": "① 두 빨간 테두리 인물 사이에 작화 오류가 없는가 (자세·표정·각도·조명 차이는 오류 아님. 좌우·생성소멸·색속성·개수가 있으면 「아님」)",
                      "prev": render(cache[ep], r["prev"]), "cur": render(cache[ep], r["query"])})
        picks.append({"id": pid, "order": k, **r})
    json.dump({"seed": SEED, "need": N_NEED, "shown": len(show), "candidates": len(cands),
               "rule": "섞은 순서(order)대로 ①「맞음」(오류 없음)이고 ②「같은 인물」인 첫 39개를 차이 없음 쌍으로 쓴다",
               "pairs": picks}, open(os.path.join(HERE, "nodiff_44_sample.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_page(out, items, "44교시 차이 없음 쌍 확인", "nodiff44-testset")
    print(out, "후보", len(cands), "보여 줌", len(items), round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1])
