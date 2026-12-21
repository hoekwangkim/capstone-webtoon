# end-to-end 기준선 단계 5: 정답지에 없는 「있음」 후보를 무작위로 뽑아 사람이 보는 단독 HTML을 만든다(계획서 「정한 것」 3번).
# 쓰는 법: python make_fp_check.py <오류사례_목록.xlsx> <out_judge_*.jsonl> <만들 html> [표본 수=30]
# 후보: 보고용 회차의 「있음」 답(같은인물 아니오 제외) 가운데, 검사 조각 y 범위가 그 회차의 어느 정답 줄(오류코드 상관없이)과도 겹치지 않는 것.
# 묻는 것: ① 모델이 말한 차이가 실제 작화 오류인가 ② 앞 컷과 검사 컷의 빨간 테두리가 같은 인물인가.
# 표본 목록은 fp_check_sample.json에 남긴다. seed 20261124.
import json
import os
import random
import sys

import cv2
import numpy as np
import openpyxl

from make_pair_check import HERE, find_root, render, resolve, write_page
from score_dev import episode_set, kinds, parse

SEED = 20261124


def all_lines(xlsx, summary, eps):
    """보고용 회차에서 y가 있는 정답지 줄 전부(오류코드·뺀 줄 상관없이). 정답지에 「없는」 후보를 고르는 데만 쓴다."""
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["목록"]
    out = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        r = tuple(r) + (None,) * 14
        try:
            key = (r[0], int(r[1]))
        except (TypeError, ValueError):
            continue
        if key not in eps or r[11] is None:
            continue
        tag = f"{key[0]}_ep{key[1]:03d}"
        y0, y1 = int(r[11]), int(r[12])
        shift = summary[tag].get("repeat_y_shift") or 0
        if shift and y0 >= shift:
            y0, y1 = y0 - shift, y1 - shift
        out.append((f"{key[0]}/ep{key[1]:03d}", y0, y1))
    return out


def main(xlsx, ans_path, out, n=30):
    summary = json.load(open(os.path.join(HERE, "pairs_summary.json"), encoding="utf-8"))
    eps = episode_set("report")
    lines = all_lines(xlsx, summary, eps)
    cands = []
    for l in open(ans_path, encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        if (r["episode"].split("/")[0], int(r["episode"].split("/ep")[1])) not in eps:
            continue
        a = parse(r.get("answer"))
        if not kinds(a) or a.get("같은인물") == "아니오":
            continue
        q = r["query"]
        if any(ep == r["episode"] and q["y0"] < y1 and q["y1"] > y0 for ep, y0, y1 in lines):
            continue
        cands.append(r)
    pick = sorted(random.Random(SEED).sample(cands, n), key=lambda r: (r["episode"], r["query"]["piece"], r["query"]["i"]))
    data = resolve(find_root(), "webtoon_data")
    cache, items, picks = {}, [], []
    for k, r in enumerate(pick, 1):
        ep = r["episode"]
        if ep not in cache:
            cache.clear()
            cache[ep] = cv2.imdecode(np.fromfile(resolve(data, ep + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        a = parse(r["answer"])
        pid = f"c{k:02d}"
        desc = (f"{ep.replace('/ep', ' ')}화 {r['query']['piece']}조각 · 모델 답: {a.get('종류')} · 부위 {a.get('부위')} · "
                f"근거: {a.get('근거')}")
        items.append({"id": pid, "desc": desc, "q2": "① 모델이 말한 차이가 실제 작화 오류인가 (장면 속 행동·조명·각도 때문이면 아님)",
                      "prev": render(cache[ep], r["prev"]), "cur": render(cache[ep], r["query"])})
        picks.append({"id": pid, "key": r["key"], "episode": ep, "query": r["query"], "prev": r["prev"], "dist": r["dist"],
                      "answer": r["answer"]})
    json.dump({"seed": SEED, "n": n, "candidates": len(cands), "answers": os.path.basename(ans_path), "pairs": picks},
              open(os.path.join(HERE, "fp_check_sample.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_page(out, items, "정답지에 없는 후보 확인", "fpcheck-stage5")
    print(out, "후보", len(cands), "표본", len(items), round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:]))
