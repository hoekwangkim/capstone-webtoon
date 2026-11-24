# end-to-end 기준선 단계 2 덧붙임: 개발용 정답 줄의 「오류 위치 y」에 걸친 등장과 그 짝을 사람이 보는 단독 HTML을 만든다.
# 쓰는 법: python make_answer_pair_check.py <오류사례_목록.xlsx> <만들 html>
# 줄 번호는 시트의 행 번호(머리글이 1행)다. 뺀 줄(18·33)과 좌우·생성소멸·색속성이 아닌 줄은 넣지 않는다.
# 등장마다 두 가지를 묻는다: ① 검사 컷의 빨간 테두리가 오류 난 인물인가 ② 앞 컷의 빨간 테두리와 같은 인물인가.
# 표본 목록은 answer_pair_check_sample.json에 남긴다.
import json
import os
import sys

import cv2
import numpy as np
import openpyxl

from make_pair_check import HERE, find_root, render, resolve, write_page

DEV = {("복학왕", 3), ("복학왕", 49), ("사신소년_2부", 34), ("사신소년_2부", 35), ("사신소년_2부", 36), ("사신소년_1부", 45)}
CODES = {"좌우", "생성소멸", "색속성"}
DROP = {18, 33}


def main(xlsx, out):
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["목록"]
    summary = json.load(open(os.path.join(HERE, "pairs_summary.json"), encoding="utf-8"))
    data = resolve(find_root(), "webtoon_data")
    picks, items, cache = [], [], {}
    for line, r in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
        try:
            key = (r[0], int(r[1]))
        except (TypeError, ValueError):
            continue
        if key not in DEV or r[4] not in CODES or line in DROP or r[11] is None:
            continue
        tag = f"{key[0]}_ep{key[1]:03d}"
        rel = f"{key[0]}/ep{key[1]:03d}"
        y0, y1 = int(r[11]), int(r[12])
        shift = summary[tag].get("repeat_y_shift") or 0
        if shift and y0 >= shift:
            y0, y1 = y0 - shift, y1 - shift   # 반복 회차에서 뒤쪽 사본에 적힌 y를 앞쪽으로 옮긴다
        hits = [x for x in map(json.loads, open(os.path.join(HERE, f"pairs_{tag}.jsonl"), encoding="utf-8"))
                if x["query"]["y0"] < y1 and x["query"]["y1"] > y0]
        if rel not in cache:
            cache.clear()
            cache[rel] = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        for k, x in enumerate(hits, 1):
            pid = f"L{line:02d}_{k}"
            desc = f"{line}번 줄 · {key[0]} {key[1]}화 · {r[4]} · 인물 {r[5]} · {r[6]} · {r[8]} (이 컷의 등장 {k}/{len(hits)})"
            if x["prev"] is None:
                desc += " — 앞 컷 짝 없음"
            picks.append({"id": pid, "line": line, "error_y": [y0, y1], **x})
            items.append({"id": pid, "desc": desc, "q2": f"① 오른쪽(검사할 컷) 빨간 테두리가 오류 난 인물({r[5]})인가",
                          "prev": render(cache[rel], x["prev"]) if x["prev"] else "", "cur": render(cache[rel], x["query"])})
    json.dump({"pairs": picks}, open(os.path.join(HERE, "answer_pair_check_sample.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    write_page(out, items, "정답 줄 짝 확인", "answerpaircheck-stage2")
    print(out, len({p["line"] for p in picks}), "줄", len(items), "등장", round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
