# 합성 오류 시험셋(히어로킬러, ADR_데이터_분할 결정 6)의 합성 대상 후보와 「차이 없음」 후보를 사람이 확인하는 단독 HTML을 만든다.
# 쓰는 법: python make_hk_check.py <만들 html> [epNNN ...]   (end2end/make_pairs.py로 pairs_히어로킬러_*.jsonl을 먼저 만든다. 회차를 안 주면 있는 것 전부)
# 규칙(결과를 보기 전에 정함, 2026-11-26 담당자):
#   - 합성은 회차당 1개, 「차이 없음」도 회차당 1개. 20회차 × (합성 1 + 차이 없음 1) = 40쌍. 회차마다 합성 쌍과 차이 없음 쌍이 1:1이 되게 한다.
#   - 회차마다 비교 쌍을 seed "20261126|<회차>"로 섞는다(회차를 나중에 더해도 이미 본 회차의 순서는 그대로다).
#   - 섞은 순서의 앞 5쌍 = 합성 대상 후보. 묻는 것: ① 좌우가 구분되는 특징(가르마, 한쪽 장신구, 한 손에 든 물건)이 있는가 ② 같은 인물인가.
#     (처음 규칙, 2026-11-26 오전) ②「같은 인물」인 첫 쌍을 합성 대상으로 쓰고, ①「맞음」인 회차에 좌우를 먼저 준다.
#     (바꾼 규칙, 2026-11-26 담당자. 고르기는 pick_hk.py) 회차의 오류 종류를 먼저 정하고 그 종류에 맞는 첫 쌍을 쓴다.
#       1) ①「맞음」②「같은 인물」인 쌍이 하나라도 있으면 "좌우 가능 회차".
#       2) 20회차 답이 다 모이면 좌우 가능 회차를 seed "20261126|type"으로 섞어 앞 10개 = 좌우, 나머지 회차 = 생성소멸.
#       3) 좌우 회차는 첫 ①「맞음」②「같은 인물」 쌍, 생성소멸 회차는 첫 ②「같은 인물」 쌍.
#     바꾼 이유: 처음 규칙은 첫 쌍에 좌우 특징이 없으면 그 회차를 좌우로 못 써서, 3회차 중 1회차만 좌우가 됐다(좌우 10건이 모자람).
#       이때 본 것은 사람 답(좌우 특징 유무)뿐이고 model 점수는 보지 않았다.
#   - 그다음 4쌍 = 차이 없음 후보. 묻는 것: ① 작화 오류가 없는가 ② 같은 인물인가.
#     섞은 순서대로 ①「맞음」②「같은 인물」이고, 합성 대상 쌍과 조각(앞 컷·검사 컷)이 겹치지 않는 첫 쌍을 쓴다.
#   - 5쌍 또는 4쌍 안에서 못 고르면 그 회차의 다음 쌍을 더 보여 준다(같은 순서).
import glob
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

SEED = "20261126"
N_SYN, N_NOD = 5, 4
PAD = 0.5   # 상자 둘레로 상자 크기의 50%를 더 보여 준다(긴 조각에서 인물이 작게 보이는 것을 막음)
WORK = "히어로킬러"
INTRO = """<details class="intro" open><summary>처음이면 읽어 주세요 (1분)</summary><ul>
<li>히어로킬러 시험셋(합성 오류 20 + 차이 없음 20)에 넣을 쌍을 고르는 페이지입니다. model이 "같은 인물"이라고 자동으로 묶은 두 컷이 나옵니다. 왼쪽이 앞 컷, 오른쪽이 검사할 컷입니다.</li>
<li><b>[합성 대상 후보]</b> ① 빨간 테두리 인물에 좌우가 구분되는 특징(가르마, 한쪽 장신구, 한 손에 든 물건)이 있는가. 좌우가 대칭이라 뒤집어도 티가 안 나면 「아님」. ② 두 테두리가 같은 인물인가.</li>
<li><b>[차이 없음 후보]</b> ① 두 인물 사이에 작화 오류가 없는가. 자세·표정·각도·조명이 다른 것은 오류가 아닙니다. 좌우가 뒤바뀜, 있던 것이 사라지거나 없던 것이 생김, 색이 바뀜, 개수가 다름이 보이면 「아님」. ② 같은 인물인가.</li>
<li>애매하면 「모르겠음」(3)을 고르세요. 그 쌍은 쓰지 않습니다. 고른 답은 브라우저에 저장되니 나눠서 해도 됩니다.</li>
<li>다 고르면 <kbd>C</kbd>로 복사해서 메신저로 보내 주세요.</li></ul></details>"""
Q_SYN = "① 이 인물에 좌우가 구분되는 특징(가르마, 한쪽 장신구, 한 손에 든 물건 등)이 있는가"
Q_NOD = "① 두 빨간 테두리 인물 사이에 작화 오류가 없는가 (자세·표정·각도·조명 차이는 오류 아님. 좌우·생성소멸·색속성·개수가 있으면 「아님」)"


def main(out, eps=None):
    if not eps:
        eps = sorted(os.path.basename(p)[len(f"pairs_{WORK}_"):-len(".jsonl")] for p in glob.glob(os.path.join(E2E, f"pairs_{WORK}_ep*.jsonl")))
    data, items, picks = resolve(find_root(), "webtoon_data"), [], []
    for ep in eps:
        rel = f"{WORK}/{ep}"
        rows = [r for r in map(json.loads, open(os.path.join(E2E, f"pairs_{WORK}_{ep}.jsonl"), encoding="utf-8")) if r["prev"]]
        rows.sort(key=lambda r: (r["query"]["piece"], r["query"]["i"]))
        random.Random(f"{SEED}|{rel}").shuffle(rows)
        bgr = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        for k, r in enumerate(rows[:N_SYN + N_NOD]):
            kind = "syn" if k < N_SYN else "nod"
            pid = f"{ep}_{kind}{k + 1:02d}"
            label = "합성 대상 후보" if kind == "syn" else "차이 없음 후보"
            items.append({"id": pid, "desc": f"[{label}] {ep} {r['query']['piece']}조각 (앞 컷 {r['prev']['piece']}조각), CCIP 거리 {r['dist']}",
                          "q2": Q_SYN if kind == "syn" else Q_NOD,
                          "prev": render(bgr, r["prev"], PAD), "cur": render(bgr, r["query"], PAD)})
            picks.append({"id": pid, "kind": kind, "order": k + 1, **r})
        print(rel, "쌍", len(rows), "보여 줌", min(len(rows), N_SYN + N_NOD), flush=True)
    json.dump({"seed": SEED, "per_episode": {"syn": N_SYN, "nod": N_NOD},
               "rule": "고르기는 pick_hk.py. 좌우 가능 회차(syn에 ①맞음 ②같은 인물 쌍이 있음)를 섞어 앞 10개 = 좌우, 나머지 = 생성소멸. "
                       "좌우 회차는 order 순서로 첫 ①맞음 ②같은 인물 쌍, 생성소멸 회차는 첫 ②같은 인물 쌍. "
                       "nod 가운데 ①맞음 ②같은 인물이고 합성 대상과 조각이 겹치지 않는 첫 쌍 = 차이 없음",
               "pairs": picks}, open(os.path.join(HERE, "hk_check_sample.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_page(out, items, "히어로킬러 합성 대상·차이 없음 확인", "hk-testset", INTRO)
    print(out, "보여 줌", len(items), round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
