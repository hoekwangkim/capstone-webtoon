# task #22 stage 8 단계 1: 44교시 시험셋 정답 줄의 「오류 위치 y」에 걸친 자동 등장과 그 짝을 사람이 보는 단독 HTML을 만든다.
# 쓰는 법: python make_t44_answer_pair_check.py <만들 html>
# make_answer_pair_check.py(개발용 6회차, xlsx에서 읽음)와 같은 페이지·같은 두 질문이고, 정답 줄만 testset/real_44_testset.json에서 읽는다.
# 등장마다 두 가지를 묻는다: ① 검사 컷의 빨간 테두리가 오류 난 인물인가 ② 앞 컷의 빨간 테두리와 같은 인물인가.
# 표본 목록은 t44_answer_pair_check_sample.json에 남긴다. 만든 html은 그림이 들어 있어 레포에 넣지 않는다.
# 앞 컷 짝이 없는 등장만 다시 보기: python make_t44_answer_pair_check.py <만들 html> noprev
#   자동 짝이 없으므로 왼쪽에는 정답지의 기준 컷(normal_cut.png, 사람이 고른 것)을 참고로 보여 주고 ①만 묻는다. 표본 목록은 다시 쓰지 않는다.
import base64
import io
import json
import os
import sys
import unicodedata

import cv2
import numpy as np

from PIL import Image

from make_pair_check import HERE, find_root, render, resolve, write_page

TESTSET = os.path.join(HERE, "..", "testset", "real_44_testset.json")


def main(out):
    lines = json.load(open(TESTSET, encoding="utf-8"))["lines"]
    data = resolve(find_root(), "webtoon_data")
    picks, items, cache = [], [], {}
    for L in lines:
        rel = unicodedata.normalize("NFC", L["episode"])
        work, ep = rel.split("/")
        y0, y1 = L["y"]
        hits = [x for x in map(json.loads, open(os.path.join(HERE, f"pairs_{work}_{ep}.jsonl"), encoding="utf-8"))
                if x["query"]["y0"] < y1 and x["query"]["y1"] > y0]
        if not hits:
            continue
        if rel not in cache:
            cache.clear()
            cache[rel] = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        for k, x in enumerate(hits, 1):
            pid = f"L{L['row']:02d}_{k}"
            desc = f"{L['row']}번 줄 · {ep} · {L['code']} · 인물 {L['person']} · {L['part']} · {L['what']} (이 컷의 등장 {k}/{len(hits)})"
            if x["prev"] is None:
                desc += " — 앞 컷 짝 없음"
            picks.append({"id": pid, "line": L["row"], "error_y": [y0, y1], **x})
            items.append({"id": pid, "desc": desc, "q2": f"① 오른쪽(검사할 컷) 빨간 테두리가 오류 난 인물({L['person']})인가",
                          "prev": render(cache[rel], x["prev"]) if x["prev"] else "", "cur": render(cache[rel], x["query"])})
    json.dump({"pairs": picks}, open(os.path.join(HERE, "t44_answer_pair_check_sample.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    write_page(out, items, "44교시 정답 줄 짝 확인", "t44answerpaircheck-stage8")
    print(out, len({p["line"] for p in picks}), "줄", len(items), "등장",
          sum(1 for p in picks if p["prev"]), "쌍", round(os.path.getsize(out) / 1e6, 1), "MB")


def fit_jpeg(path):
    im = Image.open(path).convert("RGB")
    sc = min(1.0, 560 / im.width, 900 / im.height)
    if sc < 1:
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main_noprev(out):
    lines = {L["row"]: L for L in json.load(open(TESTSET, encoding="utf-8"))["lines"]}
    picks = [p for p in json.load(open(os.path.join(HERE, "t44_answer_pair_check_sample.json"), encoding="utf-8"))["pairs"] if not p["prev"]]
    data = resolve(find_root(), "webtoon_data")
    items, cache = [], {}
    for p in picks:
        L = lines[p["line"]]
        rel = unicodedata.normalize("NFC", L["episode"])
        if rel not in cache:
            cache.clear()
            cache[rel] = cv2.imdecode(np.fromfile(resolve(data, rel + "/episode.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
        items.append({"id": p["id"], "only_t": True, "prev_label": "정답지의 기준 컷 (참고용, 자동 짝 아님)",
                      "desc": f"{L['row']}번 줄 · {rel.split('/')[1]} · {L['code']} · 인물 {L['person']} · {L['part']} · {L['what']} — 앞 컷 짝 없음",
                      "q2": f"① 오른쪽(검사할 컷) 빨간 테두리가 오류 난 인물({L['person']})인가",
                      "prev": fit_jpeg(resolve(data, unicodedata.normalize("NFC", L["normal_cut"]))), "cur": render(cache[rel], p["query"])})
    write_page(out, items, "44교시 정답 줄 짝 확인 (앞 컷 짝 없는 등장)", "t44answerpaircheck-stage8-noprev")
    print(out, len(items), "등장", [i["id"] for i in items], round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    (main_noprev if sys.argv[2:] == ["noprev"] else main)(sys.argv[1])
