# 학습용 실제 오류(ADR_데이터_분할 결정 6 「학습에는 나머지를 모두 씁니다」)를 2명이 각자 확인하는 단독 HTML을 만든다.
# 대상: 좌우·생성소멸 줄 중 시험셋 작품(44교시, 히어로킬러)을 뺀 것. 2026-11-25 팀 결정으로 두 종류에만 집중한다.
# 쓰는 법: python make_train_check.py <오류사례_목록_44교시추가2.xlsx> <webtoon_data 폴더> <만들 html>
# 질문과 화면은 make_44_check.py와 같다. 다른 점: 여러 작품, 확인자 이름 칸(이름마다 답을 따로 저장·내려받음).
# 그림은 base64로 넣으므로 만든 html은 레포에 넣지 않는다(.gitignore).
import json
import os
import sys

from make_44_check import CODES, episode_crop, imread, nfc, to_uri
import openpyxl

TEST_WORKS = {"44교시 생존 수업", "히어로킬러"}  # 시험셋 작품. 어떤 학습에도 쓰지 않는다
FOCUS = {"좌우", "생성소멸"}


def rows(xlsx):
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["목록"]
    for n, r in enumerate(ws.iter_rows(min_row=3, values_only=True), start=3):
        r = tuple(r) + (None,) * 14
        if r[0] and nfc(r[0]) not in TEST_WORKS and nfc(r[4]) in FOCUS:
            yield n, r


def main(xlsx, data, out):
    items, eps, skipped = [], {}, []
    for n, r in rows(xlsx):
        work, err_rel = nfc(r[0]), nfc(r[2])
        nor_rels = [p.strip() for p in nfc(r[3]).splitlines() if p.strip().endswith(".png")]
        parts = err_rel.split("/")
        ep, err_name = parts[-2], parts[-1]
        err_path = os.path.join(data, err_rel)
        if not os.path.exists(err_path):
            skipped.append((n, "오류 컷 파일 없음 " + err_rel))
            continue
        imgs = []
        for p in nor_rels:
            full = os.path.join(data, p)
            if os.path.exists(full):
                imgs.append(("정상 컷 (" + "/".join(p.split("/")[-2:]) + ")", to_uri(imread(full))))
        no_normal = "" if imgs else " · ⚠ 정상 컷 없음(비교 대상: " + (nfc(r[3]) or "공란") + ")"
        imgs.append(("오류 컷 (" + "/".join(parts[-2:]) + ")", to_uri(imread(err_path))))
        y0, y1 = (int(r[11]), int(r[12])) if r[11] is not None and r[12] is not None else (None, None)
        ep_path = os.path.join(data, work, ep, "episode.png")
        if y0 is not None and os.path.exists(ep_path):
            key = (work, ep)
            if key not in eps:
                eps.clear()
                eps[key] = imread(ep_path)
            crop, a, b = episode_crop(eps[key], y0, y1)
            imgs.append((f"회차 그림 y {a}~{b} (빨간 선 = 정답 y {y0}~{y1})", to_uri(crop)))
        items.append({
            "id": f"r{n}", "row": n, "work": work, "ep": ep, "file": err_name,
            "head": f"정답지 {n}번 줄 · {work} {int(r[1])}화 · {nfc(r[5])} · {nfc(r[6])}{(' · ' + nfc(r[7])) if r[7] else ''}{no_normal}",
            "what": nfc(r[8]), "code": nfc(r[4]), "memo": nfc(r[10]),
            "y": [y0, y1], "imgs": imgs, "extra": None,
        })
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_check_template.html"), encoding="utf-8").read()
    payload = json.dumps({"items": items, "codes": CODES, "source": os.path.basename(xlsx)}, ensure_ascii=False)
    payload = payload.replace("</", "<\\/")
    open(out, "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", payload))
    print(out, "줄", len(items), round(os.path.getsize(out) / 1e6, 1), "MB")
    for s in skipped:
        print("뺌:", *s)


if __name__ == "__main__":
    main(*sys.argv[1:4])
