# 실제 오류 시험셋(ADR_데이터_분할 결정 6): 44교시 생존 수업 정답 줄을 사람이 확인하는 단독 HTML을 만든다.
# 쓰는 법: python make_44_check.py <오류사례_목록_44교시추가2.xlsx> <webtoon_data 폴더> <만들 html>
# 줄마다 정상 컷, 오류 컷, 회차 그림의 정답 y 범위(빨간 선)를 보여 주고 네 가지를 묻는다:
#   ① 실제 작화 오류인가 ② 오류코드가 맞나 ③ 정상 컷이 비교 기준으로 맞나 ④ y 범위가 오류 컷 자리인가
# 그림은 base64로 페이지에 넣으므로 만든 html은 레포에 넣지 않는다(.gitignore). 답은 페이지에서 JSON으로 내려받는다.
import base64
import json
import os
import sys
import unicodedata

import cv2
import numpy as np
import openpyxl

WORK = "44교시 생존 수업"
SHOW_W = 520  # 페이지에 넣는 그림 가로 폭(px)
MARGIN = 400  # 회차 그림에서 y 범위 위아래로 더 보여 줄 높이(px)
CODES = ["좌우", "생성소멸", "색속성", "개수", "오류 없음"]
# 정답지 메모에 적힌 의심점. 해당 줄에만 추가 질문을 붙인다.
EXTRA = {("ep013", "error_cut_2.png"): ("dup", "⑤ 5화 줄(증명사진 줄무늬)과 같은 그림을 다시 쓴 것인가 (같으면 중복)",
                                         "ep005/error_cut.png")}


def nfc(s):
    return unicodedata.normalize("NFC", str(s)) if s is not None else ""


def imread(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def to_uri(bgr):
    h, w = bgr.shape[:2]
    if w > SHOW_W:
        bgr = cv2.resize(bgr, (SHOW_W, max(1, round(h * SHOW_W / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def episode_crop(ep_img, y0, y1):
    h = ep_img.shape[0]
    a, b = max(0, y0 - MARGIN), min(h, y1 + MARGIN)
    crop = ep_img[a:b].copy()
    w = crop.shape[1]
    for y in (y0 - a, y1 - a):
        cv2.line(crop, (0, y), (w - 1, y), (0, 0, 255), 6)
    return crop, a, b


def rows(xlsx):
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["목록"]
    for n, r in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        r = tuple(r) + (None,) * 14
        if nfc(r[0]) == WORK:
            yield n, r


def main(xlsx, data, out):
    items, eps = [], {}
    for n, r in rows(xlsx):
        err_rel, nor_rel = nfc(r[2]), nfc(r[3])
        ep, err_name = err_rel.split("/")[-2], err_rel.split("/")[-1]
        base = os.path.join(data, WORK)
        y0, y1 = (int(r[11]), int(r[12])) if r[11] is not None and r[12] is not None else (None, None)
        if ep not in eps:
            eps.clear()
            eps[ep] = imread(os.path.join(base, ep, "episode.png"))
        imgs = [("정상 컷 (" + "/".join(nor_rel.split("/")[-2:]) + ")", to_uri(imread(os.path.join(data, nor_rel)))),
                ("오류 컷 (" + "/".join(err_rel.split("/")[-2:]) + ")", to_uri(imread(os.path.join(data, err_rel))))]
        if y0 is not None:
            crop, a, b = episode_crop(eps[ep], y0, y1)
            imgs.append((f"회차 그림 y {a}~{b} (빨간 선 = 정답 y {y0}~{y1})", to_uri(crop)))
        extra = EXTRA.get((ep, err_name))
        if extra:
            imgs.append(("참고: " + extra[2], to_uri(imread(os.path.join(base, extra[2])))))
        items.append({
            "id": f"r{n}", "row": n, "ep": ep, "file": err_name,
            "head": f"정답지 {n}번 줄 · {int(r[1])}화 · {nfc(r[5])} · {nfc(r[6])}{(' · ' + nfc(r[7])) if r[7] else ''}",
            "what": nfc(r[8]), "code": nfc(r[4]), "memo": nfc(r[10]),
            "y": [y0, y1], "imgs": imgs, "extra": extra[:2] if extra else None,
        })
    tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "check_44_template.html"), encoding="utf-8").read()
    payload = json.dumps({"items": items, "codes": CODES, "source": os.path.basename(xlsx)}, ensure_ascii=False)
    payload = payload.replace("</", "<\\/")  # 정답지 문자열이 script 태그를 닫지 못하게
    open(out, "w", encoding="utf-8").write(tpl.replace("/*DATA*/null", payload))
    print(out, "줄", len(items), round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(*sys.argv[1:4])
