# 캐릭터 시트 만들기 (task_15): 고른 그림으로 색을 재고, 오류 y와 겹치는지 검사하고, 모음 그림과 시트 표를 만든다.
# 쓰는 법: python make_sheet.py <시트 JSON> [--write]
#   --write 없이 돌리면 겹침 검사와 색 측정만 하고 결과를 출력한다.
#   --write를 주면 Drive webtoon_data/<저장 폴더>/sheet/ 에 모음 그림, 낱장, 시트 표(xlsx)를 쓴다.
# 그림 좌표: 오린 그림은 detect jsonl(인물 탐지 결과)의 조각 y0 + 상자로 회차 그림 y를 구한다.
# 정답 보호: 정답지(오류사례_목록_44교시추가2.xlsx)의 같은 회차 오류 y 범위(앞뒤 100px 여유)와 겹치는 그림은 오류로 멈춘다.
# 색: 지정한 상자 안 픽셀의 채널별 중간값. tokens: Qwen3-VL 기준 32x32px당 1 (ADR_정답지_형식 「회차 전체 입력 크기」).
import glob
import json
import os
import sys
import unicodedata

import numpy as np
from openpyxl import load_workbook
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DRIVE = os.path.expanduser("~/Google Drive/My Drive/캡디_웹툰 테스트")
DATA = os.path.join(DRIVE, "webtoon_data")
ANSWER = "오류사례_목록_44교시추가2.xlsx"
CROPS = [os.path.expanduser("~/Downloads/sheet_make/crops"), os.path.expanduser("~/Downloads/ccip_eval/out/crops")]
DETECT = [HERE, os.path.join(HERE, "..", "ccip_eval")]
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
MARGIN = 100


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def error_ranges(work, ep):
    path = [p for p in glob.glob(os.path.join(DRIVE, "*.xlsx")) if nfc(os.path.basename(p)) == ANSWER][0]
    ws = load_workbook(path, read_only=True, data_only=True)["목록"]
    rows = list(ws.iter_rows(values_only=True))
    h = [str(c) for c in rows[0]]
    iw, ie, i0, i1 = h.index("작품"), h.index("회차"), h.index("오류 위치 시작 y"), h.index("오류 위치 끝 y")
    out = []
    for n, r in enumerate(rows[1:], 2):
        if r and r[iw] and nfc(r[iw]) == work and r[ie] is not None and float(r[ie]) == ep and r[i0] is not None:
            out.append((n, float(r[i0]), float(r[i1])))
    return out


def locate(work, ep, crop):
    tag = f"{work}_ep{ep:03d}"
    for d in DETECT:
        f = os.path.join(d, f"detect_{tag}.jsonl")
        if os.path.exists(f):
            for line in open(f):
                j = json.loads(line)
                for p in j["persons"]:
                    if p["crop"] == crop + ".jpg":
                        b = p["box"]
                        img = next(os.path.join(c, tag, crop + ".jpg") for c in CROPS
                                   if os.path.exists(os.path.join(c, tag, crop + ".jpg")))
                        return j["y0"] + b[1], j["y0"] + b[3], img
    raise SystemExit(f"좌표 없음: {tag} {crop}")


def main(spec_path, write):
    spec = json.load(open(spec_path))
    work = spec["작품_폴더"]
    imgs, bad = {}, []
    for it in spec["그림"] + spec["색"]:
        key = (it["회차"], it["그림"])
        if key in imgs:
            continue
        y0, y1, path = locate(work, it["회차"], it["그림"])
        hit = [n for n, a, b in error_ranges(work, it["회차"]) if y0 < b + MARGIN and y1 > a - MARGIN]
        imgs[key] = (y0, y1, path)
        print(f"ep{it['회차']:03d} {it['그림']}: y {y0}~{y1}" + (f"  ← 오류 줄 {hit}과 겹침" if hit else ""))
        if hit:
            bad.append(key)
    if bad:
        raise SystemExit(f"오류 y와 겹치는 그림 {len(bad)}개. 다른 그림을 고르세요.")
    for c in spec["색"]:
        im = np.asarray(Image.open(imgs[(c["회차"], c["그림"])][2]).convert("RGB"))
        x0, y0, x1, y1 = c["상자"]
        med = np.median(im[y0:y1, x0:x1].reshape(-1, 3), axis=0).astype(int)
        c["HEX"] = "#%02X%02X%02X" % tuple(med)
        print(f"색 {c['부위']}: {c['HEX']} ({c.get('색 이름', '')})")
    sheets = {"": compose(spec, imgs, True), "_nobody": compose(spec, imgs, False)}
    for k, sh in sheets.items():
        w, h = sh.size
        print(f"모음 그림{k or ''} {w}x{h}px → 약 {round(w / 32) * round(h / 32)} tokens (32x32px당 1)")
    if write:
        save(spec, imgs, sheets)


def picture(g, imgs):
    # 얼굴 상자(face_crop.py가 적음)가 있으면 그 부분만 쓴다. 회차 그림 y도 상자에 맞춰 줄인다.
    y0, y1, path = imgs[(g["회차"], g["그림"])]
    im = Image.open(path).convert("RGB")
    if g.get("얼굴 상자"):
        b = g["얼굴 상자"]
        return im.crop(tuple(b)), y0 + b[1], y0 + b[3]
    return im, y0, y1


def fit(im, w, h):
    s = min(w / im.width, h / im.height)  # 작은 그림은 키우고 큰 그림은 줄인다
    return im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)


def label(g):
    return g["종류"] + (" · " + g["메모"].split(".")[0] if g["종류"] == "표정" and g.get("메모") else "")


def compose(spec, imgs, with_body):
    # 결정 13: 모음 그림에는 회차가 바뀌어도 그대로인 것만 넣는다. 옷 색(의상 세트가 있는 색)은 넣지 않는다.
    # with_body=False는 「아직 정하지 않은 것」 6(전신을 둘지)을 비교하려고 전신을 뺀 판이다.
    font = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 18)
    full = [g for g in spec["그림"] if g["종류"].startswith("전신")][0]
    faces = [g for g in spec["그림"] if not g["종류"].startswith("전신")]
    H, FW, CW, CH = 800, 380, 250, 300
    left = FW + 30 if with_body else 20
    W = left + 3 * CW
    H = H if with_body else 110 + 2 * (CH + 10)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    if with_body:
        body = fit(Image.open(imgs[(full["회차"], full["그림"])][2]).convert("RGB"), FW, H - 40)
        sheet.paste(body, ((FW - body.width) // 2, 10))
        d.text((10, H - 30), "전신 · 체형 참고 (옷은 회차 시트 기준)", fill="black", font=small)
    x0 = left
    main_colors = [c for c in spec["색"] if c.get("모음 그림") and not c.get("의상 세트")]
    for i, c in enumerate(main_colors):
        x = x0 + i * 120
        d.rectangle([x, 12, x + 56, 68], fill=c["HEX"], outline="black")
        d.text((x, 74), f"{c['부위']}·{c['색 이름']}", fill="black", font=small)
    for i, g in enumerate(faces):
        x, y = x0 + (i % 3) * CW, 110 + (i // 3) * (CH + 10)
        im = fit(picture(g, imgs)[0], CW - 10, CH - 34)
        sheet.paste(im, (x + (CW - 10 - im.width) // 2, y))
        d.text((x, y + CH - 30), label(g), fill="black", font=small)
    d.text((W - 230, 20), f"{spec['이름']} · 작품 시트", fill="black", font=font)
    return sheet


def save(spec, imgs, sheets):
    out = os.path.join(DATA, spec["저장_폴더"], "sheet")
    os.makedirs(out, exist_ok=True)
    pid = spec["인물ID"]
    sheet_name = f"{pid}_sheet.png"
    for k, sh in sheets.items():
        sh.save(os.path.join(out, f"{pid}_sheet{k}.png"))
    rel = lambda name: f"{spec['저장_폴더']}/sheet/{name}"  # noqa: E731
    for g in spec["그림"]:
        name = f"{pid}_{g['파일']}.jpg"
        picture(g, imgs)[0].save(os.path.join(out, name), quality=92)
        g["경로"] = rel(name)
    wb = load_workbook(os.path.join(REPO, "docs", "work", "캐릭터시트_양식.xlsx"))
    for ws in wb.worksheets[1:]:
        ws.delete_rows(2, ws.max_row)
    P = spec["인물"]
    wb["인물"].append([spec["작품"], pid, spec["이름"], P["역할"], P["첫 등장 회차"], P["주로 쓰는 손"], 1, P["이 버전이 맞는 첫 회차"],
                      P["한 줄 설명"], "Claude 초안", "", "", P["메모"]])
    wb["그림"].append([spec["작품"], pid, "모음 그림", "필수", "예", rel(sheet_name), "", "", "", spec["그림"][0].get("의상 세트", ""),
                      "아래 낱장과 색 견본(옷 색 제외)을 make_sheet.py로 모음. 전신을 뺀 비교판은 " + rel(f"{pid}_sheet_nobody.png")])
    for g in spec["그림"]:
        _, y0, y1 = picture(g, imgs)
        wb["그림"].append([spec["작품"], pid, g["종류"], g["필수"], "아니오", g["경로"], g["회차"], y0, y1, g.get("의상 세트", ""),
                          g.get("메모", "")])
    for c in spec["색"]:
        y0, y1, _ = imgs[(c["회차"], c["그림"])]
        wb["색"].append([spec["작품"], pid, c["부위"], c["색 이름"], c["HEX"], c.get("의상 세트", ""),
                        f"{c['회차']}화 y {y0}~{y1} 그림 안 상자 {c['상자']}. " + c.get("메모", "")])
    for f in spec["특징"]:
        wb["특징"].append([spec["작품"], pid, f["항목"], f["부위"], f["내용"], f.get("인물 기준 좌우", ""),
                          f.get("화면 쪽", ""), f.get("개수", ""), f.get("의상 세트", ""), f.get("적용 시작 회차", ""), f.get("메모", "")])
    for o in spec["의상 세트"]:
        wb["의상 세트"].append([spec["작품"], pid, o["세트"], o["이름"], o["나오는 회차"], o["설명"]])
    wb["변경 이력"].append([spec["작품"], pid, 1, "", "Claude 초안 처음 만듦 (task_15 단계 1)", "", "", "Claude", spec["날짜"]])
    xlsx = os.path.join(out, f"{spec['작품']}_캐릭터시트.xlsx")
    wb.save(xlsx)
    print("저장:", out)


if __name__ == "__main__":
    main(sys.argv[1], "--write" in sys.argv)
