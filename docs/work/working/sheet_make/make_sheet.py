# 캐릭터 시트 만들기 (task_15): 고른 그림으로 색을 재고, 오류 y와 겹치는지 검사하고, 모음 그림과 시트 표를 만든다.
# 쓰는 법: python make_sheet.py <시트 JSON> [--write] [--preview <png 경로>]
#   --preview: 모음 그림만 그 경로에 저장한다(Drive에는 쓰지 않음). 시트를 만드는 중 눈으로 확인할 때 쓴다.
#   --write 없이 돌리면 겹침 검사와 색 측정만 하고 결과를 출력한다.
#   --write를 주면 Drive 「캡디_웹툰 테스트/sheet/<작품>/」에 모음 그림(<이름>_<인물ID>_sheet.png)을, 그 아래 낱장/에 낱장을 쓰고,
#   같은 작품의 시트 JSON(이 폴더의 sheet_<작품>_*.json)을 모두 모아 작품 표 <작품>_캐릭터시트.xlsx를 다시 만든다.
#   (2026-11-24 담당자 지시: 시트 파일은 모두 Drive 최상위 sheet 폴더에 둔다.)
# 그림 좌표: 오린 그림은 detect jsonl(인물 탐지 결과)의 조각 y0 + 상자로 회차 그림 y를 구한다.
#   그림·색 항목의 "폴더"가 있으면 그 폴더(예: 사신소년_1부), 없으면 "작품_폴더"에서 찾는다.
# 정답 보호: 정답지(오류사례_목록_44교시추가2.xlsx)의 같은 회차 오류 y 범위(앞뒤 100px 여유)와 겹치는 그림은 오류로 멈춘다.
#   같은 회차에 y가 비어 있는 오류 줄이 있으면 그 회차 전체를 쓸 수 없다(가릴 범위를 모름).
# 색: 지정한 상자 안 픽셀의 채널별 중간값. tokens: Qwen3-VL 기준 32x32px당 1 (ADR_정답지_형식 「회차 전체 입력 크기」).
# 모음 그림 배치(ADR_정답지_형식 결정 14): 위에 메인 색 견본(옷 색 제외), 아래에 얼굴을 한 줄 3개씩. 전신은 넣지 않는다.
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
OUT = os.path.join(DRIVE, "sheet")
ANSWER = "오류사례_목록_44교시추가2.xlsx"
CROPS = [os.path.expanduser("~/Downloads/sheet_make/crops"), os.path.expanduser("~/Downloads/ccip_eval/out/crops")]
DETECT = [HERE, os.path.join(HERE, "..", "ccip_eval")]
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
MARGIN = 100
_ROWS = None


def nfc(s):
    return unicodedata.normalize("NFC", str(s))


def answer_rows():
    global _ROWS
    if _ROWS is None:
        path = [p for p in glob.glob(os.path.join(DRIVE, "*.xlsx")) if nfc(os.path.basename(p)) == ANSWER][0]
        rows = list(load_workbook(path, read_only=True, data_only=True)["목록"].iter_rows(values_only=True))
        h = [str(c) for c in rows[0]]
        iw, ie, i0, i1 = h.index("작품"), h.index("회차"), h.index("오류 위치 시작 y"), h.index("오류 위치 끝 y")
        _ROWS = []
        for n, r in enumerate(rows[1:], 2):
            r = list(r) + [None] * len(h)
            if r[iw] and r[ie] is not None:
                _ROWS.append((n, nfc(r[iw]), float(r[ie]), r[i0], r[i1]))
    return _ROWS


def error_ranges(work, ep):
    # 같은 작품 폴더·회차의 오류 줄. y가 빈 줄이 있으면 None(그 회차는 쓸 수 없음).
    out = []
    for n, w, e, a, b in answer_rows():
        if w == nfc(work) and e == ep:
            if a is None or b is None:
                return None
            out.append((n, float(a), float(b)))
    # 같은 내용이 두 번 이어진 회차(repeat.json)는 오류 컷의 복사본 y도 가린다(2026-11-24 복학왕 12회차에서 찾음).
    rep = os.path.join(HERE, "repeat.json")
    if os.path.exists(rep):
        for m in json.load(open(rep)).get("오류 복사본", []):
            if m["작품"] == nfc(work) and m["회차"] == ep:
                out.append((f"{m['행']}의 복사본", float(m["y"][0]), float(m["y"][1])))
    return out


def safe(work, ep, y0, y1):
    rng = error_ranges(work, ep)
    if rng is None:
        return False, "y 없는 오류 줄이 있는 회차"
    hit = [n for n, a, b in rng if y0 < b + MARGIN and y1 > a - MARGIN]
    return (not hit), (f"오류 줄 {hit}과 겹침" if hit else "")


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


def folder(spec, it):
    return it.get("폴더") or spec["작품_폴더"]


def check(spec, quiet=False):
    # 겹침 검사와 색 측정. imgs[(폴더, 회차, 그림)] = (y0, y1, 경로)
    imgs, bad = {}, []
    for it in spec["그림"] + spec["색"]:
        key = (folder(spec, it), it["회차"], it["그림"])
        if key in imgs:
            continue
        y0, y1, path = locate(*key)
        ok, why = safe(key[0], key[1], y0, y1)
        imgs[key] = (y0, y1, path)
        if not quiet or not ok:
            print(f"{key[0]} ep{key[1]:03d} {key[2]}: y {y0}~{y1}" + ("" if ok else f"  ← {why}"))
        if not ok:
            bad.append(key)
    if bad:
        raise SystemExit(f"{spec['이름']}: 쓸 수 없는 그림 {len(bad)}개. 다른 그림을 고르세요.")
    for c in spec["색"]:
        im = np.asarray(Image.open(imgs[(folder(spec, c), c["회차"], c["그림"])][2]).convert("RGB"))
        x0, y0, x1, y1 = c["상자"]
        med = np.median(im[y0:y1, x0:x1].reshape(-1, 3), axis=0).astype(int)
        c["HEX"] = "#%02X%02X%02X" % tuple(med)
        if not quiet:
            print(f"색 {c['부위']}: {c['HEX']} ({c.get('색 이름', '')})")
    return imgs


def main(spec_path, write, preview=None):
    spec = json.load(open(spec_path))
    imgs = check(spec)
    sheet = compose(spec, imgs)
    w, h = sheet.size
    print(f"모음 그림 {w}x{h}px → 약 {round(w / 32) * round(h / 32)} tokens (32x32px당 1)")
    if preview:
        sheet.save(preview)
        print("미리보기:", preview)
    if write:
        save(spec, imgs, sheet)
        book(spec["작품"])


def picture(spec, g, imgs):
    # 얼굴 상자(face_crop.py가 적음)가 있으면 그 부분만 쓴다. 회차 그림 y도 상자에 맞춰 줄인다.
    y0, y1, path = imgs[(folder(spec, g), g["회차"], g["그림"])]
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


def compose(spec, imgs):
    # 기본 배치(ADR_정답지_형식 결정 14, 이경호 시범 시트로 정함): 위에 메인 색 견본, 아래에 얼굴을 한 줄 3개씩.
    # 결정 13: 회차가 바뀌어도 그대로인 것만 넣는다. 옷 색(의상 세트가 있는 색)과 전신(옷이 보임)은 넣지 않는다.
    font = ImageFont.truetype(FONT, 22)
    small = ImageFont.truetype(FONT, 18)
    faces = [g for g in spec["그림"] if not g["종류"].startswith("전신")]
    CW, CH = 250, 300
    x0 = 20
    W = x0 + 3 * CW
    H = 110 + -(-len(faces) // 3) * (CH + 10)
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    main_colors = [c for c in spec["색"] if c.get("모음 그림") and not c.get("의상 세트")]
    step = (W - x0 - 260) // max(1, len(main_colors))  # 오른쪽 260px은 제목 자리. 견본 이름이 겹치지 않게 나눈다
    for i, c in enumerate(main_colors):
        x = x0 + i * step
        d.rectangle([x, 12, x + 56, 68], fill=c["HEX"], outline="black")
        d.text((x, 74), f"{c['부위']}·{c['색 이름']}", fill="black", font=small)
    for i, g in enumerate(faces):
        x, y = x0 + (i % 3) * CW, 110 + (i // 3) * (CH + 10)
        im = fit(picture(spec, g, imgs)[0], CW - 10, CH - 34)
        sheet.paste(im, (x + (CW - 10 - im.width) // 2, y))
        d.text((x, y + CH - 30), label(g), fill="black", font=small)
    title = f"{spec['이름']} · 작품 시트"
    d.text((W - 20 - d.textlength(title, font=font), 20), title, fill="black", font=font)
    return sheet


def stem(spec):
    # 파일 이름 앞부분: 사람이 Drive에서 바로 알아보게 인물 이름을 붙인다(2026-11-24 담당자 요청). 예: 봉지은_BJE
    return f"{spec['이름']}_{spec['인물ID']}"


def rel(spec, name):
    return f"sheet/{spec['작품']}/{name}"


def save(spec, imgs, sheet):
    out = os.path.join(OUT, spec["작품"])
    os.makedirs(out, exist_ok=True)
    pid = spec["인물ID"]
    sheet.save(os.path.join(out, f"{stem(spec)}_sheet.png"))
    os.makedirs(os.path.join(out, "낱장"), exist_ok=True)  # 폴더 첫 화면에는 모음 그림과 표만 보이게 낱장은 하위 폴더에 둔다
    for g in spec["그림"]:
        picture(spec, g, imgs)[0].save(os.path.join(out, "낱장", f"{stem(spec)}_{g['파일']}.jpg"), quality=92)
    print("저장:", out)


def book(work):
    # 같은 작품의 시트 JSON을 모두 모아 작품 표를 다시 만든다. 원본은 JSON이 아니라 이 표다(양식 규칙 5);
    # 사람이 표를 고친 뒤에는 이 함수로 덮어쓰지 말고 JSON에 먼저 반영한다.
    wb = load_workbook(os.path.join(REPO, "docs", "work", "캐릭터시트_양식.xlsx"))
    for ws in wb.worksheets[1:]:
        ws.delete_rows(2, ws.max_row)
    specs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(HERE, "sheet_*.json")))]
    specs = [s for s in specs if s["작품"] == work]
    for spec in specs:
        imgs = check(spec, quiet=True)
        pid = spec["인물ID"]
        P = spec["인물"]
        src = lambda it: f"출처 {folder(spec, it)} {it['회차']}화 {it['그림']}. "  # noqa: E731
        wb["인물"].append([work, pid, spec["이름"], P["역할"], P["첫 등장 회차"], P["주로 쓰는 손"], 1, P["이 버전이 맞는 첫 회차"],
                          P["한 줄 설명"], spec.get("만든 사람", "Claude 초안"), "", "", P["메모"]])
        wb["그림"].append([work, pid, "모음 그림", "필수", "예", rel(spec, f"{stem(spec)}_sheet.png"), "", "", "", "",
                          "얼굴 낱장과 색 견본(옷 색 제외)을 make_sheet.py로 모음. 전신은 넣지 않음(결정 14)"])
        for g in spec["그림"]:
            _, y0, y1 = picture(spec, g, imgs)
            wb["그림"].append([work, pid, g["종류"], g["필수"], "아니오", rel(spec, f"낱장/{stem(spec)}_{g['파일']}.jpg"), g["회차"], y0, y1,
                              g.get("의상 세트", ""), src(g) + g.get("메모", "")])
        for c in spec["색"]:
            y0, y1, _ = imgs[(folder(spec, c), c["회차"], c["그림"])]
            wb["색"].append([work, pid, c["부위"], c["색 이름"], c["HEX"], c.get("의상 세트", ""),
                            f"{folder(spec, c)} {c['회차']}화 y {y0}~{y1} 그림 안 상자 {c['상자']}. " + c.get("메모", "")])
        for f in spec["특징"]:
            wb["특징"].append([work, pid, f["항목"], f["부위"], f["내용"], f.get("인물 기준 좌우", ""),
                              f.get("화면 쪽", ""), f.get("개수", ""), f.get("의상 세트", ""), f.get("적용 시작 회차", ""), f.get("메모", "")])
        for o in spec["의상 세트"]:
            wb["의상 세트"].append([work, pid, o["세트"], o["이름"], o["나오는 회차"], o["설명"]])
        wb["변경 이력"].append([work, pid, 1, "", "Claude 초안 처음 만듦 (task_15)", "", "", spec.get("만든 사람", "Claude"), spec["날짜"]])
    xlsx = os.path.join(OUT, work, f"{work}_캐릭터시트.xlsx")
    wb.save(xlsx)
    print(f"표: {xlsx} (인물 {len(specs)}명)")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], "--write" in a, a[a.index("--preview") + 1] if "--preview" in a else None)
