# 좌우 분해 질문 측정의 대상 줄을 뽑고, 컷 그림에서 해당 조각을 오려 레포 밖에 저장한다.
# 쓰는 법: python prepare.py <오린 그림을 둘 폴더(레포 밖)>
# 입력: Drive의 오류사례_목록.xlsx, webtoon_data/{작품}/ep{회차}/error_cut.png, normal_cut.png
# 출력: 이 폴더의 targets.csv (경로·정답·질문 재료만, 그림 없음), <폴더>/r{줄:03d}_{n|e}.png
# 컷 그림은 조각 여러 개를 위아래로 이어 붙인 것이다. 간격은 24px 흰 줄부터 원고의 흰·검은 여백 수백 px까지 다양하다(2026-11-19 확인).
# 메모의 "위에서 N번째"로 조각을 고른다. 한 색 줄이 20px 이상 이어지면 간격으로 본다.
# 오류 컷은 오류 목록의 「오류 위치 시작 y·끝 y」 높이와 맞는 조각이 하나뿐이면 그것을 쓴다(2026-11-19 고침).
#   메모만 따랐더니 29번 줄에서 손이 안 보이는 조각을 골랐다. 정상 컷은 목록에 y 위치가 없어 메모만 쓴다.
import csv, glob, os, re, sys
import numpy as np
import openpyxl
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOLY = 12                      # 오류 위치 높이와 조각 높이를 같다고 보는 차이(px)
TOL, GAP, MINSEG = 12, 20, 80   # 빈 줄 판정 밝기 차, 조각 사이 간격 최소 높이(px), 조각 최소 높이(px)
SIDE = {"왼손": "L", "오른손": "R", "왼팔": "L", "오른팔": "R"}


def find_drive():
    c = glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/My Drive/**/오류사례_목록.xlsx"), recursive=True)
    if len(c) != 1:
        sys.exit(f"오류사례_목록.xlsx를 하나로 찾지 못함: {len(c)}개")
    base = os.path.dirname(c[0])
    d = glob.glob(os.path.join(base, "**", "webtoon_data"), recursive=True) or glob.glob(os.path.join(os.path.dirname(base), "**", "webtoon_data"), recursive=True)
    return c[0], d[0]


def panels(im):
    """한 줄이 거의 한 색(밝기 차 TOL 이하)인 줄이 GAP px 이상 이어진 곳에서 나눈 조각의 (시작 y, 끝 y) 목록. MINSEG px 미만 조각은 버린다."""
    a = np.asarray(im.convert("RGB")).astype(np.int16)
    flat = (a.max(axis=(1, 2)) - a.min(axis=(1, 2))) <= TOL
    H = len(flat); segs = []; y = 0; s = None
    while y < H:
        if flat[y]:
            e = y
            while e < H and flat[e]:
                e += 1
            if e - y >= GAP or y == 0 or e >= H:      # 간격(또는 위아래 여백)이면 조각을 끊는다
                if s is not None and y - s >= MINSEG:
                    segs.append((s, y))
                s = None
            y = e
        else:
            if s is None:
                s = y
            y += 1
    if s is not None and H - s >= MINSEG:
        segs.append((s, H))
    return segs


def by_height(segs, h):
    """오류 목록의 오류 위치 높이 h와 맞는 조각(또는 이어진 조각 묶음)이 하나뿐이면 ((시작 y, 끝 y), 이름)을 돌려준다."""
    one = [(i, i) for i, (s, e) in enumerate(segs) if abs((e - s) - h) <= TOLY]
    span = [(i, j) for i in range(len(segs)) for j in range(i + 1, len(segs)) if abs((segs[j][1] - segs[i][0]) - h) <= TOLY]
    for cand in (one, span):
        if len(cand) == 1:
            i, j = cand[0]
            return (segs[i][0], segs[j][1]), (str(i + 1) if i == j else f"{i + 1}-{j + 1}")
    return None


def main(out):
    xlsx, data = find_drive()
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True).active
    rows = [(i + 1, r) for i, r in enumerate(ws.iter_rows(values_only=True)) if i > 0 and r[0] and not str(r[0]).startswith("(예시)")]
    lr = [(n, r) for n, r in rows if r[4] == "좌우"]
    hand = [(n, r) for n, r in lr if r[6] == "손·팔"]
    one = [(n, r) for n, r in hand if not any(k in str(r[8]) for k in ("양손", "배치", "모양"))]
    print(f"전체 {len(rows)}줄, 좌우 {len(lr)}, 손·팔 {len(hand)}, 한 손 {len(one)}")
    eps = {}
    for n, r in one:
        eps.setdefault(r[0], set()).add(int(r[1]))
    dev = {w: set(sorted(e)[: max(1, round(len(e) / 3))]) for w, e in eps.items()}
    os.makedirs(out, exist_ok=True)
    recs = []
    for n, r in one:
        memo = str(r[10])
        m = re.match(r"^(.+?):\s*(왼손|오른손|왼팔|오른팔)\s*→\s*(왼손|오른손|왼팔|오른팔)$", str(r[8]).strip())
        pn = re.search(r"정상컷 위에서 ([\d,]+)번째", memo); pe = re.search(r"오류컷 위에서 ([\d,]+)번째", memo)
        desc = re.search(r"기존 외모 설명\s*(.+)", memo)
        rec = {"row": n, "work": r[0], "ep": int(r[1]), "split": "dev" if int(r[1]) in dev[r[0]] else "test", "person": r[5],
               "action": m.group(1).strip(), "desc": re.sub(r"\s*\([^)]*\)", "", desc.group(1)).strip() if desc else "",
               "normal_side": SIDE[m.group(2)], "error_side": SIDE[m.group(3)],
               "normal_panel": pn.group(1) if pn else "", "error_panel": pe.group(1) if pe else "",
               "normal_src": r[3], "error_src": r[2], "use": "yes", "why": ""}
        for kind, src, pnl in (("n", r[3], rec["normal_panel"]), ("e", r[2], rec["error_panel"])):
            im = Image.open(os.path.join(data, src)); segs = panels(im)
            rec[f"{kind}_panels"] = len(segs)
            if not pnl.isdigit():
                rec["use"], rec["why"] = "no", "조각 번호가 둘 이상이거나 없음"
            elif int(pnl) > len(segs):
                rec["use"], rec["why"] = "no", f"조각 수({len(segs)})가 번호({pnl})보다 적음"
            else:
                s, e = segs[int(pnl) - 1]
                if kind == "e":      # 오류 컷은 메모의 번호보다 오류 목록의 「오류 위치 y」 높이를 먼저 믿는다
                    rec["memo_error_panel"], rec["e_pick"] = pnl, "메모"
                    got = by_height(segs, r[12] - r[11]) if r[11] is not None and r[12] is not None else None
                    if got:
                        (s, e), rec["error_panel"] = got
                        rec["e_pick"] = "오류 위치 y 높이" + ("" if rec["error_panel"] == pnl else " (메모와 다름)")
                crop = im.convert("RGB").crop((0, s, im.width, e)); name = f"r{n:03d}_{kind}.png"
                crop.save(os.path.join(out, name)); rec[f"{kind}_file"], rec[f"{kind}_size"] = name, f"{crop.width}x{crop.height}"
        recs.append(rec)
    cols = ["row", "work", "ep", "split", "use", "why", "person", "desc", "action", "normal_side", "error_side", "normal_panel", "error_panel",
            "n_panels", "e_panels", "n_file", "e_file", "n_size", "e_size", "normal_src", "error_src", "memo_error_panel", "e_pick"]
    with open(os.path.join(HERE, "targets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(recs)
    use = [x for x in recs if x["use"] == "yes"]
    print("쓰는 줄", len(use), "뺀 줄", [(x["row"], x["why"]) for x in recs if x["use"] == "no"])
    for sp in ("dev", "test"):
        s = [x for x in use if x["split"] == sp]
        print(sp, len(s), "줄,", len({x["n_file"] for x in s} | {x["e_file"] for x in s}), "컷,", {w: sum(1 for x in s if x["work"] == w) for w in eps})
    print("개발용 회차", {w: sorted(v) for w, v in dev.items()})


if __name__ == "__main__":
    main(sys.argv[1])
