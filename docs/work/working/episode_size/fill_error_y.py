# 오류사례_목록.xlsx의 줄마다 오류 컷이 회차 그림의 어느 세로 위치(y)에 있는지 찾아 적는다.
# 쓰는 법
#   1) python3 fill_error_y.py locate error_y.jsonl          오류 컷 파일의 조각마다 회차 그림 안 위치를 찾는다
#      python3 fill_error_y.py relocate error_y.jsonl        못 찾은 조각이 있는 파일만 다시 찾는다
#   2) python3 fill_error_y.py fill error_y.jsonl            무엇을 채울지 보여 주기만 한다
#   3) python3 fill_error_y.py fill error_y.jsonl --write    백업한 뒤 스프레드시트에 적는다
# 채우는 규칙 (틀리게 채우느니 비워 둔다)
#   - 오류 컷 파일이 조각 1개면 그 위치를 적는다.
#   - 조각이 여러 개면, 메모의 "오류컷 위에서 N번째"가 모든 줄에 있고 가장 큰 N이 컷 수와 같을 때만 N번째 컷의 위치를 적는다.
#   - 회차 그림에서도 같은 간격으로 붙어 있는 조각(그림 + 자막 띠)은 한 컷으로 합친다.
#   - 메모가 "1,2번째"처럼 컷 여러 개를 가리키면 컷마다 줄을 나눈다(2026-11-19 담당자 결정).
#   - 이미 채운 줄("자동", "사람 확인")은 다시 돌려도 건드리지 않는다. "확인 필요"와 "위치 못 찾음"인 줄만 고친다.
#   - 조각째로 못 찾으면 더 잘게 나누고 좌우 흰 여백을 잘라 다시 찾는다(컷의 일부만 오려 둔 그림, 좁은 간격으로 붙인 컷).
#   - 그 밖에는 y를 비우고 「위치 확인」 칸에 후보를 적는다. 사람이 골라야 한다.
# 위치를 찾는 방법과 조각 기준은 measure_cut_distance.py와 같다. 그림은 읽기만 하고 레포에 넣지 않는다.
import collections
import json
import os
import re
import shutil
import sys
import time
from copy import copy

import cv2
import numpy as np
import openpyxl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure_cut_distance as mcd  # noqa: E402
from measure_cut_distance import F, N, find_root, load_gray, locate, locate_scaled, pieces, resolve  # noqa: E402

COLS = ["오류 위치 시작 y", "오류 위치 끝 y", "위치 확인"]


def find_xlsx(root):
    return [os.path.join(root, f) for f in os.listdir(root) if N(f) == "오류사례_목록.xlsx"][0]


def data_rows(ws):
    """(줄 번호, 오류 컷 경로, 메모의 순번 목록, 사례 번호). 예시 줄과 오류 컷 경로가 빈 줄은 뺀다.
    순번은 메모의 "오류컷 위에서 N번째" 또는 "1,2번째"에서 읽는다. 없으면 빈 목록."""
    hdr = [c.value for c in ws[1]]
    ix = {h: i for i, h in enumerate(hdr)}
    out = []
    for r, row in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
        if not any(row) or str(row[ix["작품"]] or "").startswith("(예시)"):
            continue
        e = N(str(row[ix["오류 컷 경로"]] or "").strip())
        if not e:
            continue
        memo = str(row[ix["메모"]] or "")
        m = re.search(r"오류컷 위에서 ([\d,]+)번째", memo)
        c = re.match(r"(C\d+)", memo)
        out.append((r, e, [int(x) for x in m.group(1).split(",") if x] if m else [], c.group(1) if c else None))
    return out


def subs(gray):
    """조각을 더 잘게(빈 줄 8px 이상) 나누고 좌우 흰 여백을 잘라 낸다. (위, 아래, 왼쪽, 오른쪽)"""
    keep = mcd.MINGAP, mcd.MINSEG
    mcd.MINGAP, mcd.MINSEG = 8, 40
    try:
        segs = pieces(gray) or [(0, gray.shape[0])]
    finally:
        mcd.MINGAP, mcd.MINSEG = keep
    out = []
    for s, t in segs:
        a = gray[s:t]
        cols = np.where((a.max(axis=0).astype(int) - a.min(axis=0)) > mcd.TOL)[0]
        if len(cols):
            out.append((s, t, int(cols[0]), int(cols[-1]) + 1))
    return out


def locate_sub(ep, small, g):
    """컷의 일부만 오린 그림처럼 가로가 좁은 그림을 찾는다. 크기 0.3~2.5배를 바꿔 가며 찾고,
    같은 크기에서 맞으면 원본 크기로 ±8px를 다시 맞춘다."""
    best = None
    for sc in np.arange(0.3, 2.51, 0.05):
        tw, th = int(g.shape[1] * sc / F), int(g.shape[0] * sc / F)
        if tw < 8 or th < 8 or tw > small.shape[1] or th > small.shape[0]:
            continue
        ts = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
        _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(small, ts, cv2.TM_CCOEFF_NORMED))
        if best is None or v > best[0]:
            best = (float(v), loc[0] * F, loc[1] * F, tw * F, th * F, round(float(sc), 2))
    if best is None or best[0] < 0.8:
        return None
    v, x, y, w, h, sc = best
    if sc == 1.0:
        ya, yb = max(0, y - 8), min(ep.shape[0], y + g.shape[0] + 8)
        xa, xb = max(0, x - 8), min(ep.shape[1], x + g.shape[1] + 8)
        win = ep[ya:yb, xa:xb]
        if win.shape[0] >= g.shape[0] and win.shape[1] >= g.shape[1]:
            _, fine, _, l2 = cv2.minMaxLoc(cv2.matchTemplate(win, g, cv2.TM_CCOEFF_NORMED))
            if fine >= 0.9:
                return {"y0": int(ya + l2[1]), "y1": int(ya + l2[1] + g.shape[0]), "score": round(float(fine), 3),
                        "scale": 1.0, "x0": int(xa + l2[0]), "x1": int(xa + l2[0] + g.shape[1])}
    return {"y0": int(y), "y1": int(y + h), "score": round(v, 3), "scale": sc, "x0": int(x), "x1": int(x + w)}


def locate_file(data, e):
    """오류 컷 파일 하나의 기록을 만든다. 조각째로 못 찾으면 잘게 나눠 다시 찾는다."""
    rec = {"error_cut": e}
    pe, pep = resolve(data, e), resolve(data, os.path.dirname(e) + "/episode.png")
    if not (pe and pep):
        rec["status"] = "오류 컷 파일 없음" if not pe else "회차 그림 없음"
        return rec
    ep, tpl = load_gray(pep), load_gray(pe)
    H, W = ep.shape
    small = cv2.resize(ep, (W // F, H // F), interpolation=cv2.INTER_AREA)
    parts = []
    for s, t in pieces(tpl) or [(0, tpl.shape[0])]:
        part = tpl[s:t]
        r = locate(ep, small, part)
        if r and (r["fine"] or 0) >= 0.9:
            parts.append({"y0": r["y0"], "y1": r["y1"], "score": r["fine"], "scale": 1.0})
            continue
        r2 = locate_scaled(small, part)
        if r2:
            parts.append(r2)
            continue
        for ss, tt, x0, x1 in subs(part):
            parts.append(locate_sub(ep, small, part[ss:tt, x0:x1]) or {"missed": True})
    rec.update({"status": "ok", "W": W, "H": H, "parts": [{"i": i, **q} for i, q in enumerate(parts, 1)]})
    return rec


def show(rec):
    print(rec["error_cut"], rec["status"], [("x" if q.get("missed") else q["y0"]) for q in rec.get("parts", [])], rec.get("sec"), flush=True)


def do_locate(out_path):
    root = find_root()
    data = resolve(root, "webtoon_data")
    ws = openpyxl.load_workbook(find_xlsx(root), read_only=True, data_only=True)["목록"]
    paths = sorted({r[1] for r in data_rows(ws)})
    print("오류 컷 파일", len(paths), flush=True)
    with open(out_path, "w") as out:
        for e in paths:
            t0 = time.time()
            rec = locate_file(data, e)
            rec["sec"] = round(time.time() - t0)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            show(rec)


def do_relocate(path):
    """못 찾은 조각이 있는 파일만 다시 찾아 jsonl을 고쳐 쓴다."""
    data = resolve(find_root(), "webtoon_data")
    recs = [json.loads(x) for x in open(path)]
    for k, rec in enumerate(recs):
        if any(q.get("missed") for q in rec.get("parts", [])):
            t0 = time.time()
            recs[k] = locate_file(data, rec["error_cut"])
            recs[k]["sec"] = round(time.time() - t0)
            show(recs[k])
    with open(path, "w") as out:
        for rec in recs:
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")


# 규칙으로 정할 수 없어 메모를 읽거나 그림을 보고 정한 줄. 사례 번호 -> (쓸 컷 순번들, 이유)
# 순번은 groups()가 돌려주는 순서(오류 컷 파일의 위에서부터)다. 여러 개면 컷마다 줄을 나눈다.
OVERRIDES = {
    "C043": ([1], "메모 확인: 오류컷 2번째는 같은 장면의 확대본이라 1번째 위치만 적음"),
    "C028": ([2], "Claude가 그림으로 확인(2026-11-19): 후보 y 78355~79085에는 손이 보이지 않아 제외"),
    "C020": ([1, 2], "Claude가 그림으로 확인(2026-11-19): 두 컷 모두 작업복 앞면에 문구가 없음"),
    "C009": ([3, 5, 2], "Claude가 그림으로 확인(2026-11-19): 일체형 스마트폰이 보이는 컷. "
                        "후보 y 22944~24072는 전화기 형태를 알아볼 수 없어 넣지 않음(확인 필요), y 143693~143924는 말풍선뿐이라 제외"),
}


def groups(parts, tpl_segs, W):
    """오류 컷 파일의 조각 중 회차 그림에서도 같은 간격으로 붙어 있는 것은 한 컷으로 합친다.
    (그림 아래 자막 띠처럼, 한 컷을 조각 기준이 둘로 자른 경우)"""
    out = []
    for p in parts:
        g = {"y0": p.get("y0"), "y1": p.get("y1"), "missed": bool(p.get("missed")),
             "scale": p.get("scale"), "score": p.get("score"), "n": 1, "i": p["i"],
             "crop": "x0" in p and (p["x1"] - p["x0"]) < 0.9 * W}
        prev = out[-1] if out else None
        if prev and not prev["missed"] and not g["missed"] and prev["scale"] == 1.0 and g["scale"] == 1.0 \
                and tpl_segs and len(tpl_segs) == len(parts):
            gap_ep = g["y0"] - prev["y1"]
            gap_tpl = tpl_segs[p["i"] - 1][0] - tpl_segs[p["i"] - 2][1]
            if 0 <= gap_ep <= 200 and abs(gap_ep - gap_tpl) <= 2:
                prev.update(y1=g["y1"], score=min(prev["score"], g["score"]), n=prev["n"] + 1, i=p["i"])
                continue
        out.append(g)
    return out


def note_of(g):
    if g["scale"] != 1.0:
        return f"자동, 확인 필요: 크기를 {g['scale']}배로 맞춰 찾음 (일치 {g['score']})"
    return f"자동 (일치 {g['score']}" + (f", 붙어 있는 조각 {g['n']}개를 합침" if g["n"] > 1 else "") \
        + (", 컷의 일부만 오린 그림의 세로 범위" if g["crop"] else "") + ")"


def plan(rows, recs, tpl_pieces=None):
    """줄 번호 -> [(시작 y, 끝 y, 위치 확인 글), ...]. 둘째부터는 그 줄 아래에 새로 넣을 줄이다."""
    by = collections.defaultdict(list)
    for r, e, orders, case in rows:
        by[e].append((r, orders, case))
    out = {}
    for e, lst in by.items():
        rec = recs.get(e)
        if rec is None or rec["status"] != "ok":
            for r, _, _ in lst:
                out[r] = [(None, None, rec["status"] if rec else "측정 안 함")]
            continue
        parts = rec["parts"]
        G = groups(parts, tpl_pieces(e) if tpl_pieces and len(parts) > 1 else None, rec["W"])
        cand = " / ".join("못 찾음" if g["missed"] else f"{g['y0']}~{g['y1']}" for g in G)
        every = [n for _, orders, _ in lst for n in orders]
        if len(G) == 1 and all(set(orders) <= {1} for _, orders, _ in lst):
            pick = {r: [G[0]] for r, _, _ in lst}
        elif all(orders for _, orders, _ in lst) and max(every) == len(G):
            pick = {r: [G[n - 1] for n in orders] for r, orders, _ in lst}
        else:
            pick = {}
        for r, orders, case in lst:
            if case in OVERRIDES and not any(G[k - 1]["missed"] for k in OVERRIDES[case][0]):
                gs, why = [G[k - 1] for k in OVERRIDES[case][0]], OVERRIDES[case][1]
                if len(gs) == 1:
                    out[r] = [(gs[0]["y0"], gs[0]["y1"], note_of(gs[0]) + " · " + why)]
                else:
                    out[r] = [(gs[0]["y0"], gs[0]["y1"], note_of(gs[0]) + f" · 같은 오류가 컷 {len(gs)}개에 있어 아래 줄로 나눔 · {why}")]
                    out[r] += [(g["y0"], g["y1"], note_of(g) + " · 윗줄과 같은 오류의 다른 컷 · " + why) for g in gs[1:]]
            elif r not in pick:
                out[r] = [(None, None, "위치 못 찾음" if all(g["missed"] for g in G)
                           else f"확인 필요: 오류 컷 파일의 컷 {len(G)}개, 후보 y {cand}")]
            elif any(g["missed"] for g in pick[r]):
                out[r] = [(None, None, "위치 못 찾음")]
            elif len(pick[r]) == 1:
                out[r] = [(pick[r][0]["y0"], pick[r][0]["y1"], note_of(pick[r][0]))]
            else:
                gs = pick[r]
                out[r] = [(gs[0]["y0"], gs[0]["y1"], note_of(gs[0]) + f" · 같은 오류가 컷 {len(gs)}개에 있어 아래 줄로 나눔")]
                out[r] += [(g["y0"], g["y1"], note_of(g) + " · 윗줄과 같은 오류의 다른 컷") for g in gs[1:]]
    return out


def copy_style(dst, src):
    dst.font, dst.fill, dst.border, dst.alignment, dst.number_format = \
        copy(src.font), copy(src.fill), copy(src.border), copy(src.alignment), src.number_format


def do_fill(jsonl, write):
    root = find_root()
    data = resolve(root, "webtoon_data")
    xlsx = find_xlsx(root)
    mtime = os.stat(xlsx).st_mtime
    wb = openpyxl.load_workbook(xlsx)
    ws = wb["목록"]
    hdr = [c.value for c in ws[1]]
    has = all(h in hdr for h in COLS)
    recs = {r["error_cut"]: r for r in map(json.loads, open(jsonl))}
    rows = data_rows(ws)
    p = plan(rows, recs, lambda e: pieces(load_gray(resolve(data, e))))
    c0 = hdr.index(COLS[0]) + 1 if has else len(hdr) + 1
    open_note = lambda t: str(t or "").startswith(("확인 필요", "위치 못 찾음"))
    todo, clash = {}, []
    for r, e, orders, case in rows:
        cur = tuple(ws.cell(r, c0 + k).value for k in range(3)) if has else (None, None, None)
        if has and not open_note(cur[2]):
            # 이미 채운 줄은 건드리지 않는다. 지금 규칙과 y가 다르면 알리기만 한다.
            if cur[:2] not in {x[:2] for x in p[r]}:
                clash.append((r, cur, p[r]))
            continue
        if not has or cur != p[r][0] or len(p[r]) > 1:
            todo[r] = p[r]
    print("줄", len(rows), "| 고칠 줄", len(todo), "| 새로 넣을 줄", sum(len(v) - 1 for v in todo.values()))
    for r in sorted(todo):
        print(r, todo[r])
    for r, cur, new in clash:
        print("이미 채운 줄과 다름(건드리지 않음):", r, cur, "->", new)
    if not write or not todo:
        return
    backup = os.path.expanduser(time.strftime("~/Downloads/오류사례_목록_백업_%Y%m%d_%H%M%S.xlsx"))
    shutil.copy2(xlsx, backup)
    rules = wb["작성규칙"]

    def add_rule(name, text):
        if any(rules.cell(i, 1).value == name for i in range(1, rules.max_row + 1)):
            return
        last = rules.max_row
        for c, v in ((1, name), (2, text)):
            copy_style(rules.cell(last + 1, c, v), rules.cell(last, c))

    if not has:
        src = ws.cell(1, len(hdr))
        for k, name in enumerate(COLS):
            copy_style(ws.cell(1, c0 + k, name), src)
        ws.column_dimensions[openpyxl.utils.get_column_letter(c0 + 2)].width = 48
    add_rule("오류 위치 시작 y / 끝 y",
             "오류 컷이 회차 그림(episode.png)의 위에서 몇 px부터 몇 px까지인지 적습니다. 원본 크기 기준입니다. "
             "조각 번호는 적지 않습니다(docs/tech/ADR_정답지_형식.md 결정 9).")
    add_rule("위치 확인",
             "y값을 어떻게 채웠는지 적습니다. \"자동\"은 스크립트(fill_error_y.py)가 오류 컷 파일을 회차 그림에서 찾아 적은 값입니다. "
             "\"확인 필요\"는 사람이 후보 중에서 골라 y 칸을 채운 뒤 \"사람 확인 (이름)\"으로 바꿉니다.")
    add_rule("같은 오류가 컷 여러 개에 있으면",
             "컷마다 줄을 나눠 적습니다. 나머지 칸은 그대로 복사하고 y값만 다르게 적습니다(2026-11-19 담당자 결정). "
             "그래서 줄 수는 오류 건수와 다를 수 있습니다. 오류 건수는 메모 앞의 사례 번호(C000)로 셉니다.")
    ncol = c0 + 2
    for r in sorted(todo, reverse=True):  # 아래에서부터 고쳐야 줄 번호가 밀리지 않는다
        entries = todo[r]
        for k, (y0, y1, note) in reversed(list(enumerate(entries))):
            if k == 0:
                row = r
            else:
                row = r + 1
                ws.insert_rows(row)
                hs = {i: d.height for i, d in ws.row_dimensions.items() if i >= row and d.height}
                for i in sorted(hs, reverse=True):
                    ws.row_dimensions[i + 1].height = hs[i]
                ws.row_dimensions[row].height = ws.row_dimensions[r].height
                for c in range(1, ncol + 1):
                    copy_style(ws.cell(row, c, ws.cell(r, c).value), ws.cell(r, c))
            ws.cell(row, c0, y0)
            ws.cell(row, c0 + 1, y1)
            ws.cell(row, c0 + 2, note)
    if os.stat(xlsx).st_mtime != mtime:
        sys.exit("읽는 동안 파일이 바뀌었습니다. 저장하지 않고 멈춥니다.")
    wb.save(xlsx)
    print("저장", xlsx, "| 백업", backup)


if __name__ == "__main__":
    if sys.argv[1] == "locate":
        do_locate(sys.argv[2])
    elif sys.argv[1] == "relocate":
        do_relocate(sys.argv[2])
    else:
        do_fill(sys.argv[2], "--write" in sys.argv)
