# 오류사례_목록.xlsx의 줄마다 오류 컷이 회차 그림의 어느 세로 위치(y)에 있는지 찾아 적는다.
# 쓰는 법
#   1) python3 fill_error_y.py locate error_y.jsonl          오류 컷 파일의 조각마다 회차 그림 안 위치를 찾는다
#   2) python3 fill_error_y.py fill error_y.jsonl            무엇을 채울지 보여 주기만 한다
#   3) python3 fill_error_y.py fill error_y.jsonl --write    백업한 뒤 스프레드시트에 적는다
# 채우는 규칙 (틀리게 채우느니 비워 둔다)
#   - 오류 컷 파일이 조각 1개면 그 위치를 적는다.
#   - 조각이 여러 개면, 메모의 "오류컷 위에서 N번째"가 모든 줄에 있고 가장 큰 N이 조각 수와 같을 때만 N번째 조각의 위치를 적는다.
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
import openpyxl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_cut_distance import F, N, find_root, load_gray, locate, locate_scaled, pieces, resolve  # noqa: E402

COLS = ["오류 위치 시작 y", "오류 위치 끝 y", "위치 확인"]


def find_xlsx(root):
    return [os.path.join(root, f) for f in os.listdir(root) if N(f) == "오류사례_목록.xlsx"][0]


def data_rows(ws):
    """(줄 번호, 오류 컷 경로, 메모의 순번 또는 None). 예시 줄과 오류 컷 경로가 빈 줄은 뺀다."""
    hdr = [c.value for c in ws[1]]
    ix = {h: i for i, h in enumerate(hdr)}
    out = []
    for r, row in enumerate(ws.iter_rows(min_row=2, values_only=True), 2):
        if not any(row) or str(row[ix["작품"]] or "").startswith("(예시)"):
            continue
        e = N(str(row[ix["오류 컷 경로"]] or "").strip())
        if not e:
            continue
        m = re.search(r"오류컷 위에서 (\d+)번째", str(row[ix["메모"]] or ""))
        out.append((r, e, int(m.group(1)) if m else None))
    return out


def do_locate(out_path):
    root = find_root()
    data = resolve(root, "webtoon_data")
    ws = openpyxl.load_workbook(find_xlsx(root), read_only=True, data_only=True)["목록"]
    paths = sorted({e for _, e, _ in data_rows(ws)})
    print("오류 컷 파일", len(paths), flush=True)
    with open(out_path, "w") as out:
        for e in paths:
            t0 = time.time()
            rec = {"error_cut": e}
            pe, pep = resolve(data, e), resolve(data, os.path.dirname(e) + "/episode.png")
            if not (pe and pep):
                rec["status"] = "오류 컷 파일 없음" if not pe else "회차 그림 없음"
            else:
                ep, tpl = load_gray(pep), load_gray(pe)
                H, W = ep.shape
                small = cv2.resize(ep, (W // F, H // F), interpolation=cv2.INTER_AREA)
                parts = []
                for i, (s, t) in enumerate(pieces(tpl) or [(0, tpl.shape[0])], 1):
                    part = tpl[s:t]
                    r = locate(ep, small, part)
                    if r and (r["fine"] or 0) >= 0.9:
                        parts.append({"i": i, "y0": r["y0"], "y1": r["y1"], "score": r["fine"], "scale": 1.0})
                        continue
                    r2 = locate_scaled(small, part)
                    parts.append({"i": i, **r2} if r2 else {"i": i, "missed": True})
                rec.update({"status": "ok", "W": W, "H": H, "parts": parts})
                del ep, small
            rec["sec"] = round(time.time() - t0)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(e, rec["status"], [("x" if p.get("missed") else p["y0"]) for p in rec.get("parts", [])], rec["sec"], flush=True)


def plan(rows, recs):
    """줄 번호 -> (시작 y, 끝 y, 위치 확인 글)"""
    by = collections.defaultdict(list)
    for r, e, n in rows:
        by[e].append((r, n))
    out = {}
    for e, lst in by.items():
        rec = recs.get(e)
        if rec is None or rec["status"] != "ok":
            for r, _ in lst:
                out[r] = (None, None, rec["status"] if rec else "측정 안 함")
            continue
        parts = rec["parts"]
        cand = " / ".join("못 찾음" if p.get("missed") else f"{p['y0']}~{p['y1']}" for p in parts)
        orders = [n for _, n in lst]
        if len(parts) == 1 and all(n in (None, 1) for n in orders):
            pick = {r: parts[0] for r, _ in lst}
        elif all(n is not None for n in orders) and max(orders) == len(parts):
            pick = {r: parts[n - 1] for r, n in lst}
        else:
            for r, _ in lst:
                out[r] = (None, None, "위치 못 찾음" if all(q.get("missed") for q in parts)
                          else f"확인 필요: 오류 컷 파일 조각 {len(parts)}개, 후보 y {cand}")
            continue
        for r, p in pick.items():
            if p.get("missed"):
                out[r] = (None, None, "위치 못 찾음")
            elif p["scale"] != 1.0:
                out[r] = (p["y0"], p["y1"], f"자동, 확인 필요: 크기를 {p['scale']}배로 맞춰 찾음 (일치 {p['score']})")
            else:
                out[r] = (p["y0"], p["y1"], f"자동 (일치 {p['score']})")
    return out


def do_fill(jsonl, write):
    root = find_root()
    xlsx = find_xlsx(root)
    mtime = os.stat(xlsx).st_mtime
    wb = openpyxl.load_workbook(xlsx)
    ws = wb["목록"]
    hdr = [c.value for c in ws[1]]
    recs = {r["error_cut"]: r for r in map(json.loads, open(jsonl))}
    rows = data_rows(ws)
    p = plan(rows, recs)
    kinds = collections.Counter("채움" if v[0] is not None and v[2].startswith("자동 (") else
                                "채움(확인 필요)" if v[0] is not None else v[2].split(":")[0] for v in p.values())
    print("줄", len(rows), dict(kinds))
    for r, e, n in rows:
        print(r, e, n, p[r])
    if not write:
        return
    if any(h in hdr for h in COLS):
        sys.exit("이미 칸이 있습니다. 덮어쓰지 않고 멈춥니다.")
    backup = os.path.expanduser(time.strftime("~/Downloads/오류사례_목록_백업_%Y%m%d_%H%M%S.xlsx"))
    shutil.copy2(xlsx, backup)
    c0 = len(hdr) + 1
    src = ws.cell(1, len(hdr))
    for k, name in enumerate(COLS):
        c = ws.cell(1, c0 + k, name)
        c.font, c.fill, c.border, c.alignment = copy(src.font), copy(src.fill), copy(src.border), copy(src.alignment)
    ws.column_dimensions[openpyxl.utils.get_column_letter(c0 + 2)].width = 48
    for r, (y0, y1, note) in p.items():
        ws.cell(r, c0, y0)
        ws.cell(r, c0 + 1, y1)
        ws.cell(r, c0 + 2, note)
    rules = wb["작성규칙"]
    last = rules.max_row
    for k, (name, text) in enumerate([
        ("오류 위치 시작 y / 끝 y",
         "오류 컷이 회차 그림(episode.png)의 위에서 몇 px부터 몇 px까지인지 적습니다. 원본 크기 기준입니다. "
         "조각 번호는 적지 않습니다(docs/tech/ADR_정답지_형식.md 결정 9)."),
        ("위치 확인",
         "y값을 어떻게 채웠는지 적습니다. \"자동\"은 스크립트(fill_error_y.py)가 오류 컷 파일을 회차 그림에서 찾아 적은 값입니다. "
         "\"확인 필요\"는 사람이 후보 중에서 골라 y 칸을 채운 뒤 \"사람 확인 (이름)\"으로 바꿉니다."),
    ], 1):
        for c, v in ((1, name), (2, text)):
            cell, ref = rules.cell(last + k, c, v), rules.cell(last, c)
            cell.font, cell.fill, cell.border, cell.alignment = copy(ref.font), copy(ref.fill), copy(ref.border), copy(ref.alignment)
    if os.stat(xlsx).st_mtime != mtime:
        sys.exit("읽는 동안 파일이 바뀌었습니다. 저장하지 않고 멈춥니다.")
    wb.save(xlsx)
    print("저장", xlsx, "| 백업", backup)


if __name__ == "__main__":
    if sys.argv[1] == "locate":
        do_locate(sys.argv[2])
    else:
        do_fill(sys.argv[2], "--write" in sys.argv)
