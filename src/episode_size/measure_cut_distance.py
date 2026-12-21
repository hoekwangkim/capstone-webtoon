# 오류 컷과 정상 컷이 회차 그림 안에서 얼마나 떨어져 있는지 잰다.
# 입력: Drive의 오류사례_목록.xlsx, webtoon_data/{작품}/{회차}/episode.png, error_cut.png, normal_cut.png
# 출력: 한 줄에 (오류 컷, 정상 컷) 쌍 하나인 jsonl. 숫자와 상대 경로만 적고 그림은 넣지 않는다.
# 방법: 회색조로 바꾼 뒤 1/4로 줄여 cv2.matchTemplate(TM_CCOEFF_NORMED)로 위치를 찾고,
#       찾은 곳 주변을 원본 크기로 다시 맞춰 점수를 낸다. 조각은 measure_segments.py와 같은 기준으로 나눈다.
#       컷 파일 하나에 컷 여러 개가 이어 붙어 있는 경우가 있어, 컷 파일도 조각으로 나눠 조각마다 위치를 찾는다.
#       점수가 0.9 미만이면 배율 0.5~2.0(0.05 간격)을 바꿔 가며 다시 찾고, 0.8 이상이면 받아들인다.
#       오류 조각마다 가장 가까운 정상 조각까지의 거리를 적는다.
import collections
import glob
import json
import os
import sys
import time
import unicodedata

import cv2
import numpy as np
import openpyxl

N = lambda s: unicodedata.normalize("NFC", s)
TOL, MINGAP, MINSEG, F = 12, 30, 80, 4


def find_root():
    for r in glob.glob(os.path.expanduser("~/Library/CloudStorage/GoogleDrive-*/My Drive")):
        for name in os.listdir(r):
            if "캡디" in N(name) and "웹툰" in N(name):
                return os.path.join(r, name)


def resolve(base, rel):
    cur = base
    for part in N(rel).split("/"):
        m = [d for d in os.listdir(cur) if N(d) == part]
        if not m:
            return None
        cur = os.path.join(cur, m[0])
    return cur


def load_gray(p):
    return cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def pieces(gray):
    H = gray.shape[0]
    blank = np.zeros(H, dtype=bool)
    for y in range(0, H, 8192):
        a = gray[y : y + 8192]
        blank[y : y + a.shape[0]] = (a.max(axis=1).astype(np.int16) - a.min(axis=1)) <= TOL
    segs, y = [], 0
    while y < H:
        if blank[y]:
            y += 1
            continue
        s = y
        while y < H:
            if not blank[y]:
                y += 1
                continue
            e = y
            while e < H and blank[e]:
                e += 1
            if e - y >= MINGAP or e >= H:
                break
            y = e
        if y - s >= MINSEG:
            segs.append((s, y))
        while y < H and blank[y]:
            y += 1
    return segs


def locate(ep, ep_small, tpl):
    th, tw = tpl.shape
    if tw > ep.shape[1] or th > ep.shape[0]:
        return None
    ts = cv2.resize(tpl, (max(1, tw // F), max(1, th // F)), interpolation=cv2.INTER_AREA)
    res = cv2.matchTemplate(ep_small, ts, cv2.TM_CCOEFF_NORMED)
    _, coarse, _, loc = cv2.minMaxLoc(res)
    x0, y0 = loc[0] * F, loc[1] * F
    # 원본 크기로 주변 ±8px를 다시 맞춘다
    ya, yb = max(0, y0 - 8), min(ep.shape[0], y0 + th + 8)
    xa, xb = max(0, x0 - 8), min(ep.shape[1], x0 + tw + 8)
    win = ep[ya:yb, xa:xb]
    if win.shape[0] < th or win.shape[1] < tw:
        return {"y0": int(y0), "y1": int(y0 + th), "score": round(float(coarse), 3), "fine": None}
    r2 = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, fine, _, l2 = cv2.minMaxLoc(r2)
    y = ya + l2[1]
    return {"y0": int(y), "y1": int(y + th), "score": round(float(coarse), 3), "fine": round(float(fine), 3)}


def piece_range(segs, y0, y1):
    idx = [i for i, (s, e) in enumerate(segs) if min(e, y1) - max(s, y0) > 10]
    return (idx[0], idx[-1]) if idx else None


def locate_scaled(ep_small, tpl):
    best = None
    for s in np.arange(0.5, 2.01, 0.05):
        tw, th = int(tpl.shape[1] * s / F), int(tpl.shape[0] * s / F)
        if tw < 8 or th < 8 or tw > ep_small.shape[1] or th > ep_small.shape[0]:
            continue
        ts = cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA)
        _, v, _, loc = cv2.minMaxLoc(cv2.matchTemplate(ep_small, ts, cv2.TM_CCOEFF_NORMED))
        if best is None or v > best[0]:
            best = (v, loc[1] * F, th * F, round(float(s), 2))
    if best and best[0] >= 0.8:
        return {"y0": int(best[1]), "y1": int(best[1] + best[2]), "score": round(float(best[0]), 3), "scale": best[3]}
    return None


def locate_parts(ep, ep_small, tpl):
    """컷 파일을 조각으로 나눠 조각마다 위치를 찾는다. (찾은 것, 못 찾은 수)"""
    segs = pieces(tpl) or [(0, tpl.shape[0])]
    found, miss = [], 0
    for s, e in segs:
        part = tpl[s:e]
        r = locate(ep, ep_small, part)
        if r and (r["fine"] or 0) >= 0.9:
            found.append({"y0": r["y0"], "y1": r["y1"], "score": r["fine"], "scale": 1.0})
            continue
        r2 = locate_scaled(ep_small, part)
        if r2:
            found.append(r2)
        else:
            miss += 1
    return found, miss


def main(out_path):
    root = find_root()
    data = resolve(root, "webtoon_data")
    xlsx = [os.path.join(root, f) for f in os.listdir(root) if N(f) == "오류사례_목록.xlsx"][0]
    # read_only로 연다. 2026-11-18 21:32에 고쳐진 파일은 기본 방식으로 열면 서식 번호 오류가 났다.
    ws = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)["목록"]
    all_rows = list(ws.iter_rows(values_only=True))
    hdr = list(all_rows[0])
    ix = {h: i for i, h in enumerate(hdr)}
    g = lambda r, k: str(r[ix[k]] if r[ix[k]] is not None else "").strip()
    pairs = collections.Counter()
    for r in all_rows[1:]:
        if not any(r) or g(r, "작품").startswith("(예시)"):
            continue
        e, n = N(g(r, "오류 컷 경로")), N(g(r, "비교 대상"))
        if e and n:
            pairs[(e, n)] += 1
    print("쌍 수:", len(pairs), flush=True)
    with open(out_path, "w") as out:
        for (e, n), cnt in sorted(pairs.items()):
            t0 = time.time()
            rec = {"error_cut": e, "normal_cut": n, "rows": cnt}
            same = os.path.dirname(e) == os.path.dirname(n)
            rec["same_episode"] = same
            pe, pn = resolve(data, e), resolve(data, n)
            pep = resolve(data, os.path.dirname(e) + "/episode.png")
            if not (pe and pn and pep):
                rec["status"] = "파일 없음"
            elif not same:
                rec["status"] = "정상 컷이 다른 회차"
            else:
                ep = load_gray(pep)
                H, W = ep.shape
                small = cv2.resize(ep, (W // F, H // F), interpolation=cv2.INTER_AREA)
                segs = pieces(ep)
                fe, me = locate_parts(ep, small, load_gray(pe))
                fn, mn = locate_parts(ep, small, load_gray(pn))
                rec.update({"W": W, "H": H, "pieces": len(segs), "error_found": fe, "error_missed": me,
                            "normal_found": fn, "normal_missed": mn, "nearest": []})
                for a in fe:
                    best = None
                    for b in fn:
                        lo, hi = (b, a) if b["y0"] <= a["y0"] else (a, b)
                        gap = max(0, hi["y0"] - lo["y1"])
                        if best is None or gap < best[0]:
                            best = (gap, lo, hi, b["y0"] <= a["y0"])
                    if best is None:
                        continue
                    gap, lo, hi, nfirst = best
                    span = max(lo["y1"], hi["y1"]) - lo["y0"]
                    item = {"error_y0": a["y0"], "gap_px": gap, "span_px": span,
                            "span_tokens": int(W * span / 1024), "normal_first": nfirst}
                    pa, pb = piece_range(segs, lo["y0"], lo["y1"]), piece_range(segs, hi["y0"], hi["y1"])
                    if pa and pb:
                        item["gap_pieces"] = max(0, pb[0] - pa[1] - 1)
                        item["span_pieces"] = pb[1] - pa[0] + 1
                    rec["nearest"].append(item)
                rec["status"] = "ok" if rec["nearest"] else "위치 못 찾음"
                del ep, small
            rec["sec"] = round(time.time() - t0)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(rec["status"], e, "오류 조각", len(rec.get("error_found", [])), "못 찾음", rec.get("error_missed"),
                  "| 정상 조각", len(rec.get("normal_found", [])), "못 찾음", rec.get("normal_missed"), rec["sec"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
