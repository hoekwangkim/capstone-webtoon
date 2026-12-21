"""stage 7-4 시범 합성 납품물 자동 점검. 계획: docs/work/plans/task_22_stage7_4_pose_synth_plan.md (검수 1·2번의 기계 확인 부분)

납품 폴더 구조
  <root>/기록.csv                 쌍마다 한 줄(열 이름은 RECORD_COLUMNS)
  <root>/<쌍ID>/reference.png     기준 컷 A
  <root>/<쌍ID>/normal.png        검사 컷 B 원본(편집본과 같은 프로그램·경로로 다시 저장)
  <root>/<쌍ID>/error.png         검사 컷 B′(B에서 변경 하나)

자동 점검(실패 = 다시 만들기, 주의 = 사람이 확인)
  파일      세 그림이 있고 normal·error 크기가 같음                       실패
  변경 있음  normal과 error가 pixel 하나 이상 다름                        실패
  변경 하나  바뀐 pixel이 모두 기록의 변경 box(+2px) 안                   실패
  저장 방식  normal·error의 PNG 색 형식·ICC·dpi 같음                      주의
  보임      모델 입력 크기(80만 pixel)로 줄였을 때 변경 영역 짧은 변 ≥ 8px  주의
  기록      종류(좌우/생성소멸)·작업 시간(분)·포즈 차이 칸이 채워짐        실패
사람 검수(흔적이 눈에 띄지 않음, 정상 동작으로 설명 안 됨, 포즈가 다름)는 이 스크립트가 하지 않습니다.
사용: python check_74_pairs.py <납품 root> [결과 폴더]
"""
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
MAX_PIXELS = 800000  # build_sft_inputs.MAX_PIXELS와 같음
RECORD_COLUMNS = ["쌍ID", "작품", "회차", "인물", "종류", "부위", "바꾼 것", "변경 box", "포즈 차이", "작업 시간(분)", "제작자", "메모"]
KINDS = {"좌우", "생성소멸"}


def png_signature(im):
    return {"mode": im.mode, "icc": bool(im.info.get("icc_profile")), "dpi": tuple(round(v) for v in im.info.get("dpi", ())) or None}


def parse_box(s):
    v = [int(float(x)) for x in s.replace("(", " ").replace(")", " ").replace("~", ",").replace(" ", ",").split(",") if x.strip()]
    if len(v) != 4:
        raise ValueError(f"변경 box는 x1,y1,x2,y2 네 숫자여야 합니다: {s!r}")
    return v


def check(root, rec):
    pid = rec["쌍ID"].strip()
    d = root / pid
    fails, warns, info = [], [], {}
    if rec.get("종류", "").strip() not in KINDS:
        fails.append(f"종류 칸이 좌우/생성소멸이 아님: {rec.get('종류')!r}")
    try:
        info["minutes"] = float(rec.get("작업 시간(분)", ""))
    except ValueError:
        if not rec.get("제작자", "").startswith("assistant"):  # assistant 제작분은 시간 기준을 쓰지 않음(계획서 변경 2026-12-01)
            fails.append("작업 시간(분) 칸이 숫자가 아님")
    if not rec.get("포즈 차이", "").strip():
        fails.append("포즈 차이 칸이 비어 있음")
    paths = {k: d / f"{k}.png" for k in ("reference", "normal", "error")}
    missing = [k for k, p in paths.items() if not p.exists()]
    if missing:
        return {"쌍ID": pid, "fails": fails + [f"파일 없음: {', '.join(missing)}"], "warns": [], "info": info}
    with Image.open(paths["normal"]) as a, Image.open(paths["error"]) as b:
        sig_n, sig_e = png_signature(a), png_signature(b)
        if a.size != b.size:
            return {"쌍ID": pid, "fails": fails + [f"크기 다름: normal {a.size} / error {b.size}"], "warns": [], "info": info}
        N, E = np.asarray(a.convert("RGB")), np.asarray(b.convert("RGB"))
        w, h = a.size
    if sig_n != sig_e:
        warns.append(f"저장 방식 다름: normal {sig_n} / error {sig_e}")
    diff = (N != E).any(2)
    n_changed = int(diff.sum())
    info["changed_pixels"] = n_changed
    if n_changed == 0:
        fails.append("normal과 error가 같음")
    else:
        ys, xs = np.where(diff)
        cb = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        info["change_bbox"] = cb
        try:
            box = parse_box(rec.get("변경 box", ""))
            x1, y1, x2, y2 = box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2
            outside = int((diff & ~((np.arange(w)[None, :] >= x1) & (np.arange(w)[None, :] <= x2) &
                                     (np.arange(h)[:, None] >= y1) & (np.arange(h)[:, None] <= y2))).sum())
            info["outside_pixels"] = outside
            if outside:
                fails.append(f"기록 box 밖 변경 {outside}px (실제 변경 범위 {cb})")
        except ValueError as e:
            fails.append(str(e))
        scale = min(1.0, math.sqrt(MAX_PIXELS / (w * h)))
        short = min(cb[2] - cb[0] + 1, cb[3] - cb[1] + 1) * scale
        info["short_side_at_input"] = round(short, 1)
        if short < 8:
            warns.append(f"모델 입력 크기에서 변경 영역 짧은 변 {short:.1f}px (8px 미만)")
    return {"쌍ID": pid, "fails": fails, "warns": warns, "info": info}


def main(root, out=None):
    root = Path(root)
    with open(root / "기록.csv", newline="", encoding="utf-8-sig") as f:
        recs = list(csv.DictReader(f))
    lack = [c for c in RECORD_COLUMNS if c not in (recs[0].keys() if recs else [])]
    if lack:
        raise SystemExit(f"기록.csv에 없는 열: {lack}")
    res = [check(root, r) for r in recs if r["쌍ID"].strip()]
    listed = {r["쌍ID"] for r in res}
    extra = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in listed)
    lines = ["| 쌍ID | 자동 점검 | 실패 | 주의 | 바뀐 pixel | 입력 크기 짧은 변 | 작업 시간(분) |", "|---|---|---|---|---:|---:|---:|"]
    for r in res:
        i = r["info"]
        lines.append(f"| {r['쌍ID']} | {'실패' if r['fails'] else '통과'} | {'; '.join(r['fails'])} | {'; '.join(r['warns'])} | "
                     f"{i.get('changed_pixels', '')} | {i.get('short_side_at_input', '')} | {i.get('minutes', '')} |")
    mins = sorted(r["info"]["minutes"] for r in res if "minutes" in r["info"])
    med = (mins[len(mins) // 2] if len(mins) % 2 else (mins[len(mins) // 2 - 1] + mins[len(mins) // 2]) / 2) if mins else None
    lines += ["", f"자동 점검 통과 {sum(not r['fails'] for r in res)}/{len(res)}, 작업 시간 중앙값 {med}분",
              f"기록에 없는 폴더: {extra or '없음'}", "사람 검수(흔적·정상 동작·포즈 차이)는 따로 합니다."]
    print("\n".join(lines))
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "check_table.md").write_text("\n".join(lines) + "\n")
        (out / "check_results.json").write_text(json.dumps({"results": res, "median_minutes": med, "extra_dirs": extra}, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
