"""task_28 S6 후속(정상 쌍 box): 정상 175쌍에 그릴 box 위치를 s6_roi_labels.json과 같은 형식으로 만든다(2026-12-06).
목적: S6A(S7 crop + 정답 자리 파란 box)에서 오류 쌍 「있음」·근거 맞음이 늘었는데, 정상 쌍에도 box를 그리면 오탐이 얼마나 느는지 잰다.
위치 정하는 법(결과 보기 전에 정함):
- 틀(template): 팀원이 S6에 표시한 오류 40쌍의 ROI를 그림마다 「S2 인물 box 안 상대 좌표」로 바꾼다
  (rx0 = (x0 − 인물 box x0) / 인물 box 가로 …, 인물 box 밖이면 0 미만·1 초과 그대로).
- 정상 쌍마다 틀 하나를 sha256("<fold>|<id>")의 정수 % 40 번째로 고르고(틀 순서는 라벨 파일 순서),
  그 틀의 첫 그림(기준 컷) 상대 좌표를 두 그림 모두의 인물 box에 얹는다(두 그림이 인물 기준 같은 자리를 가리키게).
  틀의 두 그림 좌표를 따로 쓰면 오류 쌍의 자세 차이가 섞여 두 box가 서로 다른 곳(얼굴↔가슴)을 가리켜서 바꿈(2026-12-06, 결과 보기 전).
- 그림 밖은 잘라 내고, 잘라 낸 뒤 가로·세로가 4px보다 작으면 틀 가운데를 기준으로 4px로 넓힌다.
이유: 무작위 위치는 배경·빈 곳에 떨어질 수 있다. 실제 오류 자리의 인물 기준 분포를 쓰면 가슴·머리·손처럼 소품이 있을 만한 자리에 간다(추론).
쓰는 법: python make_s6_normal_boxes.py [fold3_v3] [--out s6n_box_labels.json]
"""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTS = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs")
MIN_PX = 4


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fold3_v3", nargs="?", default=str(OUTS / "fold3_v3"))
    ap.add_argument("--out", default=str(HERE / "s6n_box_labels.json"))
    a = ap.parse_args()
    O = Path(a.fold3_v3)
    folds = ["C", "A", "B"]
    meta = {(F, m["id"]): m for F in folds for m in jl(O / f"eval_{F}/t44.metadata.jsonl")}
    gone = set(json.loads((HERE / "drop_ambiguous.json").read_text())["drop"]) | set(json.loads((HERE / "review_drop.json").read_text())["drop"])
    src = json.loads((HERE / "s6_roi_labels.json").read_text())

    templates = []
    for L in src["labels"]:
        m = meta[(L["fold"], L["id"])]
        rel = []
        for k in range(2):
            bx = m["geometry"][k]["box_rendered_xyxy"]
            bw, bh = bx[2] - bx[0], bx[3] - bx[1]
            r = L["roi"][k]
            rel.append([(r[0] - bx[0]) / bw, (r[1] - bx[1]) / bh, (r[2] - bx[0]) / bw, (r[3] - bx[1]) / bh])
        templates.append({"fold": L["fold"], "id": L["id"], "rel": rel})
    assert len(templates) == 40

    labels = []
    for F in folds:
        for m in jl(O / f"eval_{F}/t44.metadata.jsonl"):
            if m["group"] != "nodiff" or m["id"] in gone:
                continue
            j = int(hashlib.sha256(f"{F}|{m['id']}".encode()).hexdigest(), 16) % len(templates)
            T = templates[j]
            roi = []
            for k in range(2):
                g = m["geometry"][k]
                W, H = g["rendered_size"]
                bx = g["box_rendered_xyxy"]
                bw, bh = bx[2] - bx[0], bx[3] - bx[1]
                rx0, ry0, rx1, ry1 = T["rel"][0]
                x0, y0, x1, y1 = bx[0] + rx0 * bw, bx[1] + ry0 * bh, bx[0] + rx1 * bw, bx[1] + ry1 * bh
                x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
                for lo, hi, lim, i in ((x0, x1, W, 0), (y0, y1, H, 1)):
                    if hi - lo < MIN_PX:
                        c = (lo + hi) / 2
                        lo = max(0, min(lim - MIN_PX, c - MIN_PX / 2))
                        hi = lo + MIN_PX
                    if i == 0:
                        x0, x1 = lo, hi
                    else:
                        y0, y1 = lo, hi
                roi.append([round(x0), round(y0), round(x1), round(y1)])
            labels.append({"fold": F, "id": m["id"], "roi": roi, "cannot": False, "confirmed": True,
                           "template": f"{T['fold']}|{T['id']}"})
    assert len(labels) == 175, len(labels)
    out = {"task": "task_28 S6 후속 정상 쌍 box", "made": "2026-12-06", "coord": src["coord"],
           "method": "s6_roi_labels.json 40쌍 중 sha256(fold|id)%40번째 틀의 기준 컷 ROI 인물 box 상대 좌표를 정상 쌍 두 그림의 인물 box에 똑같이 얹음",
           "template_labels_sha256": sha(HERE / "s6_roi_labels.json"), "min_px": MIN_PX,
           "template_use": {f"{t['fold']}|{t['id']}": sum(L["template"] == f"{t['fold']}|{t['id']}" for L in labels) for t in templates},
           "labels": labels}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    longs = sorted(min(max(r[2] - r[0], r[3] - r[1]) for r in L["roi"]) for L in labels)
    bins = {"<32": sum(x < 32 for x in longs), "32-96": sum(32 <= x < 96 for x in longs), ">=96": sum(x >= 96 for x in longs)}
    print(json.dumps({"n": len(labels), "templates_used": sum(v > 0 for v in out["template_use"].values()),
                      "max_use": max(out["template_use"].values()), "size_bins": bins}, ensure_ascii=False))


if __name__ == "__main__":
    main()
