"""task_28 S6(정답 위치 상한) 2단계: 사람이 그린 ROI(s6_roi_labels.json)로 오류 40쌍 평가 bundle을 만든다(2026-12-05).
계획: `docs/work/plans/task_28_판정개선_plan.md` S6. 입력 방식은 2026-12-05 담당자 「둘 다 돌려」로 A·B 둘 다 만든다.

두 방식(--mode)
- mark(A): S7 그림(인물 box + 여백 25%, S2와 같은 화소 수, 빨간 테두리)을 그대로 쓰고, 양쪽 그림의 ROI 자리에 파란 테두리를 그린다.
  S7과 다른 것은 파란 테두리 하나뿐이다. 질문은 바꾸지 않아 파란 테두리를 설명하지 않는다(모델이 무시하면 S7과 같게 나온다).
- roi(B): S2가 보던 view(원본 해상도)에서 ROI + 변마다 여백 25%를 자른다. 너무 작으면 인물 box의 가로·세로 절반이 될 때까지
  ROI 가운데를 기준으로 넓힌다(view 밖으로 안 나감). 그다음 S7처럼 그 그림의 S2 화소 수에 맞춰 늘리거나 줄이고,
  빨간 테두리는 「인물 box ∩ 자른 범위」에 그린다(자른 범위가 인물 box 안이면 그림 테두리 전체가 빨간 선이 된다).
  view 찾기는 build_s7_crop_bundle.view_of를 그대로 쓴다(원본이 바뀐 5장은 S2 렌더 그림에서 자름, 같은 한계).
공통
- 쌍: s6_roi_sample.json 40쌍(오류 쌍만). fold별 순서는 fold3_v3 순서. 질문 파일은 fold3_v3 v4_nosheet/t44.inference.jsonl에서
  그 40쌍 줄만 바이트 그대로 옮긴다(질문 글은 쌍마다 같아 prompt hash = S2 정본).
- ROI 좌표는 S2 렌더 그림 px. view 좌표로 옮길 때는 view 크기 / S2 렌더 크기를 곱한다.
- 정답(assistant_target)은 metadata에 옮기기만 하고, 자르는 데에는 ROI(사람 표시)만 쓴다.
- folds.json(fold별 id)을 함께 써서 score_fold3.py가 이 폴더를 data로 읽게 한다.
검사: 40쌍·80장, 질문 줄 바이트 같음, mark는 S2 인물 box를 같은 식으로 옮기면 S7 빨간 box와 맞는지(좌표 변환 확인)·파란 테두리 위치,
roi는 view_vs_s2_mad, run_fold_eval.load_bundle로 전부 읽히고 prompt hash = S2 정본.
쓰는 법: python build_s6_roi_bundle.py <fold3_v3> <새 폴더> --mode mark|roi [--s7 <S7 matched bundle>]
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_s7_crop_bundle as s7b  # noqa: E402
from build_s7_crop_bundle import RED, OUTLINE, MARGIN, VIEW_MAD, crop_window, jl, wj, sha, pixel_hash, view_mad  # noqa: E402

BLUE = (0, 110, 255)
MIN_BOX_FRAC = 0.5  # roi: 자른 범위의 가로·세로 최소 = 인물 box의 절반
S7_DEFAULT = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/fold3_v3_s7crop_matched")


def color_box(im, rgb):
    a = np.asarray(im.convert("RGB"))
    m = (a[:, :, 0] == rgb[0]) & (a[:, :, 1] == rgb[1]) & (a[:, :, 2] == rgb[2])
    rows, cols = np.where(m.sum(1) >= 8)[0], np.where(m.sum(0) >= 8)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]


def view_size(g7):
    if g7.get("fallback"):
        return g7["s2_rendered_size"]
    v = g7["view_xyxy"]
    return [v[2] - v[0], v[3] - v[1]]


def to_view(r, vw, vh, s2w, s2h):
    return [r[0] * vw / s2w, r[1] * vh / s2h, r[2] * vw / s2w, r[3] * vh / s2h]


def widen(win, need_w, need_h, vw, vh, center):
    """win을 center 기준으로 need_w·need_h 이상이 되게 넓히고 view 안으로 민다."""
    l, t, r, b = win
    cx, cy = center
    if r - l < need_w:
        w = min(vw, math.ceil(need_w))
        l = max(0, min(vw - w, math.floor(cx - w / 2)))
        r = l + w
    if b - t < need_h:
        h = min(vh, math.ceil(need_h))
        t = max(0, min(vh - h, math.floor(cy - h / 2)))
        b = t + h
    return [l, t, r, b]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fold3_v3")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=["mark", "roi"], required=True)
    ap.add_argument("--s7", default=str(S7_DEFAULT))
    ap.add_argument("--labels", default=str(HERE / "s6_roi_labels.json"))
    ap.add_argument("--group", choices=["error", "nodiff"], default="error",
                    help="nodiff: 정상 쌍 box 실험(2026-12-06, make_s6_normal_boxes.py 라벨, mark만)")
    a = ap.parse_args()
    if a.group == "nodiff" and a.mode != "mark":
        raise SystemExit("정상 쌍은 mark 방식만 만듭니다")
    O, out, S7 = Path(a.fold3_v3), Path(a.out), Path(a.s7)
    if out.exists():
        raise FileExistsError(out)
    v3m = json.loads((s7b.V3_PKG / "manifest.json").read_text())
    prompt_sha, folds = v3m["prompt_sha256"], v3m["folds"]
    labels = json.loads(Path(a.labels).read_text())
    sample = json.loads((HERE / "s6_roi_sample.json").read_text())
    lab = {(x["fold"], x["id"]): x for x in labels["labels"]}
    if a.group == "error":
        assert set(lab) == {(x["fold"], x["id"]) for x in sample["ids"]} and len(lab) == sample["n_pick"] == 40
    N = len(lab)
    assert len(labels["labels"]) == N
    assert all(x["confirmed"] and not x["cannot"] and len(x["roi"]) == 2 for x in lab.values())
    if a.mode == "roi":
        sel = {e["episode"]: e for e in json.loads(s7b.HK_SEL.read_text())["episodes"]}
        hk_sel_y0 = {}
        for ep, e in sel.items():
            hk_sel_y0[(f"hk_{ep}_nod", 0)] = e["nodiff"]["prev"]["y0"]
            hk_sel_y0[(f"hk_{ep}_nod", 1)] = e["nodiff"]["query"]["y0"]
        train_meta = {r["id"]: r for r in jl(O / "train_bundle/base/examples.metadata.jsonl")}
        s7b.T44_SIDES.update({"t44_" + r["id"].replace("|", "_"): r["sides"] for r in jl(s7b.T44_META)})
    else:
        s7meta = {(F, r["id"]): r for F in folds for r in jl(S7 / f"eval_{F}/t44.metadata.jsonl")}
    stats, fold_ids, n_eval = [], {}, {}
    for F in folds:
        src_ev, ev = O / f"eval_{F}", out / f"eval_{F}"
        (ev / "images").mkdir(parents=True)
        (ev / "v4_nosheet").mkdir()
        meta = jl(src_ev / "t44.metadata.jsonl")
        keep = [m["id"] for m in meta if (F, m["id"]) in lab]
        lines = [x for x in (src_ev / "v4_nosheet/t44.inference.jsonl").read_text(encoding="utf-8").splitlines(keepends=True) if x.strip()]
        kept_lines = [x for x in lines if json.loads(x)["id"] in set(keep)]
        assert [json.loads(x)["id"] for x in kept_lines] == keep
        (ev / "v4_nosheet/t44.inference.jsonl").write_text("".join(kept_lines), encoding="utf-8")
        em = []
        for m in meta:
            if m["id"] not in keep:
                continue
            assert m["group"] == a.group
            L = lab[(F, m["id"])]
            geo, phash, raw = [], [], []
            for k, (name, g) in enumerate(zip(m["images"], m["geometry"])):
                s2w, s2h = g["rendered_size"]
                roi2 = L["roi"][k]
                if a.mode == "mark":
                    g7 = s7meta[(F, m["id"])]["geometry"][k]
                    vw, vh = view_size(g7)
                    l, t = g7["window_in_view"][:2]
                    sx, sy = g7["crop_scale"]
                    T = lambda r: [(r[0] * vw / s2w - l) * sx, (r[1] * vh / s2h - t) * sy, (r[2] * vw / s2w - l) * sx, (r[3] * vh / s2h - t) * sy]
                    # 좌표 변환 확인: S2 인물 box를 같은 식으로 옮기면 S7에 그린 빨간 box와 맞아야 한다
                    pb, drawn = T(g["box_rendered_xyxy"]), g7["box_drawn_xyxy"]
                    zoom = (drawn[2] - drawn[0]) / (g["box_rendered_xyxy"][2] - g["box_rendered_xyxy"][0])
                    tol = max(3.0, 2.0 * zoom + 2)
                    err = max(abs(x - y) for x, y in zip(pb, drawn))
                    assert err <= tol, (m["id"], k, pb, drawn, err)
                    with Image.open(S7 / f"eval_{F}" / name) as im:
                        im = im.convert("RGB")
                    rr = T(roi2)
                    rr = [max(0, rr[0]), max(0, rr[1]), min(im.width - 1, rr[2]), min(im.height - 1, rr[3])]
                    ImageDraw.Draw(im).rectangle(rr, outline=BLUE, width=OUTLINE)
                    info = {"from_s7": f"eval_{F}/{name}", "s7_pixel_sha256": s7meta[(F, m["id"])]["rendered_pixel_sha256"][k],
                            "roi_drawn_xyxy": rr, "s2_box_transform_err_px": round(err, 2), "rendered_size": [im.width, im.height],
                            "box_rendered_xyxy": g7["box_rendered_xyxy"]}
                    exp_color, exp_box = BLUE, rr
                    roi_zoom = (rr[2] - rr[0]) / (roi2[2] - roi2[0])
                else:
                    view, box_v, desc = s7b.view_of(m, k, g, F, O, hk_sel_y0, train_meta)
                    with Image.open(src_ev / name) as r2:
                        cmad = view_mad(view, r2.convert("RGB"))
                    assert cmad <= VIEW_MAD, (m["id"], k, cmad)
                    vw, vh = view.size
                    rv = to_view(roi2, vw, vh, s2w, s2h)
                    rv = [max(0, rv[0]), max(0, rv[1]), min(vw, rv[2]), min(vh, rv[3])]
                    win = crop_window(view.size, rv, MARGIN)
                    bw, bh = box_v[2] - box_v[0], box_v[3] - box_v[1]
                    win = widen(win, MIN_BOX_FRAC * bw, MIN_BOX_FRAC * bh, vw, vh, ((rv[0] + rv[2]) / 2, (rv[1] + rv[3]) / 2))
                    l, t, r_, b = win
                    assert 0 <= l <= rv[0] and 0 <= t <= rv[1] and rv[2] <= r_ <= vw and rv[3] <= b <= vh, (m["id"], k, win, rv)
                    piece = view.crop(tuple(win))
                    scale = math.sqrt(s2w * s2h / (piece.width * piece.height))
                    if abs(scale - 1) > 1e-9:
                        piece = piece.resize((max(1, round(piece.width * scale)), max(1, round(piece.height * scale))), Image.Resampling.LANCZOS)
                    sx, sy = piece.width / (r_ - l), piece.height / (b - t)
                    ib = [max(l, box_v[0]), max(t, box_v[1]), min(r_, box_v[2]), min(b, box_v[3])]
                    assert ib[0] < ib[2] and ib[1] < ib[3], (m["id"], k, "인물 box와 안 겹침")
                    red = [(ib[0] - l) * sx, (ib[1] - t) * sy, min(piece.width - 1, (ib[2] - l) * sx), min(piece.height - 1, (ib[3] - t) * sy)]
                    ImageDraw.Draw(piece).rectangle(red, outline=RED, width=OUTLINE)
                    im = piece
                    rr = [(rv[0] - l) * sx, (rv[1] - t) * sy, (rv[2] - l) * sx, (rv[3] - t) * sy]
                    info = {**desc, "view_vs_s2_mad": round(cmad, 3), "box_in_view_xyxy": box_v, "roi_in_view_xyxy": [round(v, 2) for v in rv],
                            "window_in_view": win, "window_vs_box": [round((r_ - l) / bw, 3), round((b - t) / bh, 3)],
                            "crop_scale": [sx, sy], "rendered_size": [im.width, im.height], "roi_in_rendered_xyxy": rr,
                            "red_drawn_xyxy": red, "red_is_whole_border": ib == [l, t, r_, b]}
                    exp_color, exp_box = RED, red
                    roi_zoom = (rr[2] - rr[0]) / (roi2[2] - roi2[0])
                im.save(ev / name)
                with Image.open(ev / name) as chk:
                    chk = chk.convert("RGB")
                    found = color_box(chk, exp_color)
                    phash.append(pixel_hash(chk))
                    raw.append(hashlib.sha256(chk.tobytes()).hexdigest())
                ex = [math.floor(exp_box[0]), math.floor(exp_box[1]), math.floor(exp_box[2]) + 1, math.floor(exp_box[3]) + 1]
                if a.mode == "mark":
                    # 파란 선은 빨간 선 위에 겹칠 수 있어 바깥 둘레만 확인
                    assert found is not None and max(abs(x - y) for x, y in zip(found, ex)) <= 3, (m["id"], k, found, ex)
                else:
                    assert found is not None and max(abs(x - y) for x, y in zip(found, ex)) <= 3, (m["id"], k, found, ex)
                px_ratio = im.width * im.height / (s2w * s2h)
                geo.append({**info, "s2_rendered_size": [s2w, s2h], "roi_s2_xyxy": roi2, "roi_zoom_vs_s2": round(roi_zoom, 3), "px_ratio": round(px_ratio, 4)})
                stats.append({"fold": F, "id": m["id"], "k": k, "종류": m["assistant_target"]["종류"], "src": m["src"],
                              "roi_long_s2": max(roi2[2] - roi2[0], roi2[3] - roi2[1]), "roi_zoom_vs_s2": roi_zoom, "px_ratio": px_ratio,
                              **({"window_vs_box": info["window_vs_box"], "red_is_whole_border": info["red_is_whole_border"]} if a.mode == "roi" else
                                 {"s2_box_transform_err_px": info["s2_box_transform_err_px"]})})
            em.append({**{k_: m[k_] for k_ in ("id", "group", "work", "real", "src", "images", "assistant_target")},
                       "rendered_pixel_sha256": phash, "rendered_raw_sha256": raw, "geometry": geo,
                       "s2_rendered_pixel_sha256": m["rendered_pixel_sha256"], "s6_roi_s2": L["roi"]})
        wj(ev / "t44.metadata.jsonl", em)
        fold_ids[F] = {"ids": keep}
        n_eval[F] = len(keep)
        files = sorted(p for p in ev.rglob("*") if p.is_file() and p.name != "checksums.json")
        (ev / "checksums.json").write_text(json.dumps({p.relative_to(ev).as_posix(): sha(p) for p in files}, indent=1))
    assert sum(n_eval.values()) == N and len(stats) == 2 * N
    (out / "folds.json").write_text(json.dumps(fold_ids, ensure_ascii=False, indent=1))

    sys.path.insert(0, str(s7b.V3_PKG))
    import run_fold_eval as rfe
    for F in folds:
        rows, missing = rfe.load_bundle(out / f"eval_{F}")
        assert not missing and len(rows) == n_eval[F], F
        assert rfe.prompt_hash(rows) == prompt_sha, F

    z = [s["roi_zoom_vs_s2"] for s in stats]
    summary = {"n_images": len(stats), "roi_zoom_vs_s2_median": round(statistics.median(z), 3),
               "roi_zoom_vs_s2_min_max": [round(min(z), 3), round(max(z), 3)],
               "px_ratio_min_max": [round(min(s["px_ratio"] for s in stats), 4), round(max(s["px_ratio"] for s in stats), 4)]}
    if a.mode == "roi":
        summary["red_is_whole_border"] = sum(s["red_is_whole_border"] for s in stats)
        summary["window_vs_box_median"] = [round(statistics.median(s["window_vs_box"][i] for s in stats), 3) for i in (0, 1)]
    else:
        summary["s2_box_transform_err_px_max"] = max(s["s2_box_transform_err_px"] for s in stats)
    manifest = {"dataset_version": f"fold3_v3_s6_{a.mode}" + ("_nodiff" if a.group == "nodiff" else ""), "base": str(O), "mode": a.mode,
                "group": a.group, "labels": a.labels, "labels_sha256": sha(a.labels),
                "sample_sha256": sha(HERE / "s6_roi_sample.json") if a.group == "error" else None, "s7_bundle": str(S7) if a.mode == "mark" else None,
                "s7_manifest_sha256": sha(S7 / "s7_crop_manifest.json") if a.mode == "mark" else None,
                "margin_per_side": MARGIN, "min_box_frac": MIN_BOX_FRAC if a.mode == "roi" else None,
                "outline": {"red": RED, "blue": BLUE if a.mode == "mark" else None, "width": OUTLINE}, "resample": "LANCZOS",
                "prompt_sha256": prompt_sha, "inference_lines_copied_bytewise": True, "n_pairs": N, "n_eval": n_eval, "folds": folds,
                "eval_checksums_sha256": {F: sha(out / f"eval_{F}/checksums.json") for F in folds},
                "builder_sha256": sha(Path(__file__)), "s7_builder_sha256": sha(HERE / "build_s7_crop_bundle.py"), "summary": summary}
    (out / "s6_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "s6_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("summary",)}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
