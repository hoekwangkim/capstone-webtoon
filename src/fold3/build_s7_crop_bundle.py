"""task_28 S7(정답을 쓰지 않는 인물 box crop 286쌍 zero-shot)용 평가 bundle을 fold3_v3에서 만든다(2026-12-05).
계획: `docs/work/plans/task_28_판정개선_plan.md` S7 「S2와 crop만 다름」.

무엇이 S2와 같고 무엇이 다른가
- 같음: 쌍·id·fold, 질문(v4_nosheet/t44.inference.jsonl을 바이트 그대로 복사 → 정본 prompt hash 그대로), 그림 파일 이름,
  빨간 테두리 색(255,40,30)·두께(4px, 줄인/늘린 뒤 그림), 인물 box(정답이 아니라 S2 입력에 이미 그린 그 box).
- 다름: 그림마다 S2가 보던 view(원본에서 잘라 80만 화소 이하로 줄인 그림)에서 인물 box + 변마다 여백 25%만 잘라 다시 그린다.
  잘라 내는 규칙은 task22/input_crop.py의 crop_window를 그대로 쓴다(view 밖으로 나가지 않음).
- 크기(--mode):
  matched(기본): 잘라 낸 조각을 그 그림의 S2 화소 수(가로×세로)에 맞춰 늘리거나 줄인다. 그림마다 visual token 수가 S2와 거의 같고
    인물만 커진다. 계획서 S7 해석의 「확대 효과」를 보려면 늘려야 하고, token 수까지 바뀌면 원인이 하나 더 섞이므로 이렇게 정했다(Claude, 사용자 검토 전).
  policy: task22 input_crop.POLICY 그대로(늘리지 않음, 80만 화소를 넘을 때만 줄임). task_22 stage 3에서 써 본 방식. 작은 인물은 그대로 작고 token 수가 줄어든다.
- 원본 view를 찾는 법:
  train422: 원본 = webtoon_data/<source>, view = source.crop(view_xyxy), box = box_in_view_xyxy.
  44교시: view = 원본 전체(S2가 원본 전체를 scale로 줄여 렌더), box = geometry.box.
  히어로킬러: 메타데이터에 원본 좌표가 없다. 검사 컷(오류 쌍 2번째 그림)은 렌더 = error_cut.png 전체를 줄인 것이라 offset 0.
    회차 조각은 episode.png(가로 690)의 세로 위치를 그림 맞추기로 찾는다: episode를 렌더 가로로 줄인 뒤, 빨간 선을 뺀 열의 줄별 평균 밝기로
    위치 후보를 고르고, 그 자리에서 빨간 선을 뺀 픽셀 평균 절대차가 작아야 통과(MATCH_MAD). box = 렌더 빨간 box / 배율.
    hk_selection_v2.json은 합성 쌍 일부가 다른 조각으로 바뀐 뒤라 쓰지 않고, 차이 없음 쌍(기록과 맞음)으로 찾은 위치를 대조만 한다.
- 정답(assistant_target)은 metadata에 그대로 옮기기만 하고 crop에 쓰지 않는다.
검사: 286쌍·572장·id·inference 바이트 동일, 다시 그린 빨간 box가 계산 위치와 2px 안, run_fold_eval.load_bundle로 전부 읽히고 prompt hash = S2 정본.
쓰는 법: python build_s7_crop_bundle.py <fold3_v3 폴더> <새 폴더> [--mode matched|policy]
"""
import argparse
import hashlib
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "task22"))
from input_crop import POLICY, crop_window  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
DRIVE = Path("/Users/a/Google Drive/My Drive/캡디_웹툰 테스트/webtoon_data")
T44_META = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/t44_lora_eval_v1/bundle_v2/t44.metadata.jsonl")
T44_SIDES = {}  # fold3 id(t44_<group>_<pair>) → bundle_v2 sides
HK_SEL = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/hk_testset_v2/hk_selection_v2.json")
V3_PKG = Path("/Users/a/Google Drive/My Drive/capstone_colab/task22_lora_sft_v1/diagnostics/t28_s0s2_v3")
V3_PROMPT_SHA = None  # v3 manifest에서 읽음
RED = (255, 40, 30)
OUTLINE = POLICY["outline_width_after_resize"]
MARGIN = POLICY["margin_per_side"]
MATCH_MAD = 8.0  # 히어로킬러 위치 맞추기 통과 기준(0~255 밝기 평균 절대차)
VIEW_MAD = 6.0  # 찾은 view를 S2 렌더 크기로 줄였을 때 S2 그림과의 평균 절대차 상한(모든 그림)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pixel_hash(im):
    return hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode() + im.tobytes()).hexdigest()


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


def wj(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def red_mask(a):
    return (a[:, :, 0] == RED[0]) & (a[:, :, 1] == RED[1]) & (a[:, :, 2] == RED[2])


def red_box(im):
    a = np.asarray(im.convert("RGB"))
    m = red_mask(a)
    rows, cols = np.where(m.sum(1) >= 20)[0], np.where(m.sum(0) >= 20)[0]
    if len(rows) == 0 or len(cols) == 0:
        return None
    return [int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1]


_ep_cache = {}


def episode(path, width):
    """episode.png를 렌더 가로(width)로 줄인 회색조 배열과 원본 RGB."""
    if path not in _ep_cache:
        with Image.open(path) as im:
            _ep_cache[path] = {"rgb": im.convert("RGB")}
    c = _ep_cache[path]
    if width not in c:
        src = c["rgb"]
        s = width / src.width
        small = src.resize((width, max(1, round(src.height * s))), Image.Resampling.LANCZOS)
        c[width] = np.asarray(small.convert("L"), dtype=np.float64)
    return c["rgb"], c[width]


def locate_hk(rendered, rbox, ep_path):
    """렌더 그림이 episode.png의 어느 세로 위치에서 왔는지 찾는다. 반환: (y0 원본 px, 배율 s, MAD)."""
    R = np.asarray(rendered.convert("RGB"))
    rh, rw = R.shape[:2]
    rgb, E = episode(ep_path, rw)
    s = rw / rgb.width
    G = np.asarray(rendered.convert("L"), dtype=np.float64)
    bad = red_mask(R)
    # 빨간 선 주변 열·행을 뺀다(줄인 그림의 경계 번짐 포함)
    x0, y0, x1, y1 = rbox
    cols = np.ones(rw, bool)
    for a, b in ((x0 - 3, x0 + OUTLINE + 3), (x1 - OUTLINE - 3, x1 + 3)):
        cols[max(0, a):min(rw, b)] = False
    rows = np.ones(rh, bool)
    for a, b in ((y0 - 3, y0 + OUTLINE + 3), (y1 - OUTLINE - 3, y1 + 3)):
        rows[max(0, a):min(rh, b)] = False
    rows[:2] = rows[-2:] = False  # 조각 경계 resample 차이
    r = G[:, cols].mean(1)
    e = E[:, cols].mean(1)
    w = rows.astype(np.float64)
    n = len(e) - rh + 1
    if n <= 0:
        raise ValueError("episode가 렌더보다 짧습니다")
    # SSD(o) = Σw r² - 2 Σ w r e[o+y] + Σ w e[o+y]²
    cross = np.correlate(e, w * r, mode="valid")
    esq = np.correlate(e * e, w, mode="valid")
    ssd = (w * r * r).sum() - 2 * cross + esq
    best = np.argsort(ssd)[:5]
    out = []
    for o in best:
        win = E[o:o + rh]
        mask = (~bad) & rows[:, None] & cols[None, :]
        mad = float(np.abs(win - G)[mask].mean())
        out.append((mad, int(o)))
    mad, o = min(out)
    return o / s, s, mad


def view_mad(view, s2_rendered):
    """view를 S2 렌더 크기로 줄여 S2 렌더 그림과 비교(빨간 선 주변 3px 제외). 원본·위치를 맞게 찾았는지 확인용."""
    from scipy.ndimage import binary_dilation
    v = np.asarray(view.resize(s2_rendered.size, Image.Resampling.LANCZOS), dtype=np.float64)
    b = np.asarray(s2_rendered, dtype=np.float64)
    keep = ~binary_dilation(red_mask(np.asarray(s2_rendered)), iterations=3)
    return float(np.abs(v - b)[keep].mean())


def render_crop(view, box, mode, s2_px):
    """view(PIL RGB)에서 box+여백 25%를 잘라 크기를 맞추고 빨간 box를 그린다."""
    window = crop_window(view.size, box, MARGIN)
    l, t, r_, b = window
    piece = view.crop(window)
    area = piece.width * piece.height
    if mode == "matched":
        scale = math.sqrt(s2_px / area)
    else:
        scale = min(1.0, math.sqrt(POLICY["max_pixels"] / area))
    if abs(scale - 1) > 1e-9:
        piece = piece.resize((max(1, round(piece.width * scale)), max(1, round(piece.height * scale))), Image.Resampling.LANCZOS)
    sx, sy = piece.width / (r_ - l), piece.height / (b - t)
    moved = [(box[0] - l) * sx, (box[1] - t) * sy, (box[2] - l) * sx, (box[3] - t) * sy]
    ImageDraw.Draw(piece).rectangle(moved, outline=RED, width=OUTLINE)
    return piece, {"window_in_view": window, "crop_scale": [sx, sy], "rendered_size": [piece.width, piece.height],
                   "box_drawn_xyxy": moved}


_src_cache = {}


def open_rgb(path):
    """같은 episode.png를 여러 번 열지 않도록 최근 3개만 기억한다."""
    if path not in _src_cache:
        if len(_src_cache) >= 3:
            _src_cache.pop(next(iter(_src_cache)))
        with Image.open(path) as im:
            _src_cache[path] = (im.convert("RGB"), sha(path))
    return _src_cache[path]


def view_of(m, k, g, F, O, hk_sel_y0, train_meta):
    """(view PIL, box_in_view, 설명)"""
    if m["src"] == "train422":
        # 원본 기록 3가지: 파일 전체 / crop_xyxy / crop{y0,y1}(회차 그림에서 세로로 자른 조각). pixel_sha256으로 S2가 쓴 원본과 같은지 확인
        s = train_meta[m["id"]]["source_images"][k]
        assert s["path"] == g["source"] and s["view_xyxy"] == g["view_xyxy"] and s["box_in_view_xyxy"] == g["box_in_view_xyxy"], m["id"]
        full, fsha = open_rgb(DRIVE / s["path"])
        if "crop_xyxy" in s:
            src, how = full.crop(tuple(s["crop_xyxy"])), {"crop_xyxy": s["crop_xyxy"]}
        elif "crop" in s:
            src, how = full.crop((0, s["crop"]["y0"], full.width, s["crop"]["y1"])), {"crop_rows": [s["crop"]["y0"], s["crop"]["y1"]]}
        else:
            src, how = full, {}
        assert s["size"] == g["source_size"], m["id"]
        if list(src.size) != s["size"] or pixel_hash(src) != s["pixel_sha256"]:
            # 원본 파일이 S2 bundle을 만든 뒤 바뀜(5장, 2026-12-05 확인, 옛 사본 못 찾음) → S2 렌더 그림에서 자른다.
            # 이미 그려진 4px 빨간 선이 함께 확대되어 이 그림만 테두리가 두껍다.
            with Image.open(O / f"eval_{F}" / m["images"][k]) as im:
                rendered = im.convert("RGB")
            rb = g["box_rendered_xyxy"]
            return rendered, [rb[0], rb[1], min(rendered.width, rb[2]), min(rendered.height, rb[3])], {
                "source": s["path"], "fallback": "원본 파일이 S2 이후 바뀜(pixel hash 불일치) → S2 렌더 그림에서 자름, 기존 빨간 선도 함께 확대됨",
                "view_xyxy": "S2 렌더 그림 전체"}
        v = s["view_xyxy"]
        return src.crop(tuple(v)), list(s["box_in_view_xyxy"]), {"source": s["path"], **how, "view_xyxy": v,
                                                                  "source_pixel_sha256_checked": s["pixel_sha256"], "source_sha256": fsha}
    if m["src"] == "t44":
        # 44교시 bundle_v2 sides: 파일 전체 또는 회차 그림의 세로 조각(y0·y1). source_pixel_sha256으로 S2 원본과 같은지 확인
        sd = T44_SIDES[m["id"]][k]
        assert sd["source"] == g["source"] and sd["box"] == g["box"], m["id"]
        full, fsha = open_rgb(DRIVE / sd["source"])
        if "y0" in sd:
            src, how = full.crop((0, sd["y0"], full.width, sd["y1"])), {"crop_rows": [sd["y0"], sd["y1"]]}
        else:
            src, how = full, {}
        assert list(src.size) == sd["source_size"] == g["source_size"] and pixel_hash(src) == sd["source_pixel_sha256"], m["id"]
        return src, list(sd["box"]), {"source": sd["source"], **how, "view_xyxy": [0, 0, *src.size],
                                      "source_pixel_sha256_checked": sd["source_pixel_sha256"], "source_sha256": fsha}
    # 히어로킬러
    ep = m["id"].split("_")[1]
    with Image.open(O / f"eval_{F}" / m["images"][k]) as im:
        rendered = im.convert("RGB")
    rb = g["box_rendered_xyxy"]
    assert rb == red_box(rendered), m["id"]
    if m["group"] == "error" and k == 1:
        p = DRIVE / "히어로킬러_합성오류" / ep / "error_cut.png"
        with Image.open(p) as im:
            src = im.convert("RGB")
        s = rendered.width / src.width
        assert abs(round(src.height * s) - rendered.height) <= 1, m["id"]
        box = [max(0, math.floor(rb[0] / s)), max(0, math.floor(rb[1] / s)), min(src.width, math.ceil(rb[2] / s)), min(src.height, math.ceil(rb[3] / s))]
        return src, box, {"source": f"히어로킬러_합성오류/{ep}/error_cut.png", "view_xyxy": [0, 0, *src.size], "hk_scale": s,
                          "box_from": "렌더 빨간 box / 배율", "source_sha256": sha(p)}
    p = DRIVE / "히어로킬러" / ep / "episode.png"
    y0f, s, mad = locate_hk(rendered, rb, p)
    if mad > MATCH_MAD:
        raise ValueError(f"히어로킬러 위치 맞추기 실패 {m['id']} {k} MAD={mad:.2f}")
    rgb, _ = episode(p, rendered.width)
    ph = round(rendered.height / s)
    y0 = int(round(y0f))
    known = hk_sel_y0.get((m["id"], k))
    if known is not None:
        assert abs(known - y0) <= 3, (m["id"], k, known, y0)
    y0 = max(0, min(rgb.height - ph, y0))
    # 원본 px 단위로 다듬기: y0 ±4, 높이 ±1 중 S2 렌더와 가장 비슷한 조각
    best = None
    for dy in range(-4, 5):
        for dh in (-1, 0, 1):
            yy, hh = y0 + dy, ph + dh
            if yy < 0 or yy + hh > rgb.height:
                continue
            d = view_mad(rgb.crop((0, yy, rgb.width, yy + hh)), rendered)
            if best is None or d < best[0]:
                best = (d, yy, hh)
    _, y0, ph = best
    if known is not None:
        assert abs(known - y0) <= 3, (m["id"], k, known, y0)
    view = rgb.crop((0, y0, rgb.width, y0 + ph))
    box = [max(0, math.floor(rb[0] / s)), max(0, math.floor(rb[1] / s)), min(view.width, math.ceil(rb[2] / s)), min(view.height, math.ceil(rb[3] / s))]
    return view, box, {"source": f"히어로킬러/{ep}/episode.png", "view_xyxy": [0, y0, rgb.width, y0 + ph], "hk_scale": s,
                       "hk_match_mad": round(mad, 3), "hk_refined_mad": round(best[0], 3), "hk_selection_y0": known, "box_from": "렌더 빨간 box / 배율", "source_sha256": sha(p)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fold3_v3")
    ap.add_argument("out")
    ap.add_argument("--mode", choices=["matched", "policy"], default="matched")
    a = ap.parse_args()
    O, out = Path(a.fold3_v3), Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    v3m = json.loads((V3_PKG / "manifest.json").read_text())
    prompt_sha = v3m["prompt_sha256"]
    folds = v3m["folds"]
    # 차이 없음 쌍은 hk_selection_v2 기록과 맞으므로 대조용 y0로 쓴다(이전 확인: 10쌍 20장 box·크기 일치)
    sel = {e["episode"]: e for e in json.loads(HK_SEL.read_text())["episodes"]}
    hk_sel_y0 = {}
    for ep, e in sel.items():
        hk_sel_y0[(f"hk_{ep}_nod", 0)] = e["nodiff"]["prev"]["y0"]
        hk_sel_y0[(f"hk_{ep}_nod", 1)] = e["nodiff"]["query"]["y0"]
    train_meta = {r["id"]: r for r in jl(O / "train_bundle/base/examples.metadata.jsonl")}
    T44_SIDES.update({"t44_" + r["id"].replace("|", "_"): r["sides"] for r in jl(T44_META)})
    stats, n_pairs, n_img = [], 0, 0
    for F in folds:
        src_ev, ev = O / f"eval_{F}", out / f"eval_{F}"
        (ev / "images").mkdir(parents=True)
        (ev / "v4_nosheet").mkdir()
        shutil.copy2(src_ev / "v4_nosheet/t44.inference.jsonl", ev / "v4_nosheet/t44.inference.jsonl")
        assert sha(ev / "v4_nosheet/t44.inference.jsonl") == sha(src_ev / "v4_nosheet/t44.inference.jsonl")
        em = []
        for m in jl(src_ev / "t44.metadata.jsonl"):
            geo, phash, raw = [], [], []
            for k, (name, g) in enumerate(zip(m["images"], m["geometry"])):
                s2_px = g["rendered_size"][0] * g["rendered_size"][1]
                view, box, desc = view_of(m, k, g, F, O, hk_sel_y0, train_meta)
                with Image.open(src_ev / name) as r2:
                    cmad = view_mad(view, r2.convert("RGB"))
                assert cmad <= VIEW_MAD, (m["id"], k, cmad)
                desc["view_vs_s2_mad"] = round(cmad, 3)
                im, info = render_crop(view, box, a.mode, s2_px)
                im.save(ev / name)
                with Image.open(ev / name) as chk:
                    chk = chk.convert("RGB")
                    found = red_box(chk)
                    phash.append(pixel_hash(chk))
                    raw.append(hashlib.sha256(chk.tobytes()).hexdigest())
                d = info["box_drawn_xyxy"]
                exp = [math.floor(d[0]), math.floor(d[1]), math.floor(d[2]) + 1, math.floor(d[3]) + 1]
                assert found is not None and max(abs(x - y) for x, y in zip(found, exp)) <= 2, (m["id"], k, found, exp)
                s2_box_w = g["box_rendered_xyxy"][2] - g["box_rendered_xyxy"][0]
                s7_box_w = found[2] - found[0]
                orig_box_w = box[2] - box[0]
                geo.append({**desc, "box_in_view_xyxy": box, **info, "box_rendered_xyxy": found,
                            "s2_rendered_size": g["rendered_size"], "s2_box_rendered_xyxy": g["box_rendered_xyxy"],
                            "zoom_vs_s2": s7_box_w / s2_box_w, "scale_vs_original": s7_box_w / orig_box_w})
                stats.append({"id": m["id"], "k": k, "src": m["src"], "group": m["group"], "zoom_vs_s2": s7_box_w / s2_box_w,
                              "scale_vs_original": s7_box_w / orig_box_w, "px_ratio": im.width * im.height / s2_px,
                              "orig_box_w": orig_box_w, "s7_box_w": s7_box_w, "s2_box_w": s2_box_w})
                n_img += 1
            em.append({**{k_: m[k_] for k_ in ("id", "group", "work", "real", "src", "images", "assistant_target")},
                       "rendered_pixel_sha256": phash, "rendered_raw_sha256": raw, "geometry": geo,
                       "s2_rendered_pixel_sha256": m["rendered_pixel_sha256"]})
            n_pairs += 1
        wj(ev / "t44.metadata.jsonl", em)
        assert [r["id"] for r in em] == [r["id"] for r in jl(src_ev / "t44.metadata.jsonl")]
        files = sorted(p for p in ev.rglob("*") if p.is_file() and p.name != "checksums.json")
        (ev / "checksums.json").write_text(json.dumps({p.relative_to(ev).as_posix(): sha(p) for p in files}, indent=1))
    assert n_pairs == v3m["n_total"] and n_img == 2 * n_pairs, (n_pairs, n_img)

    # 평가기로 읽기 + prompt hash
    sys.path.insert(0, str(V3_PKG))
    import run_fold_eval as rfe
    for F in folds:
        rows, missing = rfe.load_bundle(out / f"eval_{F}")
        assert not missing and len(rows) == v3m["n_eval"][F], F
        assert rfe.prompt_hash(rows) == prompt_sha, F

    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    def summ(rows):
        z = [r["zoom_vs_s2"] for r in rows]
        so = [r["scale_vs_original"] for r in rows]
        px = [r["px_ratio"] for r in rows]
        return {"n_images": len(rows), "zoom_vs_s2_median": round(statistics.median(z), 3), "zoom_vs_s2_p10_p90": [round(q(z, .1), 3), round(q(z, .9), 3)],
                "zoom_vs_s2_<1.1": sum(x < 1.1 for x in z), "scale_vs_original_median": round(statistics.median(so), 3),
                "scale_vs_original_>2": sum(x > 2 for x in so), "scale_vs_original_>3": sum(x > 3 for x in so),
                "px_ratio_median": round(statistics.median(px), 3), "px_ratio_min_max": [round(min(px), 3), round(max(px), 3)]}
    small = [r for r in stats if r["orig_box_w"] < 200]
    summary = {"all": summ(stats), "by_src": {s: summ([r for r in stats if r["src"] == s]) for s in ("train422", "t44", "hk")},
               "orig_box_w<200": summ(small) if small else None}
    manifest = {"dataset_version": f"fold3_v3_s7crop_{a.mode}", "base": str(O), "mode": a.mode, "margin_per_side": MARGIN,
                "outline": {"rgb": RED, "width_after_resize": OUTLINE}, "resample": "LANCZOS",
                "policy_source": "task22/input_crop.py crop_window(여백 25%, view 밖으로 안 나감)",
                "prompt_sha256": prompt_sha, "inference_copied_bytewise": True, "n_pairs": n_pairs, "n_images": n_img,
                "eval_checksums_sha256": {F: sha(out / f"eval_{F}/checksums.json") for F in folds},
                "builder_sha256": sha(Path(__file__)), "input_crop_sha256": sha(HERE.parent / "task22/input_crop.py"),
                "hk_match_mad_max": max((g.get("hk_match_mad") or 0) for F in folds for m in jl(out / f"eval_{F}/t44.metadata.jsonl") for g in m["geometry"]),
                "view_vs_s2_mad_max": max(g["view_vs_s2_mad"] for F in folds for m in jl(out / f"eval_{F}/t44.metadata.jsonl") for g in m["geometry"]),
                "fallback_from_s2_render": [(m["id"], k) for F in folds for m in jl(out / f"eval_{F}/t44.metadata.jsonl") for k, g in enumerate(m["geometry"]) if g.get("fallback")],
                "summary": summary}
    (out / "s7_crop_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "s7_crop_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "summary"}, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
