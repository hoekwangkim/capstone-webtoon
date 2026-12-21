"""부위 mask(anime-seg 출력)로 머리·옷 색을 바꿔 본다. 방법 확인용이며 학습 data를 만드는 것이 아니다.

사용: python recolor.py <crop 폴더> <mask 폴더(_ids.npy)> <출력 폴더>
출력: <이름>_recolor.jpg (원본 | 머리 바꿈 | 옷 바꿈), recolor_sheet_part*.jpg, recolor_stats.json

색 바꾸는 규칙
- hue: 채도가 있고 어둡지 않은 영역(평균 S >= 40/255, 평균 V >= 90/255). HSV hue를 돌린다 (옷 +90도, 머리 +150도).
- multiply: 채도가 낮고 밝은 영역(흰색·회색, 평균 V >= 90). 목표 색을 곱한다. 그림자와 선이 그대로 어두워진다.
- lab: 어두운 영역(검은 머리 등). Lab에서 a,b를 목표 색 쪽으로 옮기고 L을 조금 올린다.

mask 다듬기
- v2 구멍 메우기: mask에 둘러싸였거나 7x7 closing으로 닿는 곳 중, anime-seg가 background 또는 accessory로 본 곳만 채운다.
- v2 작은 조각 버리기: 가장 큰 덩어리 넓이의 30% 미만인 덩어리는 버린다.
- v3 선까지 넓히기(grow): mask 바깥 1px씩 최대 8번 넓힌다. 주변 mask 안쪽의 평균 색과 Lab 거리가 12 미만인 pixel만 넣는다.
  선(색이 다른 pixel)에서 멈춘다. 피부·얼굴 등 다른 부위로 분류된 pixel로는 넓히지 않는다.

흔적 줄이기 (v3)
- 다른 부위 보호: 섞는 비율(alpha)을 피부·얼굴 등 다른 부위 pixel에서는 0으로 둔다.
- 영역 색과 다른 pixel 제외:
  - hue 규칙: hue가 영역 중앙값에서 약 25도 넘게 벗어난 pixel은 바꾸지 않는다 (옷깃 그림자 등).
  - multiply 규칙: 영역 중앙값보다 훨씬 밝은 pixel(L 차이 18 초과)은 바꾸지 않는다 (회색 옷에 섞여 들어온 흰 셔츠 등).
  - lab 규칙: 제외 없음. (선 보존을 시도했으나 머리 안에 검은 얼룩이 생겨 뺐다.)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

HAIR, CLOTHES = 3, 10
SAT_TH = 40
GROW_ITERS, GROW_DIST = 8, 12.0


def clean(ids: np.ndarray, cid: int) -> np.ndarray:
    m = ids == cid
    fillable = (ids == 0) | (ids == 11)
    closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8)).astype(bool)
    filled = ndimage.binary_fill_holes(closed)
    m = m | (filled & fillable)
    lab, n = ndimage.label(m)
    if n > 1:
        areas = ndimage.sum(m, lab, range(1, n + 1))
        keep = [i + 1 for i, a in enumerate(areas) if a >= 0.3 * areas.max()]
        m = np.isin(lab, keep)
    return m


def grow(bgr: np.ndarray, m: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    """mask를 같은 색이 이어지는 곳까지(선 앞까지) 넓힌다."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    m = m.copy()
    k3 = np.ones((3, 3), np.uint8)
    for _ in range(GROW_ITERS):
        mf = m.astype(np.float32)
        cnt = cv2.boxFilter(mf, -1, (9, 9), normalize=False)
        mean = cv2.boxFilter(lab * mf[..., None], -1, (9, 9), normalize=False) / np.maximum(cnt, 1)[..., None]
        cand = cv2.dilate(m.astype(np.uint8), k3).astype(bool) & ~m & allowed
        dist = np.linalg.norm(lab - mean, axis=-1)
        add = cand & (dist < GROW_DIST)
        if not add.any():
            break
        m |= add
    return m


def recolor(bgr, mask, protect, hue_deg, lab_ab, tint):
    """(바꾼 그림, 쓴 규칙, 영역 평균 채도)를 돌려준다."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    labimg = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = labimg[..., 0]
    mean_s = float(hsv[..., 1][mask].mean())
    mean_v = float(hsv[..., 2][mask].mean())
    med_L = float(np.median(L[mask]))
    use = mask.copy()
    if mean_s >= SAT_TH and mean_v >= 90:
        hh = hsv[..., 0].astype(np.int32)
        sat = mask & (hsv[..., 1] > 30)
        med_h = int(np.median(hh[sat])) if sat.any() else 0
        dh = np.abs(((hh - med_h + 90) % 180) - 90)  # OpenCV hue는 0~179 (1 = 2도)
        use &= (dh <= 12) | (hsv[..., 1] <= 30)  # 무채색 pixel은 hue를 돌려도 변하지 않는다
        h = hsv.copy()
        h[..., 0] = (hh + hue_deg // 2) % 180
        out, rule = cv2.cvtColor(h, cv2.COLOR_HSV2BGR), "hue"
    elif mean_v >= 90:
        use &= L <= med_L + 18 * 2.55
        out = (bgr.astype(np.float32) * (np.array(tint, np.float32) / 255)).astype(np.uint8)
        rule = "multiply"
    else:
        lab = labimg.copy()
        # 선 보존(영역 중앙값보다 어두운 pixel 제외)을 넣어 봤으나 머리 안에 검은 얼룩이 생겨 뺐다.
        L2 = 255 * (L / 255) ** 0.6
        w = np.clip(L2 / 255 * 2.2, 0, 1) * np.clip((255 - L2) / 255 * 6, 0, 1)
        lab[..., 0] = L2
        lab[..., 1] += lab_ab[0] * w
        lab[..., 2] += lab_ab[1] * w
        out, rule = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR), "lab"
    a = cv2.GaussianBlur(use.astype(np.float32), (0, 0), 1.0)
    a[protect] = 0
    a = a[..., None]
    return (bgr * (1 - a) + out * a).astype(np.uint8), rule, round(mean_s, 1)


def region(bgr: np.ndarray, ids: np.ndarray, cid: int):
    """(다듬은 mask, 보호할 pixel)을 돌려준다."""
    allowed = (ids == 0) | (ids == 11) | (ids == cid)
    m = grow(bgr, clean(ids, cid), allowed)
    return m, ~allowed


def main(src: Path, masks: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    stats, tiles = [], []
    for p in sorted(src.glob("*.jpg")):
        bgr = cv2.imread(str(p))
        ids = np.load(masks / f"{p.stem}_ids.npy")
        row, rec = [bgr], {"file": p.name}
        # tint는 BGR
        for name, cid, hue, ab, tint in (("hair", HAIR, 150, (28, 38), (120, 170, 230)),
                                         ("clothes", CLOTHES, 90, (45, 25), (175, 165, 250))):
            raw = ids == cid
            if raw.mean() < 0.005:
                row.append(bgr.copy())
                rec[name] = "mask 없음"
                continue
            m, protect = region(bgr, ids, cid)
            out, rule, s = recolor(bgr, m, protect, hue, ab, tint)
            row.append(out)
            rec[name] = {"rule": rule, "mean_s": s, "frac_raw": round(float(raw.mean()), 3),
                         "frac": round(float(m.mean()), 3)}
        tile = np.hstack(row)
        cv2.imwrite(str(dst / f"{p.stem}_recolor.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tiles.append(tile)
        stats.append(rec)
        print(rec)
    (dst / "recolor_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))

    H = 420
    rs = [cv2.resize(t, (int(t.shape[1] * H / t.shape[0]), H)) for t in tiles]
    for k in range(0, len(rs), 4):
        part = rs[k:k + 4]
        W = max(r.shape[1] for r in part)
        sheet = np.full((H * len(part), W, 3), 255, np.uint8)
        for i, r in enumerate(part):
            sheet[H * i:H * (i + 1), :r.shape[1]] = r
        cv2.imwrite(str(dst / f"recolor_sheet_part{k // 4 + 1}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
