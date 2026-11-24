"""소품 지우기(inpainting)용 mask를 만들고, 다른 컷에서 소품을 오려 붙여 본다. 방법 확인용이며 학습 data를 만드는 것이 아니다.

사용: python remove_paste_prep.py <crop 폴더> <mask 폴더(_ids.npy)> <출력 폴더>
출력:
  <출력>/img/<이름>__<대상>.png, <출력>/mask/<이름>__<대상>.png   (IOPaint 입력. mask 흰색 = 지울 곳)
  <출력>/paste/<대상>.jpg  (받는 그림 원본 | 붙인 그림),  <출력>/paste/<대상>_out.png

대상 위치는 anime-seg의 accessory mask를 쓰지 못해(셔츠 조각·머리 윤곽이 대부분) 사람이 좌표 상자를 적었다.
상자 안에서 색 조건으로 pixel을 고른다. 좌표는 이 15장에만 맞는다.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

EYES = (4, 5, 6, 7)  # 눈, 눈썹


def box_mask(shape, box):
    m = np.zeros(shape[:2], bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


def red(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 0] < 10) | (hsv[..., 0] > 168)) & (hsv[..., 1] > 80) & (hsv[..., 2] > 80)


def dark(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2] < 110


def morph(m, op, k):
    return cv2.morphologyEx(m.astype(np.uint8), op, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)


def obj_mask(bgr, ids, kind, box):
    """소품 pixel만 고른 mask (넓히기 전)."""
    if kind == "button":  # box 자리에 중심 좌표들이 온다
        m = np.zeros(bgr.shape[:2], np.uint8)
        for cx, cy in box:
            cv2.circle(m, (cx, cy), 20, 1, -1)
        return m.astype(bool)
    b = box_mask(bgr.shape, box)
    if kind == "ribbon":  # 빨간 선 + 선 사이 흰 속
        return morph(red(bgr) & b, cv2.MORPH_CLOSE, 31) & b
    if kind == "tie":
        return red(bgr) & b
    if kind == "glasses":  # 검은 테. 눈과 눈썹은 뺀다.
        eyes = morph(np.isin(ids, EYES), cv2.MORPH_DILATE, 5)
        return dark(bgr) & b & ~eyes
    raise ValueError(kind)


# (crop, 대상 이름, 종류, 상자 x0 y0 x1 y1)
REMOVE = [
    ("SR034237_person0", "ribbon", "ribbon", (440, 435, 595, 605)),
    ("SR034237_person0", "buttons", "button", ((495, 635), (462, 762))),
    ("SR034238_person0", "glasses", "glasses", (320, 230, 550, 300)),
    ("SR034247_person0", "glasses", "glasses", (250, 205, 480, 280)),
    ("SR034246_person0", "tie", "tie", (365, 335, 425, 485)),
]
# (주는 crop, 종류, 상자, 받는 crop, 붙일 중심 x y, 배율, 이름)
PASTE = [
    ("SR034238_person0", "glasses", (320, 230, 550, 300), "SR034245_person0", (445, 378), 1.3, "glasses_to_245"),
    ("SR034238_person0", "glasses", (320, 230, 550, 300), "SR034246_person0", (380, 205), 0.6, "glasses_to_246"),
    ("SR034237_person0", "ribbon", (440, 435, 595, 605), "SR034238_person0", (450, 455), 0.9, "ribbon_to_238"),
    ("SR034246_person0", "tie", (365, 335, 425, 485), "SR034247_person0", (385, 500), 1.0, "tie_to_247"),
]


def main(src: Path, masks: Path, dst: Path) -> None:
    for d in ("img", "mask", "paste"):
        (dst / d).mkdir(parents=True, exist_ok=True)
    load = lambda s: (cv2.imread(str(src / f"{s}.jpg")), np.load(masks / f"{s}_ids.npy"))

    for stem, name, kind, box in REMOVE:
        bgr, ids = load(stem)
        m = morph(obj_mask(bgr, ids, kind, box), cv2.MORPH_DILATE, 9)
        cv2.imwrite(str(dst / "img" / f"{stem}__{name}.png"), bgr)
        cv2.imwrite(str(dst / "mask" / f"{stem}__{name}.png"), m.astype(np.uint8) * 255)
        print("remove", stem, name, "mask 비율", round(float(m.mean()), 4))

    for s_stem, kind, box, t_stem, (cx, cy), scale, name in PASTE:
        sb, sids = load(s_stem)
        tb, _ = load(t_stem)
        m = obj_mask(sb, sids, kind, box)
        ys, xs = np.where(m)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        patch, pm = sb[y0:y1, x0:x1], m[y0:y1, x0:x1].astype(np.float32)
        w, h = max(1, int((x1 - x0) * scale)), max(1, int((y1 - y0) * scale))
        patch = cv2.resize(patch, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        a = cv2.GaussianBlur(cv2.resize(pm, (w, h)), (0, 0), 0.8)[..., None]
        px, py = cx - w // 2, cy - h // 2
        out = tb.copy()
        H, W = tb.shape[:2]
        tx0, ty0, tx1, ty1 = max(px, 0), max(py, 0), min(px + w, W), min(py + h, H)
        sl = (slice(ty0 - py, ty1 - py), slice(tx0 - px, tx1 - px))
        roi = out[ty0:ty1, tx0:tx1]
        out[ty0:ty1, tx0:tx1] = (roi * (1 - a[sl]) + patch[sl] * a[sl]).astype(np.uint8)
        cv2.imwrite(str(dst / "paste" / f"{name}_out.png"), out)
        cv2.imwrite(str(dst / "paste" / f"{name}.jpg"), np.hstack([tb, out]), [cv2.IMWRITE_JPEG_QUALITY, 92])
        print("paste", name, "붙인 크기", (w, h))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
