"""도입의 제작 과정 카드 그림을 만든다: 완성된 컷 하나를 콘티·선화처럼 보이게 바꾼다(연출용. 실제 작업 파일이 아니다).
쓰는 법: python make_stages.py <컷 그림> <출력 폴더>   → conti.jpg, line.jpg, color.jpg
"""
import sys
from pathlib import Path

import cv2
import numpy as np

src, out = Path(sys.argv[1]), Path(sys.argv[2])
im = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
im = im[8:-8, 6:-6]
im = cv2.resize(im, None, fx=900 / im.shape[0], fy=900 / im.shape[0], interpolation=cv2.INTER_CUBIC)
h, w = im.shape[:2]
g = cv2.cvtColor(cv2.bilateralFilter(im, 9, 40, 7), cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
rng = np.random.default_rng(7)


def dog(s, k=1.6, p=18.0, eps=.0, phi=14):
    """선 뽑기(XDoG). 1은 종이, 0은 선"""
    d = cv2.GaussianBlur(g, (0, 0), s) * (1 + p) - cv2.GaussianBlur(g, (0, 0), s * k) * p
    return np.where(d >= eps, 1.0, 1 + np.tanh(phi * (d - eps))).astype(np.float32)


def edge(s, lo):
    """같은 굵기의 선: 밝기뿐 아니라 색이 바뀌는 자리도 잡는다"""
    m = np.zeros((h, w), np.float32)
    for c in cv2.split(cv2.GaussianBlur(cv2.bilateralFilter(im, 9, 50, 9), (0, 0), s)):
        x, y = cv2.Sobel(c, cv2.CV_32F, 1, 0), cv2.Sobel(c, cv2.CV_32F, 0, 1)
        m = np.maximum(m, np.hypot(x, y))
    return np.clip((m - lo) / (lo * 1.6), 0, 1)


def warp(a, amp, s, seed):
    r = np.random.default_rng(seed)
    dx, dy = (cv2.GaussianBlur(r.standard_normal((h, w)).astype(np.float32), (0, 0), s) for _ in range(2))
    dx, dy = dx / np.abs(dx).max() * amp, dy / np.abs(dy).max() * amp
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(a, X + dx, Y + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def paint(ink, paper, color):
    ink = ink[..., None]
    return np.clip(np.array(paper, np.float32) * (1 - ink) + np.array(color, np.float32) * ink, 0, 255).astype(np.uint8)


thin = np.clip(edge(1.0, 34), 0, 1)
dark = np.clip((.30 - g) / .12, 0, 1)                     # 머리카락처럼 검은 면은 선화에서 칠하지 않고 테두리만 남긴다
line = np.maximum(thin, (1 - dog(1.0)) * (1 - cv2.erode(dark, np.ones((7, 7)))))
cv2.imwrite(str(out / "line.jpg"), paint(np.clip(line, 0, 1), (252, 253, 253), (40, 34, 32)), [cv2.IMWRITE_JPEG_QUALITY, 90])

# 콘티: 큰 윤곽만 가는 연필 선으로, 손으로 여러 번 그은 것처럼 조금씩 흔들어 겹친다
blur = cv2.GaussianBlur(cv2.bilateralFilter(im, 15, 60, 15), (0, 0), 3.0)
can = np.max([cv2.Canny(c, 22, 58) for c in cv2.split(blur)], axis=0)
n, lab, st, _ = cv2.connectedComponentsWithStats(can, connectivity=8)
can = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 45]).astype(np.float32)
pen = np.clip(cv2.GaussianBlur(cv2.dilate(can, np.ones((2, 2))), (0, 0), .9) * 1.25, 0, 1)
sk = np.clip(sum(warp(pen, a, 34, s) * k for a, s, k in ((4, 1, .75), (8, 2, .5), (11, 3, .38), (13, 4, .25))), 0, 1)
grain = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 1.0)
sk = sk * np.clip(.85 + (grain - grain.mean()) * 1.6, .35, 1)
cv2.imwrite(str(out / "conti.jpg"), paint(sk, (236, 244, 247), (120, 78, 52)), [cv2.IMWRITE_JPEG_QUALITY, 90])
cv2.imwrite(str(out / "color.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
