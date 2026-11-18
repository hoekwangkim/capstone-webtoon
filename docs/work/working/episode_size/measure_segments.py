# 회차 전체 그림에서 빈 줄(배경 한 색)을 찾아 내용 조각 수와 크기를 잰다. 그림을 밖으로 보내지 않는다.
import os, sys, glob, unicodedata, statistics, time
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
N = lambda s: unicodedata.normalize('NFC', s)
roots = glob.glob(os.path.expanduser('~/Library/CloudStorage/GoogleDrive-*/My Drive'))
target = None
for r in roots:
    for name in os.listdir(r):
        if '캡디' in N(name) and '웹툰' in N(name):
            target = os.path.join(r, name)
want = [N(a) for a in sys.argv[1:]]
found = {}
for dp, dn, fn in os.walk(os.path.join(target, [d for d in os.listdir(target) if N(d) == 'webtoon_data'][0])):
    rel = N(os.path.relpath(dp, target))
    for w in want:
        if rel.endswith(w):
            for f in fn:
                if N(f) == 'episode.png':
                    found[w] = os.path.join(dp, f)
TOL, MINGAP, MINSEG = 12, 30, 80
for w in want:
    p = found.get(w)
    if not p:
        print(w, '파일 없음'); continue
    t0 = time.time()
    im = Image.open(p).convert('RGB')
    W, H = im.size
    blank = np.zeros(H, dtype=bool)
    step = 8192
    for y in range(0, H, step):
        a = np.asarray(im.crop((0, y, W, min(H, y + step))))
        rng = a.max(axis=1).astype(np.int16) - a.min(axis=1).astype(np.int16)
        blank[y:y + a.shape[0]] = (rng.max(axis=1) <= TOL)
    # 짧은 빈 구간(MINGAP 미만)은 내용으로 본다
    segs = []; y = 0
    while y < H:
        if blank[y]:
            y += 1; continue
        s = y
        while y < H:
            if not blank[y]:
                y += 1; continue
            e = y
            while e < H and blank[e]:
                e += 1
            if e - y >= MINGAP or e >= H:
                break
            y = e
        segs.append((s, y))
        while y < H and blank[y]:
            y += 1
    hs = sorted(e - s for s, e in segs if e - s >= MINSEG)
    content = sum(hs)
    tok = [W * h / 1024 for h in hs]
    q = lambda v, p: v[min(len(v) - 1, int(len(v) * p))]
    print(f'{w}: {W}x{H} | 빈 줄 {blank.mean()*100:.0f}% | 조각 {len(hs)}개 | 조각 세로 중간 {int(statistics.median(hs))} / 90% {q(hs,0.9)} / 최대 {hs[-1]}px')
    print(f'   조각당 tokens 중간 {int(statistics.median(tok))} / 90% {int(q(sorted(tok),0.9))} / 최대 {int(max(tok))} | 내용 전체 {int(W*content/1024):,} tokens (전체 {int(W*H/1024):,}) | 4,000 tokens 넘는 조각 {sum(t>4000 for t in tok)}개 | {time.time()-t0:.0f}초', flush=True)
