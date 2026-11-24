"""anime-seg의 accessory mask에서 지우거나 옮길 만한 덩어리 후보를 번호 붙여 그린다. 방법 확인용.

사용: python acc_candidates.py <crop 폴더> <mask 폴더(_ids.npy)> <출력 폴더>
출력: <이름>_cand.jpg (번호 붙인 그림), candidates.json (덩어리별 bbox·넓이), cand_sheet_part*.jpg

후보 조건: accessory(11) 덩어리 중 넓이가 그림의 0.2~6%이고, 5px 넓힌 테두리의 30% 이상이 옷·피부·머리와 닿는 것.
(말풍선이나 배경 사람처럼 인물과 떨어진 덩어리를 빼려는 조건이다.)
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

ACC = 11
BODY = (1, 2, 3, 10)


def main(src: Path, masks: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    out, tiles = {}, []
    for p in sorted(src.glob("*.jpg")):
        bgr = cv2.imread(str(p))
        ids = np.load(masks / f"{p.stem}_ids.npy")
        lab, n = ndimage.label(ids == ACC)
        body = np.isin(ids, BODY)
        vis, cands = bgr.copy(), []
        for i in range(1, n + 1):
            m = lab == i
            frac = float(m.mean())
            if not 0.002 <= frac <= 0.06:
                continue
            ring = cv2.dilate(m.astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool) & ~m
            touch = float(body[ring].mean()) if ring.any() else 0.0
            if touch < 0.3:
                continue
            ys, xs = np.where(m)
            box = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            k = len(cands)
            cands.append({"label": i, "bbox": box, "frac": round(frac, 4), "touch": round(touch, 2)})
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
            cv2.putText(vis, str(k), (box[0], max(box[1] + 28, 28)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
        out[p.stem] = cands
        cv2.imwrite(str(dst / f"{p.stem}_cand.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(vis)
        print(p.stem, len(cands), [(c["frac"], c["touch"]) for c in cands])
    (dst / "candidates.json").write_text(json.dumps(out, indent=1))

    H = 520
    rs = [cv2.resize(t, (int(t.shape[1] * H / t.shape[0]), H)) for t in tiles]
    for k in range(0, len(rs), 5):
        part = rs[k:k + 5]
        cv2.imwrite(str(dst / f"cand_sheet_part{k // 5 + 1}.jpg"), np.hstack(part), [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
