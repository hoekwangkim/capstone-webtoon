# 회차 그림 한 장을 빈 줄에서 잘라 조각 파일로 저장한다.
# 쓰는 법: python3 split_pieces.py <episode.png> <결과 폴더> [모아 보기 그림 경로]
# 기준은 measure_cut_distance.py와 같다: 줄의 밝기 차이 12 이하면 빈 줄, 빈 줄 30px 이상에서 자름, 80px 미만은 버림.
# 결과 폴더와 모아 보기 그림은 레포 밖에 둔다. 레포에는 그림을 넣지 않는다.
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure_cut_distance import pieces  # noqa: E402


def main(src, out_dir, sheet_path=None):
    color = cv2.imdecode(np.fromfile(src, dtype=np.uint8), cv2.IMREAD_COLOR)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    segs = pieces(gray)
    os.makedirs(out_dir, exist_ok=False)
    rows = []
    for i, (s, e) in enumerate(segs, 1):
        name = f"piece_{i:03d}_y{s}-{e}.png"
        ok, buf = cv2.imencode(".png", color[s:e])
        buf.tofile(os.path.join(out_dir, name))
        rows.append([i, name, s, e, e - s, int(W * (e - s) / 1024)])
    with open(os.path.join(out_dir, "index.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["번호", "파일", "시작 y", "끝 y", "세로 px", "tokens(32x32px당 1)"])
        w.writerows(rows)
    hs = sorted(r[4] for r in rows)
    print(f"{W}x{H} | 조각 {len(rows)}개 | 세로 중간 {hs[len(hs)//2]} / 최대 {hs[-1]}px | 내용 {sum(hs)/H*100:.0f}%")
    print("tokens 중간", sorted(r[5] for r in rows)[len(rows) // 2], "| 4,000 넘는 조각", [r[0] for r in rows if r[5] > 4000])
    if sheet_path:
        tw, col_h, pad = 120, 1700, 6
        cols, cur, y = [], [], 0
        for i, (s, e) in enumerate(segs, 1):
            th = max(8, int((e - s) * tw / W))
            thumb = cv2.resize(color[s:e], (tw, th), interpolation=cv2.INTER_AREA)
            if th > col_h - 20:
                thumb = thumb[: col_h - 20]
                th = thumb.shape[0]
            if y + th + 16 > col_h and cur:
                cols.append(cur)
                cur, y = [], 0
            cur.append((i, thumb))
            y += th + 16
        if cur:
            cols.append(cur)
        sheet = np.full((col_h, len(cols) * (tw + pad) + pad, 3), 200, dtype=np.uint8)
        for c, col in enumerate(cols):
            x, y = pad + c * (tw + pad), 0
            for i, thumb in col:
                cv2.putText(sheet, str(i), (x, y + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
                y += 14
                sheet[y : y + thumb.shape[0], x : x + tw] = thumb
                y += thumb.shape[0] + 2
        cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(sheet_path)
        print("모아 보기", sheet.shape[1], "x", sheet.shape[0])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
