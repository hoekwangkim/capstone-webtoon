"""anime-seg(Mask2Former)로 인물 crop의 부위 mask를 뽑아 본다.

사용: python seg_animeseg.py <crop 폴더> <출력 폴더>
출력: <이름>_overlay.jpg (원본 | mask | 겹친 그림), contact_sheet.jpg, stats.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from anime_seg import AnimeSegPipeline

CLASSES = ["background", "skin", "face", "hair_main", "left_eye", "right_eye",
           "left_eyebrow", "right_eyebrow", "nose", "mouth", "clothes", "accessory"]
COLORS = np.array([
    (0, 0, 0), (255, 220, 180), (100, 150, 255), (255, 0, 0), (0, 255, 255),
    (255, 255, 0), (150, 255, 0), (0, 255, 100), (255, 140, 0), (255, 0, 150),
    (180, 0, 255), (128, 128, 0)], dtype=np.int32)


def to_ids(mask_rgb: np.ndarray) -> np.ndarray:
    """색 mask를 class id로 바꾼다. 가장 가까운 색을 고른다."""
    d = ((mask_rgb[:, :, None, :].astype(np.int32) - COLORS[None, None]) ** 2).sum(-1)
    return d.argmin(-1).astype(np.uint8)


def main(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        pipe = AnimeSegPipeline.from_mask2former().to(device)
    except Exception as e:  # mps에서 안 되면 cpu
        print("mps 실패, cpu로 전환:", repr(e)[:200])
        device = "cpu"
        pipe = AnimeSegPipeline.from_mask2former().to(device)
    print("device", device)

    stats, tiles = [], []
    for p in sorted(src.glob("*.jpg")):
        img = Image.open(p).convert("RGB")
        t = time.time()
        try:
            mask = pipe(img).convert("RGB")
        except Exception as e:
            if device == "mps":
                print("mps 추론 실패, cpu로 전환:", repr(e)[:200])
                device = "cpu"
                pipe = AnimeSegPipeline.from_mask2former().to(device)
                mask = pipe(img).convert("RGB")
            else:
                raise
        sec = time.time() - t
        if mask.size != img.size:
            mask = mask.resize(img.size, Image.NEAREST)
        ids = to_ids(np.asarray(mask))
        np.save(dst / f"{p.stem}_ids.npy", ids)
        frac = {c: round(float((ids == i).mean()), 4) for i, c in enumerate(CLASSES)}
        stats.append({"file": p.name, "w": img.width, "h": img.height,
                      "sec": round(sec, 2), "device": device, "frac": frac})
        blend = Image.blend(img, mask, 0.5)
        tile = Image.new("RGB", (img.width * 3, img.height))
        for k, im in enumerate((img, mask, blend)):
            tile.paste(im, (img.width * k, 0))
        tile.save(dst / f"{p.stem}_overlay.jpg", quality=90)
        tiles.append(tile)
        print(p.name, img.size, f"{sec:.1f}s",
              {k: v for k, v in frac.items() if v >= 0.005 and k != "background"})

    # 한 장으로 모은 그림
    H = 360
    rs = [t.resize((int(t.width * H / t.height), H)) for t in tiles]
    W = max(r.width for r in rs)
    sheet = Image.new("RGB", (W, H * len(rs)), (255, 255, 255))
    for i, r in enumerate(rs):
        sheet.paste(r, (0, H * i))
    sheet.save(dst / "contact_sheet.jpg", quality=85)
    (dst / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
