"""손만 나오는 쌍 1차 후보: 빨간 테두리 안에서 머리(head)·얼굴(face) 탐지기를 돌린다.
기준(2026-12-02 담당자): 기준 컷·검사 컷 중 한쪽이라도 대상 인물 얼굴이 안 보이면 쌍을 뺀다.
이 스크립트는 후보만 뽑는다. 확정은 사람(또는 Claude) 눈 확인으로 한다.
쓰는 법: ~/Downloads/ccip_eval/venv/bin/python detect_heads_in_box.py
출력: heads_in_box.jsonl (그림 한 장에 한 줄)
"""
import json
import os

import numpy as np
from PIL import Image
from imgutils.detect import detect_faces, detect_heads

O = "/Users/a/Documents/Codex/2026-11-26/lo/outputs"
SETS = {
    "train": (f"{O}/sft_synth_v2", "examples.metadata.jsonl"),
    "t44": (f"{O}/t44_lora_eval_v1/bundle_v2", "t44.metadata.jsonl"),
    "hk": (f"{O}/hk_eval_v1/bundle", "t44.metadata.jsonl"),
}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "heads_in_box.jsonl")
CONF = 0.2


def red_box(im):
    a = np.asarray(im.convert("RGB")).astype(int)
    m = (a[..., 0] > 200) & (a[..., 1] < 70) & (a[..., 2] < 70)
    if m.sum() < 50:
        return None
    rows = np.where(m.sum(1) > 0.3 * m.sum(1).max())[0]
    cols = np.where(m.sum(0) > 0.3 * m.sum(0).max())[0]
    return [int(cols.min()), int(rows.min()), int(cols.max()), int(rows.max())]


def main():
    done = set()
    if os.path.exists(OUT):
        done = {(r["set"], r["image"]) for r in map(json.loads, open(OUT, encoding="utf-8"))}
    with open(OUT, "a", encoding="utf-8") as f:
        for name, (root, meta) in SETS.items():
            for line in open(os.path.join(root, meta), encoding="utf-8"):
                r = json.loads(line)
                if name == "train" and r.get("split") != "train":
                    continue
                for i, rel in enumerate(r["images"]):
                    if (name, rel) in done:
                        continue
                    im = Image.open(os.path.join(root, rel)).convert("RGB")
                    box = red_box(im)
                    crop = im.crop((box[0] + 3, box[1] + 3, box[2] - 3, box[3] - 3)) if box else im
                    heads = [(b, round(s, 3)) for b, _, s in detect_heads(crop, conf_threshold=CONF)]
                    faces = [(b, round(s, 3)) for b, _, s in detect_faces(crop, conf_threshold=CONF)]
                    f.write(json.dumps({
                        "set": name, "id": r["id"], "idx": i, "image": rel,
                        "class": r.get("class_label") or r.get("group"),
                        "box": box, "crop_size": crop.size,
                        "heads": heads, "faces": faces,
                    }, ensure_ascii=False) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
