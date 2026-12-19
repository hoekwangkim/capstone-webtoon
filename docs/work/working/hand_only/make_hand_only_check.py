"""손만 나오는 쌍 판정을 팀원이 다시 보는 단독 HTML을 만든다.
대상: Claude가 H(얼굴 없음)·B(머리는 보이나 얼굴 안 보임)로 고른 쌍 전부 + F(얼굴 보임) 무작위 20쌍.
Claude 판정은 페이지에 넣지 않고 순서를 섞는다(팀원이 답을 보고 따라가지 않게).
쓰는 법: python make_hand_only_check.py <만들 html>
표본 목록은 hand_only_check_sample.json에 남긴다. 만든 html은 그림이 들어 있어 레포에 넣지 않는다.
"""
import base64
import io
import json
import os
import random
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "end2end"))
from make_pair_check import write_page  # noqa: E402

O = "/Users/a/Documents/Codex/2026-11-26/lo/outputs"
ROOT = {"train": f"{O}/sft_synth_v2", "t44": f"{O}/t44_lora_eval_v1/bundle_v2", "hk": f"{O}/hk_eval_v1/bundle"}
SEED = 20261202
Q = "두 빨간 테두리 모두에서 대상 인물의 얼굴이 보이는가 (뒷모습·손만·몸만이면 「아님」)"


def crop(path, box, pad=0.5):
    im = Image.open(path).convert("RGB")
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    im = im.crop((max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(im.width, int(x1 + dx)), min(im.height, int(y1 + dy))))
    sc = min(1.0, 560 / im.width, 900 / im.height)
    if sc < 1:
        im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main(out):
    J = json.load(open(os.path.join(HERE, "judgments_final.json"), encoding="utf-8"))
    rows = {(r["set"], r["id"], r["idx"]): r for r in map(json.loads, open(os.path.join(HERE, "heads_in_box.jsonl"), encoding="utf-8"))}
    rng = random.Random(SEED)
    flagged = [x for x in J if x["judge"] in ("H", "B")]
    faces = rng.sample([x for x in J if x["judge"] == "F"], 20)
    pick = flagged + faces
    rng.shuffle(pick)
    items, sample = [], []
    for k, x in enumerate(pick, 1):
        sides = [rows[(x["set"], x["id"], i)] for i in (0, 1)]
        img = [crop(os.path.join(ROOT[x["set"]], s["image"]), s["box"]) for s in sides]
        items.append({"id": f"h{k:03d}", "prev": img[0], "cur": img[1], "q2": Q, "only_t": True, "prev_label": "기준 컷"})
        sample.append({"id": f"h{k:03d}", "set": x["set"], "pair_id": x["id"], "claude": x["judge"]})
    json.dump({"seed": SEED, "question": Q, "n": len(sample), "pairs": sample},
              open(os.path.join(HERE, "hand_only_check_sample.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_page(out, items, "손만 나오는 쌍 확인", "handonly-20261202")
    print(out, len(items), "쌍", round(os.path.getsize(out) / 1e6, 1), "MB")


if __name__ == "__main__":
    main(sys.argv[1])
