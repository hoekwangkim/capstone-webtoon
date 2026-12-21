"""train422에서 실제(사람 정답) 좌우·손·팔 train 쌍 29개 중 14개를 빼는 목록을 만듭니다(half_lr 실험).
- 작품별로 나눠 각 작품에서 절반(내림)을 뺍니다. 고르는 순서는 seed 20261130 무작위입니다. 결과를 보기 전에 정했습니다.
- 뺀 쌍은 다른 데이터로 채우지 않습니다.
사용: python select_half_real_lr.py <sft_sheet_synth_v2 폴더> <출력 json>
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
meta = [json.loads(x) for x in (root / "base/examples.metadata.jsonl").read_text().splitlines() if x.strip()]
cand = [m for m in meta if m["split"] == "train" and not m["id"].startswith("synth")
        and m["assistant_target"]["종류"] == "좌우" and m["assistant_target"]["부위"] == "손·팔"]
assert len(cand) == 29, len(cand)
by_work = defaultdict(list)
for m in sorted(cand, key=lambda m: m["id"]):
    by_work[m["work"]].append(m["id"])
rng = random.Random(20261130)
drop, plan = [], {}
for work in sorted(by_work):
    ids = by_work[work][:]
    rng.shuffle(ids)
    k = len(ids) // 2
    drop += sorted(ids[:k])
    plan[work] = {"real_lr_hand": len(ids), "dropped": k, "kept": len(ids) - k}
# 작품별 내림이라 14개가 안 되면 남은 후보에서 같은 rng로 채웁니다.
rest = sorted(set(m["id"] for m in cand) - set(drop))
rng.shuffle(rest)
while len(drop) < 14:
    drop.append(rest.pop())
drop = sorted(drop)
assert len(drop) == 14 and len(set(drop)) == 14
out.write_text(json.dumps({"purpose": "half_lr: 실제 좌우·손·팔 train 29 → 15", "seed": 20261130, "by_work": plan,
                           "drop_ids": drop}, ensure_ascii=False, indent=1) + "\n")
print(json.dumps(plan, ensure_ascii=False), len(drop))
