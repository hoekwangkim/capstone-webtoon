"""확대 쌍 추론 결과(zoom_check_v1)를 정리한다.
1) z0(기존 그림) 답이 저장된 44교시 답과 같은지 본다(재현 확인).
2) 확대 단계별로 「있음」 답 수를 센다. 「있음」 규칙은 rescore_face_only.positive와 같다.
쓰는 법: python score_zoom_check.py  → zoom_check_scores.json
"""
import json
import os
from collections import defaultdict

import rescore_face_only as r

HERE = os.path.dirname(os.path.abspath(__file__))
Z = r.O + "/zoom_check_v1"
OLD = {"control": r.T44["train422 control"], "seed2": r.T44["train422 seed2"], "seed3": r.T44["train422 seed3"],
       "t70_s1": r.T44["train70 s1"], "t70_s2": r.T44["train70 s2"], "t70_s3": r.T44["train70 s3"]}
FIELDS = ["같은인물", "차이", "종류", "부위", "소품"]
LEVEL = {"z0": "기존 그림", "z1": "인물 확대", "z2": "오류 부위 확대", "z2f": "얼굴 부위 확대(대조)"}

meta = {m["id"]: m for m in map(json.loads, open(Z + "/bundle/t44.metadata.jsonl", encoding="utf-8"))}
out = {"gpu": open(Z + "/run/gpu.txt").read().strip(), "repro": {}, "answers": {}, "yes_counts": {}}
cnt = defaultdict(lambda: [0, 0])
for m, old_path in OLD.items():
    new = {x["key"]: x for x in map(json.loads, open(f"{Z}/run/{m}/answers.jsonl", encoding="utf-8"))}
    old = {x["key"]: x for x in map(json.loads, open(old_path, encoding="utf-8"))}
    z0 = [k for k in new if k.startswith("z0|")]
    out["repro"][m] = {"pairs": len(z0),
                       "decision_field_matches": sum(all(json.loads(new[k]["answer"]).get(f) == json.loads(old[meta[k]["source_id"]]["answer"]).get(f)
                                                         for f in FIELDS) for k in z0),
                       "exact_matches": sum(new[k]["answer"] == old[meta[k]["source_id"]]["answer"] for k in z0)}
    for k, x in new.items():
        a = json.loads(x["answer"])
        yes = r.positive(x["answer"])
        out["answers"].setdefault(k, {"group": meta[k]["group"]})[m] = {"있음": yes, "부위": a.get("부위"), "소품": a.get("소품"), "근거": a.get("근거")}
        c = cnt[(meta[k]["group"], k.split("|")[0])]
        c[0] += yes is not None
        c[1] += 1
out["yes_counts"] = {f"{g} {LEVEL[z]}": f"{a}/{b}" for (g, z), (a, b) in sorted(cnt.items())}
json.dump(out, open(os.path.join(HERE, "zoom_check_scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({"gpu": out["gpu"], "repro": out["repro"], "yes_counts": out["yes_counts"]}, ensure_ascii=False, indent=1))
