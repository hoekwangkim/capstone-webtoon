"""회차 전체 시험(task_22 stage 8, 44교시 13회차 1,486쌍)에서 얼굴이 안 보이는 정답 줄을 빼고 다시 센다.
뺀 줄: 83·85·86·87·88·89·91·92 (hand_only_result.jsonl에서 exclude=true인 44교시 오류 쌍, 2026-12-02 담당자 확정).
모델을 다시 돌리지 않고 stage 8 채점 결과(score_v4_*.json의 main_wo_line3)만 다시 계산한다.
뺀 줄을 맞힌 「있음」 답은 맞음도 틀림도 아닌 것으로 보고 precision 분모에서 뺀다.
1,486쌍 자체(오탐 쪽)에서 얼굴이 안 보이는 쌍은 빼지 않았다.
쓰는 법: python rescore_e2e_face_only.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = "/Users/a/Documents/Codex/2026-11-26/lo/outputs/e2e_t44_v1"
MODELS = {"학습 전": "score_v4_base.json", "train422 seed2": "score_v4_lora_seed2.json", "train70 s2": "score_v4_t70_s2.json"}

res = [json.loads(l) for l in open(os.path.join(HERE, "hand_only_result.jsonl"), encoding="utf-8")]
EX = {int(r["pair_id"].split("|")[1]) for r in res if r["set"] == "t44" and r["class"] == "error" and r["exclude"]}
out = {"excluded_lines": sorted(EX), "models": {}}
for name, f in MODELS.items():
    d = json.load(open(os.path.join(E2E, f), encoding="utf-8"))
    m = d["main_wo_line3"]
    keep = [x for x in m["found"] if x not in EX]
    yes = m["yes_answers"] - m["dup"] - (len(m["found"]) - len(keep))
    n = m["lines"] - len(EX)
    out["models"][name] = {"전체": {"found": m["found"], "lines": m["lines"], "yes": m["yes_answers"], "precision": m["precision"], "recall": m["recall"]},
                           "얼굴만": {"found": keep, "lines": n, "yes": yes, "precision": round(len(keep) / yes, 4) if yes else 0, "recall": round(len(keep) / n, 3)}}
    out["remaining_lines"] = [{k: L[k] for k in ("line", "code", "appearances", "pairs", "target_appearances")}
                              for L in d["leak"]["lines"] if L["line"] not in EX]
json.dump(out, open(os.path.join(HERE, "face_only_e2e_scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
