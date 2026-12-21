"""팀원 확인 페이지 답(human_check_answers.json)을 hand_only_result.jsonl에 합친다.
답 yes = 두 테두리 모두 얼굴 보임, no = 아님, unsure = 모르겠음. 확인 안 한 쌍은 human=null.
exclude: H·B이거나 사람이 no라고 답하면 true(2026-12-02 담당자 확정).
쓰는 법: python apply_human_check.py
"""
import collections
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ans = json.load(open(os.path.join(HERE, "human_check_answers.json"), encoding="utf-8"))["ans"]
sample = json.load(open(os.path.join(HERE, "hand_only_check_sample.json"), encoding="utf-8"))["pairs"]
human = {(p["set"], p["pair_id"]): ans.get(p["id"] + "_t") for p in sample}

path = os.path.join(HERE, "hand_only_result.jsonl")
rows = [json.loads(l) for l in open(path, encoding="utf-8")]
for r in rows:
    h = human.get((r["set"], r["pair_id"]))
    r["human"] = h
    r["human_checked"] = h is not None
    r["human_reviewer"] = "박세인" if h is not None else None
    # 확정 규칙(2026-12-02 담당자): H·B는 뺌, 사람이 「아님」이라 한 쌍도 뺌. 확인 안 한 F는 유지.
    r["exclude"] = r["judge"] in ("H", "B") or h == "no"
with open(path, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

tab = collections.Counter((r["judge"], r["human"]) for r in rows if r["human_checked"])
for k, v in sorted(tab.items()):
    print(k, v)
