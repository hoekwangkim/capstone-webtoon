"""4.6절의 무작위 비교값 계산 (2026-12-18).

44교시 13회차 1,486쌍의 답을 쌍 사이에서 섞어, 관찰한 줄 수 이상을 찾는 비율을 셉니다.
채점은 working/end2end/score_dev.py의 score()를 그대로 씁니다.

사용: /opt/anaconda3/bin/python check_permutation.py <judge_v4_*.jsonl이 있는 폴더> [시행 수]
"""
import json
import random
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "working/end2end"))
import score_dev as S  # noqa: E402

folder, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 10000
lines = [{"line": x["row"], "episode": x["episode"], "code": x["code"], "y": x["y"], "part": x["part"]} for x in S.T44["lines"]]
for name in ("base", "lora_seed2", "t70_s2"):
    rows = [json.loads(l) for l in open(folder / f"judge_v4_{name}.jsonl", encoding="utf-8") if l.strip()]
    for r in rows:
        r["parsed"] = S.parse(r.get("answer"))
    obs = len(S.score(rows, lines)["found"])
    answers = [r["parsed"] for r in rows]
    rng = random.Random(20261126)
    found = []
    for _ in range(n):
        rng.shuffle(answers)
        for r, a in zip(rows, answers):
            r["parsed"] = a
        found.append(len(S.score(rows, lines)["found"]))
    print(f"{name}: 관찰 {obs}줄, 무작위 평균 {sum(found) / n:.2f}줄, {obs}줄 이상 {sum(f >= obs for f in found)}/{n}")
