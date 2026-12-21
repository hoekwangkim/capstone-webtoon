"""옛 판정 파일(judge_strict.json·judge_lenient.json, fold|id → true/false)을 judge_v2(답 hash 포함)로 바꾼다(2026-12-04).
판정은 fold3_base_v1 답을 보고 만든 것이라, 그 답 문자열의 hash를 붙여 다른 조건의 답에 잘못 쓰이지 않게 한다.
답 문자열은 fold3_scores.json rows(옛 채점기로 fold3_base_v1 389쌍을 채점한 결과)의 "answer"에서 가져온다.
strict = hit, lenient에서만 true인 쌍(= strict의 ambiguous 목록) = ambiguous. 괴물 93·94(drop_ambiguous) 판정은 버린다.
쓰는 법: python make_judge_base_v1.py  → judge_base_v1.json
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
strict = json.loads((HERE / "judge_strict.json").read_text(encoding="utf-8"))
lenient = json.loads((HERE / "judge_lenient.json").read_text(encoding="utf-8"))
scores = json.loads((HERE / "fold3_scores.json").read_text(encoding="utf-8"))
answers = {f"{r['fold']}|{r['id']}": r["answer"] for r in scores["rows"]}
amb = set(strict["ambiguous"])
assert set(strict["judgments"]) == set(lenient["judgments"])
assert all(lenient["judgments"][k] == (strict["judgments"][k] or k in amb) for k in strict["judgments"])
drop = set(json.loads((HERE / "drop_ambiguous.json").read_text(encoding="utf-8"))["drop"])
skipped = sorted(k for k in strict["judgments"] if k not in answers)
assert all(k.split("|")[1] in drop for k in skipped), skipped  # 괴물 93·94는 389쌍 채점에 없어 판정도 버린다
judgments = {}
for k, hit in sorted(strict["judgments"].items()):
    if k in skipped:
        continue
    judgments[k] = {"answer_sha256": hashlib.sha256(answers[k].encode("utf-8")).hexdigest(), "hit": hit, "ambiguous": k in amb}
    assert not (hit and k in amb)
out = {"format": "judge_v2", "reviewer": strict["reviewer"], "rule": strict["rule"],
       "condition": "fold3_base_v1(LoRA r8·20 epoch, 3-fold)",
       "converted_from": {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in ("judge_strict.json", "judge_lenient.json", "fold3_scores.json")},
       "skipped_dropped": skipped, "judgments": judgments}
(HERE / "judge_base_v1.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(judgments), sum(v["hit"] for v in judgments.values()), sum(v["ambiguous"] for v in judgments.values()))
