"""3-fold held-out 답을 채점한다. 세 fold를 합친 값이 결론이고, fold별 값은 참고다(ADR 결정 8, 2026-12-03).
정답으로 치는 기준을 다섯 단계로 낸다. 위로 갈수록 느슨하다.
  있음        : 오류 쌍에 「있음」(같은인물≠아니오, 차이=있음, 종류∈좌우·생성소멸)이라고 답함
  종류        : 위 + 종류가 정답과 같음
  종류·부위   : 위 + 부위가 정답과 같음(자동, 근거 글은 안 봄)
  근거        : 위 「있음」 답 중 근거가 실제 오류를 가리킨다고 판정된 것(judge 파일이 있을 때만, 엄격)
  근거_애매포함 : 근거 + 글만으로 같은 물건인지 가릴 수 없다고 한 것(ambiguous)
precision = 정답으로 친 답 / 「있음」 답 전체(차이 없음 쌍의 「있음」 + 오류 쌍의 틀린 「있음」 포함).
쓰는 법: python score_fold3.py <runs 폴더> <fold3 데이터 폴더> [--judge J.json ...] [--out 파일] [--expect-n N] [--keep-review]
  runs 폴더 = <F>/t44_v4_nosheet/answers.jsonl 이 fold마다 있는 곳(Drive runs/<tag>, task_28 S2는 <launch root>/S2_zeroshot).
뺀 쌍: drop_ambiguous.json(괴물 93·94)은 늘 빼고, review_drop.json(팀원 검토 X, 2026-12-04)은 --keep-review가 없으면 뺀다.
v3(2026-12-04, task_28 계획서 Codex 검토 7라운드 반영):
- folds.json의 fold마다 답 파일이 있어야 하고, 뺀 쌍을 제외한 답 key 집합이 그 fold 평가 metadata와 정확히 같아야 한다(빠짐·중복·남는 쌍이면 실패).
  --expect-n을 주면 채점한 쌍 수가 그 값이어야 한다(v3는 286).
- judge 파일은 judge_v2 형식만 받는다: {"format":"judge_v2", "reviewer", "rule", "judgments": {"<fold>|<id>": {"answer_sha256", "hit", "ambiguous"}}}.
  answer_sha256 = 그 답 문자열(answers.jsonl의 "answer")의 UTF-8 SHA-256. 판정은 답이 글자까지 같을 때만 쓴다.
  여러 파일을 주면 (key, answer_sha256)로 찾는다(조건이 달라도 답이 같으면 재사용). 같은 답에 판정이 엇갈리면 실패.
- 오류 쌍 「있음」 답 중 판정이 없는 것이 있으면 <out>.judge_todo.json(judge_v2 모양, hit·ambiguous = null, 정답·답 글 포함)을 쓰고 실패한다.
  그 파일의 hit·ambiguous를 채우면 그대로 --judge로 넣을 수 있다.
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

LEVELS = ["있음", "종류", "종류·부위", "근거", "근거_애매포함"]
JUDGE_LEVELS = {"근거", "근거_애매포함"}
FIELDS = ("같은인물", "차이", "종류", "부위", "소품", "근거")


def positive(ans):
    try:
        a = json.loads(ans)
    except (TypeError, json.JSONDecodeError):
        return None
    if not isinstance(a, dict) or a.get("같은인물") == "아니오" or a.get("차이") != "있음" or a.get("종류") not in ("좌우", "생성소멸"):
        return None
    return a


def answer_sha(ans):
    return hashlib.sha256(ans.encode("utf-8")).hexdigest()


def prf(tp, pos, n):
    p = tp / pos if pos else 0.0
    r = tp / n if n else 0.0
    return {"tp": tp, "positive_answers": pos, "n_error": n, "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}


def load_judges(paths):
    """judge_v2 파일들을 (key, answer_sha256) → {hit, ambiguous}로 합친다."""
    table, reviewers = {}, []
    for path in paths:
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        if j.get("format") != "judge_v2":
            raise SystemExit(f"judge_v2 형식이 아닙니다: {path} (옛 judge_strict.json은 judge_base_v1.json으로 바뀜)")
        reviewers.append(j.get("reviewer"))
        for key, v in j["judgments"].items():
            if not isinstance(v.get("hit"), bool) or not isinstance(v.get("ambiguous"), bool):
                raise SystemExit(f"판정이 비어 있습니다: {path} {key}")
            if v["hit"] and v["ambiguous"]:
                raise SystemExit(f"hit와 ambiguous가 함께 true입니다: {path} {key}")
            k = (key, v["answer_sha256"])
            new = {"hit": v["hit"], "ambiguous": v["ambiguous"]}
            if k in table and table[k] != new:
                raise SystemExit(f"같은 답에 판정이 엇갈립니다: {key}")
            table[k] = new
    return table, reviewers


def main(runs, data, judge_paths=(), out_path=None, keep_review=False, expect_n=None):
    runs, data = Path(runs), Path(data)
    out_file = Path(out_path) if out_path else Path(__file__).with_name("fold3_scores.json")
    judges, reviewers = load_judges(judge_paths) if judge_paths else (None, [])
    folds = json.loads((data / "folds.json").read_text())
    drop = json.loads(Path(__file__).with_name("drop_ambiguous.json").read_text())["drop"]   # 애매한 쌍(괴물 등, 2026-12-03)
    review = {} if keep_review else json.loads(Path(__file__).with_name("review_drop.json").read_text())["drop"]
    gone = set(drop) | set(review)
    rows, todo, stale = [], {}, 0
    for F in folds:
        f = runs / F / "t44_v4_nosheet/answers.jsonl"
        if not f.exists():
            raise SystemExit(f"fold {F}의 답이 없습니다: {f}")
        meta = {m["id"]: m for m in map(json.loads, (data / f"eval_{F}/t44.metadata.jsonl").read_text().splitlines())}
        answers = [x for x in map(json.loads, f.read_text().splitlines()) if x["key"] not in gone]
        keys = [x["key"] for x in answers]
        want = set(meta) - gone
        if len(keys) != len(set(keys)) or set(keys) != want:
            raise SystemExit(f"fold {F} 답 key가 평가 쌍과 다릅니다: 답 {len(keys)}개(중복 {len(keys) - len(set(keys))}), "
                             f"빠짐 {len(want - set(keys))}, 남음 {len(set(keys) - want)}")
        for x in answers:
            m = meta[x["key"]]
            a = positive(x["answer"])
            g = m["assistant_target"]
            hit = {"있음": a is not None and m["group"] == "error"}
            hit["종류"] = hit["있음"] and a["종류"] == g["종류"]
            hit["종류·부위"] = hit["종류"] and a["부위"] == g["부위"]
            key = f"{F}|{x['key']}"
            sha = answer_sha(x["answer"])
            if judges is not None:
                v = judges.get((key, sha))
                if hit["있음"] and v is None:
                    stale += any(k == key for k, _ in judges)
                    todo[key] = {"answer_sha256": sha, "hit": None, "ambiguous": None,
                                 "gold": {k: g.get(k) for k in ("종류", "부위", "소품", "근거")},
                                 "pred": {k: a.get(k) for k in ("종류", "부위", "소품", "근거")}}
                hit["근거"] = bool(hit["있음"] and v and v["hit"])
                hit["근거_애매포함"] = bool(hit["있음"] and v and (v["hit"] or v["ambiguous"]))
            rows.append({"fold": F, "id": x["key"], "group": m["group"], "work": m["work"], "real": m["real"], "src": m["src"],
                         "positive": a is not None, "hit": hit, "answer": x["answer"], "answer_sha256": sha, "gold": g})
    if todo:
        tf = out_file.with_suffix(".judge_todo.json")
        tf.write_text(json.dumps({"format": "judge_v2", "reviewer": None, "rule": "fold3/judge_base_v1.json의 rule과 같게",
                                  "judgments": todo}, ensure_ascii=False, indent=1), encoding="utf-8")
        raise SystemExit(f"판정이 없는 「있음」 답 {len(todo)}개(그중 같은 쌍의 다른 답에 대한 판정만 있던 것 {stale}개) → {tf}")
    if expect_n is not None and len(rows) != expect_n:
        raise SystemExit(f"채점한 쌍 {len(rows)}개 ≠ 기대 {expect_n}개")
    levels = [lv for lv in LEVELS if lv not in JUDGE_LEVELS or judges is not None]
    out = {"folds_scored": sorted({r["fold"] for r in rows}), "judge": reviewers or None, "judge_files": [str(p) for p in judge_paths],
           "dropped": sorted(drop), "dropped_review": len(review), "n_pairs": len(rows),
           "answers_sha256": {F: hashlib.sha256((runs / F / "t44_v4_nosheet/answers.jsonl").read_bytes()).hexdigest() for F in folds}}

    def block(sel):
        err = [r for r in sel if r["group"] == "error"]
        pos = sum(r["positive"] for r in sel)
        nod = [r for r in sel if r["group"] == "nodiff"]
        res = {lv: prf(sum(r["hit"][lv] for r in err), pos, len(err)) for lv in levels}
        res["nodiff_false_positive"] = f"{sum(r['positive'] for r in nod)}/{len(nod)}"
        return res

    out["합계"] = block(rows)
    out["합계_실제오류만"] = block([r for r in rows if r["group"] == "nodiff" or r["real"]])
    out["fold별"] = {F: block([r for r in rows if r["fold"] == F]) for F in out["folds_scored"]}
    out["작품별_recall"] = {}
    by = defaultdict(list)
    for r in rows:
        if r["group"] == "error":
            by[r["work"]].append(r)
    for w, rs in by.items():
        out["작품별_recall"][w] = {lv: f"{sum(r['hit'][lv] for r in rs)}/{len(rs)}" for lv in levels}
    out["rows"] = rows
    out_file.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("data")
    ap.add_argument("--judge", action="append", default=[], help="judge_v2 파일(여러 번 줄 수 있음)")
    ap.add_argument("--out")
    ap.add_argument("--expect-n", type=int)
    ap.add_argument("--keep-review", action="store_true", help="팀원 검토 X 쌍도 채점(v2 389쌍 기준 재현용)")
    a = ap.parse_args()
    main(a.runs, a.data, a.judge, a.out, a.keep_review, a.expect_n)
