# 실제 오류 시험셋 「판정만」 답(out_judge_<판>_t44only.jsonl)을 채점한다. 입력은 make_judge_only.py가 만든 t44_judge_only.jsonl.
# 쓰는 법: python score_judge_only.py <답 jsonl> [결과 json]
# 「있음」 = 같은인물이 「아니오」가 아니고, 차이 「있음」이고, 종류가 없음이 아님(end2end score_dev.py와 같은 기준).
# 점수(묶음마다 따로, 지난_실험_함정 13번):
#   main (error 13 + nodiff 39):
#     쌍 단위   - 오류 쌍에 「있음」이면 TP, 차이 없음 쌍에 「있음」이면 FP. recall·precision·F1.
#     종류까지  - 오류 쌍에 정답 종류로 「있음」이면 TP. precision 분모는 모든 「있음」. 부위까지 맞은 수도 센다.
#   parting (11): 가르마 좌우. 「있음」 수와 좌우로 답한 수(recall만 낸다. 이 묶음에는 차이 없음 쌍이 따로 없다).
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))


def parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def yes(a):
    return bool(a) and a.get("같은인물") != "아니오" and a.get("차이") == "있음" and a.get("종류") not in (None, "없음")


def prf(tp, fp, n):
    r = tp / n if n else 0
    p = tp / (tp + fp) if tp + fp else 0
    # f2: recall에 precision의 4배 무게(β=2). 2026-12-01 멘토링에서 추가. 기존 f1 값은 그대로.
    return {"recall": round(r, 3), "precision": round(p, 3), "f1": round(2 * r * p / (r + p), 3) if r + p else 0,
            "f2": round(5 * r * p / (4 * p + r), 3) if 4 * p + r else 0}


def main(ans_path, save=None):
    inp = {r["key"]: r for r in map(json.loads, open(os.path.join(HERE, "t44_judge_only.jsonl"), encoding="utf-8"))}
    ans = {}
    for l in open(ans_path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            ans[r["key"]] = r
    assert set(ans) == set(inp), ("답과 입력 쌍이 다름", sorted(set(ans) ^ set(inp))[:5])
    g = {k: [] for k in ("error", "nodiff", "parting")}
    for k, r in inp.items():
        a = parse(ans[k].get("answer"))
        g[r["group"]].append((r, a))
    err, nod, par = g["error"], g["nodiff"], g["parting"]
    tp = sum(yes(a) for _, a in err)
    fp = sum(yes(a) for _, a in nod)
    tp_kind = sum(yes(a) and a.get("종류") == r["code"] for r, a in err)
    part_ok = sum(yes(a) and a.get("종류") == r["code"] and a.get("부위") == r["part"] for r, a in err)
    wrong_kind_yes = sum(yes(a) and a.get("종류") != r["code"] for r, a in err)
    res = {
        "answers": len(ans), "unparsed": sum(a is None for v in g.values() for _, a in v),
        "errors": sum("error" in r for r in ans.values()),
        "main_pair": {"error_pairs": len(err), "nodiff_pairs": len(nod), "tp": tp, "fp": fp, **prf(tp, fp, len(err))},
        "main_kind": {"tp": tp_kind, "all_yes": tp + fp, "part_ok": part_ok, "wrong_kind_yes": wrong_kind_yes,
                      **prf(tp_kind, tp + fp - tp_kind, len(err))},
        "by_code": {c: {"lines": sum(r["code"] == c for r, _ in err),
                        "yes": sum(yes(a) for r, a in err if r["code"] == c),
                        "kind_ok": sum(yes(a) and a.get("종류") == c for r, a in err if r["code"] == c)}
                    for c in sorted({r["code"] for r, _ in err})},
        "nodiff_yes_kinds": dict(Counter(a.get("종류") for _, a in nod if yes(a))),
        "parting": {"pairs": len(par), "yes": sum(yes(a) for _, a in par), "lr": sum(yes(a) and a.get("종류") == "좌우" for _, a in par)},
        "same_person_no": dict(Counter(r["group"] for k, r in inp.items() if (parse(ans[k].get("answer")) or {}).get("같은인물") == "아니오")),
        "error_answers": {str(r["row"]): {"code": r["code"], "part": r["part"], "answer": (a or {})} for r, a in err},
    }
    print(json.dumps({k: v for k, v in res.items() if k != "error_answers"}, ensure_ascii=False, indent=1))
    if save:
        json.dump(res, open(save, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
