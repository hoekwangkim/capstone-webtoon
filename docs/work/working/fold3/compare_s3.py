"""task_28 S3·S7: 조건 답을 S2(zero-shot 정본) 답과 같은 쌍끼리 비교한다(paired 변화표, 2026-12-05). GPU 없음.
입력: score_fold3.py 출력(같은 286쌍, judge 채움). 기준 = S2(--base), 비교 = --cand 이름=파일 여러 개.
내는 것(조건마다):
  오류 111쌍: 「있음」 수, 근거 맞음(엄격) 수, S2→조건 바뀐 쌍(잃음/얻음), 차이 없음 수
  정상 175쌍: 「있음」(오탐) 수, 그중 좌우·생성소멸, 바뀐 쌍
  실제 오류 17쌍: 「있음」·근거 맞음과 바뀐 쌍 id
  부호 검정: 바뀐 쌍만 보고 양쪽 binomial(p=0.5) 정확 검정(McNemar exact). 여러 비교를 보정하지 않은 값이라 참고로만 씀.
쓰는 법: python compare_s3.py --base s2_scores.json --cand cand1=s3_cand1_scores.json [--cand cand2=...] --out s3_compare.json
"""
import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path


def kind(row):
    try:
        a = json.loads(row["answer"])
        return a.get("종류") if isinstance(a, dict) else None
    except (TypeError, json.JSONDecodeError):
        return None


def sign_p(lost, gained):
    n = lost + gained
    if n == 0:
        return 1.0
    k = min(lost, gained)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def side(rows, base):
    """rows: id→row. base: id→row. 오류·정상·실제 오류 표."""
    ids = sorted(base)
    assert set(rows) == set(ids), "쌍이 다릅니다"
    err = [i for i in ids if base[i]["group"] == "error"]
    nod = [i for i in ids if base[i]["group"] != "error"]
    real = [i for i in err if base[i]["real"]]

    def flip(sel, f):
        lost = [i for i in sel if f(base[i]) and not f(rows[i])]
        gained = [i for i in sel if not f(base[i]) and f(rows[i])]
        return lost, gained

    pos = lambda r: r["positive"]
    hit = lambda r: bool(r["hit"].get("근거"))
    out = {}
    l, g = flip(err, pos)
    out["오류_있음"] = {"base": sum(pos(base[i]) for i in err), "cand": sum(pos(rows[i]) for i in err), "잃음": len(l), "얻음": len(g), "p": round(sign_p(len(l), len(g)), 4)}
    l, g = flip(err, hit)
    out["오류_근거맞음"] = {"base": sum(hit(base[i]) for i in err), "cand": sum(hit(rows[i]) for i in err), "잃음": len(l), "얻음": len(g), "p": round(sign_p(len(l), len(g)), 4)}
    l, g = flip(nod, pos)
    out["정상_오탐"] = {"base": sum(pos(base[i]) for i in nod), "cand": sum(pos(rows[i]) for i in nod), "없어짐": len(l), "새로생김": len(g), "p": round(sign_p(len(l), len(g)), 4),
                      "종류_base": dict(Counter(kind(base[i]) for i in nod if pos(base[i]))), "종류_cand": dict(Counter(kind(rows[i]) for i in nod if pos(rows[i])))}
    out["오류_있음_종류_cand"] = dict(Counter(kind(rows[i]) for i in err if pos(rows[i])))
    l, g = flip(real, pos)
    lh, gh = flip(real, hit)
    out["실제오류"] = {"n": len(real), "있음_base": sum(pos(base[i]) for i in real), "있음_cand": sum(pos(rows[i]) for i in real),
                     "근거_base": sum(hit(base[i]) for i in real), "근거_cand": sum(hit(rows[i]) for i in real),
                     "있음_잃음": l, "있음_얻음": g, "근거_잃음": lh, "근거_얻음": gh}
    n_err, n_nod = len(err), len(nod)
    tp, fp = out["오류_있음"]["cand"], out["정상_오탐"]["cand"]
    out["요약"] = {"있음_precision": round(tp / (tp + fp), 3) if tp + fp else None, "있음_recall": round(tp / n_err, 3),
                 "근거_recall": round(out["오류_근거맞음"]["cand"] / n_err, 3), "정상_오탐률": round(fp / n_nod, 3),
                 "우연_precision(오류 비율)": round(n_err / (n_err + n_nod), 3)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", action="append", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    key = lambda r: f'{r["fold"]}|{r["id"]}'
    base = {key(r): r for r in json.loads(Path(a.base).read_text())["rows"]}
    res = {"base": a.base, "note": "같은 쌍끼리 비교. 근거 판정은 Claude가 그림 없이 함(사람 확인 아님). p는 보정 안 한 참고값.", "cands": {}}
    for c in a.cand:
        name, path = c.split("=", 1)
        rows = {key(r): r for r in json.loads(Path(path).read_text())["rows"]}
        res["cands"][name] = {"file": path, **side(rows, base)}
    res["base_summary"] = side(base, base)["요약"]
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
