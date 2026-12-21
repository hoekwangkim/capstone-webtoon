"""task_28 S1·S2b: 3-fold 답의 실패 원인을 나눈다. GPU 없음.
입력: score_fold3.py 출력(judge_v2로 채점해 rows[].hit에 근거·근거_애매포함이 있는 것), ../box_size.json
출력: --out(기본 s1_summary.json)
분류(오류 쌍, 하나에만 들어감):
  다른 인물      : 같은인물 = 아니오
  차이 없음      : 위가 아니고, 차이 ≠ 있음 이거나 종류 ∉ {좌우, 생성소멸}  (score_fold3.positive와 같은 기준)
  있음·부위 틀림 : 「있음」이지만 근거 판정 false (ambiguous 포함, 따로 셈)
  있음·부위 맞음 : 근거 판정 true
인물 box 크기 구간(결과 보기 전에 고정): box_size.json rows[].sides[].now(지금 모델이 보는 렌더 그림의 빨간 box 가로·세로 px).
  쌍 크기 = 두 장 중 작은 쪽의 min(가로, 세로). 구간 <200 / 200~400 / ≥400.
쓰는 법: python3 analyze_s1.py --scores <score_fold3 출력> [--out 파일] [--expect-error N --expect-nodiff N]
  2026-12-03 S1(389쌍, fold3_base_v1): score_fold3.py <runs/fold3_base_v1> <fold3_v2> --judge ../judge_base_v1.json --keep-review 출력 → 오류 179·정상 210.
v2(2026-12-04, 계획서 S2b): 389쌍·옛 judge 파일 고정을 없애고 채점 결과 파일을 받는다. 쌍 수 검사는 --expect-*로 준다.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
F3 = HERE.parent
CATS = ["다른 인물", "차이 없음", "있음·부위 틀림", "있음·부위 맞음"]
BINS = ["<200", "200~400", "≥400"]


def parse(ans):
    try:
        a = json.loads(ans)
        return a if isinstance(a, dict) else None
    except (TypeError, json.JSONDecodeError):
        return None


def positive(a):
    return a.get("같은인물") != "아니오" and a.get("차이") == "있음" and a.get("종류") in ("좌우", "생성소멸")


def table(recs, field, keys=None):
    t = defaultdict(Counter)
    for x in recs:
        t[x[field] if not callable(field) else field(x)][x["cat"]] += 1
    ks = keys or sorted(t, key=lambda k: -sum(t[k].values()))
    return {str(k): {"n": sum(t[k].values()), **{c: t[k][c] for c in CATS}} for k in ks if k in t}


def main(scores_path, out_path, expect_error=None, expect_nodiff=None):
    scores = json.loads(Path(scores_path).read_text(encoding="utf-8"))
    assert scores.get("judge_files"), "judge_v2로 채점한 score_fold3.py 출력이어야 합니다(근거 판정 필요)"
    box = {(r["fold"], r["id"]): r for r in json.loads((F3 / "box_size.json").read_text())["rows"]}
    rows = scores["rows"]

    def size_bin(r):
        s = min(min(x["now"]) for x in box[(r["fold"], r["id"])]["sides"])
        return s, ("<200" if s < 200 else "200~400" if s < 400 else "≥400")

    malformed, out_err, out_nod = [], [], []
    for r in rows:
        key = f"{r['fold']}|{r['id']}"
        a = parse(r["answer"])
        if a is None:
            malformed.append(key)
            continue
        px, b = size_bin(r)
        pos = positive(a)
        assert pos == r["positive"], key
        rec = {"key": key, "work": r["work"], "real": r["real"], "src": r["src"], "size_px": px, "size_bin": b,
               "pred": {k: a.get(k) for k in ("같은인물", "차이", "종류", "부위", "소품", "근거")}, "gold": r["gold"]}
        if r["group"] == "error":
            if a.get("같은인물") == "아니오":
                c = "다른 인물"
            elif not pos:
                c = "차이 없음"
            else:
                c = "있음·부위 맞음" if r["hit"]["근거"] else "있음·부위 틀림"
            rec["cat"] = c
            rec["ambiguous"] = bool(r["hit"]["근거_애매포함"] and not r["hit"]["근거"])
            out_err.append(rec)
        else:
            rec["positive"] = pos
            out_nod.append(rec)

    n_err, n_nod = len(out_err), len(out_nod)
    if expect_error is not None:
        assert n_err == expect_error, (n_err, expect_error)
    if expect_nodiff is not None:
        assert n_nod == expect_nodiff, (n_nod, expect_nodiff)
    cat_n = Counter(x["cat"] for x in out_err)
    assert sum(cat_n.values()) == n_err
    wrong = [x for x in out_err if x["cat"] == "있음·부위 틀림"]
    fp = [x for x in out_nod if x["positive"]]

    summary = {
        "기준": {"scores": str(scores_path), "judge_files": scores["judge_files"], "judge": scores.get("judge"),
                "rows": len(rows), "error": n_err, "nodiff": n_nod, "malformed": len(malformed), "malformed_keys": malformed,
                "size_field": "box_size.json rows[].sides[].now, 쌍 크기 = 두 장 중 작은 쪽의 min(가로,세로) px"},
        "오류_분류": {c: cat_n[c] for c in CATS},
        "오류_분류_ambiguous_포함수": sum(x["ambiguous"] for x in out_err),
        "오류_작품별": table(out_err, "work"),
        "오류_정답종류별": table(out_err, lambda x: x["gold"]["종류"]),
        "오류_실제·합성별": table(out_err, lambda x: "실제" if x["real"] else "합성"),
        "오류_인물box크기별": table(out_err, "size_bin", BINS),
        "오류_정답부위별": table(out_err, lambda x: x["gold"]["부위"]),
        "부위틀림_상세": {
            "n": len(wrong),
            "종류_일치": sum(x["pred"]["종류"] == x["gold"]["종류"] for x in wrong),
            "부위_일치": sum(x["pred"]["부위"] == x["gold"]["부위"] for x in wrong),
            "ambiguous": sum(x["ambiguous"] for x in wrong),
            "예측종류×정답종류": Counter(f"{x['pred']['종류']}←{x['gold']['종류']}" for x in wrong),
            "예측부위": Counter(x["pred"]["부위"] for x in wrong),
        },
        "다른인물_정답부위": Counter(x["gold"]["부위"] for x in out_err if x["cat"] == "다른 인물"),
        "있음_답_예측종류(오류쌍)": Counter(x["pred"]["종류"] for x in out_err if x["cat"].startswith("있음")),
        "정답종류_분포(오류쌍)": Counter(x["gold"]["종류"] for x in out_err),
        "정상": {
            "n": n_nod,
            "오탐": len(fp),
            "다른인물_답": sum(x["pred"]["같은인물"] == "아니오" for x in out_nod),
            "오탐_예측종류": Counter(x["pred"]["종류"] for x in fp),
            "오탐_예측부위": Counter(x["pred"]["부위"] for x in fp),
            "오탐_예측소품_상위": Counter(x["pred"]["소품"] for x in fp).most_common(15),
            "오탐_작품별": {w: f"{sum(x['work'] == w for x in fp)}/{sum(x['work'] == w for x in out_nod)}" for w in sorted({x['work'] for x in out_nod})},
            "오탐_출처별": {s: f"{sum(x['src'] == s for x in fp)}/{sum(x['src'] == s for x in out_nod)}" for s in sorted({x['src'] for x in out_nod})},
            "오탐_인물box크기별": {b: f"{sum(x['size_bin'] == b for x in fp)}/{sum(x['size_bin'] == b for x in out_nod)}" for b in BINS},
        },
        "오류쌍_있음비율_작품별": {w: f"{sum(x['work'] == w and x['cat'].startswith('있음') for x in out_err)}/{sum(x['work'] == w for x in out_err)}" for w in sorted({x['work'] for x in out_err})},
        "rows_error": out_err,
        "rows_nodiff_fp": fp,
    }
    pos_all = [x for x in out_err if x["cat"].startswith("있음")] + fp
    gold_train = {F: {r["gold"]["근거"] for r in rows if r["fold"] != F and r["group"] == "error"} for F in "ABC"}
    summary["부가"] = {
        "차이없음_근거_서로다른문장수": len({x["pred"]["근거"] for x in out_err if x["cat"] == "차이 없음"}),
        "차이없음_근거_예": Counter(x["pred"]["근거"] for x in out_err if x["cat"] == "차이 없음").most_common(1),
        "있음답_수(오류+정상)": len(pos_all),
        "있음답_근거가_다른fold_정답문장과_같음": sum(x["pred"]["근거"] in gold_train[x["key"][0]] for x in pos_all),
        "있음답_양식자리표시_복사(소품 이름·무늬 이름)": sum(any(t in (x["pred"]["근거"] or "") + (x["pred"]["소품"] or "") for t in ("소품 이름", "무늬 이름")) for x in pos_all),
        "한자·키릴·긴영단어_섞인_답(오류 전체+정상 오탐)": sum(bool(re.search(r"[一-鿿Ѐ-ӿ]|[A-Za-z]{4,}", (x["pred"]["근거"] or "") + (x["pred"]["소품"] or ""))) for x in out_err + fp),
    }
    assert sum(summary["정상"]["오탐_예측종류"].values()) == len(fp)
    for k in ("오류_작품별", "오류_정답종류별", "오류_실제·합성별", "오류_인물box크기별", "오류_정답부위별"):
        assert sum(v["n"] for v in summary[k].values()) == n_err, k
    Path(out_path).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("rows")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default=str(HERE / "s1_summary.json"))
    ap.add_argument("--expect-error", type=int)
    ap.add_argument("--expect-nodiff", type=int)
    a = ap.parse_args()
    main(a.scores, a.out, a.expect_error, a.expect_nodiff)
