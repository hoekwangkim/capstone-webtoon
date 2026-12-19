"""task_28 S6: 정답 위치 표시(A mark)·정답 위치 확대(B roi)를 같은 40쌍의 S2·S7과 비교한다.
쓰는 법: python s6_compare.py --sample s6_roi_sample.json --labels s6_roi_labels.json \
          --cond S2=s2_scores.json --cond S7=s7_scores.json --cond S6A=s6a_scores.json --cond S6B=s6b_scores.json \
          [--base S2] --out s6_compare.json
- 각 scores 파일은 score_fold3.py 출력(rows 포함). 40쌍 밖의 행은 버리고, 40쌍이 모두 있어야 한다.
- 크기 구간: ROI 긴 변(S2 렌더 그림 px)을 두 그림 중 짧은 쪽으로 잡는다(s6_roi_sample.json size_bins와 같음).
- 짝 비교: --base 조건 대비 「있음」·「근거」를 얻음/잃음으로 세고 양측 sign test p를 낸다.
"""
import argparse
import json
from math import comb
from pathlib import Path


def sign_p(a, b):
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return round(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def same_person_no(ans):
    try:
        a = json.loads(ans)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(a, dict) and a.get("같은인물") == "아니오"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--cond", action="append", required=True, help="이름=scores.json")
    ap.add_argument("--base", default="S2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    sample = json.loads(Path(a.sample).read_text())
    ids = {f"{x['fold']}|{x['id']}" for x in sample["ids"]}
    bins = sample["size_bins"]["bins"]
    labels = {f"{x['fold']}|{x['id']}": x for x in json.loads(Path(a.labels).read_text())["labels"]}
    keys = set(labels)
    assert keys == ids and len(keys) == 40, "표본 40쌍과 라벨이 다릅니다"

    def size_bin(k):
        s = min(max(r[2] - r[0], r[3] - r[1]) for r in labels[k]["roi"])
        for name, lo, hi in bins:
            if s >= lo and (hi is None or s < hi):
                return name
        raise ValueError(k)

    conds = {}
    for c in a.cond:
        name, path = c.split("=", 1)
        rows = {f"{r['fold']}|{r['id']}": r for r in json.loads(Path(path).read_text())["rows"]}
        sel = {k: rows[k] for k in keys if k in rows}
        if set(sel) != keys:
            raise SystemExit(f"{name}: 40쌍 중 빠진 쌍 {sorted(keys - set(sel))}")
        if any(r["group"] != "error" for r in sel.values()):
            raise SystemExit(f"{name}: 오류 쌍이 아닌 행이 섞였습니다")
        conds[name] = sel

    gold_kind = {k: next(iter(conds.values()))[k]["gold"]["종류"] for k in keys}
    sbin = {k: size_bin(k) for k in keys}
    groups = {"전체": sorted(keys)}
    for kind in sorted(set(gold_kind.values())):
        groups[f"종류={kind}"] = sorted(k for k in keys if gold_kind[k] == kind)
    for name, _, _ in bins:
        groups[f"크기={name}"] = sorted(k for k in keys if sbin[k] == name)

    def count(sel, ks):
        return {"n": len(ks),
                "있음": sum(sel[k]["hit"]["있음"] for k in ks),
                "종류": sum(sel[k]["hit"]["종류"] for k in ks),
                "근거": sum(sel[k]["hit"]["근거"] for k in ks),
                "근거_애매포함": sum(sel[k]["hit"]["근거_애매포함"] for k in ks),
                "같은인물_아니오": sum(same_person_no(sel[k]["answer"]) for k in ks)}

    out = {"n_pairs": 40, "base": a.base, "size_bin_rule": sample["size_bins"]["basis"],
           "표": {g: {c: count(sel, ks) for c, sel in conds.items()} for g, ks in groups.items()},
           "짝비교": {}, "쌍별": {}}
    base = conds[a.base]
    for c, sel in conds.items():
        if c == a.base:
            continue
        res = {}
        for lv in ("있음", "근거"):
            gain = sorted(k for k in keys if sel[k]["hit"][lv] and not base[k]["hit"][lv])
            lose = sorted(k for k in keys if base[k]["hit"][lv] and not sel[k]["hit"][lv])
            res[lv] = {"얻음": len(gain), "잃음": len(lose), "p": sign_p(len(gain), len(lose)), "얻은쌍": gain, "잃은쌍": lose}
        out["짝비교"][f"{c}_vs_{a.base}"] = res
    for k in sorted(keys):
        out["쌍별"][k] = {"종류": gold_kind[k], "크기": sbin[k],
                         **{c: ("근거" if sel[k]["hit"]["근거"] else "애매" if sel[k]["hit"]["근거_애매포함"]
                                else "있음" if sel[k]["hit"]["있음"] else "아니오" if same_person_no(sel[k]["answer"]) else "없음")
                            for c, sel in conds.items()}}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for g, t in out["표"].items():
        print(g, {c: f"있음{v['있음']} 근거{v['근거']}(+애매{v['근거_애매포함'] - v['근거']}) 아니오{v['같은인물_아니오']}" for c, v in t.items()})
    for c, r in out["짝비교"].items():
        print(c, {lv: f"+{v['얻음']}/-{v['잃음']} p={v['p']}" for lv, v in r.items()})


if __name__ == "__main__":
    main()
