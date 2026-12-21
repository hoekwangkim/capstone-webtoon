"""S7 결과를 인물 확대 배율 구간별로 S2와 비교한다.

쌍 배율 = 쌍의 두 그림 중 S2 대비 인물 box 가로가 더 많이 커진 쪽(build_s7_crop_bundle.py의 zoom_vs_s2).
구간은 S7 단계 보고서에 결과를 보기 전에 적은 것과 같다: <1.05, 1.05~1.5, >=1.5.
원본 대비 2배 넘게 늘린 그림(scale_vs_original > 2)이 든 쌍도 따로 본다(흐림 확인).

사용: python3 s7_zoom_bins.py <s7_crop_stats.json> --base s2_scores.json --cand s7_scores.json --out s7_zoom_bins.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

BINS = [("<1.05", 0, 1.05), ("1.05~1.5", 1.05, 1.5), (">=1.5", 1.5, float("inf"))]


def rows_of(path):
    return {(r["fold"], r["id"]): r for r in json.loads(Path(path).read_text())["rows"]}


def main(stats_path, base_path, cand_path, out_path):
    zoom, orig = defaultdict(float), defaultdict(float)
    for s in json.loads(Path(stats_path).read_text()):
        zoom[s["id"]] = max(zoom[s["id"]], s["zoom_vs_s2"])
        orig[s["id"]] = max(orig[s["id"]], s["scale_vs_original"])
    base, cand = rows_of(base_path), rows_of(cand_path)
    assert set(base) == set(cand), "S2와 S7의 쌍이 다릅니다"
    ids = {i for _, i in base}
    assert ids <= set(zoom), f"배율 기록이 없는 쌍: {sorted(ids - set(zoom))[:5]}"

    def block(keys):
        err = [k for k in keys if base[k]["group"] == "error"]
        nod = [k for k in keys if base[k]["group"] == "nodiff"]
        real = [k for k in err if base[k]["real"]]
        cnt = lambda rs, ks, f: sum(f(rs[k]) for k in ks)
        pos = lambda r: r["positive"]
        hit = lambda r: r["hit"]["근거"]
        return {"쌍": len(keys), "오류": len(err), "정상": len(nod), "실제오류": len(real),
                "오류_있음 S2→S7": [cnt(base, err, pos), cnt(cand, err, pos)],
                "오류_근거맞음 S2→S7": [cnt(base, err, hit), cnt(cand, err, hit)],
                "정상_오탐 S2→S7": [cnt(base, nod, pos), cnt(cand, nod, pos)],
                "실제오류_있음 S2→S7": [cnt(base, real, pos), cnt(cand, real, pos)],
                "실제오류_근거 S2→S7": [cnt(base, real, hit), cnt(cand, real, hit)]}

    out = {"note": "쌍 배율 = 두 그림 중 S2 대비 인물 box 가로가 더 커진 쪽. 근거 판정은 Claude가 그림 없이 함(사람 확인 아님).",
           "base": str(base_path), "cand": str(cand_path), "stats": str(stats_path), "구간": {}}
    for name, lo, hi in BINS:
        out["구간"][name] = block([k for k in base if lo <= zoom[k[1]] < hi])
    out["원본 대비 >2배 그림이 든 쌍"] = block([k for k in base if orig[k[1]] > 2])
    out["합계"] = block(list(base))
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stats")
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    main(a.stats, a.base, a.cand, a.out)
