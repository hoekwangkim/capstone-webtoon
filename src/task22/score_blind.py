"""stage 7-1 같은 그림 두 장 점검 채점. 판정은 계획서에 실행 전에 고정했습니다(docs/work/plans/task_22_stage7_synth_plan.md 7-1).
- 모델마다 묶음별 「있음」 수(정답은 모두 「차이 없음」)
- 합성 오류 컷(A)과 같은 사례 원본 컷(B)을 사례별로 짝지어 정확 McNemar
- 판정: 판정 대상 모델(control·seed2·seed3) 중 2개 이상에서 A−B ≥ 6 이고 p < 0.05 → 「편집 흔적 학습 의심」
사용: python score_blind.py <결과 폴더> name=<answers.jsonl> ... (판정 대상 이름은 --judge control,seed2,seed3)
"""
import json
import sys
from math import comb
from pathlib import Path


def mcnemar(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n)


def flagged(row):
    a = row.get("answer")
    try:
        a = json.loads(a) if isinstance(a, str) else a
    except json.JSONDecodeError:
        return None
    return a.get("같은인물") == "예" and a.get("차이") == "있음"


def main(out, specs, judge):
    res, lines = {}, []
    lines += ["| 모델 | A 합성 오류 컷 /36 | B 원본 컷 /36 | A만 있음 | B만 있음 | p | C 실제 오류 컷 /13 | D 실제 정상 컷 /39 | 형식 오류 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for spec in specs:
        name, path = spec.split("=", 1)
        rows = {r["key"]: r for r in map(json.loads, Path(path).read_text().splitlines()) if r}
        f = {k: flagged(r) for k, r in rows.items()}
        cases = sorted(k[len("blindA_"):] for k in f if k.startswith("blindA_"))
        a = sum(bool(f[f"blindA_{c}"]) for c in cases)
        b = sum(bool(f[f"blindB_{c}"]) for c in cases)
        only_a = sum(bool(f[f"blindA_{c}"]) and not f[f"blindB_{c}"] for c in cases)
        only_b = sum(bool(f[f"blindB_{c}"]) and not f[f"blindA_{c}"] for c in cases)
        p = mcnemar(only_a, only_b)
        cc = sum(bool(v) for k, v in f.items() if k.startswith("blindC_"))
        dd = sum(bool(v) for k, v in f.items() if k.startswith("blindD_"))
        bad = sum(v is None for v in f.values())
        hk_a = sum(bool(f[f"blindA_{c}"]) for c in cases if c.startswith("hk_"))
        hk_b = sum(bool(f[f"blindB_{c}"]) for c in cases if c.startswith("hk_"))
        res[name] = {"A": a, "B": b, "only_A": only_a, "only_B": only_b, "p": p, "C": cc, "D": dd, "invalid": bad,
                     "hk_A": hk_a, "hk_B": hk_b, "val_A": a - hk_a, "val_B": b - hk_b,
                     "suspect": (a - b) >= 6 and p < 0.05}
        lines.append(f"| {name} | {a} | {b} | {only_a} | {only_b} | {p:.3f} | {cc} | {dd} | {bad} |")
    hits = [n for n in judge if res.get(n, {}).get("suspect")]
    verdict = "편집 흔적 학습 의심" if len(hits) >= 2 else "흔적 학습 근거 없음"
    lines += ["", f"판정(대상 {', '.join(judge)}): {verdict} — 기준 충족 모델 {hits or '없음'}",
              "", "나눠 본 값(A/B): " + "; ".join(f"{n} 검증셋 {r['val_A']}/{r['val_B']}·히어로킬러 {r['hk_A']}/{r['hk_B']}" for n, r in res.items())]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "blind_table.md").write_text("\n".join(lines) + "\n")
    (out / "blind_scores.json").write_text(json.dumps({"results": res, "verdict": verdict, "judge": judge}, ensure_ascii=False, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    args = sys.argv[1:]
    judge = ["control", "seed2", "seed3"]
    if "--judge" in args:
        i = args.index("--judge")
        judge = args[i + 1].split(",")
        del args[i:i + 2]
    main(args[0], args[1:], judge)
