"""방법 B 2단계: detect_sweep.py 결과를 조건별 기준값으로 잘라 1단계 통과 줄 수와 등장 수를 셉니다.
계획: docs/work/plans/task_미정_탐지확대_plan.md 「고정한 조건」
- 1단계 통과: 정답 줄 y 범위와 겹치는 조각에 남은 box가 하나라도 있음(make_pairs/score_dev와 같은 y 겹침 규칙).
- 합치기: person box를 먼저 두고, halfbody → heads 순으로 이미 남은 box와 IoU 0.5 이상이면 버립니다.
- C4(손)는 1단계 셈에만 넣고 등장 수에는 넣지 않습니다(CCIP로 짝을 못 지음).
- 고르는 규칙: C1~C3 가운데 통과 줄이 가장 많고 등장 수가 C0의 1.5배 이하인 조건. 같으면 등장이 적은 쪽.
쓰는 법: python3 analyze.py <정답지 xlsx> <tune|t44> [결과 json]
"""
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
E2E = os.path.join(HERE, "..", "end2end")
sys.path.insert(0, E2E)
import score_dev as S  # noqa: E402

HEADS_CONF, HANDS_CONF, IOU, CAP = 0.4, 0.35, 0.5, 1.5   # heads·hands는 imgutils 기본 기준값


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def kept(dets, pc, hc, use_heads):
    out = [b for b, s in dets["person"] if s >= pc]
    extra = [b for b, s in dets["halfbody"] if hc is not None and s >= hc]
    if use_heads:
        extra += [b for b, s in dets["heads"] if s >= HEADS_CONF]
    for b in extra:
        if all(iou(b, k) < IOU for k in out):
            out.append(b)
    return out


def conditions():
    yield "C0", 0.3, None, False
    for pc in (0.2, 0.1, 0.05):
        yield f"C1 p{pc}", pc, None, False
    for pc, hc in itertools.product((0.2, 0.1, 0.05), (0.5, 0.3, 0.1)):
        yield f"C2 p{pc} h{hc}", pc, hc, False
    for pc, hc in itertools.product((0.2, 0.1, 0.05), (0.5, 0.3, 0.1)):
        yield f"C3 p{pc} h{hc}", pc, hc, True


def main(xlsx, which, save=None):
    summary = json.load(open(os.path.join(E2E, "pairs_summary.json"), encoding="utf-8"))
    eps = S.episode_set("t44" if which == "t44" else "report") | (set() if which == "t44" else S.DEV)
    lines = [L for L in S.answer_lines(xlsx, summary, eps) if L["line"] not in S.PENDING]
    rows = {}
    for L in lines:
        tag = L["episode"].replace("/", "_")
        if tag not in rows:
            rows[tag] = [json.loads(x) for x in open(os.path.join(HERE, f"detect_{tag}.jsonl"), encoding="utf-8")]
    all_tags = sorted({f"{w}_ep{n:03d}" for w, n in eps})
    missing = [t for t in all_tags if not os.path.exists(os.path.join(HERE, f"detect_{t}.jsonl"))]
    assert not missing, f"탐지 결과가 없는 회차: {missing}"
    pieces = [json.loads(x) for t in all_tags for x in open(os.path.join(HERE, f"detect_{t}.jsonl"), encoding="utf-8")]

    def on_line(L):
        return [r for r in rows[L["episode"].replace("/", "_")] if r["y0"] < L["y"][1] and r["y1"] > L["y"][0]]

    res = []
    for name, pc, hc, uh in conditions():
        passed = [L["line"] for L in lines if any(kept(r["dets"], pc, hc, uh) for r in on_line(L))]
        apps = sum(len(kept(r["dets"], pc, hc, uh)) for r in pieces)
        res.append({"name": name, "person": pc, "halfbody": hc, "heads": uh, "passed": len(passed), "lines": passed, "appearances": apps})
    c0 = res[0]
    hands = [L["line"] for L in lines if L["line"] not in c0["lines"]
             and any(s >= HANDS_CONF for r in on_line(L) for _, s in r["dets"]["hands"])]
    ok = [r for r in res[1:] if r["appearances"] <= CAP * c0["appearances"]]
    best = max(ok, key=lambda r: (r["passed"], -r["appearances"])) if ok else None
    if best and best["passed"] <= c0["passed"]:
        best = None
    out = {"which": which, "lines": len(lines), "episodes": len(all_tags), "cap_appearances": round(CAP * c0["appearances"]),
           "conditions": res, "C4_hands_only_lines_beyond_C0": hands,
           "chosen": best["name"] if best else "B로는 안 됨(상한 안에서 C0보다 통과 줄이 늘지 않음)",
           "c0_missing_lines": [L["line"] for L in lines if L["line"] not in c0["lines"]],
           "line_info": {L["line"]: {"episode": L["episode"], "code": L["code"], "part": L["part"], "what": L["what"]} for L in lines}}
    for r in res:
        flag = "" if r["appearances"] <= CAP * c0["appearances"] else "  (상한 넘음)"
        print(f"{r['name']:<16} 통과 {r['passed']:>3}/{len(lines)}  등장 {r['appearances']:>6}{flag}")
    print("C0에서 빠진 줄:", out["c0_missing_lines"], "| 손으로만 잡히는 줄:", hands)
    print("고른 조건:", out["chosen"])
    if save:
        json.dump(out, open(save, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
