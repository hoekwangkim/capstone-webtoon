# model 답을 정답과 대조한다.
# 쓰는 법: python score.py <dev|test> <out.jsonl> [두 번째 실행 out.jsonl]
# 조건 A: 답 그대로 인물 기준 손. 조건 B: B1(몸이 향한 곳) + B2(화면 기준 쪽)를 규칙으로 인물 기준 손으로 바꾼다.
#   앞: 화면 왼쪽 = 인물의 오른손. 뒤: 화면 왼쪽 = 인물의 왼손. 옆이나 그 밖의 답: 판정 불가(틀린 것으로 센다).
# 정답은 targets.csv의 normal_side, error_side (오류 목록에서 가져온 것, 사람 2명 확인 전).
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def side(a):
    if "없" in a: return "none"
    l, r = "왼" in a, "오른" in a
    return "L" if l and not r else "R" if r and not l else "?"


def facing(a):
    for k, v in (("앞", "front"), ("뒤", "back"), ("옆", "side")):
        if k in a: return v
    return "?"


def rule(face, scr):
    if scr not in ("L", "R"): return scr                    # none 또는 ?
    if face == "front": return "R" if scr == "L" else "L"
    if face == "back": return scr
    return "undecided"


def load(p):
    return {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(p, encoding="utf-8") if l.strip()}


def main(split, out1, out2=None):
    rows = [r for r in csv.DictReader(open(os.path.join(HERE, "targets.csv"), encoding="utf-8")) if r["use"] == "yes" and r["split"] == split]
    ans = load(out1); res = []
    for r in rows:
        for kind, gold in (("n", r["normal_side"]), ("e", r["error_side"])):
            k = f"r{int(r['row']):03d}_{kind}"
            a = side(ans[k + "_A"]); f = facing(ans[k + "_B1"]); s = side(ans[k + "_B2"]); b = rule(f, s)
            res.append({"cut": k, "work": r["work"], "gold": gold, "A": a, "B1": f, "B2": s, "B": b, "A_ok": a == gold, "B_ok": b == gold})
    n = len(res)
    print(f"{split}: 줄 {len(rows)}, 컷 {n}")
    print(f"조건 A 정답률 {sum(x['A_ok'] for x in res)}/{n} = {sum(x['A_ok'] for x in res) / n:.3f}")
    print(f"조건 B 정답률 {sum(x['B_ok'] for x in res)}/{n} = {sum(x['B_ok'] for x in res) / n:.3f}")
    cnt = lambda key: {v: sum(1 for x in res if x[key] == v) for v in sorted({x[key] for x in res})}
    print("A 답 분포", cnt("A"), "| B1", cnt("B1"), "| B2", cnt("B2"), "| B", cnt("B"), "| 정답", cnt("gold"))
    for w in sorted({x["work"] for x in res}):
        s = [x for x in res if x["work"] == w]
        print(f"  {w}: 컷 {len(s)}, A {sum(x['A_ok'] for x in s)}, B {sum(x['B_ok'] for x in s)}")
    pair = lambda key: sum(1 for i in range(0, n, 2) if res[i][key] in ("L", "R") and res[i + 1][key] in ("L", "R") and res[i][key] != res[i + 1][key])
    print(f"오류 쌍에서 '두 컷의 손이 다르다'로 나온 수: A {pair('A')}/{n // 2}, B {pair('B')}/{n // 2}")
    if out2:
        b2 = load(out2); diff = [k for k in ans if ans[k] != b2.get(k)]
        print(f"두 번 돌려 답이 바뀐 질문 {len(diff)}/{len(ans)}", diff[:10])
    with open(os.path.join(HERE, f"scored_{split}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)


if __name__ == "__main__":
    main(*sys.argv[1:])
