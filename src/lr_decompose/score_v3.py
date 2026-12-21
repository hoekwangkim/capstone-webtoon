# 보류(판단하지 않음)를 넣은 질문 v3의 답을 채점한다. 판정률과 판정한 컷의 정확도를 함께 낸다.
# 쓰는 법: python score_v3.py <out_v3.jsonl>
#   질문: V(손이 보이는가), B1u(몸통 앞·뒤·판단불가), B2u(머리 기준 화면 쪽·가운데·판단불가), S(팔이 시작되는 어깨의 화면 쪽), H(손 모양만으로 왼손·오른손)
# 방법:
#   B_forced : 보류 없는 v2의 결과 (scored_dev_v2.csv, scored_test.csv에서 가져옴)
#   gate_B   : V=보임이고 B1u·B2u가 둘 다 정해졌을 때만 규칙으로 판정
#   gate_S   : V=보임이고 B1u·S가 둘 다 정해졌을 때만 규칙으로 판정 (손의 위치 대신 어깨의 위치)
#   H        : 손 모양만으로 판정 (판단불가면 보류)
#   route    : gate_S가 판정하면 그것, 아니면 H, 둘 다 못 하면 보류
# 판정률 = 판정한 컷 / 전체 컷, 판정 정확도 = 맞은 컷 / 판정한 컷, 전체 정답률 = 맞은 컷 / 전체 컷
# 이 66컷은 이미 여러 번 들여다본 개발용이다. 여기서 나온 수치는 성능으로 보고하지 않는다.
import csv, json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))


def vis(a): return "no" if "안" in a else "yes" if "보임" in a else "?"
def face(a): return "front" if "앞" in a else "back" if "뒤" in a else "?"
def side(a):
    l, r = "왼" in a, "오른" in a
    return "L" if l and not r else "R" if r and not l else "?"


def rule(f, s):
    if f == "front" and s in "LR": return "R" if s == "L" else "L"
    if f == "back" and s in "LR": return s
    return None


def main(out_path):
    ans = {json.loads(l)["id"]: json.loads(l)["answer"] for l in open(out_path, encoding="utf-8") if l.strip()}
    gold, split = {}, {}
    for r in csv.DictReader(open(os.path.join(HERE, "targets.csv"), encoding="utf-8")):
        if r["use"] != "yes": continue
        for k, g in (("n", r["normal_side"]), ("e", r["error_side"])):
            gold[f"r{int(r['row']):03d}_{k}"] = g; split[f"r{int(r['row']):03d}_{k}"] = r["split"]
    old = {}
    for f in ("scored_dev_v2.csv", "scored_test.csv"):
        for r in csv.DictReader(open(os.path.join(HERE, f), encoding="utf-8")): old[r["cut"]] = r["B"]
    typ = {r["cut"]: r["type"] for r in csv.DictReader(open(os.path.join(HERE, "oracle_check.csv"), encoding="utf-8"))} if os.path.exists(os.path.join(HERE, "oracle_check.csv")) else {}
    rows = []
    for c in sorted(gold):
        v, f = vis(ans[c + "_V"]), face(ans[c + "_B1u"])
        b2, s, h = side(ans[c + "_B2u"]), side(ans[c + "_S"]), side(ans[c + "_H"])
        gb = rule(f, b2) if v == "yes" else None
        gs = rule(f, s) if v == "yes" else None
        hh = h if h in "LR" else None
        rows.append({"cut": c, "split": split[c], "type": typ.get(c, ""), "gold": gold[c], "V": v, "B1u": f, "B2u": b2, "S": s, "H": h,
                     "B_forced": old[c] if old[c] in ("L", "R") else "", "gate_B": gb or "", "gate_S": gs or "", "H_only": hh or "", "route": gs or hh or ""})
    with open(os.path.join(HERE, "scored_v3.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    methods = ["B_forced", "gate_B", "gate_S", "H_only", "route"]

    def line(rs, m):
        dec = [r for r in rs if r[m]]; ok = sum(r[m] == r["gold"] for r in dec)
        return f"판정 {len(dec)}/{len(rs)} ({len(dec) / len(rs):.2f}), 판정 정확도 {ok}/{len(dec)}" + (f" ({ok / len(dec):.2f})" if dec else "") + f", 전체 정답률 {ok / len(rs):.2f}"

    for name, rs in (("전체", rows), ("시험용", [r for r in rows if r["split"] == "test"]), ("개발용", [r for r in rows if r["split"] == "dev"])):
        print(f"\n== {name} 컷 {len(rs)}")
        for m in methods: print(f"  {m:9s} {line(rs, m)}")
    print("\n== 유형별 (전체)")
    t = defaultdict(list)
    for r in rows: t[r["type"]].append(r)
    for k, rs in sorted(t.items(), key=lambda kv: -len(kv[1])):
        print(f"  [{k}] 컷 {len(rs)}")
        for m in methods: print(f"    {m:9s} {line(rs, m)}")
    cnt = lambda key: {v: sum(1 for r in rows if r[key] == v) for v in sorted({r[key] for r in rows})}
    print("\n답 분포: V", cnt("V"), "| B1u", cnt("B1u"), "| B2u", cnt("B2u"), "| S", cnt("S"), "| H", cnt("H"))


if __name__ == "__main__":
    main(sys.argv[1])
