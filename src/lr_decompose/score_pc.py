# 두 실험을 함께 채점한다.
#   P: 답의 확률로 보류하기 (확신이 낮은 컷부터 보류했을 때 판정률과 판정 정확도)
#   C: 컷 전체 대신 대상 인물을 오린 그림을 넣기 (model이 낸 인물 상자에 여백 15%)
# 쓰는 법: python score_pc.py <컷 전체 out.jsonl> <인물 그림 out.jsonl>
# 질문은 v2 그대로(A, B1, B2). 확신: A는 고른 답의 확률 ÷ 선택지 확률 합, B는 B1의 그것 × B2의 그것.
# 이 66컷은 이미 여러 번 들여다본 개발용이다. 여기서 나온 수치는 성능으로 보고하지 않는다.
import csv, json, os, sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
DOUBT = {"r019_e", "r066_e"}     # 오린 그림에서 대상 인물이 틀렸거나 애매해 보인 컷 (Claude가 줄인 그림으로 확인)


def side(a):
    if "없" in a: return "none"
    l, r = "왼" in a, "오른" in a
    return "L" if l and not r else "R" if r and not l else "?"


def face(a): return "front" if "앞" in a else "back" if "뒤" in a else "?"
def rule(f, s):
    if s not in ("L", "R"): return s
    return ("R" if s == "L" else "L") if f == "front" else s if f == "back" else "?"


def norm(rec):
    p = rec["probs"]; tot = sum(p.values()) or 1e-9
    return max(p.values()) / tot


def load(path, gold):
    d = {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}
    out = {}
    for c in gold:
        a, b1, b2 = d[c + "_A"], d[c + "_B1"], d[c + "_B2"]
        A = side(a["answer"]); B = rule(face(b1["answer"]), side(b2["answer"]))
        out[c] = {"A": A, "B": B, "A_ok": A == gold[c], "B_ok": B == gold[c], "A_conf": norm(a), "B_conf": norm(b1) * norm(b2), "tokens": a["tokens"]}
    return out


def curve(rs, key):
    """확신이 높은 컷부터 남겼을 때 (판정률, 판정 정확도)"""
    s = sorted(rs, key=lambda r: -r[key + "_conf"]); n = len(s); res = []
    for cov in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5):
        k = max(1, round(n * cov)); res.append((cov, k, sum(r[key + "_ok"] for r in s[:k])))
    return res


def auroc(rs, key):
    """확신이 맞은 컷과 틀린 컷을 가르는 정도. 0.5면 못 가름, 1이면 완전히 가름."""
    pos = [r[key + "_conf"] for r in rs if r[key + "_ok"]]; neg = [r[key + "_conf"] for r in rs if not r[key + "_ok"]]
    if not pos or not neg: return float("nan")
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def main(full_path, crop_path):
    gold, split = {}, {}
    for r in csv.DictReader(open(os.path.join(HERE, "targets.csv"), encoding="utf-8")):
        if r["use"] != "yes": continue
        for k, g in (("n", r["normal_side"]), ("e", r["error_side"])):
            gold[f"r{int(r['row']):03d}_{k}"] = g; split[f"r{int(r['row']):03d}_{k}"] = r["split"]
    typ = {r["cut"]: r["type"] for r in csv.DictReader(open(os.path.join(HERE, "oracle_check.csv"), encoding="utf-8"))}
    info = json.load(open(os.path.join(HERE, "person_crops.json")))
    full, crop = load(full_path, gold), load(crop_path, gold)
    cuts = sorted(gold); n = len(cuts)
    rows = [{"cut": c, "split": split[c], "type": typ.get(c, ""), "gold": gold[c], "has_box": info[c]["crop"] is not None, "crop_frac": info[c]["frac"],
             **{"full_" + k: v for k, v in full[c].items()}, **{"crop_" + k: v for k, v in crop[c].items()}} for c in cuts]
    with open(os.path.join(HERE, "scored_pc.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    F, C = [full[c] for c in cuts], [crop[c] for c in cuts]
    print(f"컷 {n}")
    print("\n== 실험 C: 컷 전체 대 인물 그림 (보류 없음)")
    for q in ("A", "B"):
        print(f"  {q}: 컷 전체 {sum(r[q + '_ok'] for r in F)}/{n}, 인물 그림 {sum(r[q + '_ok'] for r in C)}/{n}"
              f" | 둘 다 맞음 {sum(full[c][q + '_ok'] and crop[c][q + '_ok'] for c in cuts)}, 컷 전체만 {sum(full[c][q + '_ok'] and not crop[c][q + '_ok'] for c in cuts)}, 인물 그림만 {sum(crop[c][q + '_ok'] and not full[c][q + '_ok'] for c in cuts)}, 둘 다 틀림 {sum(not full[c][q + '_ok'] and not crop[c][q + '_ok'] for c in cuts)}")
    print("  답이 바뀐 컷(B):", sum(full[c]["B"] != crop[c]["B"] for c in cuts))
    sub = {"상자가 나온 컷": [c for c in cuts if info[c]["crop"]], "넓이가 절반 미만으로 준 컷": [c for c in cuts if info[c]["frac"] < 0.5],
           "거의 그대로인 컷(0.9 이상)과 상자 없는 컷": [c for c in cuts if info[c]["frac"] >= 0.9], "대상 인물이 의심되는 컷": [c for c in cuts if c in DOUBT]}
    for name, cs in sub.items():
        print(f"  [{name}] 컷 {len(cs)}: B 컷 전체 {sum(full[c]['B_ok'] for c in cs)}, 인물 그림 {sum(crop[c]['B_ok'] for c in cs)} | A 컷 전체 {sum(full[c]['A_ok'] for c in cs)}, 인물 그림 {sum(crop[c]['A_ok'] for c in cs)}")
    t = defaultdict(list)
    for c in cuts: t[typ.get(c, "")].append(c)
    for k, cs in sorted(t.items(), key=lambda kv: -len(kv[1])):
        print(f"  [{k}] 컷 {len(cs)}: B 컷 전체 {sum(full[c]['B_ok'] for c in cs)}, 인물 그림 {sum(crop[c]['B_ok'] for c in cs)}")
    print("  tokens 중간: 컷 전체", sorted(r["tokens"] for r in F)[n // 2], "인물 그림", sorted(r["tokens"] for r in C)[n // 2])
    print("\n== 실험 P: 답의 확률로 보류 (판정률 → 판정한 컷 수, 그중 맞은 수)")
    for name, rs in (("컷 전체", F), ("인물 그림", C)):
        for q in ("B", "A"):
            cv = curve(rs, q)
            print(f"  {name} {q}: " + " | ".join(f"{int(cov * 100)}% {ok}/{k}={ok / k:.2f}" for cov, k, ok in cv) + f" | 가르는 정도 {auroc(rs, q):.2f}")
    for name, rs in (("컷 전체", F), ("인물 그림", C)):
        ok = [r["B_conf"] for r in rs if r["B_ok"]]; no = [r["B_conf"] for r in rs if not r["B_ok"]]
        print(f"  {name} B 확신의 중간값: 맞은 컷 {sorted(ok)[len(ok) // 2]:.3f}, 틀린 컷 {sorted(no)[len(no) // 2]:.3f} | 확신 0.9 이상 컷 {sum(r['B_conf'] >= 0.9 for r in rs)}, 그중 맞음 {sum(r['B_ok'] for r in rs if r['B_conf'] >= 0.9)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
