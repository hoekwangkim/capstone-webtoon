# 사람(또는 독립 검수자)이 붙인 중간 정답으로 지금의 변환 규칙을 검사한다. model은 돌리지 않는다.
# 쓰는 법: python oracle_check.py <key.json> <labels_1.json> [labels_2.json ...]
#   key.json: 가린 이름(k01) → 컷 이름(r006_n). labels: 컷마다 붙인 라벨.
# 보는 것:
#   1) 붙인 방향·화면 쪽을 규칙에 넣으면 정답이 나오는가 (규칙 자체의 한계)
#   2) 그림만 보고 붙인 손(own_hand)이 오류 목록의 정답과 같은가 (정답이 의심되는 컷)
#   3) model의 중간 답이 어디서 틀렸는가 (방향 / 화면 쪽 / 규칙 / 적용 불가)
#   4) 컷 유형별 분모
import csv, json, os, sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
FACE = {"앞": "front", "뒤": "back"}
SCR = {"왼쪽": "L", "오른쪽": "R"}
OWN = {"왼손": "L", "오른손": "R"}


def rule(face, scr):
    if face == "front": return "R" if scr == "L" else "L"
    if face == "back": return scr
    return None


def main(key_path, *label_paths):
    key = json.load(open(key_path, encoding="utf-8"))
    lab = {}
    for p in label_paths:
        for x in json.load(open(p, encoding="utf-8")):
            lab[key[x["id"]]] = x
    gold, split = {}, {}
    for r in csv.DictReader(open(os.path.join(HERE, "targets.csv"), encoding="utf-8")):
        if r["use"] != "yes": continue
        for k, g in (("n", r["normal_side"]), ("e", r["error_side"])):
            gold[f"r{int(r['row']):03d}_{k}"] = g; split[f"r{int(r['row']):03d}_{k}"] = r["split"]
    model = {}
    for f in ("scored_dev_v2.csv", "scored_test.csv"):
        for r in csv.DictReader(open(os.path.join(HERE, f), encoding="utf-8")):
            model[r["cut"]] = r
    cuts = sorted(c for c in lab if c in gold)      # 사람 재확인으로 뺀 줄의 컷은 넘어간다
    print(f"라벨 붙은 컷 {len(cuts)} / 대상 {len(gold)}")
    out = []
    for c in cuts:
        x, g, m = lab[c], gold[c], model[c]
        face, scr = FACE.get(x["body_facing"]), SCR.get(x["screen_side_vs_head"])
        applicable = bool(face and scr and x["hand_visible"] == "보임")
        o = rule(face, scr) if applicable else None
        own = OWN.get(x["own_hand"])
        if not applicable: why = "적용 불가"
        elif m["B_ok"] == "True": why = "맞음"
        elif o != g: why = "규칙이 틀림(중간 정답을 넣어도 틀림)"
        elif m["B1"] != face and m["B2"] != scr: why = "방향과 화면 쪽 둘 다 틀림"
        elif m["B1"] != face: why = "방향을 틀림"
        elif m["B2"] != scr: why = "화면 쪽을 틀림"
        else: why = "?"
        out.append({"cut": c, "split": split[c], "gold": g, "type": x["cut_type"], "visible": x["hand_visible"], "facing": x["body_facing"],
                    "screen": x["screen_side_vs_head"], "cross": x["arm_crosses_body"], "own": x["own_hand"], "conf": x["confidence"],
                    "applicable": applicable, "oracle": o or "", "oracle_ok": (o == g) if applicable else "", "own_ok": (own == g) if own else "",
                    "model_B": m["B"], "model_B_ok": m["B_ok"], "model_A_ok": m["A_ok"], "why": why, "basis": x["own_hand_basis"], "note": x.get("note", "")})
    with open(os.path.join(HERE, "oracle_check.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    for name, rows in (("전체", out), ("시험용", [r for r in out if r["split"] == "test"]), ("개발용", [r for r in out if r["split"] == "dev"])):
        n = len(rows); app = [r for r in rows if r["applicable"]]
        print(f"\n== {name} 컷 {n}")
        print(f"1) 규칙을 쓸 수 있는 컷 {len(app)}/{n}. 그중 중간 정답을 넣어 정답이 나온 컷 {sum(r['oracle_ok'] is True for r in app)}/{len(app)}")
        print(f"   규칙을 쓸 수 없는 이유: 손이 안 보임 {sum(r['visible'] != '보임' for r in rows)}, 방향 판정불가·옆 {sum(r['facing'] not in FACE for r in rows)}, 화면 쪽 가운데·판정불가 {sum(r['screen'] not in SCR for r in rows)} (겹칠 수 있음)")
        cross = [r for r in app if r["cross"] == "예"]
        print(f"   팔이 몸을 가로지른 컷 {len(cross)}, 그중 규칙이 맞은 컷 {sum(r['oracle_ok'] is True for r in cross)}")
        own = [r for r in rows if r["own_ok"] != ""]
        print(f"2) 그림만 보고 손을 정한 컷 {len(own)}/{n}. 오류 목록의 정답과 같은 컷 {sum(r['own_ok'] is True for r in own)}/{len(own)}. 판단불가 {n - len(own)}")
        print(f"   확신별(같음/정한 수): " + ", ".join(f"{k} {sum(r['own_ok'] is True for r in own if r['conf'] == k)}/{sum(1 for r in own if r['conf'] == k)}" for k in ("높음", "중간", "낮음")))
        print(f"3) model B: 맞음 {sum(r['model_B_ok'] == 'True' for r in rows)}/{n}. 규칙을 쓸 수 있는 컷에서 {sum(r['model_B_ok'] == 'True' for r in app)}/{len(app)}, 쓸 수 없는 컷에서 {sum(r['model_B_ok'] == 'True' for r in rows if not r['applicable'])}/{n - len(app)}")
        print("   model B가 틀린 컷의 원인:", dict(Counter(r["why"] for r in rows if r["model_B_ok"] != "True")))
        print("4) 유형별 (컷 수, 규칙 가능, model B 맞음, model A 맞음):")
        t = defaultdict(list)
        for r in rows: t[r["type"]].append(r)
        for k, v in sorted(t.items(), key=lambda kv: -len(kv[1])):
            print(f"   {k}: {len(v)}, {sum(r['applicable'] for r in v)}, {sum(r['model_B_ok'] == 'True' for r in v)}, {sum(r['model_A_ok'] == 'True' for r in v)}")
    print("\n정답과 어긋나는 컷(그림만 보고 정한 손 ≠ 오류 목록):")
    for r in out:
        if r["own_ok"] is False: print(f"   {r['cut']} {r['split']} 목록 {r['gold']} / 검수 {r['own']} ({r['conf']}) | {r['type']} | {r['basis'][:60]}")
    print("손이 안 보이거나 판단불가인 컷:", [r["cut"] for r in out if r["own_ok"] == ""])


if __name__ == "__main__":
    main(*sys.argv[1:])
