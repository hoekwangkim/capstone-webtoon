# 사람이 확인한 답을 targets.csv의 정답에 반영한다.
# 쓰는 법: python apply_checks.py <checks/검수자.json> --ans|--re [--write]
#   --ans: 정답을 보여 주고 받은 답(ans). flip은 지금 값을 뒤집으므로 prepare.py를 새로 돌린 직후에 한 번만 쓴다.
#   --re : 정답 없이 그림만 보고 받은 답(re). L/R이면 정답을 그 값으로 두고, unknown·absent면 그 줄을 뺀다. 여러 번 돌려도 결과가 같다.
# 답: ok(그대로) / flip(정답 손을 반대로) / other·unsure(그 줄을 채점에서 뺌)
# 2026-11-19 담당자 결정: 확인은 1명으로 진행한다(계획서는 2명이었음).
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
FLIP = {"L": "R", "R": "L"}
path = os.path.join(HERE, "targets.csv")
doc = json.load(open(sys.argv[1], encoding="utf-8"))
ans = doc.get("ans", {}) if "--ans" in sys.argv else {}
re_ans = doc.get("re", {}) if "--re" in sys.argv else {}
if not ans and not re_ans:
    sys.exit("--ans 또는 --re를 주세요")
rows = list(csv.DictReader(open(path, encoding="utf-8")))
cols = list(rows[0].keys()) + [c for c in ("checked",) if c not in rows[0]]
# 오류 컷을 다시 오린 줄(e_pick에 "메모와 다름")은 확인 페이지에서 컷 이름이 r000_e2로 바뀐다. 옛 그림에 한 답은 쓰지 않는다.
log, recheck = [], []
for r in rows:
    if r["use"] != "yes":
        continue
    cid = f"r{int(r['row']):03d}"
    for kind, key in (("n", "normal_side"), ("e", "error_side")):
        h = re_ans.get(f"{cid}_{kind}")
        if h in ("L", "R") and h != r[key]:
            log.append(f"{cid}_{kind} 정답 {r[key]} → {h} (그림만 본 사람의 답)"); r[key] = h
        elif h in ("unknown", "absent"):
            r["use"], r["why"] = "no", f"사람 재확인: {cid}_{kind} {h}"; log.append(f"{cid} 줄을 뺌 (재확인 {h})")
        if not ans:
            continue
        a = ans.get(f"{cid}_{kind}")
        if kind == "e" and "다름" in r.get("e_pick", ""):      # 확인한 뒤에 오류 컷 그림이 바뀐 줄. 새 그림의 답(_e2)만 쓴다
            a = ans.get(f"{cid}_e2", "recheck")
            if a == "recheck":
                recheck.append(cid); continue
        if a == "flip":
            r[key] = FLIP[r[key]]; log.append(f"{cid}_{kind} 정답을 {r[key]}로 뒤집음")
        elif a in ("other", "unsure") or a is None:
            r["use"], r["why"] = "no", f"사람 확인: {cid}_{kind} {a or '답 없음'}"; log.append(f"{cid} 줄을 뺌 ({a})")
    if ans:
        r["checked"] = "오류 컷 다시 확인 필요" if cid in recheck else "1명"
    if any(f"{cid}_{k}" in re_ans for k in "ne"):
        r["checked"] = (r.get("checked") or "") + " + 재확인"
print("\n".join(log) or "바뀐 것 없음")
if "--write" in sys.argv:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    print("targets.csv 저장")
