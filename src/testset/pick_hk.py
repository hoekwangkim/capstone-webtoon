# 히어로킬러 확인 페이지 답(human_hk_check.json)으로 합성 대상과 「차이 없음」 쌍을 고른다. 규칙은 make_hk_check.py 머리 주석(바꾼 규칙).
# 쓰는 법: python pick_hk.py   → hk_selection.json. 회차가 N_EP개보다 적으면 오류 종류는 정하지 않고 후보만 적는다(final: false).
import json
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = "20261126|type"
N_EP, N_LR = 20, 10


def main():
    ans = json.load(open(os.path.join(HERE, "human_hk_check.json"), encoding="utf-8"))["ans"]
    by = defaultdict(list)
    for p in json.load(open(os.path.join(HERE, "hk_check_sample.json"), encoding="utf-8"))["pairs"]:
        by[p["episode"]].append(p)
    same = lambda p: ans.get(p["id"]) == "same"
    q1 = lambda p: ans.get(p["id"] + "_t") == "yes"
    pcs = lambda p: {p["query"]["piece"], p["prev"]["piece"]}
    eps = {}
    for ep, ps in sorted(by.items()):
        syn = sorted((p for p in ps if p["kind"] == "syn"), key=lambda p: p["order"])
        nod = sorted((p for p in ps if p["kind"] == "nod"), key=lambda p: p["order"])
        if any(p["id"] not in ans for p in ps):
            continue   # 아직 답이 안 온 회차
        eps[ep] = {"lr": next((p for p in syn if q1(p) and same(p)), None), "any": next((p for p in syn if same(p)), None), "nod": nod}
    final = len(eps) >= N_EP
    lr_ok = sorted(ep for ep, e in eps.items() if e["lr"])
    random.Random(SEED).shuffle(lr_ok)
    lr_eps = set(lr_ok[:N_LR]) if final else set()
    out, need_more = [], []
    for ep, e in eps.items():
        kind = ("좌우" if ep in lr_eps else "생성소멸") if final else None
        tgt = e["lr"] if kind == "좌우" else e["any"]
        # 종류가 아직 안 정해졌으면 두 후보 모두와 겹치지 않는 차이 없음 쌍을 고른다(종류가 정해져도 바뀌지 않게).
        block = pcs(tgt) if (final and tgt) else set().union(*(pcs(p) for p in (e["lr"], e["any"]) if p))
        nd = next((p for p in e["nod"] if q1(p) and same(p) and not (pcs(p) & block)), None)
        if not e["any"] or not nd:
            need_more.append(ep)
        strip = lambda p: None if p is None else {k: p[k] for k in ("id", "query", "prev", "dist")}
        out.append({"episode": ep, "kind": kind, "target": strip(tgt) if final else None,
                    "cand_lr": strip(e["lr"]), "cand_any": strip(e["any"]), "nodiff": strip(nd)})
    res = {"final": final, "episodes_answered": len(eps), "lr_capable": len(lr_ok), "lr_assigned": sorted(lr_eps),
           "need_more_candidates": need_more, "episodes": out}
    json.dump(res, open(os.path.join(HERE, "hk_selection.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print({k: v for k, v in res.items() if k != "episodes"})
    for o in out:
        print(o["episode"], "종류", o["kind"], "| 좌우 후보", o["cand_lr"] and o["cand_lr"]["id"], "| 생성소멸 후보", o["cand_any"] and o["cand_any"]["id"],
              "| 차이 없음", o["nodiff"] and o["nodiff"]["id"])


if __name__ == "__main__":
    main()
