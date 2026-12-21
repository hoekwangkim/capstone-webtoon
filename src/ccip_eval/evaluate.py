# CCIP 거리로 "같은 인물이 나온 다른 조각의 그림"을 고르게 하고 정답 라벨과 대조한다. (계획서 단계 3, 4)
# 쓰는 법
#   python evaluate.py tune <태그> <그림 출력 폴더> <기준값 json>     개발용 회차: 기준값을 정해 json에 적는다
#   python evaluate.py test <태그> <그림 출력 폴더> <기준값 json> <결과 json>   시험용 회차: 정해 둔 기준값으로 한 번 잰다
# 조건 A(거리만): 다른 조각의 그림 중 거리가 가장 가까운 것을 기준으로 고른다. 기준값 이하인 쌍을 같은 인물로 본다.
# 조건 B(같은 조각 제약): "같은 조각에 함께 나온 두 그림은 다른 사람"이라는 제약을 지키며 평균 연결로 묶는다(기준값에서 멈춤).
#   기준은 같은 묶음 안의 다른 조각 그림 중 가장 가까운 것. 묶음에 다른 조각 그림이 없으면 조건 A와 같게 고른다.
# 채점에서 빼는 것: UNSURE는 묻는 쪽과 후보 쪽 모두에서 뺀다. NOT_PERSON은 후보에 남기고, 고르면 틀린 것으로 센다.
# MULTI(두 명 이상이 함께 든 상자)는 묻는 쪽에서 빼고, 후보로 골랐을 때 라벨의 multi_ids에 묻는 인물이 있으면 맞은 것으로 센다
#   (기준으로 쓰는 것은 그 그림이 나온 조각 전체이므로. 2026-11-19 담당자 결정, 결과를 본 뒤 바꾼 규칙).
import csv
import json
import os
import sys

import numpy as np

GRID = [round(x, 3) for x in np.arange(0.02, 0.4001, 0.005)]


def load(tag, out_dir):
    here = os.path.dirname(os.path.abspath(__file__))
    z = np.load(os.path.join(out_dir, "feat", tag + ".npz"))
    names, D = [str(n) for n in z["names"]], z["diff"].astype(float)
    lab = {r["crop"]: r for r in csv.DictReader(open(os.path.join(here, f"labels_{tag}.csv"), encoding="utf-8"))}
    missing = [n for n in names if n not in lab]
    if missing:
        sys.exit(f"라벨이 없는 그림 {len(missing)}개: {missing[:5]}")
    # 회차 파일에 같은 내용이 두 번 이어 붙은 경우 등, 쓸 조각 범위를 piece_range.json에 적어 둔다.
    rng_path = os.path.join(here, "piece_range.json")
    # 값은 쓸 조각 구간의 목록이다. 예: [[1, 70], [145, 167]]
    spans = json.load(open(rng_path)).get(tag, [[1, 10 ** 9]]) if os.path.exists(rng_path) else [[1, 10 ** 9]]
    in_range = [any(lo <= int(n[1:4]) <= hi for lo, hi in spans) for n in names]
    n_unsure = sum(1 for n, r in zip(names, in_range) if r and lab[n]["id"].strip() == "UNSURE")
    keep = [i for i, n in enumerate(names) if in_range[i] and lab[n]["id"].strip() != "UNSURE"]
    names = [names[i] for i in keep]
    D = D[np.ix_(keep, keep)]
    ids = [lab[n]["id"].strip() for n in names]
    piece = np.array([int(n[1:4]) for n in names])
    flag = lambda k: np.array([str(lab[n].get(k, "")).strip() == "1" for n in names])
    outfit = [lab[n].get("outfit", "").strip() for n in names]
    multi = [set(x for x in str(lab[n].get("multi_ids") or "").split("+") if x) for n in names]
    return dict(names=names, D=D, ids=ids, piece=piece, person=np.array([i.startswith("P") for i in ids]),
                minor=flag("minor"), back=flag("back_view"), face=flag("face_visible"), outfit=outfit, multi=multi, n_unsure=n_unsure, n_out_of_range=in_range.count(False))


def cluster(D, piece, t):
    """같은 조각의 두 그림이 한 묶음에 들지 않게 하면서 평균 연결로 묶는다."""
    n = len(D)
    C = D.copy()
    np.fill_diagonal(C, np.inf)
    forb = piece[:, None] == piece[None, :]
    size = np.ones(n)
    alive = np.ones(n, dtype=bool)
    lab = np.arange(n)
    while True:
        M = np.where(forb | ~alive[:, None] | ~alive[None, :], np.inf, C)
        i, j = np.unravel_index(np.argmin(M), M.shape)
        if not np.isfinite(M[i, j]) or M[i, j] > t:
            break
        C[i] = C[:, i] = (size[i] * C[i] + size[j] * C[j]) / (size[i] + size[j])
        C[i, i] = np.inf
        forb[i] = forb[:, i] = forb[i] | forb[j]
        size[i] += size[j]
        alive[j] = False
        lab[lab == j] = i
    return lab


def pick_a(d):
    """조건 A: 다른 조각의 그림 중 가장 가까운 것"""
    M = np.where(d["piece"][:, None] == d["piece"][None, :], np.inf, d["D"])
    return M.argmin(axis=1)


def pick_b(d, t):
    lab = cluster(d["D"], d["piece"], t)
    same = (lab[:, None] == lab[None, :]) & (d["piece"][:, None] != d["piece"][None, :])
    M = np.where(same, d["D"], np.inf)
    ch = M.argmin(axis=1)
    fb = ~np.isfinite(M.min(axis=1))
    ch[fb] = pick_a(d)[fb]
    return ch, lab, int(fb.sum())


def score(d, choice, same_pred):
    ids, piece = np.array(d["ids"]), d["piece"]
    same_true = (ids[:, None] == ids[None, :]) & d["person"][:, None] & d["person"][None, :]
    other = piece[:, None] != piece[None, :]
    q = d["person"] & (same_true & other).any(axis=1)          # 같은 인물이 다른 조각에 한 번 이상 나오는 그림
    ok = ((ids[choice] == ids) & d["person"][choice]) | np.array(
        [ids[c] == "MULTI" and ids[i] in d["multi"][c] for i, c in enumerate(choice)], dtype=bool)
    out_multi = int(np.array([ids[c] == "MULTI" and ids[i] in d["multi"][c] for i, c in enumerate(choice)])[q].sum())
    out = {"queries": int(q.sum()), "top1": round(float(ok[q].mean()), 3) if q.any() else None, "MULTI 안의 같은 인물을 고른 것": out_multi}
    # 옷이 같은 기준이 다른 조각에 있는 그림과 없는 그림
    of = np.array(d["outfit"])
    has_same_outfit = (same_true & other & (of[:, None] == of[None, :])).any(axis=1)
    for name, m in (("얼굴 보임", d["face"]), ("얼굴 안 보임", ~d["face"]), ("뒷모습", d["back"]), ("주연·조연", ~d["minor"]), ("단역", d["minor"]),
                    ("옷 같은 기준 있음", has_same_outfit), ("옷 같은 기준 없음", ~has_same_outfit)):
        mm = q & m
        out[name] = [int(mm.sum()), round(float(ok[mm].mean()), 3) if mm.any() else None]
    iu = np.triu_indices(len(ids), 1)
    pair_ok = (d["person"][:, None] & d["person"][None, :])[iu]
    tr, pr = same_true[iu][pair_ok], same_pred[iu][pair_ok]
    tp = int((tr & pr).sum())
    prec, rec = tp / max(1, int(pr.sum())), tp / max(1, int(tr.sum()))
    out.update(pair_precision=round(prec, 3), pair_recall=round(rec, 3), pair_f1=round(2 * prec * rec / max(1e-9, prec + rec), 3),
               same_pairs=int(tr.sum()), all_pairs=int(pair_ok.sum()))
    so = (of[:, None] == of[None, :])[iu][pair_ok]
    out["recall_옷 같은 쌍"] = [int((tr & so).sum()), round(float((pr & tr & so).sum() / max(1, (tr & so).sum())), 3)]
    out["recall_옷 다른 쌍"] = [int((tr & ~so).sum()), round(float((pr & tr & ~so).sum() / max(1, (tr & ~so).sum())), 3)]
    wrong = [{"q": d["names"][i], "q_id": ids[i], "chosen": d["names"][choice[i]], "chosen_id": ids[choice[i]],
              "dist": round(float(d["D"][i, choice[i]]), 3)} for i in np.where(q & ~ok)[0]]
    return out, wrong


def run(d, tA, tB):
    a = pick_a(d)
    resA, wrongA = score(d, a, d["D"] <= tA)
    b, lab, fb = pick_b(d, tB)
    resB, wrongB = score(d, b, lab[:, None] == lab[None, :])
    resB["기준이 묶음 밖에서 골라진 그림"] = fb
    return {"A": resA, "B": resB}, {"A": wrongA, "B": wrongB}


def facts(d):
    ids, piece = np.array(d["ids"]), d["piece"]
    dup = sum(1 for p in set(piece) for i in set(ids[(piece == p) & d["person"]]) if ((piece == p) & (ids == i)).sum() > 1)
    return {"그림": len(ids), "조각 범위 밖이라 뺀 것": d["n_out_of_range"], "UNSURE로 뺀 것": d["n_unsure"], "인물 ID가 붙은 것": int(d["person"].sum()),
            "NOT_PERSON": int((ids == "NOT_PERSON").sum()), "MULTI": int((ids == "MULTI").sum()),
            "ID 수": len({i for i in ids if i.startswith("P")}), "같은 인물이 한 조각에 두 번 나온 경우": dup}


if __name__ == "__main__":
    mode, tag, out_dir, thr_path = sys.argv[1:5]
    work = tag.rsplit("_ep", 1)[0]
    d = load(tag, out_dir)
    thr = json.load(open(thr_path)) if os.path.exists(thr_path) else {}
    if mode == "tune":
        f1a = [score(d, pick_a(d), d["D"] <= t)[0]["pair_f1"] for t in GRID]
        f1b = []
        for t in GRID:
            lab = cluster(d["D"], d["piece"], t)
            f1b.append(score(d, pick_a(d), lab[:, None] == lab[None, :])[0]["pair_f1"])
        tA, tB = GRID[int(np.argmax(f1a))], GRID[int(np.argmax(f1b))]
        thr[work] = {"dev": tag, "tA": tA, "tB": tB, "dev_f1_A": max(f1a), "dev_f1_B": max(f1b)}
        json.dump(thr, open(thr_path, "w"), ensure_ascii=False, indent=1)
        res, wrong = run(d, tA, tB)
        print(json.dumps({"tag": tag, "facts": facts(d), "thr": thr[work], "res": res}, ensure_ascii=False, indent=1))
    else:
        tA, tB = thr[work]["tA"], thr[work]["tB"]
        res, wrong = run(d, tA, tB)
        json.dump({"tag": tag, "facts": facts(d), "thr": thr[work], "res": res, "wrong": wrong}, open(sys.argv[5], "w"), ensure_ascii=False, indent=1)
        print(json.dumps({"tag": tag, "facts": facts(d), "thr": thr[work], "res": res}, ensure_ascii=False, indent=1))
