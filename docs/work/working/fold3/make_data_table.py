"""3-fold 실험 데이터 한 장 표용 개수 세기(2026-12-06, Issue #28 「데이터 한 장 표」).
교수님 요청(12/2): 단위별(회차·컷·쌍) 개수, 오류/정상, 실제/합성, 작품 수를 한 표로.

세는 기준
- 쌍: bundle metadata 한 줄 = 한 쌍(기준 컷 + 검사 컷).
- 그림(컷): 쌍에 들어간 그림을 rendered_raw_sha256으로 중복 제거한 수. 같은 기준 컷을 여러 쌍이 쓰면 1장으로 셈.
- 회차: (작품, 회차 번호), 그림마다 셈(두 그림이 다른 회차인 쌍이 있음). 회차 번호는 geometry source 경로의 ep 폴더, 히어로킬러는 id의 epNNN(source가 없음).
- 실제/합성: metadata real. 정상 쌍의 real=False는 합성 작업 회차에서 고른 정상 쌍이고, 그림은 고치지 않은 원본이다.
- 출처: src(train422 = 학습용으로 모은 422쌍, t44 = 44교시, hk = 히어로킬러).
쓰는 법: python make_data_table.py [--outs OUTPUTS_DIR] [--out data_table.json]
"""
import argparse
import collections
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTS = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs")
FOLDS = ["A", "B", "C"]


def load(bundle):
    rows = []
    for F in FOLDS:
        for line in (bundle / f"eval_{F}/t44.metadata.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                m = json.loads(line)
                m["fold"] = F
                rows.append(m)
    return rows


def episodes(m):
    """쌍의 두 그림이 나온 회차 집합. 기준 컷과 검사 컷이 다른 회차인 쌍이 있다(예: err_…_r18_19 = ep135·ep136)."""
    if m["src"] == "hk":
        return {re.match(r"hk_(ep\d+)_", m["id"]).group(1)}
    eps = set()
    for g in m["geometry"]:
        hit = re.search(r"/(ep[^/]*)/", g["source"])
        assert hit, (m["id"], g["source"])
        eps.add(hit.group(1))
    return eps


def summary(rows):
    err = [m for m in rows if m["group"] == "error"]
    nod = [m for m in rows if m["group"] == "nodiff"]
    return {"pairs": len(rows), "error": len(err), "nodiff": len(nod),
            "error_real": sum(m["real"] for m in err), "error_synth": sum(not m["real"] for m in err)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outs", default=str(OUTS))
    ap.add_argument("--out", default=str(HERE / "data_table.json"))
    a = ap.parse_args()
    outs = Path(a.outs)

    # 데이터가 줄어든 과정: bundle마다 출처별로 셈
    stages = {}
    for name in ["fold3_v1", "fold3_v2", "fold3_v3"]:
        rows = load(outs / name)
        stages[name] = {"all": summary(rows),
                        "by_src": {s: summary([m for m in rows if m["src"] == s]) for s in ["train422", "t44", "hk"]}}
    assert stages["fold3_v1"]["all"]["pairs"] == 391 and stages["fold3_v1"]["all"]["error"] == 181
    assert stages["fold3_v2"]["all"]["pairs"] == 389 and stages["fold3_v2"]["all"]["error"] == 179
    assert stages["fold3_v3"]["all"]["pairs"] == 286 and stages["fold3_v3"]["all"]["error"] == 111

    rows = load(outs / "fold3_v3")
    folds = json.loads((outs / "fold3_v3/folds.json").read_text(encoding="utf-8"))
    work_fold = {w: F for F in FOLDS for w in folds[F]["works"]}
    for m in rows:
        m["eps"] = episodes(m)
        assert work_fold[m["work"]] == m["fold"], m["id"]

    def units(rs):
        return {"works": len({m["work"] for m in rs}),
                "episodes": len({(m["work"], e) for m in rs for e in m["eps"]}),
                "images": len({s for m in rs for s in m["rendered_raw_sha256"]}),
                "image_slots": 2 * len(rs)} | summary(rs)

    err = [m for m in rows if m["group"] == "error"]
    kind = collections.Counter((m["real"], m["assistant_target"]["종류"]) for m in err)
    nod_src = collections.Counter(("합성 작업 회차" if not m["real"] else m["src"]) for m in rows if m["group"] == "nodiff")

    cross = [m["id"] for m in rows if len(m["eps"]) > 1]

    by_work = {}
    for w in sorted({m["work"] for m in rows}, key=lambda w: (work_fold[w], w)):
        rs = [m for m in rows if m["work"] == w]
        by_work[w] = {"fold": work_fold[w]} | units(rs)

    by_fold = {}
    for F in FOLDS:
        rs = [m for m in rows if m["fold"] == F]
        by_fold[F] = {"works": folds[F]["works"], "train_pairs": len(rows) - len(rs)} | units(rs)

    out = {"made": "2026-12-06", "bundle": "fold3_v3", "rule": __doc__.split("세는 기준")[1].split("쓰는 법")[0].strip(),
           "total": units(rows),
           "error_kind": {f"{'실제' if r else '합성'}|{k}": v for (r, k), v in sorted(kind.items())},
           "nodiff_source": dict(nod_src), "cross_episode_pairs": cross,
           "by_fold": by_fold, "by_work": by_work, "stages": stages}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ["total", "error_kind", "nodiff_source", "cross_episode_pairs"]}, ensure_ascii=False, indent=1))
    for w, v in by_work.items():
        print(w, v)
    for F, v in by_fold.items():
        print(F, v)
    for s, v in stages.items():
        print(s, v)


if __name__ == "__main__":
    main()
