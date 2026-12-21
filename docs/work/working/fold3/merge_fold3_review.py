"""팀원 O/X 답(review/human_fold3_review_<이름>.json)을 id로 합쳐 뺄 쌍·의견 갈린 쌍·미정 쌍을 정리한다.
쓰는 법: python merge_fold3_review.py [답 폴더(기본 review)] [만들 json(기본 review/fold3_review_merged.json)]
- 판정: 본 사람이 모두 O → 쓴다, 모두 X → 뺀다, O와 X가 섞임 → 갈림, 아무도 안 봄 → 미정.
  한 사람만 본 쌍은 그 사람 답을 그대로 쓴다(coverage 칸에 본 사람 수를 남긴다).
- 답 파일의 dataset_version·generated_at이 모두 같고, id 집합이 389쌍 전체와 같아야 한다.
"""
import glob
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(folder="review", out=None):
    folder = HERE / folder
    out = Path(out) if out else folder / "fold3_review_merged.json"
    files = sorted(glob.glob(str(folder / "human_fold3_review_*.json")))
    assert files, "답 파일이 없습니다"
    docs = [json.loads(Path(f).read_text(encoding="utf-8")) for f in files]
    assert len({(d["dataset_version"], d["generated_at"]) for d in docs}) == 1, "서로 다른 페이지에서 만든 답입니다"
    base = {a["id"]: a for a in docs[0]["answers"]}
    for d in docs:
        assert {a["id"] for a in d["answers"]} == set(base) and len(d["answers"]) == len(base), d["checker"]

    rows = []
    for pid, a in sorted(base.items(), key=lambda kv: kv[1]["no"]):
        votes = []
        for d in docs:
            x = next(y for y in d["answers"] if y["id"] == pid)
            if x["decision"]:
                votes.append({"checker": d["checker"], "decision": x["decision"], "note": x["note"].strip()})
        ds = {v["decision"] for v in votes}
        status = "미정" if not ds else "갈림" if len(ds) == 2 else ("쓴다" if ds == {"O"} else "뺀다")
        rows.append({k: a[k] for k in ("no", "id", "fold", "work", "group", "real", "src")} |
                    {"status": status, "coverage": len(votes), "votes": votes})

    def tally(rs):
        return {"쌍": len(rs), "오류": sum(r["group"] == "error" for r in rs),
                "실제오류": sum(r["group"] == "error" and r["real"] for r in rs), "정상": sum(r["group"] == "nodiff" for r in rs)}

    kept = [r for r in rows if r["status"] == "쓴다"]
    summary = {"checkers": [d["checker"] for d in docs], "dataset_version": docs[0]["dataset_version"],
               "status": dict(Counter(r["status"] for r in rows)), "coverage": dict(Counter(r["coverage"] for r in rows)),
               "before": tally(rows), "after_keep": tally(kept),
               "after_keep_by_fold": {f: tally([r for r in kept if r["fold"] == f]) for f in "ABC"},
               "dropped_by_fold_group": dict(Counter(f"{r['fold']}·{r['group']}·{'real' if r['real'] else 'synth'}"
                                                     for r in rows if r["status"] == "뺀다"))}
    out.write_text(json.dumps({"summary": summary, "pairs": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:3])
