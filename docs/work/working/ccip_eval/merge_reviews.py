# 검수 페이지(claude.ai artifact)에서 제출된 검수 결과를 합친다.
# 쓰는 법: python merge_reviews.py <reviews json 폴더> [--write]
#   reviews json 폴더: ArtifactData list(collection "reviews", out_dir=...)로 받은 <out_dir>/reviews/*.json
#   --write 없이: 사람끼리 답이 같은 것과 다른 것을 세어 보여 주기만 한다.
#   --write: 모든 검수자의 답이 같은 그림만 labels_<태그>.csv에 반영한다. 처음 한 번은 원래 초벌을 labels_<태그>_초벌.csv로 남긴다.
#            답이 갈린 그림은 disagree_<태그>.csv에 적고 라벨은 바꾸지 않는다. 합의한 뒤 다시 돌린다.
# 새 인물(N1, N2…)은 검수자마다 번호가 따로 붙으므로 합치지 않고 답이 갈린 것으로 둔다.
# MULTI는 들어 있는 인물(multi_ids)까지 같아야 같은 답이다. 검수자가 고르지 않았으면 라벨의 초벌 multi_ids를 그 사람의 답으로 본다.
import csv
import glob
import json
import os
import re
import shutil
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
is_new = lambda i: re.fullmatch(r"N\d+", i) is not None  # 검수 페이지에서 새로 만든 인물


def load_reviews(folder):
    out = {}
    for p in sorted(glob.glob(os.path.join(folder, "**", "*.json"), recursive=True)):
        doc = json.load(open(p, encoding="utf-8"))
        body = doc.get("data", doc) if isinstance(doc, dict) else {}
        if "changes" not in body:
            continue
        out[os.path.splitext(os.path.basename(p))[0]] = body
    return out


def main(folder, write):
    reviews = load_reviews(folder)
    if len(reviews) < 2:
        print(f"제출한 검수자 {len(reviews)}명. 2명이 제출해야 합칩니다.")
    who = list(reviews)
    for path in sorted(glob.glob(os.path.join(HERE, "labels_*.csv"))):
        tag = os.path.basename(path)[len("labels_"):-len(".csv")]
        if tag.endswith("_초벌"):
            continue
        base = os.path.join(HERE, f"labels_{tag}_초벌.csv")
        rows = list(csv.DictReader(open(base if os.path.exists(base) else path, encoding="utf-8")))
        fields = list(rows[0].keys())
        if "multi_ids" not in fields:
            fields.append("multi_ids")

        def answer(w, r):
            i = ((reviews[w].get("changes") or {}).get(tag) or {}).get(r["crop"], r["id"])
            if i != "MULTI":
                return i
            inc = ((reviews[w].get("multi") or {}).get(tag) or {}).get(r["crop"])
            return "MULTI:" + ("+".join(sorted(inc)) if inc else (r.get("multi_ids") or ""))

        answers = {r["crop"]: [answer(w, r) for w in who] for r in rows}
        agree_changed, disagree = [], []
        for r in rows:
            a = answers[r["crop"]]
            if not a:
                continue
            cur = r["id"] if r["id"] != "MULTI" else "MULTI:" + (r.get("multi_ids") or "")
            if len(set(a)) == 1 and not is_new(a[0]):
                if a[0] != cur:
                    agree_changed.append((r["crop"], r["id"], a[0]))
            else:
                disagree.append((r["crop"], r["id"], a))
        done = Counter(bool((reviews[w].get("done") or {}).get(tag)) for w in who)
        print(f"{tag} | 검수자 {len(who)} (다 봤다고 표시 {done[True]}) | 모두 같은 답으로 바뀐 것 {len(agree_changed)} | 답이 갈린 것 {len(disagree)}")
        if not write or len(who) < 2:
            continue
        if not os.path.exists(base):
            shutil.copy2(path, base)
        fix = {c: new for c, _, new in agree_changed}
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                if r["crop"] in fix:
                    new = fix[r["crop"]]
                    r = dict(r, id=new.split(":")[0], multi_ids=new.split(":", 1)[1] if new.startswith("MULTI:") else "")
                w.writerow(r)
        with open(os.path.join(HERE, f"disagree_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["crop", "초벌_id"] + [f"검수자{i + 1}" for i in range(len(who))])
            for c, old, a in disagree:
                w.writerow([c, old] + a)


if __name__ == "__main__":
    main(sys.argv[1], "--write" in sys.argv)
