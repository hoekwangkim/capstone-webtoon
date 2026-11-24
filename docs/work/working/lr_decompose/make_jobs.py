# targets.csv와 질문 파일로 model에 넣을 질문 목록(jobs)을 만든다.
# 쓰는 법: python make_jobs.py <dev|test|all> <prompts.json> <jobs.jsonl>
# 컷 1장마다 질문 파일에 든 질문을 전부 만든다. v1·v2는 A·B1·B2, v3는 V·B1u·B2u·S·H.
import csv, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
split, prompts_path, out = sys.argv[1:4]
P = json.load(open(prompts_path, encoding="utf-8"))
rows = [r for r in csv.DictReader(open(os.path.join(HERE, "targets.csv"), encoding="utf-8")) if r["use"] == "yes" and split in (r["split"], "all")]
n = 0
with open(out, "w", encoding="utf-8") as f:
    for r in rows:
        for kind in ("n", "e"):
            for q in P:
                prompt = P[q].format(desc=r["desc"], action=r["action"])
                f.write(json.dumps({"id": f"r{int(r['row']):03d}_{kind}_{q}", "image": r[f"{kind}_file"], "prompt": prompt}, ensure_ascii=False) + "\n")
                n += 1
print(split, len(rows), "줄,", n, "질문")
