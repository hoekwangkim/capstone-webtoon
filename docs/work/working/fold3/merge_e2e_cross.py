"""회차 넘어 짝짓기 쌍의 답을 모아 score_e2e.py score가 읽는 jsonl로 만든다.
- 새로 돌린 쌍: e2e_cross bundle + 새 실행 답(입력 그림 sha가 bundle과 같아야 함).
- 다시 쓴 쌍: e2e_heads bundle + 기존 실행 답(e2e_heads_foldC_v2). query와 prev가 같은 쌍만 쓴다.
쓰는 법: python merge_e2e_cross.py <cross bundle> <cross run 폴더> <heads bundle> <heads run 폴더> <출력 jsonl>
"""
import glob
import json
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = "t44_v4_nosheet"
nfc = lambda t: unicodedata.normalize("NFC", t)


def answers(run, ep):
    p = Path(run) / ep / V / "answers.jsonl"
    return {a["key"]: a for a in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def meta(bundle, ep):
    p = Path(bundle) / ep / "t44.metadata.jsonl"
    return {m["id"]: m for m in map(json.loads, p.read_text().splitlines())} if p.exists() else {}


def main(cb, cr, hb, hr, out):
    episodes = [nfc(e) for e in json.loads((HERE.parent / "testset/real_44_testset.json").read_text())["episodes"]]
    rows, rep = [], {}
    for rel in episodes:
        work, ep = rel.split("/")
        f = [p for p in glob.glob(str(HERE / "e2e_cross/pairs_*.jsonl")) if nfc(Path(p).name) == f"pairs_{work}_{ep}.jsonl"]
        pairs = [r for r in map(json.loads, open(f[0], encoding="utf-8")) if r["prev"] is not None]
        cm, ca, hm, ha = meta(cb, ep), answers(cr, ep), meta(hb, ep), answers(hr, ep)
        n_new = n_old = 0
        for r in pairs:
            key = f"{rel}|{r['query']['piece']}|{r['query']['i']}"
            if key in cm:
                a, m = ca[key], cm[key]
                n_new += 1
            else:
                a, m = ha[key], hm[key]
                assert (m["prev"]["piece"], m["prev"]["i"]) == (r["prev"]["piece"], r["prev"]["i"]) and r["prev"]["episode"] == rel, key
                n_old += 1
            assert a["image_sha256"] == m["rendered_raw_sha256"], key
            rows.append({"key": key, "episode": rel, "query": r["query"], "prev": r["prev"], "dist": r["dist"], "ver": "v4_foldC_cross",
                         "tokens": a.get("tokens"), "out_tokens": a.get("out_tokens"), "sec": a.get("sec"),
                         "output_validation": a.get("output_validation"), "answer": a["answer"]})
        assert n_new == len(cm), (ep, n_new, len(cm))
        rep[ep] = {"pairs": len(pairs), "new": n_new, "reused": n_old}
    Path(out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"pairs": len(rows), "per_episode": rep}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
