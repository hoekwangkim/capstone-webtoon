"""회차 넘어 짝짓기(make_pairs_cross.py) 쌍 중 판정 모델에 새로 넣어야 하는 쌍만 bundle로 만든다.
- 그림 규칙·질문은 build_e2e_heads_bundle.py와 같다. 다른 점: 앞 등장이 다른 회차일 수 있어 그 회차 그림에서 자른다.
- 이미 돌린 쌍(e2e_heads에서 query와 prev가 같은 쌍)은 넣지 않는다. 같은 입력·greedy라 답이 같으므로 기존 답을 쓴다(merge_e2e_cross.py).
쓰는 법: python build_e2e_cross_bundle.py --data <webtoon_data> --out <출력>
"""
import argparse
import glob
import hashlib
import json
import shutil
import sys
import unicodedata
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
T22 = HERE.parent / "task22"
sys.path.insert(0, str(T22))
from build_t44_eval_bundle import MAX_PIXELS, render  # noqa: E402
from build_training_manifest import file_hash, pixel_hash, resolve, write_json  # noqa: E402
from sheet_sft_core import ROLE_NOTE, make_messages  # noqa: E402

GROUP = "e2e"
nfc = lambda t: unicodedata.normalize("NFC", t)


def load(dirname, tag):
    f = [p for p in glob.glob(str(HERE / dirname / "pairs_*.jsonl")) if nfc(Path(p).name) == f"pairs_{tag}.jsonl"]
    assert len(f) == 1, (dirname, tag)
    return [json.loads(l) for l in open(f[0], encoding="utf-8")]


def same_prev(old, new, rel):
    if old is None or new is None:
        return False
    return new["episode"] == rel and (old["piece"], old["i"]) == (new["piece"], new["i"])


def main(data, out):
    if out.exists():
        raise FileExistsError(out)
    episodes = [nfc(e) for e in json.loads((HERE.parent / "testset/real_44_testset.json").read_text())["episodes"]]
    prompt = (T22 / "judge_v4.txt").read_text().strip()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
    messages = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], False)[:1]
    assert messages[0]["content"][-1]["text"] == prompt + ROLE_NOTE
    Image.MAX_IMAGE_PIXELS = None
    imgs = {}

    def ep_img(rel):
        if rel not in imgs:
            with Image.open(resolve(data, rel + "/episode.png")) as im:
                imgs[rel] = im.convert("RGB")
        return imgs[rel]

    out.mkdir(parents=True)
    per, stats = {}, {}
    for rel in episodes:
        work, ep = rel.split("/")
        tag = f"{work}_{ep}"
        old = {(r["query"]["piece"], r["query"]["i"]): r["prev"] for r in load("e2e_heads", tag)}
        new = [r for r in load("e2e_cross", tag) if r["prev"] is not None]
        todo = [r for r in new if not same_prev(old[(r["query"]["piece"], r["query"]["i"])], r["prev"], rel)]
        stats[ep] = {"pairs": len(new), "reuse": len(new) - len(todo), "new": len(todo)}
        if not todo:
            continue
        bdir = out / ep
        (bdir / "images").mkdir(parents=True)
        (bdir / "v4_nosheet").mkdir()
        rendered = {}

        def appearance(side, side_rel):
            ident = (side_rel, side["piece"], side["i"])
            if ident not in rendered:
                im = ep_img(side_rel)
                image, scale = render(im.crop((0, side["y0"], im.width, side["y1"])), side["box"])
                name = f"images/{side_rel.split('/')[1]}_p{side['piece']:03d}_{side['i']}.png"
                image.save(bdir / name)
                rendered[ident] = {"file": name, "pixel": pixel_hash(image), "raw": hashlib.sha256(image.tobytes()).hexdigest(),
                                   "size": list(image.size), "scale": scale}
            return rendered[ident]

        inf, rec = [], []
        for r in todo:
            key = f"{rel}|{r['query']['piece']}|{r['query']['i']}"
            s = [appearance(r["prev"], r["prev"]["episode"]), appearance(r["query"], rel)]
            files = [x["file"] for x in s]
            inf.append({"id": key, "group": GROUP, "images": files, "messages": messages})
            rec.append({"id": key, "group": GROUP, "episode": rel, "prev": r["prev"], "query": r["query"], "dist": r["dist"], "images": files,
                        "rendered_pixel_sha256": [x["pixel"] for x in s], "rendered_raw_sha256": [x["raw"] for x in s],
                        "rendered_sizes": [x["size"] for x in s], "scales": [x["scale"] for x in s], "sheet_id": None})
        (bdir / "v4_nosheet/t44.inference.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inf))
        (bdir / "t44.metadata.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rec))
        shutil.copy2(T22 / "judge_v4.txt", bdir / "judge_v4.txt")
        write_json(bdir / "checksums.json", {p.relative_to(bdir).as_posix(): file_hash(p) for p in sorted(bdir.rglob("*"))
                                             if p.is_file() and p != bdir / "checksums.json"})
        per[ep] = {"pairs": len(todo), "images": len(rendered), "checksums_sha256": file_hash(bdir / "checksums.json")}
        print(ep, stats[ep], flush=True)
    write_json(out / "summary.json", {"dataset_version": "e2e_cross_v1", "pairs": sum(v["pairs"] for v in per.values()), "episodes": per,
                                      "reuse_stats": stats, "max_pixels": MAX_PIXELS, "pairs_source": "fold3/e2e_cross (make_pairs_cross.py)"})
    print(json.dumps({k: sum(v[k] for v in stats.values()) for k in ("pairs", "reuse", "new")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    main(a.data, a.out)
