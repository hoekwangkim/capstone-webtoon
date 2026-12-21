"""44교시 회차 전체 시험 bundle(머리 탐지기 포함 쌍)을 만든다. fold C 모델(A+B로 학습, 44교시를 안 봄)로 돌린다.
task22/build_e2e_bundle.py와 같은 그림 규칙(조각 전체, 80만 화소 상한, 빨간 4px box)·같은 질문(judge_v4 + ROLE_NOTE)이다.
다른 점: 쌍 파일이 fold3/e2e_heads/(make_pairs_heads.py 출력)이고, 기존 기준선과 쌍 집합 비교를 하지 않는다(쌍이 늘었기 때문).
누수 검사: fold C 학습 쌍(train_ids_C) 중 44교시가 없어야 한다.
쓰는 법: python build_e2e_heads_bundle.py --data <webtoon_data> --fold3 <fold3_v1 폴더> --out <출력>
"""
import argparse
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

PAIRS = HERE / "e2e_heads"
TESTSET = HERE.parent / "testset" / "real_44_testset.json"
GROUP = "e2e"


def nfc(t):
    return unicodedata.normalize("NFC", t)


def main(data, fold3, out):
    if out.exists():
        raise FileExistsError(out)
    episodes = [nfc(e) for e in json.loads(TESTSET.read_text())["episodes"]]
    summ = {nfc(k): v for k, v in json.loads((PAIRS / "pairs_summary.json").read_text()).items()}
    folds = json.loads((fold3 / "folds.json").read_text())
    meta = {m["id"]: m for m in map(json.loads, (fold3 / "train_bundle/base/examples.metadata.jsonl").read_text().splitlines())}
    leak = sorted({meta[i]["work"] for i in folds["C"]["train_ids"] if "44교시" in nfc(meta[i]["work"])})
    assert not leak, leak
    prompt = (T22 / "judge_v4.txt").read_text().strip()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
    messages = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], False)[:1]
    assert messages[0]["content"][-1]["text"] == prompt + ROLE_NOTE
    Image.MAX_IMAGE_PIXELS = None
    out.mkdir(parents=True)
    per = {}
    for rel in episodes:
        work, ep = rel.split("/")
        tag = f"{work}_{ep}"
        f = [p for p in PAIRS.glob("pairs_*.jsonl") if nfc(p.name) == f"pairs_{tag}.jsonl"]
        assert len(f) == 1, tag
        rows = [r for r in map(json.loads, f[0].read_text().splitlines()) if r["prev"] is not None]
        assert len(rows) == summ[tag]["pairs"], tag
        with Image.open(resolve(data, rel + "/episode.png")) as im:
            episode = im.convert("RGB")
        bdir = out / ep
        (bdir / "images").mkdir(parents=True)
        (bdir / "v4_nosheet").mkdir()
        rendered = {}

        def appearance(side):
            ident = (side["piece"], side["i"])
            if ident not in rendered:
                piece = episode.crop((0, side["y0"], episode.width, side["y1"]))
                image, scale = render(piece, side["box"])
                name = f"images/p{side['piece']:03d}_{side['i']}.png"
                image.save(bdir / name)
                rendered[ident] = {"file": name, "pixel": pixel_hash(image), "raw": hashlib.sha256(image.tobytes()).hexdigest(),
                                   "size": list(image.size), "scale": scale}
            return rendered[ident]

        inf, rec = [], []
        for r in rows:
            key = f"{rel}|{r['query']['piece']}|{r['query']['i']}"
            s = [appearance(r["prev"]), appearance(r["query"])]
            imgs = [x["file"] for x in s]
            inf.append({"id": key, "group": GROUP, "images": imgs, "messages": messages})
            rec.append({"id": key, "group": GROUP, "episode": rel, "prev": r["prev"], "query": r["query"], "dist": r["dist"], "images": imgs,
                        "rendered_pixel_sha256": [x["pixel"] for x in s], "rendered_raw_sha256": [x["raw"] for x in s],
                        "rendered_sizes": [x["size"] for x in s], "scales": [x["scale"] for x in s], "sheet_id": None})
        (bdir / "v4_nosheet/t44.inference.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inf))
        (bdir / "t44.metadata.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rec))
        shutil.copy2(T22 / "judge_v4.txt", bdir / "judge_v4.txt")
        write_json(bdir / "checksums.json", {p.relative_to(bdir).as_posix(): file_hash(p) for p in sorted(bdir.rglob("*"))
                                             if p.is_file() and p != bdir / "checksums.json"})
        per[ep] = {"pairs": len(rows), "images": len(rendered), "checksums_sha256": file_hash(bdir / "checksums.json")}
        print(ep, per[ep], flush=True)
    write_json(out / "summary.json", {"dataset_version": "e2e_heads_v1", "pairs": sum(v["pairs"] for v in per.values()), "episodes": per,
                                      "max_pixels": MAX_PIXELS, "pairs_source": "fold3/e2e_heads (make_pairs_heads.py)", "leak_check_fold_C": "44교시 없음"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--fold3", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    main(a.data, a.fold3, a.out)
