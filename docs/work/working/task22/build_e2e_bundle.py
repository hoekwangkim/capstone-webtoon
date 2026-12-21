"""stage 8: 44교시 13회차의 자동 비교 쌍(end2end/pairs_44교시*.jsonl, 짝이 있는 등장만)을 LoRA 추론 bundle로 만듭니다.

- 회차마다 bundle 하나를 만듭니다(<out>/<ep>/). 실행기 run_t44_eval_v2.py를 고치지 않고 회차 단위로 끊어 돌리기 위해서입니다.
  묶음 이름은 "e2e" 하나이고, 실행기에는 --expect-groups '{"e2e": <쌍 수>}'로 넘깁니다.
- 그림은 build_t44_eval_bundle.render와 같은 규칙입니다(조각 전체, 그림당 80만 화소 상한, LANCZOS, 축소 뒤 빨간 4px box).
  같은 등장(조각, i)은 여러 쌍에 쓰여도 그림 파일 하나만 둡니다.
- 질문은 judge_v4 + sheet_sft_core.ROLE_NOTE, 그림 두 장(앞 컷, 검사 컷)입니다. 시트는 붙이지 않습니다.
- key는 학습 전 end-to-end 기준선(end2end/out/judge_v3_t44.jsonl)과 같은 "<회차>|<조각>|<i>"입니다. 정답은 넣지 않습니다.
- 검사: 쌍 수(pairs_summary.json), 기준선과 key 집합·그림 크기가 같은지, box가 그림 안인지, 학습 bundle에 44교시가 없는지.
조건: docs/work/plans/task_22_stage8_end2end_plan.md
사용: python build_e2e_bundle.py --data <webtoon_data> --train-meta <sft_sheet_synth_v2/base/examples.metadata.jsonl> --out <e2e_t44_v1/bundle>
"""
import argparse
import hashlib
import json
import shutil
import unicodedata
from pathlib import Path

from PIL import Image

from build_t44_eval_bundle import MAX_PIXELS, render
from build_training_manifest import file_hash, pixel_hash, resolve, write_json
from sheet_sft_core import ROLE_NOTE, make_messages

HERE = Path(__file__).resolve().parent
E2E = HERE.parent / "end2end"
TESTSET = HERE.parent / "testset" / "real_44_testset.json"
BASELINE = E2E / "out" / "judge_v3_t44.jsonl"
GROUP = "e2e"


def nfc(text):
    return unicodedata.normalize("NFC", text)


def find_pairs_file(tag):
    hits = [p for p in E2E.glob("pairs_*.jsonl") if nfc(p.name) == f"pairs_{tag}.jsonl"]
    assert len(hits) == 1, tag
    return hits[0]


def main(data, train_meta, out):
    if out.exists():
        raise FileExistsError("기존 결과는 덮어쓰지 않습니다")
    episodes = [nfc(e) for e in json.loads(TESTSET.read_text())["episodes"]]
    assert len(episodes) == 13 and len(set(episodes)) == 13
    pairs_summary = {nfc(k): v for k, v in json.loads((E2E / "pairs_summary.json").read_text()).items()}
    baseline = {}
    for line in BASELINE.read_text().splitlines():
        if line.strip():
            a = json.loads(line)
            baseline[nfc(a["key"])] = a
    prompt = (HERE / "judge_v4.txt").read_text().strip()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
    dummy = {"role": "assistant", "content": [{"type": "text", "text": ""}]}
    messages = make_messages([user, dummy], False)[:1]  # 학습 control·「판정만」 v4_nosheet와 같은 함수
    assert messages[0]["content"][-1]["text"] == prompt + ROLE_NOTE and len(messages[0]["content"]) == 3
    Image.MAX_IMAGE_PIXELS = None
    out.mkdir(parents=True)
    per_episode, all_keys, box_problems, size_match, source_hashes = {}, set(), [], {True: 0, False: 0}, {}
    for rel in episodes:
        work, ep = rel.split("/")
        tag = f"{work}_{ep}"
        pairs_file = find_pairs_file(tag)
        rows = [json.loads(x) for x in pairs_file.read_text().splitlines() if x.strip()]
        rows = [r for r in rows if r["prev"] is not None]
        assert len(rows) == pairs_summary[tag]["pairs"], (tag, len(rows))
        src = resolve(data, rel + "/episode.png")
        source_hashes[rel] = file_hash(src)
        with Image.open(src) as im:
            episode = im.convert("RGB")
        bdir = out / ep
        (bdir / "images").mkdir(parents=True)
        (bdir / "v4_nosheet").mkdir()
        rendered = {}  # (조각, i) → 그림 기록

        def appearance(side, key, role):
            ident = (side["piece"], side["i"])
            if ident in rendered:
                assert rendered[ident]["box"] == side["box"] and rendered[ident]["y"] == [side["y0"], side["y1"]], (key, role)
                return rendered[ident]
            if not 0 <= side["y0"] < side["y1"] <= episode.height:
                box_problems.append({"key": key, "role": role, "problem": "조각 y 범위가 회차 그림 밖"})
            piece = episode.crop((0, side["y0"], episode.width, side["y1"]))
            x0, y0, x1, y1 = side["box"]
            if not (0 <= x0 < x1 <= piece.width and 0 <= y0 < y1 <= piece.height):
                box_problems.append({"key": key, "role": role, "box": side["box"], "size": list(piece.size), "problem": "box가 그림 밖"})
            image, scale = render(piece, side["box"])
            name = f"images/p{side['piece']:03d}_{side['i']}.png"
            image.save(bdir / name)
            with Image.open(bdir / name) as saved:
                assert saved.convert("RGB").tobytes() == image.tobytes(), "PNG 저장 뒤 pixel이 달라졌습니다"
            rendered[ident] = {"file": name, "box": side["box"], "y": [side["y0"], side["y1"]], "scale": scale,
                               "size": list(image.size), "raw": hashlib.sha256(image.tobytes()).hexdigest(), "pixel": pixel_hash(image)}
            return rendered[ident]

        inference, records = [], []
        for r in rows:
            assert nfc(r["episode"]) == rel
            key = f"{rel}|{r['query']['piece']}|{r['query']['i']}"
            assert key not in all_keys and key in baseline, key
            all_keys.add(key)
            sides = [appearance(r["prev"], key, "prev"), appearance(r["query"], key, "query")]
            size_match[[s["size"] for s in sides] == [list(x) for x in baseline[key]["sizes"]]] += 1
            images = [s["file"] for s in sides]
            inference.append({"id": key, "group": GROUP, "images": images, "messages": messages})
            records.append({"id": key, "group": GROUP, "episode": rel, "prev": r["prev"], "query": r["query"], "dist": r["dist"],
                            "images": images, "rendered_pixel_sha256": [s["pixel"] for s in sides],
                            "rendered_raw_sha256": [s["raw"] for s in sides], "rendered_sizes": [s["size"] for s in sides],
                            "scales": [s["scale"] for s in sides], "sheet_id": None})
        (bdir / "v4_nosheet" / "t44.inference.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in inference))
        (bdir / "t44.metadata.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in records))
        shutil.copy2(HERE / "judge_v4.txt", bdir / "judge_v4.txt")
        write_json(bdir / "checksums.json", {p.relative_to(bdir).as_posix(): file_hash(p) for p in sorted(bdir.rglob("*"))
                                             if p.is_file() and p != bdir / "checksums.json"})
        per_episode[ep] = {"pairs": len(rows), "images": len(rendered), "checksums_sha256": file_hash(bdir / "checksums.json"),
                           "pairs_file_sha256": file_hash(pairs_file)}
        print(ep, per_episode[ep]["pairs"], "쌍", per_episode[ep]["images"], "그림", flush=True)
        del episode
    assert all_keys == set(baseline), "기준선(judge_v3_t44)과 쌍 집합이 다릅니다"
    train = [json.loads(x) for x in Path(train_meta).read_text().splitlines() if x.strip()]
    leak = {"train_examples": len(train),
            "train_works_with_44": sorted({m["work"] for m in train if "44교시" in nfc(m["work"])}),
            "train_paths_with_44": sorted({nfc(s["path"]) for m in train for s in m["source_images"] if "44교시" in nfc(s["path"])}),
            "source_file_overlap": sorted(set(source_hashes.values()) & {s["sha256"] for m in train for s in m["source_images"] if "sha256" in s})}
    leak["clean"] = not (leak["train_works_with_44"] or leak["train_paths_with_44"] or leak["source_file_overlap"])
    summary = {"dataset_version": "e2e_t44_v1", "pairs": len(all_keys), "group": GROUP, "episodes": per_episode,
               "images": sum(v["images"] for v in per_episode.values()),
               "prompt_sha256": file_hash(HERE / "judge_v4.txt"), "role_note_sha256": hashlib.sha256(ROLE_NOTE.encode()).hexdigest(),
               "rendering": {"max_pixels": MAX_PIXELS, "resample": "LANCZOS", "outline_rgb": [255, 40, 30],
                             "outline_width_after_resize": 4, "view_crop": False, "pillow": Image.__version__},
               "box_provenance": "자동 쌍(end2end make_pairs)의 인물 box. 사람 검수 아님",
               "box_problems": box_problems,
               "baseline_size_match": {"same": size_match[True], "different": size_match[False], "baseline": str(BASELINE.relative_to(HERE.parent))},
               "source_files": source_hashes, "leak_check": leak}
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("episodes", "source_files")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--train-meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    main(args.data, args.train_meta, args.out)
