"""train422 시트 bundle(sft_sheet_synth_v2)을 B(인물 기준 쪽 칸) 입력으로 바꾼 새 bundle을 만듭니다.

바꾸는 것: 질문 마지막 출력 형식 줄(judge_v4_b.txt), 정답 schema(answer_schema_b.json), 정답 JSON에 쪽 두 칸.
바꾸지 않는 것: 그림·box·split·쌍 순서·기존 6칸 정답 값·시트 연결.
- 로더(lora_experiment_core.load_bundle)가 base/judge_v4.txt, base/answer_schema.json 이름을 고정해서 읽으므로,
  B bundle에서는 그 이름에 B용 내용을 넣습니다(summary.json에 기록).
- 쪽 라벨: task22/b_side_targets_v2.json(438쌍).
사용: python build_b_bundle.py --src <sft_sheet_synth_v2> --out <sft_sheet_synth_v2_b>
"""
import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from b_side_core import SIDE_FIELDS, with_sides
from sheet_sft_core import make_messages, load_sheet_bundle

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def write_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main(src, out):
    if out.exists():
        raise FileExistsError(out)
    old_prompt = (src / "base/judge_v4.txt").read_text().strip()
    assert sha(src / "base/judge_v4.txt") == sha(HERE / "judge_v4.txt")
    new_prompt = (HERE / "judge_v4_b.txt").read_text().strip()
    labels = json.loads((HERE / "b_side_targets_v2.json").read_text())["targets"]
    shutil.copytree(src, out)
    base = out / "base"
    shutil.copy2(HERE / "judge_v4_b.txt", base / "judge_v4.txt")
    shutil.copy2(HERE / "answer_schema_b.json", base / "answer_schema.json")
    meta = read_jsonl(base / "examples.metadata.jsonl")
    targets = {}
    for m in meta:
        sides = {k: labels[m["id"]][k] for k in SIDE_FIELDS}
        m["assistant_target"] = with_sides(m["assistant_target"], sides)
        m["acceptable_targets"] = [with_sides(t, sides) for t in m["acceptable_targets"]]
        m["b_side_source"] = labels[m["id"]]["source"]
        targets[m["id"]] = m["assistant_target"]
    write_jsonl(base / "examples.metadata.jsonl", meta)
    conn = {c["id"]: c for c in json.loads((out / "connections.json").read_text())}
    for split in ["train", "validation"]:
        rows = read_jsonl(src / f"base/{split}.jsonl")
        new_rows = []
        for r in rows:
            user, assistant = r["messages"]
            assert user["content"][2]["text"] == old_prompt
            old_target = json.loads(assistant["content"][0]["text"])
            t = targets[r["id"]]
            assert {k: t[k] for k in old_target} == old_target, r["id"]
            user = {**user, "content": [*user["content"][:2], {"type": "text", "text": new_prompt}]}
            assistant = {"role": "assistant", "content": [{"type": "text", "text": json.dumps(t, ensure_ascii=False)}]}
            new_rows.append({**r, "messages": [user, assistant]})
        write_jsonl(base / f"{split}.jsonl", new_rows)
        write_jsonl(base / f"{split}.inference.jsonl", [{**r, "messages": r["messages"][:1]} for r in new_rows])
        for arm in ["control", "sheet"]:
            old_arm = read_jsonl(src / arm / f"{split}.jsonl")
            arm_rows = []
            for r, o in zip(new_rows, old_arm, strict=True):
                assert r["id"] == o["id"]
                has = arm == "sheet" and conn[r["id"]]["sheet_id"] is not None
                arm_rows.append({"id": r["id"], "images": o["images"], "messages": make_messages(r["messages"], has)})
            write_jsonl(out / arm / f"{split}.jsonl", arm_rows)
            write_jsonl(out / arm / f"{split}.inference.jsonl", [{**r, "messages": r["messages"][:1]} for r in arm_rows])
    summary = {"dataset_version": out.name, "parent": str(src), "parent_checksums_sha256": sha(src / "checksums.json"),
               "change": "질문 출력 형식 줄 + 정답 JSON에 「앞 컷 쪽」「검사 컷 쪽」(같은인물 바로 뒤). 그림·split·기존 6칸 값 불변",
               "file_name_note": "base/judge_v4.txt = judge_v4_b.txt, base/answer_schema.json = answer_schema_b.json (로더가 이름 고정)",
               "prompt_sha256": sha(HERE / "judge_v4_b.txt"), "schema_sha256": sha(HERE / "answer_schema_b.json"),
               "labels": "task22/b_side_targets_v2.json", "labels_sha256": sha(HERE / "b_side_targets_v2.json"),
               "side_counts": {s: dict(Counter((t["종류"], t["앞 컷 쪽"], t["검사 컷 쪽"]) .__str__() for i, t in targets.items()
                                             if next(m for m in meta if m["id"] == i)["split"] == s).most_common(12))
                               for s in ["train", "validation"]}}
    (out / "summary_b.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    base_keys = json.loads((src / "base/checksums.json").read_text()).keys()
    (base / "checksums.json").write_text(json.dumps({k: sha(base / k) for k in base_keys}, ensure_ascii=False, indent=2) + "\n")
    root_keys = list(json.loads((src / "checksums.json").read_text()).keys()) + ["summary_b.json"]
    (out / "checksums.json").write_text(json.dumps({k: sha(out / k) for k in root_keys}, ensure_ascii=False, indent=2) + "\n")
    n = (sum(1 for _ in read_jsonl(base / "train.jsonl")), sum(1 for _ in read_jsonl(base / "validation.jsonl")))
    for arm in ["control", "sheet"]:
        loaded = load_sheet_bundle(out, arm, n)
        print(arm, {k: len(v) for k, v in loaded.items()}, "images/row",
              dict(Counter(len(r["pil_images"]) for r in loaded["train"] + loaded["validation"])))
    print(json.dumps(summary["side_counts"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.src, a.out)
