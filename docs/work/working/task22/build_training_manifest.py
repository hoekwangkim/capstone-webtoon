"""검수 근거와 원본 회차를 보존하는 학습 준비용 manifest를 생성합니다.

이 출력은 학습 입력이 아닙니다. 사람 검수와 target box가 완성된 뒤 별도
SFT 변환 단계에서 ready_for_training을 확인해야 합니다.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import unicodedata

import openpyxl
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FOCUS = {"좌우", "생성소멸"}
SEED = 20261126


def nfc(value):
    return unicodedata.normalize("NFC", str(value if value is not None else "")).strip()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_id(prefix, value):
    return prefix + digest(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())[:16]


def resolve(root, relative):
    """NFC/NFD를 연결하되 root 밖의 경로와 모호한 이름은 거부합니다."""
    relative = nfc(relative)
    parts = relative.split("/")
    if not relative or relative.startswith("/") or any(p in {"", ".", ".."} for p in parts):
        raise ValueError(f"허용하지 않는 상대 경로: {relative}")
    cur = Path(root).resolve()
    for part in parts:
        matches = [p for p in cur.iterdir() if nfc(p.name) == part]
        if len(matches) != 1:
            raise FileNotFoundError(relative)
        cur = matches[0]
    cur = cur.resolve()
    if not cur.is_relative_to(Path(root).resolve()):
        raise ValueError("root 밖의 symlink입니다")
    return cur


def episode(relative):
    parts = PurePosixPath(nfc(relative)).parts
    idx = next((i for i, p in enumerate(parts) if re.fullmatch(r"ep\d+", p)), None)
    if idx is None or idx == 0:
        raise ValueError(f"회차 식별 불가: {relative}")
    return parts[idx - 1] + "/ep" + str(int(parts[idx][2:])).zfill(3)


def work_key(value):
    return re.sub(r"[\W_]", "", nfc(value)).casefold()


def held_out(relative, aihub):
    ep = episode(relative)
    work, number = ep.rsplit("/ep", 1)
    if work_key(work) in {work_key(x) for x in {"44교시 생존 수업", "히어로킬러"} | set(aihub)}:
        return True
    return work == "사신소년_2부" and 129 <= int(number) <= 155


def pixel_hash(image):
    im = image.convert("RGB")
    h = hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode())
    for y in range(0, im.height, 256):
        h.update(im.crop((0, y, im.width, min(im.height, y + 256))).tobytes())
    return h.hexdigest()


def image_info(root, relative):
    p = resolve(root, relative)
    with Image.open(p) as im:
        im.load()
        return {"path": nfc(relative), "sha256": file_hash(p),
                "pixel_sha256": pixel_hash(im), "size": list(im.size)}


def match_review(review, rows):
    suffix = f"/{review['ep']}/{review['file']}"
    matches = [r for r in rows if r["error_path"].endswith(suffix)]
    original = [r for r in matches if r["row"] == review["row"]]
    if len(original) == 1:
        return original[0]
    # 행이 이동한 경우 유일한 image identity만 허용합니다.
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"검수 행 연결이 모호합니다: {review['id']}")


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, key):
        self.parent.setdefault(key, key)
        if self.parent[key] != key:
            self.parent[key] = self.find(self.parent[key])
        return self.parent[key]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def group_records(records):
    uf = UnionFind()
    for r in records:
        for key in r["leakage_keys"]:
            uf.union("pair:" + r["id"], key)
    members = defaultdict(list)
    for r in records:
        members[uf.find("pair:" + r["id"])].append(r)
    for rs in members.values():
        keys = sorted({k for r in rs for k in r["leakage_keys"]})
        gid = stable_id("g_", keys)
        for r in rs:
            r["group_id"] = gid
    return records


def assign_split(records, seed=SEED, fraction=0.2):
    """회차 group 단위로 결정합니다. 성능 결과는 사용하지 않습니다."""
    eligible = [r for r in records if r["source"] == "human_train_check"]
    groups = sorted({r["group_id"] for r in eligible})
    if len(groups) < 2:
        raise ValueError("분리할 독립 group이 부족합니다")
    rng = random.Random(seed)
    total_types = Counter(t for r in eligible for t in r["types"])
    total_works = Counter(r["work"] for r in eligible)
    def cost(selected):
        val = [r for r in eligible if r["group_id"] in selected]
        if not val or len(val) == len(eligible):
            return float("inf")
        types = Counter(t for r in val for t in r["types"])
        works = Counter(r["work"] for r in val)
        score = abs(len(val) / len(eligible) - fraction) * 10
        score += sum(abs(types[t] / n - fraction) for t, n in total_types.items())
        score += sum(abs(works[w] / n - fraction) for w, n in total_works.items())
        score += 100 * sum(types[t] == 0 or types[t] == n for t, n in total_types.items())
        return score
    # 작은 후보 풀에서 group 조합을 고르며 seed와 결과를 함께 저장합니다.
    options = []
    for _ in range(4000):
        order = rng.sample(groups, len(groups))
        for n in range(max(1, round(len(groups) * fraction) - 2), min(len(groups), round(len(groups) * fraction) + 3)):
            selected = frozenset(order[:n])
            options.append((cost(selected), tuple(sorted(selected))))
    selected = set(min(options)[1])
    existing = {g: "validation" if g in selected else "train" for g in groups}
    for r in records:
        g = r["group_id"]
        if g not in existing:
            existing[g] = "validation" if int(digest(f"{seed}:{g}".encode())[:8], 16) / 2**32 < fraction else "train"
        r["split"] = existing[g]
    return existing


def validate_split(records, aihub):
    seen = {}
    for r in records:
        for im in r["images"]:
            if held_out(im["path"], aihub):
                raise ValueError("시험셋이 준비용 manifest에 들어왔습니다")
        for key in ["group:" + r["group_id"], *r["leakage_keys"]]:
            if key in seen and seen[key] != r["split"]:
                raise ValueError(f"split 간 중복: {key}")
            seen[key] = r["split"]


def load_rows(xlsx):
    book = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    rows = []
    for i, values in enumerate(book["목록"].iter_rows(min_row=3, values_only=True), 3):
        r = list(values) + [None] * 14
        if not r[0]:
            continue
        rows.append({"row": i, "work": nfc(r[0]), "episode_number": r[1],
                     "error_path": nfc(r[2]),
                     "reference_paths": [nfc(p) for p in nfc(r[3]).splitlines() if nfc(p).endswith(".png")],
                     "code": nfc(r[4]), "character": nfc(r[5]), "part": nfc(r[6]),
                     "prop": nfc(r[7]) or "없음", "rationale": nfc(r[8]),
                     "memo": nfc(r[10]), "y": [r[11], r[12]]})
    book.close()
    return rows


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, values):
    Path(path).write_text("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in values), encoding="utf-8")


def crop_candidate(data, pair, side):
    path = resolve(data, pair["episode"] + "/episode.png")
    s = pair[side]
    with Image.open(path) as im:
        if not (0 <= s["y0"] < s["y1"] <= im.height):
            raise ValueError(f"crop 범위 오류: {pair['id']} {side}")
        crop = im.crop((0, s["y0"], im.width, s["y1"])).convert("RGB")
    x0, y0, x1, y1 = s["box"]
    if not (0 <= x0 < x1 <= crop.width and 0 <= y0 < y1 <= crop.height):
        raise ValueError(f"box 범위 오류: {pair['id']} {side}")
    return crop


def build(xlsx, data, out, review_html=None):
    # 사용자가 선택한 로컬 회차 원본은 긴 세로 이미지입니다.
    Image.MAX_IMAGE_PIXELS = None
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("기존 snapshot을 덮어쓰지 않습니다. 새 출력 폴더를 지정하십시오")
    rows = load_rows(xlsx)
    train_review_path = HERE.parent / "testset/human_train_check_김회광.json"
    fp_path = HERE.parent / "end2end/fp_check_sample.json"
    old_fp_path = HERE.parent / "end2end/human_fp_check.json"
    aihub_path = REPO / "docs/tech/AIHub_095_작품목록.md"
    aihub = [line.split("|")[1].strip() for line in aihub_path.read_text().splitlines()
             if line.startswith("|") and len(line.split("|")) > 5 and line.split("|")[4].strip().isdigit()]
    assert len(aihub) == 96, "AI Hub 작품 목록의 형식이 바뀌었습니다"
    review = json.loads(train_review_path.read_text())
    samples = json.loads(fp_path.read_text())["pairs"]
    sources = {"xlsx": Path(xlsx), "human_review": train_review_path, "fp_candidates": fp_path,
               "old_fp_review": old_fp_path, "aihub_exclusions": aihub_path,
               "prompt": HERE / "judge_v4.txt", "answer_schema": HERE / "answer_schema.json"}
    source_hashes = {k: file_hash(p) for k, p in sources.items()}
    cache = {}
    def info(path):
        if path not in cache:
            cache[path] = image_info(data, path)
        return cache[path]
    grouped, excluded, matched, remaps = {}, [], set(), []
    positive_rows = 0
    for check in review["answers"]:
        row = match_review(check, rows)
        matched.add(row["row"])
        if row["row"] != check["row"]:
            remaps.append({"review_row": check["row"], "current_row": row["row"], "image": row["error_path"]})
        code = check["code"]
        kind = next((t for t in FOCUS if code == f"맞음 ({t})"), None)
        if kind is None:
            excluded.append({"source": "human_train_check", "rows": [row["row"]], "reason": "human_corrected_out_of_scope", "paths": [row["error_path"], *row["reference_paths"]]})
            continue
        if row["code"] != kind or any(check.get(k) != v for k, v in {"real": "오류 맞음", "normal": "맞음", "ypos": "맞음"}.items()):
            raise ValueError(f"현재 label과 검수 결과 불일치: {row['row']}")
        paths = [*row["reference_paths"], row["error_path"]]
        if len(paths) != 2:
            raise ValueError(f"2-image pair가 아닙니다: {row['row']}")
        if any(held_out(p, aihub) for p in paths):
            excluded.append({"rows": [row["row"]], "reason": "held_out", "paths": paths})
            continue
        images = [info(p) for p in paths]
        key = tuple(im["pixel_sha256"] for im in images)
        if key[0] == key[1]:
            raise ValueError(f"동일 pixel 이미지에 오류 label: {row['row']}")
        p = grouped.setdefault(key, {"id": stable_id("err_", key), "source": "human_train_check",
            "work": row["work"], "images": images, "path_aliases": [], "annotations": [], "leakage_keys": [],
            "ready_for_training": False, "target_boxes": None, "assistant_target": None})
        p["path_aliases"].append(paths)
        p["leakage_keys"].extend("episode:" + episode(path) for path in paths)
        p["leakage_keys"].extend("pixel:" + im["pixel_sha256"] for im in images)
        p["leakage_keys"].extend("file:" + im["sha256"] for im in images)
        fields = {k: row[k] for k in ["character", "part", "prop", "rationale"]}
        p["annotations"].append({"type": kind, **fields, "sheet_row": row["row"], "review_row": check["row"],
                                  "reviewer": review["checker"], "reviewed_at": review["checked_at"], "query_y": row["y"]})
        positive_rows += 1
    positives = sorted(grouped.values(), key=lambda r: r["id"])
    for r in positives:
        unique = defaultdict(list)
        for a in r["annotations"]:
            unique[tuple(a[k] for k in ["type", "character", "part", "prop", "rationale"])].append(a["sheet_row"])
        r["distinct_annotations"] = [{"type": k[0], "character": k[1], "part": k[2], "prop": k[3], "rationale": k[4], "sheet_rows": v} for k, v in unique.items()]
        r["types"] = sorted({a["type"] for a in r["annotations"]})
        r["leakage_keys"] = sorted(set(r["leakage_keys"]))
        r["path_aliases"] = sorted({tuple(p) for p in r["path_aliases"]})
        r["label_status"] = "error_type_human_checked"
        r["blockers"] = ["reference_and_query_target_boxes_unreviewed"]
        if len(unique) > 1:
            r["blockers"].append("multiple_annotations_require_separate_target_pairs")
        else:
            a = r["distinct_annotations"][0]
            r["draft_target"] = {"같은인물": "예", "차이": "있음", "종류": a["type"], "부위": a["part"], "소품": a["prop"], "근거": a["rationale"]}
            r["blockers"].append("draft_target_requires_review_with_selected_boxes")
    negatives = []
    for s in samples:
        relative = s["episode"] + "/episode.png"
        if held_out(relative, aihub):
            excluded.append({"id": s["id"], "reason": "held_out", "paths": [relative]})
            continue
        path = resolve(data, relative)
        fhash = file_hash(path)
        images = []
        for side in ["prev", "query"]:
            crop = crop_candidate(data, s, side)
            images.append({"path": relative, "sha256": fhash, "pixel_sha256": pixel_hash(crop),
                           "size": list(crop.size), "crop": {k: s[side][k] for k in ["y0", "y1", "box"]}})
        negatives.append({"id": "fp_" + s["id"], "source": "fp_check_sample", "review_id": s["id"],
            "work": s["episode"].split("/")[0], "images": images, "types": [],
            "leakage_keys": sorted({"episode:" + episode(relative), "file:" + fhash, *("pixel:" + im["pixel_sha256"] for im in images)}),
            "label_status": "pending_full_scope_human_review", "ready_for_training": False,
            "assistant_target": None, "blockers": ["old_review_only_rejected_model_claim", "user_requires_rereview"],
            "provenance": {"old_review_not_accepted": True, "decision": "2026-11-26 사용자: 기억나지 않아 재검수가 필요합니다"}})
    # 현 정답지에 있지만 이미지·검수 근거가 완성되지 않은 행도 이유를 남깁니다.
    deferred = []
    for r in rows:
        if r["row"] in matched:
            continue
        paths = [r["error_path"], *r["reference_paths"]]
        try:
            test = any(held_out(p, aihub) for p in paths)
        except ValueError:
            test = False
        if test or r["code"] not in FOCUS | {"오류 없음"}:
            excluded.append({"rows": [r["row"]], "reason": "held_out" if test else "outside_focus_or_no_label", "paths": paths})
            continue
        missing = []
        for path in paths:
            try:
                resolve(data, path)
            except (FileNotFoundError, ValueError):
                missing.append(path)
        deferred.append({"source": "unmatched_sheet_row", "row": r["row"], "work": r["work"], "code": r["code"],
                         "paths": paths, "missing_images": missing, "blockers": ["no_matching_full_scope_pair_review"] +
                         (["missing_images"] if missing else []) + (["no_reference_image"] if not r["reference_paths"] else [])})
    all_records = group_records(positives + negatives)
    assignments = assign_split(all_records)
    validate_split(all_records, aihub)
    # 시험 작품의 기존 cut 파일과도 정확한 image 중복을 검사합니다.
    heldout_images = []
    for path in sorted(Path(data).rglob("*.png")):
        rel = nfc(path.relative_to(data))
        if path.name == "episode.png" or not held_out(rel, aihub):
            continue
        heldout_images.append(info(rel))
    blocked_hashes = {im["pixel_sha256"] for im in heldout_images}
    if any(im["pixel_sha256"] in blocked_hashes for r in all_records for im in r["images"]):
        raise ValueError("시험셋 cut과 동일한 pixel 이미지가 발견됐습니다")
    if {k: file_hash(p) for k, p in sources.items()} != source_hashes:
        raise RuntimeError("생성 중 source 파일이 바뀌었습니다. 새 snapshot으로 다시 실행하십시오")
    def counts(rs):
        return {"pairs": len(rs), "works": dict(Counter(r["work"] for r in rs)),
                "type_sets": dict(Counter("+".join(r["types"]) for r in rs)),
                "single_annotation_pairs": sum(len(r.get("distinct_annotations", [])) == 1 for r in rs)}
    summary = {"created_at": datetime.now(timezone.utc).isoformat(), "kind": "preparation_manifest_not_sft",
        "seed": SEED, "validation_target_fraction": 0.2, "sheet_rows": len(rows),
        "human_review_rows": len(review["answers"]), "confirmed_error_rows": positive_rows,
        "error_pairs": counts(positives), "verified_normal_pairs": 0, "pending_normal_candidates": len(negatives),
        "deferred_sheet_rows": len(deferred), "excluded_sheet_rows": sum(len(r.get("rows", [])) for r in excluded),
        "distinct_annotations": sum(len(r["distinct_annotations"]) for r in positives),
        "ambiguous_multi_annotation_pairs": sum(len(r["distinct_annotations"]) > 1 for r in positives),
        "train": counts([r for r in positives if r["split"] == "train"]),
        "validation": counts([r for r in positives if r["split"] == "validation"]),
        "ready_for_training_pairs": 0, "ready_for_training": False, "ready_for_validation_scoring": False,
        "blockers": ["verified_normal_pairs_missing", "positive_pair_target_boxes_and_final_targets_pending"],
        "review_row_remaps": remaps, "groups": len(assignments),
        "leakage_check": {"known_episode_and_file_and_pixel_overlap": 0, "heldout_work_or_episode": 0,
            "heldout_cut_pixel_overlap": 0, "heldout_cut_images_checked": len(heldout_images),
            "limitations": ["근접 이미지·재촬영·이름을 바꾼 작품은 자동 검출 보장 없음", "AI Hub 원본 전체의 image hash 대조는 미실시; 96개 작품명으로 제외", "추가 데이터와 target crop 생성 시 다시 검사 필요"]}}
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "summary.json", summary)
    write_json(out / "source_snapshot.json", {"source_files": {k: {"name": nfc(p.name), "sha256": source_hashes[k]} for k, p in sources.items()},
        "root_alias": "webtoon_data", "rows": rows, "review": review,
        "human_decision": "기존 FP 30쌍은 정상 label로 확정하지 않고 재검수합니다", "aihub_work_exclusions": aihub})
    write_jsonl(out / "pair_inventory.jsonl", all_records)
    for split in ["train", "validation"]:
        write_jsonl(out / f"{split}.provisional.jsonl", [r for r in positives if r["split"] == split])
        write_jsonl(out / f"{split}.ready.jsonl", [])
    write_jsonl(out / "normal_review_queue.jsonl", negatives)
    write_jsonl(out / "deferred_sheet_rows.jsonl", deferred)
    write_jsonl(out / "excluded.jsonl", excluded)
    write_json(out / "split_groups.json", [{"group_id": g, "split": s,
        "pair_ids": sorted(r["id"] for r in all_records if r["group_id"] == g),
        "episodes": sorted({k[8:] for r in all_records if r["group_id"] == g for k in r["leakage_keys"] if k.startswith("episode:")})}
        for g, s in sorted(assignments.items())])
    if review_html:
        make_review_page(data, samples, negatives, Path(review_html), source_hashes["fp_candidates"])
    write_json(out / "checksums.json", {p.name: file_hash(p) for p in sorted(out.iterdir()) if p.is_file()})
    return summary


def make_review_page(data, samples, records, out, source_hash):
    """모델 답을 숨기고 두 종류 전체를 다시 묻는 로컬 검수 화면입니다."""
    items = []
    records = {r["review_id"]: r for r in records}
    for s in samples:
        if s["id"] not in records:
            continue
        pics = []
        for side in ["prev", "query"]:
            im = crop_candidate(data, s, side)
            ImageDraw.Draw(im).rectangle(s[side]["box"], outline=(255, 40, 30), width=6)
            buf = io.BytesIO()
            im.save(buf, "PNG")
            pics.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
        items.append({"id": s["id"], "episode": s["episode"], "images": pics})
    template = (HERE / "normal_review_template.html").read_text()
    payload = json.dumps({"source_sha256": source_hash, "items": items}, ensure_ascii=False).replace("</", "<\\/")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*PAYLOAD*/null", payload))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--review-html", type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.xlsx, args.data, args.out, args.review_html), ensure_ascii=False, indent=2))
