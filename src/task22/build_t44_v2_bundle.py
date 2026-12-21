"""44교시 63쌍 추론 입력 v2: B 질문 형식과 시트(세 번째 그림) 입력을 더합니다. 그림 126장은 v1 bundle과 같은 파일입니다.

variant 4가지(질문 × 시트):
- v4_nosheet : judge_v4 + 시트 안내 문단, 2장   (v1 bundle과 같은 입력. control·sheet 모델 기존 조건)
- v4_sheet   : judge_v4 + 시트 안내 문단, 시트가 있는 쌍은 3장   (+A 모델 + 시트 입력)
- b_nosheet  : judge_v4_b + 시트 안내 문단, 2장   (+B, +A+B 모델)
- b_sheet    : judge_v4_b + 시트 안내 문단, 시트가 있는 쌍은 3장   (+A+B 모델 + 시트 입력)
시트 연결 규칙(추론 전에 고정): 팀원이 답한 인물 이름(testset/human_44_names_2026-11-30.json, 52쌍)이 시트 8명 중 하나면 그 시트를 붙입니다.
가르마 11쌍은 이름 답이 없어 시트를 붙이지 않습니다. 시트 그림은 Drive sheet/44교시/(Codex가 만든 것, 사람 검수 전).
누수 검사: 시트 provenance의 그림 출처(회차·조각·y)가 시험 쌍 조각(±1조각) 또는 오류 줄 y 구간(±100px)과 겹치면 중단합니다.
사용: python build_t44_v2_bundle.py <t44_lora_eval_v1 폴더>
"""
import hashlib
import json
import shutil
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from PIL import Image

from build_training_manifest import file_hash, write_json
from sheet_sft_core import ROLE_NOTE, make_messages

HERE = Path(__file__).resolve().parent
TESTSET = HERE.parent / "testset"
SHEET_DIR = Path("/Users/a/Google Drive/My Drive/캡디_웹툰 테스트/sheet/44교시")
PROV = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs/test_sheets/44/provenance.json")
nfc = lambda s: unicodedata.normalize("NFC", s)


def pixel_hash(im):
    return hashlib.sha256(f"RGB:{im.width}:{im.height}:".encode() + im.tobytes()).hexdigest()


def leak_check(prov, ts):
    """시트 그림 출처가 시험 쌍 조각(±1)·오류 줄 y(±100)와 겹치는지 봅니다."""
    test_pieces, err_y = [], []
    for g in ("nodiff_pairs", "parting_pairs"):
        for p in ts[g]:
            ep = p["episode"].split("/")[-1]
            for s in ("prev", "query"):
                test_pieces.append((ep, p[s]["piece"], p[s]["y0"], p[s]["y1"]))
    for L in ts["lines"]:
        if L.get("y"):
            err_y.append((L["episode"].split("/")[-1], L["y"][0] - 100, L["y"][1] + 100))
    bad = []
    for name, v in prov.items():
        for pn in v["panels"]:
            for ep, piece, y0, y1 in test_pieces:
                if pn["ep"] == ep and (abs(pn["piece"] - piece) <= 1 or (pn["y0"] < y1 and y0 < pn["y1"])):
                    bad.append((name, pn["ep"], pn["piece"], "시험 쌍 조각", piece))
            for ep, a, b in err_y:
                if pn["ep"] == ep and pn["y0"] < b and a < pn["y1"]:
                    bad.append((name, pn["ep"], pn["piece"], "오류 줄 y", (a, b)))
    return bad


def main(root):
    root = Path(root)
    v1 = root / "bundle"
    out = root / "bundle_v2"
    if out.exists():
        raise FileExistsError(out)
    ts = json.loads((TESTSET / "real_44_testset.json").read_text())
    prov = json.loads(PROV.read_text())
    bad = leak_check(prov, ts)
    if bad:
        raise SystemExit(f"시트 누수 의심: {bad[:10]}")
    names = json.loads((TESTSET / "human_44_names_2026-11-30.json").read_text())["ans"]
    sheets = {}
    for f in sorted(SHEET_DIR.glob("*.png")):
        n = nfc(f.stem)
        assert n in prov, n
        assert file_hash(f) == file_hash(PROV.parent / f.name), f"Drive 시트와 provenance 사본이 다름: {n}"
        sheets[n] = f
    assert len(sheets) == 8
    meta = {m["id"]: m for m in map(json.loads, (v1 / "t44.metadata.jsonl").read_text().splitlines())}
    base_rows = [json.loads(x) for x in (v1 / "control/t44.inference.jsonl").read_text().splitlines() if x.strip()]
    shutil.copytree(v1 / "images", out / "images")
    (out / "sheets").mkdir()
    sheet_files = {}
    for n, f in sheets.items():
        with Image.open(f) as im:
            rgb = im.convert("RGB")
        rel = f"sheets/{hashlib.sha1(n.encode()).hexdigest()[:10]}.png"
        rgb.save(out / rel)
        sheet_files[n] = {"file": rel, "source": str(f), "source_sha256": file_hash(f), "pixel_sha256": pixel_hash(rgb), "size": list(rgb.size)}
    prompts = {"v4": (HERE / "judge_v4.txt").read_text().strip(), "b": (HERE / "judge_v4_b.txt").read_text().strip()}
    link = {}
    for r in base_rows:
        k = r["id"]
        key = f"t44_row{meta[k]['row']}" if r["group"] == "error" else (f"t44_{meta[k]['pair_id']}" if r["group"] == "nodiff" else None)
        nm = names.get(key) if key else None
        link[k] = nm if nm in sheets else None
    variants = {}
    for pv, prompt in prompts.items():
        for use_sheet in (False, True):
            name = f"{pv}_{'sheet' if use_sheet else 'nosheet'}"
            rows = []
            for r in base_rows:
                user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
                has = use_sheet and link[r["id"]] is not None
                msgs = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], has)[:1]
                assert msgs[0]["content"][-1]["text"] == prompt + ROLE_NOTE
                imgs = r["images"] + ([sheet_files[link[r["id"]]]["file"]] if has else [])
                rows.append({"id": r["id"], "group": r["group"], "images": imgs, "messages": msgs})
            (out / name).mkdir()
            (out / name / "t44.inference.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
            variants[name] = {"pairs": len(rows), "with_sheet": sum(len(x["images"]) == 3 for x in rows)}
    # v4_nosheet는 v1 입력과 글자까지 같아야 합니다.
    assert (out / "v4_nosheet/t44.inference.jsonl").read_text() == (v1 / "control/t44.inference.jsonl").read_text()
    md = []
    for k, m in meta.items():
        nm = link[k]
        md.append({**m, "sheet_person": nm, "sheet_file": sheet_files[nm]["file"] if nm else None,
                   "sheet_pixel_sha256": sheet_files[nm]["pixel_sha256"] if nm else None})
    (out / "t44.metadata.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in md))
    by_group = Counter((m["group"], m["sheet_person"] is not None) for m in md)
    summary = {"version": "t44_bundle_v2", "variants": variants, "prompt_sha256": {k: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
               for k, f in (("v4", "judge_v4.txt"), ("b", "judge_v4_b.txt"))},
               "sheet_rule": "팀원 인물 이름 답(human_44_names_2026-11-30.json)이 시트 8명 중 하나인 쌍에 그 시트를 세 번째 그림으로 붙임. 가르마 11쌍은 이름 답이 없어 시트 없음",
               "sheet_people_pairs": dict(Counter(m["sheet_person"] for m in md if m["sheet_person"])),
               "sheet_by_group": {f"{g}|{'시트' if s else '없음'}": n for (g, s), n in sorted(by_group.items())},
               "sheets": sheet_files, "sheet_review": "Codex가 시험 쌍 제외 규칙으로 만든 시트. 사람 검수 전(provenance rule 문구)",
               "leak_check": "통과(시험 쌍 조각 ±1, 오류 줄 y ±100 겹침 0건)", "name_answers": "팀원 1명(human_44_names_2026-11-30.json who 칸)"}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*"))
                                        if p.is_file() and p != out / "checksums.json"})
    print(json.dumps({k: summary[k] for k in ("variants", "sheet_people_pairs", "sheet_by_group", "leak_check")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
