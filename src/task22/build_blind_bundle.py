"""stage 7-1 편집 흔적 점검 입력: 같은 그림을 두 장 넣은 쌍을 만듭니다. 정답은 모두 「차이 없음」입니다.
조건: docs/work/plans/task_22_stage7_synth_plan.md 7-1

- A syn_error  : 합성 오류 검사컷 × 2 (검증셋 추가분 16 + 히어로킬러 20)
- B syn_normal : 같은 사례의 원본 컷 × 2, A와 같은 box·크기 (검증셋은 N쌍의 검사컷, 히어로킬러는 normal_cut을 A와 같은 box로 다시 그림)
- C real_error : 44교시 오류 검사컷 × 2 (13)
- D real_nodiff: 44교시 차이 없음 검사컷 × 2 (39)
그림은 기존 bundle에서 이미 그린 것을 그대로 씁니다. 히어로킬러 원본 컷만 새로 그리며, 같은 box로 다시 그린 오류 컷이
기존 bundle 그림과 pixel까지 같은지 확인해 box가 같음을 보장합니다.
사용: python build_blind_bundle.py <출력 폴더>
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

import build_hk_bundle as hk
from build_sft_inputs import render
from build_training_manifest import file_hash, pixel_hash, write_json
from sheet_sft_core import ROLE_NOTE, make_messages

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
O = Path("/Users/a/Documents/Codex/2026-11-26/lo/outputs")
VAL, HKB, T44 = O / "val_v2/bundle", O / "hk_eval_v1/bundle", O / "t44_lora_eval_v1/bundle_v2"


def read(p):
    return [__import__("json").loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def hk_boxes():
    """build_hk_bundle과 같은 규칙으로 히어로킬러 오류 쌍의 검사컷 box를 다시 계산합니다."""
    sel = json.loads((hk.TESTSET / "hk_selection_v2.json").read_text())
    xl = hk.read_xlsx()
    manual = json.loads((HERE / "hk_lr_manual_picks.json").read_text())["picks"]
    out = {}
    for e in sel["episodes"]:
        ep = e["episode"]
        x = xl[ep]
        with Image.open(hk.SYN / ep / "normal_cut.png") as a, Image.open(hk.SYN / ep / "error_cut.png") as b:
            normal, error = a.convert("RGB"), b.convert("RGB")
        cb, _ = hk.change_bbox(normal, error)
        if x["change_type"] != "좌우":
            v = hk.VARIANT[x["cut"]]
            q = (e["target"] if v == "target" else e["backups"][v])["query"]
            box, _ = hk.widen(q["box"], cb, error.size)
        else:
            with Image.open(hk.DRIVE / "히어로킬러" / ep / "episode.png") as im:
                ep_img = im.convert("RGB")
            y = hk.locate(ep_img, normal)
            h = normal.height
            m, _ = hk.lr_match(ep, y, h, [cb[0], cb[1] + y, cb[2], cb[3] + y])
            if m is None:
                mp = manual[ep]
                tbox = [5, 5, error.width - 5, error.height - 5] if mp["test_box"] == "full" else \
                    [max(0, cb[0] - 15), max(0, cb[1] - 15), min(error.width, cb[2] + 16), min(error.height, cb[3] + 16)]
                box, _ = hk.widen(tbox, cb, error.size)
            else:
                a = m[3]
                box_cut = [a["box"][0], max(0, a["box"][1] + a["y0"] - y), a["box"][2], min(h, a["box"][3] + a["y0"] - y)]
                box, _ = hk.widen(box_cut, cb, error.size)
        out[ep] = (normal, error, box)
    return out


def main(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    (out / "images").mkdir(parents=True)
    rows = []

    def add(pid, group, src_img=None, pil=None, note=""):
        name = f"images/{pid}.png"
        if pil is not None:
            pil.save(out / name)
        else:
            shutil.copy2(src_img, out / name)
        with Image.open(out / name) as im:
            im = im.convert("RGB")
            ph = pixel_hash(im)
            raw = __import__("hashlib").sha256(im.tobytes()).hexdigest()
        rows.append({"id": pid, "group": group, "images": [name, name], "rendered_pixel_sha256": [ph, ph],
                     "rendered_raw_sha256": [raw, raw], "assistant_target": {"같은인물": "예", "차이": "없음", "종류": "없음"},
                     "source_note": note})

    # 검증셋 추가분 16사례: E·N 검사컷의 box·크기가 같음을 확인(빨간 box pixel 위치 비교는 사전 점검에서 16/16 같음)
    for m in read(VAL / "t44.metadata.jsonl"):
        if m["group"] != "error":
            continue
        e_img, n_img = VAL / m["images"][1], VAL / m["images"][1].replace("_E_", "_N_")
        with Image.open(e_img) as a, Image.open(n_img) as b:
            assert a.size == b.size, m["id"]
        add(f"blindA_{m['case_id']}", "syn_error", e_img, note=f"검증셋 {m['id']} 검사컷")
        add(f"blindB_{m['case_id']}", "syn_normal", n_img, note=f"검증셋 {m['id'].replace('_E', '_N')} 검사컷")
    # 히어로킬러 20사례
    hk_meta = {m["id"]: m for m in read(HKB / "t44.metadata.jsonl")}
    for ep, (normal, error, box) in sorted(hk_boxes().items()):
        m = hk_meta[f"hk_{ep}_syn"]
        re_err = render(error, box)
        assert pixel_hash(re_err) == m["rendered_pixel_sha256"][1], f"{ep} 다시 그린 오류 컷이 bundle과 다름"
        add(f"blindA_hk_{ep}", "syn_error", HKB / m["images"][1], note=f"히어로킬러 {m['id']} 검사컷")
        add(f"blindB_hk_{ep}", "syn_normal", pil=render(normal, box), note=f"히어로킬러 {ep} normal_cut, 오류 컷과 같은 box")
    # 44교시
    for m in read(T44 / "t44.metadata.jsonl"):
        if m["group"] == "error":
            add(f"blindC_{m['id'].replace('|', '_')}", "real_error", T44 / m["images"][1], note=f"44교시 {m['id']} 검사컷")
        elif m["group"] == "nodiff":
            add(f"blindD_{m['id'].replace('|', '_')}", "real_nodiff", T44 / m["images"][1], note=f"44교시 {m['id']} 검사컷")
    prompt = (HERE / "judge_v4.txt").read_text().strip()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
    msgs = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], False)[:1]
    assert msgs[0]["content"][-1]["text"] == prompt + ROLE_NOTE
    (out / "v4_nosheet").mkdir()
    (out / "v4_nosheet/t44.inference.jsonl").write_text("".join(
        json.dumps({"id": r["id"], "group": r["group"], "images": r["images"], "messages": msgs}, ensure_ascii=False) + "\n" for r in rows))
    (out / "t44.metadata.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {"version": "blind_same_image_v1", "pairs": len(rows), "groups": dict(Counter(r["group"] for r in rows))}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*"))
                                        if p.is_file() and p != out / "checksums.json"})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1])
