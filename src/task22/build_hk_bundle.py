"""히어로킬러 합성 시험셋 bundle을 만듭니다(시험 전용, 학습 금지). 조건: docs/work/working/task_22_stage6_hk_conditions.md

쌍 구성(회차당 최대 2쌍)
- 오류 쌍: 앞컷(비교 컷) + 팀원이 만든 error_cut.png
  - 생성소멸 10회차: seed 규칙으로 고른 쌍(testset/hk_selection_v2.json)에서 xlsx 「사용한 컷」(기본=합성대상, 예비1, 예비2)의 앞컷을 씁니다.
    normal_cut.png가 그 검사컷 원본과 pixel까지 같아야 합니다.
  - 좌우 10회차: 팀원이 컷을 직접 골랐습니다(「사용자 지정」). normal_cut.png를 회차 원본에서 찾고,
    자동 쌍 후보(hk_pairs/, end2end make_pairs 출력)에서 변경 영역을 덮는 인물 box이면서 짝 컷이 있는 것을 고릅니다.
    변경 영역과 겹치는 비율이 가장 큰 것, 같으면 파일 순서상 앞의 것. 없으면 그 회차 오류 쌍은 뺍니다(비교 컷 없음).
- 차이 없음 쌍: hk_selection_v2.json의 nodiff 쌍. 팀원 이름 확인(testset/human_hk_names_2026-11-30.json)이 「[다른 인물]」이면 뺍니다.
- 그림은 학습·44교시와 같은 render(80만 화소 상한, 빨간 4px box)를 씁니다. 검사 box가 변경 영역을 다 덮지 않으면 덮도록 넓힙니다.
- 정답: 오류 쌍 = 같은인물 예·차이 있음·종류(xlsx 변경 유형: 생성/소멸 → 생성소멸, 좌우 → 좌우). 차이 없음 쌍 = 차이 없음.
  부위·소품은 채점하지 않습니다.
- 출력 형식은 검증셋 v2 bundle과 같습니다(run_t44_eval_v2.py --stage t44, variant v4_nosheet). 히어로킬러는 시트가 없어 2장입니다.
사용: python build_hk_bundle.py <출력 폴더>
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image

from build_sft_inputs import render
from build_training_manifest import file_hash, pixel_hash, write_json
from sheet_sft_core import ROLE_NOTE, make_messages

Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).resolve().parent
TESTSET = HERE.parent / "testset"
DRIVE = Path("/Users/a/Google Drive/My Drive/캡디_웹툰 테스트/webtoon_data")
SYN = DRIVE / "히어로킬러_합성오류"
XLSX = SYN / "히어로킬러_생성소멸_수정내용_최종.xlsx"
XLSX_ID = "1UXmQcIFQOh3hWpZ9OMGasCMlRm2SZdzR"  # 담당자가 준 링크의 Drive 파일 ID와 같음(확인 2026-11-30)
VARIANT = {"기본": "target", "예비1": 0, "예비2": 1}


def arr(im):
    return np.asarray(im.convert("RGB"))


def read_xlsx():
    rows = {}
    for r in openpyxl.load_workbook(XLSX, data_only=True).active.iter_rows(values_only=True):
        if r and isinstance(r[0], str) and r[0].startswith("ep") and r[2] in ("생성", "소멸", "좌우"):
            rows[r[0]] = {"cut": r[1], "change_type": r[2], "where": r[3], "what": r[4], "coords": r[5], "pixels": r[6], "outside": r[7]}
    return rows


def contains(box, cb):
    return box[0] <= cb[0] and box[1] <= cb[1] and box[2] >= cb[2] + 1 and box[3] >= cb[3] + 1


def widen(box, cb, size):
    if contains(box, cb):
        return list(box), ""
    w, h = size
    return [max(0, min(box[0], cb[0])), max(0, min(box[1], cb[1])), min(w, max(box[2], cb[2] + 1)), min(h, max(box[3], cb[3] + 1))], \
        "검사 box가 변경 영역을 모두 포함하도록 확장"


def change_bbox(normal, error):
    d = (arr(normal) != arr(error)).any(2)
    ys, xs = np.where(d)
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())], int(d.sum())


def locate(ep_img, cut):
    """cut(전체 폭 조각)이 회차 원본의 몇 번째 행에서 시작하는지 찾습니다."""
    E, C = arr(ep_img), arr(cut)
    assert E.shape[1] == C.shape[1], "폭이 다릅니다"
    for y in np.where((E == C[0]).all((1, 2)))[0]:
        if y + C.shape[0] <= E.shape[0] and (E[y:y + C.shape[0]] == C).all():
            return int(y)
    return None


def lr_match(ep, y, h, cb_ep):
    """변경 영역(회차 좌표)을 덮는 인물 box 중 짝 컷이 있는 것을 고릅니다."""
    f = HERE / "hk_pairs" / f"pairs_히어로킬러_{ep}.jsonl"
    if not f.exists():
        return None, "자동 쌍 후보 파일 없음"
    best = None
    for n, r in enumerate(json.loads(x) for x in f.read_text().splitlines() if x.strip()):
        for side, other in (("query", "prev"), ("prev", "query")):
            a, b = r.get(side), r.get(other)
            if not a or not b or a["y1"] <= y or a["y0"] >= y + h:
                continue
            bx = a["box"]
            B = (bx[0], bx[1] + a["y0"], bx[2], bx[3] + a["y0"])
            ix = max(0, min(B[2], cb_ep[2] + 1) - max(B[0], cb_ep[0]))
            iy = max(0, min(B[3], cb_ep[3] + 1) - max(B[1], cb_ep[1]))
            frac = ix * iy / ((cb_ep[2] - cb_ep[0] + 1) * (cb_ep[3] - cb_ep[1] + 1))
            if frac > 0 and (best is None or frac > best[0]):
                best = (frac, n, side, a, b)
    if best is None:
        return None, "변경 영역을 덮는 인물 box에 짝 컷이 없음"
    return best, ""


def main(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    sel = json.loads((TESTSET / "hk_selection_v2.json").read_text())
    names = json.loads((TESTSET / "human_hk_names_2026-11-30.json").read_text())["ans"]
    xl = read_xlsx()
    assert len(xl) == 20, len(xl)
    kind_of = {e["episode"]: e["kind"] for e in sel["episodes"]}
    manual = json.loads((HERE / "hk_lr_manual_picks.json").read_text())["picks"]
    (out / "images").mkdir(parents=True)
    meta, excluded = [], {}

    def emit(pid, group, ep, pieces, gold, extra):
        rendered, phash, rawh = [], [], []
        for i, (piece, box) in enumerate(pieces):
            im = render(piece, box)
            name = f"images/{pid}_{i}.png"
            im.save(out / name)
            rendered.append(name)
            phash.append(pixel_hash(im))
            rawh.append(hashlib.sha256(im.tobytes()).hexdigest())
        meta.append({"id": pid, "group": group, "work": "히어로킬러", "episode": ep, "images": rendered,
                     "rendered_pixel_sha256": phash, "rendered_raw_sha256": rawh, "assistant_target": gold, **extra})

    for e in sorted(sel["episodes"], key=lambda e: e["episode"]):
        ep = e["episode"]
        with Image.open(DRIVE / "히어로킬러" / ep / "episode.png") as im:
            ep_img = im.convert("RGB")
        piece = lambda a: ep_img.crop((0, a["y0"], ep_img.width, a["y1"]))
        # 차이 없음 쌍
        nod = e["nodiff"]
        if names.get(f"hk_{ep}_nod") == "[다른 인물]":
            excluded[f"hk_{ep}_nod"] = "팀원 이름 확인에서 다른 인물"
        else:
            emit(f"hk_{ep}_nod", "nodiff", ep, [(piece(nod["prev"]), nod["prev"]["box"]), (piece(nod["query"]), nod["query"]["box"])],
                 {"같은인물": "예", "차이": "없음", "종류": "없음"},
                 {"pair_source": "hk_selection_v2 nodiff", "person_name": names.get(f"hk_{ep}_nod")})
        # 오류 쌍
        x = xl[ep]
        kind = "좌우" if x["change_type"] == "좌우" else "생성소멸"
        assert kind == kind_of[ep], (ep, kind, kind_of[ep])
        with Image.open(SYN / ep / "normal_cut.png") as a, Image.open(SYN / ep / "error_cut.png") as b:
            normal, error = a.convert("RGB"), b.convert("RGB")
        assert normal.size == error.size, ep
        cb, npx = change_bbox(normal, error)
        gold = {"같은인물": "예", "차이": "있음", "종류": kind}
        info = {"xlsx": {k: (str(v) if v is not None else None) for k, v in x.items()}, "change_bbox_in_check_cut": cb, "changed_pixels": npx}
        if kind == "생성소멸":
            v = VARIANT[x["cut"]]
            pair = e["target"] if v == "target" else e["backups"][v]
            q, p = pair["query"], pair["prev"]
            assert pixel_hash(piece(q)) == pixel_hash(normal), f"{ep} normal_cut이 지정 검사컷과 다름"
            box, note = widen(q["box"], cb, error.size)
            emit(f"hk_{ep}_syn", "error", ep, [(piece(p), p["box"]), (error, box)], gold,
                 {**info, "pair_source": f"hk_selection_v2 {x['cut']}", "localization_note": note, "person_name": names.get(f"hk_{ep}_syn") if v == "target" else None})
        else:
            y = locate(ep_img, normal)
            assert y is not None, f"{ep} normal_cut을 회차 원본에서 찾지 못함"
            h = normal.height
            m, why = lr_match(ep, y, h, [cb[0], cb[1] + y, cb[2], cb[3] + y])
            if m is None:
                mp = manual.get(ep)
                if mp is None:
                    excluded[f"hk_{ep}_syn"] = why
                    continue
                c = mp["compare"]
                cp = ep_img.crop((0, c["y0"], ep_img.width, c["y1"]))
                cbox = c["box"] or [5, 5, cp.width - 5, cp.height - 5]
                if mp["test_box"] == "full":
                    tbox = [5, 5, error.width - 5, error.height - 5]
                else:
                    tbox = [max(0, cb[0] - 15), max(0, cb[1] - 15), min(error.width, cb[2] + 16), min(error.height, cb[3] + 16)]
                tbox, note = widen(tbox, cb, error.size)
                emit(f"hk_{ep}_syn", "error", ep, [(cp, cbox), (error, tbox)], gold,
                     {**info, "pair_source": f"assistant가 고른 앞컷(piece {c['piece']}, y {c['y0']}~{c['y1']}): {mp['why']}",
                      "compare_box_source": c["source"], "check_cut_y_in_episode": [y, y + h], "localization_note": note,
                      "person_name": None, "human_pair_reviewed": False})
                continue
            frac, n, side, a, b = m
            box_cut = [a["box"][0], max(0, a["box"][1] + a["y0"] - y), a["box"][2], min(h, a["box"][3] + a["y0"] - y)]
            box, note = widen(box_cut, cb, error.size)
            emit(f"hk_{ep}_syn", "error", ep, [(piece(b), b["box"]), (error, box)], gold,
                 {**info, "pair_source": f"hk_pairs line {n} ({side} box가 변경 영역의 {frac:.2f}를 덮음, 짝 컷 piece {b['piece']})",
                  "check_cut_y_in_episode": [y, y + h], "localization_note": note, "person_name": None})
    prompt = (HERE / "judge_v4.txt").read_text().strip()
    user = {"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": prompt}]}
    msgs = make_messages([user, {"role": "assistant", "content": [{"type": "text", "text": ""}]}], False)[:1]
    assert msgs[0]["content"][-1]["text"] == prompt + ROLE_NOTE
    (out / "v4_nosheet").mkdir()
    (out / "v4_nosheet/t44.inference.jsonl").write_text("".join(
        json.dumps({"id": m["id"], "group": m["group"], "images": m["images"], "messages": msgs}, ensure_ascii=False) + "\n" for m in meta))
    (out / "t44.metadata.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta))
    summary = {"version": "hk_synth_v1", "pairs": len(meta), "groups": dict(Counter(m["group"] for m in meta)),
               "kinds": dict(Counter(m["assistant_target"]["종류"] for m in meta)), "excluded": excluded,
               "xlsx": str(XLSX), "xlsx_drive_id": XLSX_ID, "xlsx_sha256": file_hash(XLSX),
               "selection_sha256": file_hash(TESTSET / "hk_selection_v2.json"),
               "box_provenance": "자동 쌍 후보(end2end make_pairs)의 인물 box. 사람 검수 아님",
               "manual_picks_sha256": file_hash(HERE / "hk_lr_manual_picks.json")}
    write_json(out / "summary.json", summary)
    write_json(out / "checksums.json", {p.relative_to(out).as_posix(): file_hash(p) for p in sorted(out.rglob("*"))
                                        if p.is_file() and p != out / "checksums.json"})
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
